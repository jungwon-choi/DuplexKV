"""Eviction of one MiniCPM-o duplex stream, decided before every input's forward (Sec. 4.3, Algorithm 3)."""

import torch

from duplexkv.gate import EvictionGate
from duplexkv.inference import RankAggregatedEviction, compact


class EvictionSession:
    """Per-KV-head eviction of the thinker cache, attached to a duplex model's stream decoder.

    Each input (the chunk marker, the audio block, then one token each) is one step. Before its
    forward the step's rows N_t are appended and counted toward the budget M, every (layer, KV head)
    keeps its top M - |N_t| of the previous step's retained positions, and the cache is compacted
    to the retained slots. Retained keys keep the position they were written at. After the
    forward the step's attention is accumulated and its rows are scored by the gate.
    With `reserve` the newest `reserve` counted rows stay out of the ranking for the first
    decision, the realtime graph serves the later ones.
    """

    def __init__(self, llm, decoder, gate: EvictionGate, rule: RankAggregatedEviction,
                 record_positions: bool = False, reserve: int = 0) -> None:
        self.llm = llm
        self.decoder = decoder
        self.gate = gate
        self.rule = rule
        self.record_positions = record_positions
        self.reserve = reserve
        self.layers = llm.model.layers
        self.device = llm.device
        self.prefix = 0
        self.stream_end = 0
        self.step_start = 0
        self.frozen = False
        self.retained: torch.Tensor | None = None
        self.positions: torch.Tensor | None = None
        self.step_ends: list[int] = []
        self.cache_widths: list[int] = []
        self.evicted_per_step: list[int] = []
        self.position_trace: list[torch.Tensor] = []
        self.realtime = None
        self.tags = None
        self._wrapped = False
        self._handles: list = []
        self._vendor_forward = None

    def attach(self) -> None:
        """Hook the stream decoder and the language model. The prefix is what the cache holds now."""
        cache = self.decoder.cache
        self.prefix = self.stream_end = int(cache.key_cache[0].shape[2])
        n_layers, n_kv = len(self.layers), cache.key_cache[0].shape[1]
        self.retained = torch.ones(n_layers, n_kv, self.prefix, dtype=torch.bool, device=self.device)
        self.positions = torch.arange(self.prefix, device=self.device).expand(n_layers, n_kv, -1).clone()
        self._vendor_forward = self.decoder.feed
        self.decoder.feed = self._forward_input
        self._wrapped = True
        self.decoder.get_cache_length = lambda: self.stream_end
        for layer in self.layers:
            self._handles.append(layer.self_attn.register_forward_hook(self._observe_attention))
        self._handles.append(self.llm.model.norm.register_forward_hook(self._observe_hidden))

    def release(self) -> None:
        """Remove the hooks and the input wrapper. The stream length binding stays."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        del self.decoder.feed
        self._wrapped = False

    def detach(self) -> None:
        if self._wrapped:
            self.release()
        del self.decoder.get_cache_length

    def record_graphed_step(self, end: int, q: int, positions: torch.Tensor) -> None:
        """Bookkeeping of a step served by the realtime graph, which keeps the cache at its width."""
        self.step_ends.append(end)
        self.cache_widths.append(int(positions.shape[-1]))
        self.evicted_per_step.append(q)
        if self.record_positions:
            self.position_trace.append(positions.to("cpu", torch.int32))

    @torch.no_grad()
    def _forward_input(self, embeds: torch.Tensor, return_logits: bool = False):
        if self.realtime is not None and self.realtime.ready(int(embeds.shape[0])):
            self.realtime.hand_off()
            return self._vendor_forward(embeds, return_logits=return_logits)
        if self.tags is not None:
            self.tags.tag(embeds)
        start = self.stream_end
        end = start + int(embeds.shape[0])
        self._decide(start, end)
        out = self._vendor_forward(embeds, return_logits=return_logits)
        self.stream_end = end
        return out

    def _decide(self, start: int, end: int) -> None:
        n_layers, n_kv, _ = self.retained.shape
        appended = self.retained.new_ones(n_layers, n_kv, end - start)
        before = torch.cat([self.retained, appended], dim=-1)
        keep = before if self.frozen else self._rank(before, end)
        evicted = int((before != keep).sum()) // (n_layers * n_kv)
        if evicted:
            self._compact(keep)
        new = torch.arange(start, end, device=self.device).expand(n_layers, n_kv, -1)
        self.positions = torch.cat([self.positions, new], dim=-1)
        self.retained = keep
        self.step_start = start
        self.step_ends.append(end)
        self.cache_widths.append(int(self.positions.shape[-1]))
        self.evicted_per_step.append(evicted)
        if self.record_positions:
            self.position_trace.append(self.positions.to("cpu", torch.int32))

    def _rank(self, before: torch.Tensor, end: int) -> torch.Tensor:
        if not self.reserve:
            return self.rule.decide(before, end, self.prefix)
        if sum(self.evicted_per_step):
            raise RuntimeError("reserve is served by the realtime graph after the first decision, "
                               "the step that follows it has to be a captured size")
        # Before the first eviction every row holds every position, so the newest counted rows are the newest positions.
        scored = self.rule.n_scored
        self.rule.n_scored = min(scored, end - self.reserve)
        try:
            return self.rule.decide(before, end, self.prefix)
        finally:
            self.rule.n_scored = scored

    def _compact(self, keep: torch.Tensor) -> None:
        cache = self.decoder.cache
        positions = []
        for layer in range(len(self.layers)):
            keys, values, slot_positions = compact(cache.key_cache[layer], cache.value_cache[layer],
                                                   keep[layer], self.positions[layer])
            cache.key_cache[layer], cache.value_cache[layer] = keys, values
            positions.append(slot_positions)
        self.positions = torch.stack(positions)

    def _observe_attention(self, module, args, output) -> None:
        probs = output[1]
        self.rule.observe_attention(module.layer_idx, probs[0], self.positions[module.layer_idx],
                                    self.step_ends[-1])

    def _observe_hidden(self, module, args, output) -> None:
        rows = output[0].detach().float().cpu()
        self.rule.observe_log_alpha(self.step_start, self.gate(rows))

    def summary(self) -> dict:
        return {"prefix": self.prefix, "budget": self.rule.budget, "steps": len(self.step_ends),
                "step_ends": self.step_ends, "cache_width": self.cache_widths,
                "evicted_per_step": self.evicted_per_step}
