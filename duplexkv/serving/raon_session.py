"""Eviction of the Raon-SpeechChat thinker cache, one decision per 80 ms step (Sec. 4.3, Algorithm 3)."""

import torch

from duplexkv.gate import EvictionGate
from duplexkv.inference import RankAggregatedEviction, compact


class EvictionSession:
    """Per-KV-head Top-M eviction on the thinker's decoder layers of one stream.

    The first forward is the prompt: its length is the prefix, which is never evicted and not counted toward M.
    Every later forward is one step that appends N_t, and the decision before it keeps M - |N_t| earlier rows.
    """

    def __init__(self, thinker, gate: EvictionGate | None, budget: int,
                 weights: tuple[float, float, float], trace: bool) -> None:
        cfg = thinker.config
        self.thinker, self.gate, self.budget = thinker, gate, budget
        self.n_layers, self.n_kv = cfg.num_hidden_layers, cfg.num_key_value_heads
        self.device = next(thinker.parameters()).device
        self.rule = RankAggregatedEviction(self.n_layers, self.n_kv, budget, weights)
        self.retained = torch.ones(self.n_layers, self.n_kv, 0, dtype=torch.bool, device=self.device)
        self.positions = torch.zeros(self.n_layers, self.n_kv, 0, dtype=torch.long, device=self.device)
        self.mask: torch.Tensor | None = None
        self.prefix = self.prompt_rows = self.cur_end = self.q_start = self.n_steps = 0
        self.frozen = False
        self.widths: list[int] = []
        self.evicted: list[int] = []
        self.snapshots: list[torch.Tensor] | None = [] if trace else None
        self._handles: list = []

    def attach(self) -> None:
        for layer in self.thinker.layers:
            self._handles.append(layer.register_forward_pre_hook(self._before_layer, with_kwargs=True))
            self._handles.append(layer.self_attn.register_forward_hook(self._observe_attention))
        self._handles.append(self.thinker.register_forward_hook(self._observe_hidden))

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _before_layer(self, layer, args, kwargs):
        if layer.self_attn.layer_idx == 0:
            self._begin_step(kwargs)
        kwargs["attention_mask"] = self.mask
        return args, kwargs

    def _begin_step(self, kwargs: dict) -> None:
        """Decide, compact every layer's cache, and build the mask over the compacted columns."""
        cache, base = kwargs["past_key_values"], kwargs["attention_mask"]
        q = int(kwargs["cache_position"].numel())
        held = cache.get_seq_length()
        assert base.is_floating_point() and base.shape[-1] == held + q, (
            "the thinker must run on an eager growable cache with an additive mask")
        if self.n_steps == 0:
            self.prefix = self.prompt_rows = q
        self.q_start, self.cur_end = self.cur_end, self.cur_end + q
        self.retained = torch.cat([self.retained, self.retained.new_ones(self.n_layers, self.n_kv, q)], dim=-1)
        if not self.frozen:
            self.retained = self.rule.decide(self.retained, self.cur_end, self.prefix)
        arrived = torch.arange(self.q_start, self.cur_end, device=self.device)
        arrived = arrived.expand(self.n_layers, self.n_kv, q)
        if not self.frozen and self.cur_end - self.prefix > self.budget:
            kept = []
            for index, layer in enumerate(cache.layers):
                layer.keys, layer.values, positions = compact(
                    layer.keys, layer.values, self.retained[index], self.positions[index])
                kept.append(positions)
            self.positions = torch.cat([torch.stack(kept), arrived], dim=-1)
        else:
            self.positions = torch.cat([self.positions, arrived], dim=-1)
        width = self.positions.shape[-1] - q
        visible = base.new_zeros(*base.shape[:-1], width)
        self.mask = torch.cat([visible, base[..., held:]], dim=-1)
        self.widths.append(width + q)
        self.evicted.append(held - width)
        if self.snapshots is not None:
            self.snapshots.append(self.positions.to("cpu", torch.int32))

    def _observe_attention(self, module, args, output) -> None:
        probs = output[1]
        assert probs is not None, "the thinker must run with eager attention"
        layer = module.layer_idx
        self.rule.observe_attention(layer, probs[0], self.positions[layer], self.cur_end)

    def _observe_hidden(self, module, args, output) -> None:
        """Price the rows of this step from the final-norm hidden state. The prompt is not priced."""
        if self.n_steps > 0:
            rows = output.last_hidden_state[0].detach().float().cpu()
            self.rule.observe_log_alpha(self.q_start, self.price(rows))
        self.n_steps += 1

    def price(self, rows: torch.Tensor) -> torch.Tensor:
        """log alpha of the rows of a step. Without a gate the rows are priced 0, which a rule with gate weight 0 never reads."""
        return rows.new_zeros(rows.shape[0]) if self.gate is None else self.gate(rows)

    def summary(self) -> dict:
        return {"steps": self.n_steps, "prefix": self.prefix, "budget": self.budget,
                "cache_width": self.widths, "evicted": self.evicted}
