"""CUDA graphs of one thinker step on a cache of fixed width k = prefix + M (Appendix J).

A step is the policy step of `fixed_width` followed by the language model forward over the step's q input rows, captured once per
bucket q. The survivors fill the first k - q columns of the cache buffers and the forward writes the input rows after them. A forward
hook on every attention module adds the step's attention A to the accumulator of the state. A replay reads no host value because the
caller sets the stream extent and the scored count in place (`StaticState.set_extent`). Append mode is Full KV on the same
buffers: column c holds stream row c, nothing is evicted and no attention is accumulated.
"""

import inspect

import torch
from transformers import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast

from duplexkv.realtime.fixed_width import StaticState

WARMUP_STEPS = 3
NEW_ROW_MASKS = ("visible", "causal")


class RowCache(Cache):
    """The cache the model sees: fixed per-layer buffers with the step's rows written after the survivors, or at `cols` in append mode."""

    def __init__(self, keys: list[torch.Tensor], values: list[torch.Tensor]) -> None:
        if "layers" not in inspect.signature(Cache.__init__).parameters:
            super().__init__()
        self.keys, self.values = keys, values
        self.q = 0
        self.cols: torch.Tensor | None = None

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if self.cols is not None:
            self.keys[layer_idx].index_copy_(2, self.cols, key_states)
            self.values[layer_idx].index_copy_(2, self.cols, value_states)
        else:
            width = self.keys[layer_idx].shape[2]
            self.keys[layer_idx][:, :, width - self.q:] = key_states
            self.values[layer_idx][:, :, width - self.q:] = value_states
        return self.keys[layer_idx], self.values[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.keys[0].shape[2]


def new_rows_mask(q: int, k: int, evicted: torch.Tensor, mode: str, dtype: torch.dtype) -> torch.Tensor:
    """Additive mask (1, 1, q, k) of a step that appends q rows to a cache compacted to k columns.

    The survivors are visible to every new row. With `causal` a new row sees itself and the rows before it. With `visible` row i sees
    new row j when j - i <= evicted, where `evicted` = cur_end - k is the number of rows the stream has dropped (a device scalar).
    """
    mask = torch.zeros(1, 1, q, k, device=evicted.device, dtype=dtype)
    rows = torch.arange(q, device=evicted.device)
    hidden = rows[None, :] - rows[:, None] > (evicted if mode == "visible" else 0)
    mask[..., k - q:] = torch.zeros(q, q, device=evicted.device, dtype=dtype).masked_fill(hidden, torch.finfo(dtype).min)
    return mask


def append_rows_mask(q: int, k: int, cur_end: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Additive mask (1, 1, q, k) of a step that writes q rows at the columns cur_end .. cur_end + q - 1, row i sees columns c <= cur_end + i."""
    own = cur_end + torch.arange(q, device=cur_end.device)
    hidden = torch.arange(k, device=cur_end.device)[None, :] > own[:, None]
    return torch.zeros(1, 1, q, k, device=cur_end.device, dtype=dtype).masked_fill(hidden, torch.finfo(dtype).min)


class ThinkerGraph:
    """One graph per bucket of input rows over a shared fixed-width state and cache.

    `text_forward` is the language model's forward and `text` the module whose layers are hooked and sized. `model` keeps the
    thinker's `accepted_thinker_hidden_states` (None when the backbone keeps none). `weights` are (w_g, w_a, w_d) as
    `fixed_width.normalised` returns them. `reserve` is the number of newest counted slots per row kept out of the ranking.
    `gate_head` maps the step's final-norm hidden rows (1, q, hidden) to log alpha (1, q), as `EvictionGate` does, and the graph
    writes gate_threshold + log alpha at the step's stream rows. `append=True` is Full KV: `prefix` is 0 and `budget` is the width.
    """

    def __init__(self, text_forward, text, *, prefix: int, budget: int, weights: tuple[float, float, float], max_len: int,
                 buckets: tuple[int, ...], new_rows: str, model=None, reserve: int = 0, gate_head=None,
                 gate_threshold: float = 0.0, append: bool = False) -> None:
        assert new_rows in NEW_ROW_MASKS, new_rows
        assert not append or (gate_head is None and prefix == 0), "append mode is the forward alone on a cache without a prefix"
        assert gate_head is None or weights[0] != 0, "the gate head prices rows for a ranking that weights the gate"
        assert reserve <= budget, f"reserve {reserve} exceeds the budget {budget}"
        self.append, self.new_rows, self.model, self.text_forward = append, new_rows, model, text_forward
        self.prefix, self.budget, self.weights, self.reserve = prefix, budget, weights, reserve
        self.attn_capture = weights[1] != 0 and not append
        self.gate_head, self.gate_threshold = gate_head, float(gate_threshold)
        self.k = prefix + budget
        self.buckets = buckets
        self.text = text
        cfg = text.config
        self.n_layers, self.n_kv = cfg.num_hidden_layers, cfg.num_key_value_heads
        self.group = cfg.num_attention_heads // self.n_kv
        self.hidden_size = cfg.hidden_size
        self.device = next(text.parameters()).device
        self.dtype = next(text.parameters()).dtype
        shape = (1, self.n_kv, self.k, cfg.head_dim)
        self.keys = [torch.zeros(shape, device=self.device, dtype=self.dtype) for _ in range(self.n_layers)]
        self.values = [torch.zeros(shape, device=self.device, dtype=self.dtype) for _ in range(self.n_layers)]
        self.cache = RowCache(self.keys, self.values)
        self.state = StaticState(self.n_layers, self.n_kv, self.k, prefix, max_len, self.device)
        self.emb: dict[int, torch.Tensor] = {}
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.bodies: dict[int, object] = {}
        self.out: dict[int, torch.Tensor] = {}
        self.accepted: dict[int, object] = {}
        self.last_out: torch.Tensor | None = None

    def has_bucket(self, q: int) -> bool:
        return q in self.graphs

    def load_append(self, past_keys: list[torch.Tensor], past_values: list[torch.Tensor], cur_end: int) -> None:
        """Append mode: take over the cache of a session that has evicted nothing, its cur_end rows into the first cur_end columns."""
        assert self.append and all(t.shape[2] == cur_end for t in past_keys), f"a cache of {past_keys[0].shape[2]} rows at stream extent {cur_end}"
        assert cur_end + max(self.buckets) <= self.k, f"stream extent {cur_end} leaves no room for a step of {max(self.buckets)} rows in {self.k} columns"
        for layer in range(self.n_layers):
            self.keys[layer].zero_()
            self.values[layer].zero_()
            self.keys[layer][:, :, :cur_end].copy_(past_keys[layer])
            self.values[layer][:, :, :cur_end].copy_(past_values[layer])
        self.state.set_extent(cur_end, cur_end)

    def load(self, past_keys: list[torch.Tensor], past_values: list[torch.Tensor], pos: torch.Tensor, acc: torch.Tensor,
             gate_by_pos: torch.Tensor, cur_end: int, n_scored: int) -> None:
        """Take over the state of a running session at a step boundary: k slots per row, their positions and accumulators."""
        for layer in range(self.n_layers):
            self.keys[layer].copy_(past_keys[layer])
            self.values[layer].copy_(past_values[layer])
        self.state.pos.copy_(pos)
        self.state.acc.copy_(acc)
        self.state.gate_by_pos.zero_()
        self.state.gate_by_pos[: gate_by_pos.numel()].copy_(gate_by_pos)
        self.state.set_extent(cur_end, n_scored)

    def _snapshot(self) -> dict:
        saved = {"keys": [t.clone() for t in self.keys], "values": [t.clone() for t in self.values], "acc": self.state.acc.clone(),
                 "pos": self.state.pos.clone(), "cur_end": self.state.cur_end.clone(), "n_scored": self.state.n_scored.clone()}
        if self.gate_head is not None:
            saved["gate_by_pos"] = self.state.gate_by_pos.clone()
        return saved

    def _restore(self, saved: dict) -> None:
        for layer in range(self.n_layers):
            self.keys[layer].copy_(saved["keys"][layer])
            self.values[layer].copy_(saved["values"][layer])
        self.state.acc.copy_(saved["acc"])
        self.state.pos.copy_(saved["pos"])
        self.state.cur_end.copy_(saved["cur_end"])
        self.state.n_scored.copy_(saved["n_scored"])
        if "gate_by_pos" in saved:
            self.state.gate_by_pos.copy_(saved["gate_by_pos"])

    def _hooks(self) -> list:
        """Forward hooks that add the step's attention, summed over queries and averaged over each KV group, to the accumulator."""
        if not self.attn_capture:
            return []

        def capture(layer: int):
            def hook(module, args, output):
                assert output[1] is not None, "attention capture needs the eager attention implementation"
                heads = output[1][0].float().sum(dim=1)
                self.state.acc[layer] += heads.unflatten(0, (self.n_kv, self.group)).mean(dim=1)
            return hook
        return [block.self_attn.register_forward_hook(capture(layer)) for layer, block in enumerate(self.text.layers)]

    def _mask(self, q: int) -> torch.Tensor:
        """Additive mask from the stream extent held on the device, so that a replay reads the current step's."""
        if self.append:
            return append_rows_mask(q, self.k, self.state.cur_end, self.dtype)
        return new_rows_mask(q, self.k, self.state.cur_end - self.k, self.new_rows, self.dtype)

    def capture(self) -> None:
        """Capture every bucket. The state and the buffers are as they were before the call."""
        self._capture_buckets(self.buckets)

    def capture_bucket_now(self, q: int) -> None:
        """Capture one more bucket from the current state, which the capture leaves as it found it."""
        self._capture_buckets((q,))

    def _capture_buckets(self, buckets: tuple[int, ...]) -> None:
        hooks = self._hooks()
        saved = self._snapshot()
        try:
            for q in buckets:
                self._capture_bucket(q, saved)
        finally:
            for handle in hooks:
                handle.remove()
            self._restore(saved)

    def _capture_bucket(self, q: int, saved: dict) -> None:
        if q not in self.emb:
            self.emb[q] = torch.zeros(1, q, self.hidden_size, device=self.device, dtype=self.dtype)
        emb = self.emb[q]
        cache_position = torch.arange(self.k - q, self.k, device=self.device)
        steps = torch.arange(q, device=self.device)

        def forward() -> torch.Tensor:
            self.cache.q = q
            self.cache.cols = self.state.cur_end + steps if self.append else None
            out = self.text_forward(inputs_embeds=emb, attention_mask=self._mask(q), position_ids=(self.state.cur_end + steps).unsqueeze(0),
                                    past_key_values=self.cache, use_cache=True, cache_position=cache_position)
            return out.last_hidden_state

        def body() -> torch.Tensor:
            if not self.append:
                self.state.policy_step(self.keys, self.values, q, budget=self.budget, weights=self.weights, reserve=self.reserve)
            hidden = forward()
            if self.gate_head is not None:
                log_alpha = self.gate_head(hidden.float())[0]
                self.state.gate_by_pos.scatter_(0, self.state.cur_end + steps, (self.gate_threshold + log_alpha).to(self.state.gate_by_pos.dtype))
            return hidden

        self.bodies[q] = body
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(WARMUP_STEPS):
                body()
                self._restore(saved)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph, capture_error_mode="thread_local"):
            hidden = body()
        if self.model is not None:
            self.accepted[q] = self.model.accepted_thinker_hidden_states
            self.model.accepted_thinker_hidden_states = None
        self.out[q], self.graphs[q] = hidden, graph
        self._restore(saved)
        torch.cuda.synchronize()

    def step(self, inputs_embeds: torch.Tensor, cur_end: int, n_scored: int) -> BaseModelOutputWithPast:
        """One step as a graph replay: the policy step and the forward of q rows."""
        q = inputs_embeds.shape[1]
        self.emb[q].copy_(inputs_embeds)
        self.state.set_extent(cur_end, n_scored)
        self.graphs[q].replay()
        if self.model is not None:
            self.model.accepted_thinker_hidden_states = self.accepted[q]
        self.last_out = self.out[q]
        return BaseModelOutputWithPast(last_hidden_state=self.out[q])

    def verify(self, inputs_embeds: torch.Tensor, cur_end: int, n_scored: int, head=None) -> dict:
        """One step twice from the same state, as a graph replay and as the same body run eagerly, and the largest absolute differences.

        With `head`, a callable from hidden rows to logits, the report also says whether the two steps' last rows give the same
        most probable token. The state is left as the replay left it.
        """
        q = inputs_embeds.shape[1]
        self.emb[q].copy_(inputs_embeds)
        self.state.set_extent(cur_end, n_scored)
        saved = self._snapshot()
        self.graphs[q].replay()
        hidden_g = self.out[q].clone()
        after = self._snapshot()
        self._restore(saved)
        hooks = self._hooks()
        try:
            with torch.no_grad():
                hidden_e = self.bodies[q]()
        finally:
            for handle in hooks:
                handle.remove()
        eager = self._snapshot()
        report = {
            "hidden_max_abs_diff": float((hidden_g.float() - hidden_e.float()).abs().max()),
            "acc_max_abs_diff": float((after["acc"] - eager["acc"]).abs().max()),
            "pos_equal": bool(torch.equal(after["pos"], eager["pos"])),
            "keys_max_abs_diff": max(float((a.float() - b.float()).abs().max()) for a, b in zip(after["keys"], eager["keys"])),
            "values_max_abs_diff": max(float((a.float() - b.float()).abs().max()) for a, b in zip(after["values"], eager["values"])),
        }
        if self.gate_head is not None:
            report["gate_max_abs_diff"] = float((after["gate_by_pos"] - eager["gate_by_pos"]).abs().max())
        if head is not None:
            with torch.no_grad():
                report["argmax_equal"] = bool((head(hidden_g[:, -1]).argmax(-1) == head(hidden_e[:, -1]).argmax(-1)).all())
        self._restore(after)
        if self.model is not None:
            self.model.accepted_thinker_hidden_states = self.accepted[q]
        self.last_out = self.out[q]
        return report
