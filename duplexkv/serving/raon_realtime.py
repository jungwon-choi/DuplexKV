"""Fixed-width real-time step for the Raon-SpeechChat thinker (Appendix J)."""

import contextlib

import torch
from transformers.modeling_outputs import BaseModelOutputWithPast

from duplexkv.realtime.graph import ThinkerGraph
from duplexkv.serving.pipeline import shadowed
from duplexkv.serving.raon_session import EvictionSession

BUCKETS = (2, 3)
MAX_STREAM_ROWS = 1 << 17
GRAPHS: dict[tuple, ThinkerGraph] = {}


class GraphedThinker:
    """Replaces the thinker's forward by a graph replay once the cache holds prefix + M rows.

    The eager session drives the stream until then. At the next step boundary its state is loaded into a ThinkerGraph,
    its hooks are removed, and each later call is one replay of the policy step and the forward. The gate prices the
    rows of each step after the replay. With verify_steps = N the first N replays are also run eagerly and compared.
    """

    def __init__(self, session: EvictionSession, model, verify_steps: int, reserve: int) -> None:
        self.session, self.model, self.reserve = session, model, reserve
        self.thinker = session.thinker
        self.group = self.thinker.config.num_attention_heads // session.n_kv
        self.graph: ThinkerGraph | None = None
        self.graphed = False
        self.cur_end = self.scored = 0
        self.handoff_step: int | None = None
        self.graphed_steps = 0
        self.verify_left = verify_steps
        self.verify_log: list[dict] = []
        self._forward_orig = None
        self._stack = contextlib.ExitStack()

    def __enter__(self) -> "GraphedThinker":
        self._stack.enter_context(shadowed(self.thinker, "forward", self._wrap))
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()

    def _wrap(self, original):
        self._forward_orig = original
        return self._forward

    def _forward(self, *args, **kwargs):
        emb = kwargs["inputs_embeds"]
        q = emb.shape[1]
        if not self.graphed and self._ready(kwargs, q):
            self._hand_off(kwargs)
        if not self.graphed:
            return self._forward_orig(*args, **kwargs)
        return self._replay(emb, q)

    def _ready(self, kwargs: dict, q: int) -> bool:
        session = self.session
        width = session.prefix + session.budget
        return (q in BUCKETS and session.rule.n_scored > 0
                and kwargs["past_key_values"].get_seq_length() == width)

    def _hand_off(self, kwargs: dict) -> None:
        session, rule = self.session, self.session.rule
        q = kwargs["inputs_embeds"].shape[1]
        assert session.cur_end + q == int(kwargs["cache_position"][-1]) + 1, "the session is behind the stream"
        weights = (rule.w_g, rule.w_a, rule.w_d)
        if self.reserve and any(session.evicted):
            raise ValueError("the cache passed the width prefix + M before the hand-off, so rows were evicted without the reserve")
        key = (id(self.model), session.prefix, session.budget, weights, self.reserve)
        graph = GRAPHS.get(key)
        fresh = graph is None
        if fresh:
            graph = ThinkerGraph(self._forward_orig, self.thinker, prefix=session.prefix, budget=session.budget,
                                 weights=weights, max_len=MAX_STREAM_ROWS, buckets=BUCKETS,
                                 new_rows="visible", model=self.model, reserve=self.reserve)
        layers = kwargs["past_key_values"].layers
        # The graph averages the query heads of a KV group where the rule sums them.
        acc = rule.attn.to(session.device).gather(-1, session.positions) / self.group
        graph.load([layer.keys for layer in layers], [layer.values for layer in layers], session.positions, acc,
                   rule.log_alpha[:rule.n_scored], session.cur_end, rule.n_scored)
        session.detach()
        if fresh:
            graph.capture()
            GRAPHS[key] = graph
        self.graph = graph
        self.cur_end, self.scored = session.cur_end, rule.n_scored
        self.handoff_step = session.n_steps
        self.graphed = True

    def _replay(self, emb: torch.Tensor, q: int):
        graph, q0, q1 = self.graph, self.cur_end, self.cur_end + q
        if self.verify_left > 0:
            self.verify_left -= 1
            self.verify_log.append({"step": self.handoff_step + self.graphed_steps,
                                    **graph.verify(emb, q0, self.scored)})
            out = BaseModelOutputWithPast(last_hidden_state=graph.last_out)
        else:
            out = graph.step(emb, q0, self.scored)
        rows = out.last_hidden_state[0].detach().float().cpu()
        graph.state.gate_by_pos[q0:q1].copy_(self.session.price(rows))
        self.cur_end = self.scored = q1
        self.graphed_steps += 1
        self.session.n_steps += 1
        self.session.widths.append(graph.k)
        self.session.evicted.append(q)
        if self.session.snapshots is not None:
            self.session.snapshots.append(graph.state.pos.to("cpu", torch.int32))
        return out

    def report(self) -> dict:
        return {"handoff_step": self.handoff_step, "graphed_steps": self.graphed_steps, "verify": self.verify_log}
