"""Graphed thinker steps of MiniCPM-o once the cache is full (Appendix J).

An eager `EvictionSession` serves until every (layer, KV head) holds the prefix and M slots and the gate has
scored rows. At the next step boundary this class hands the session's state (slot positions, accumulated
attention, gate scores, cache tensors) to a `ThinkerGraph` and answers each call of the language model with a
replay of the fixed-width step: rank, compact, forward, accumulate. The audio encoder, the sampling and the unit
state machine stay eager. The gate scores each step's rows after its forward, on the host or inside the graph,
and not at all when its weight is 0.
"""

import copy

import torch
from transformers.modeling_outputs import BaseModelOutputWithPast

from duplexkv.realtime.graph import ThinkerGraph

BUCKETS = (1, 10)
MAX_STREAM_ROWS = 1 << 17
NEW_ROWS = "causal"
# Captured graphs are kept for the whole process, so a capture is paid once per configuration and not once per sample.
GRAPHS: dict[tuple, ThinkerGraph] = {}


class RealtimeThinker:
    """Takes over an `EvictionSession` at a step boundary and serves the language model from a graph."""

    def __init__(self, session, verify_steps: int, gate_in_graph: bool) -> None:
        self.session = session
        self.llm = session.llm
        self.text = session.llm.model
        self.decoder = session.decoder
        self.gate_in_graph = gate_in_graph and session.rule.w_g != 0
        self.graph: ThinkerGraph | None = None
        self.steady = False
        self.cur_end = 0
        self.scored = 0
        self.handoff_step: int | None = None
        self.graphed_steps = 0
        self.late_buckets: list[int] = []
        self.verify_left = verify_steps
        self.verify_log: list[dict] = []
        self._forward_original = None

    def install(self) -> None:
        self._forward_original = self.text.forward
        self.text.forward = self._forward

    def uninstall(self) -> None:
        del self.text.forward
        self._forward_original = None

    def ready(self, q: int) -> bool:
        """The cache is full, the gate has scored rows and the step has a captured size."""
        session = self.session
        return (q in BUCKETS and session.positions.shape[-1] == session.prefix + session.rule.budget
                and session.rule.n_scored > 0)

    def hand_off(self) -> None:
        session, rule = self.session, self.session.rule
        weights = (rule.w_g, rule.w_a, rule.w_d)
        key = (id(self.text), session.prefix, rule.budget, weights, session.reserve,
               id(session.gate) if self.gate_in_graph else None)
        graph = GRAPHS.get(key)
        captured = graph is not None
        if not captured:
            head = copy.deepcopy(session.gate).to(session.device) if self.gate_in_graph else None
            graph = ThinkerGraph(self._forward_original, self.text, prefix=session.prefix, budget=rule.budget,
                                 weights=weights, max_len=MAX_STREAM_ROWS, buckets=BUCKETS, new_rows=NEW_ROWS,
                                 reserve=session.reserve, gate_head=head)
        cache = self.decoder.cache
        # The graph accumulates the mean over the query heads of a KV group, the rule the sum.
        attention = rule.attn.to(session.device).gather(-1, session.positions) / graph.group
        graph.load(list(cache.key_cache), list(cache.value_cache), session.positions, attention,
                   rule.log_alpha.to(graph.device), session.stream_end, rule.n_scored)
        session.release()
        if not captured:
            graph.capture()
            GRAPHS[key] = graph
        self.graph = graph
        self.cur_end, self.scored = session.stream_end, rule.n_scored
        self.handoff_step = len(session.step_ends)
        self.decoder.get_cache_length = lambda: self.cur_end
        self.steady = True

    def _forward(self, *args, **kwargs):
        if not self.steady:
            return self._forward_original(*args, **kwargs)
        return self._replay(kwargs["inputs_embeds"], kwargs["past_key_values"])

    def _replay(self, embeds: torch.Tensor, past):
        graph, session = self.graph, self.session
        q = embeds.shape[1]
        q0, q1 = self.cur_end, self.cur_end + q
        if not graph.has_bucket(q):
            graph.capture_bucket_now(q)
            self.late_buckets.append(q)
        if self.verify_left > 0:
            self.verify_left -= 1
            self.verify_log.append({"step": self.handoff_step + self.graphed_steps + 1, "q": q,
                                    **graph.verify(embeds, q0, self.scored, head=self.llm.lm_head)})
        else:
            graph.step(embeds, q0, self.scored)
        hidden = graph.last_out.clone()
        if session.rule.w_g != 0 and not self.gate_in_graph:
            graph.state.gate_by_pos[q0:q1].copy_(session.gate(hidden[0].detach().float().cpu()))
        self.cur_end = self.scored = q1
        self.graphed_steps += 1
        session.record_graphed_step(q1, q, graph.state.pos)
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=past, hidden_states=(hidden,))

    def report(self) -> dict:
        return {"handoff_step": self.handoff_step, "graphed_steps": self.graphed_steps,
                "final_stream_extent": self.cur_end, "late_buckets": self.late_buckets,
                "gate_in_graph": self.gate_in_graph, "verify_steps": len(self.verify_log), "verify": self.verify_log}
