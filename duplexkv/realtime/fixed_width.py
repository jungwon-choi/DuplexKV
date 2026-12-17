"""Policy step of rank-aggregated eviction on a cache of fixed width (Sec. 4.3, Algorithm 3, Appendix J).

A cache at its budget holds k = prefix + M rows before and after every step. A step of q input rows decides before its
forward. The q rows count toward M and are not candidates, so q candidates leave every (layer, KV head) row and the forward
appends the q rows. Nothing is read on the host: the stream extent and the number of scored positions are device scalars.
"""

import torch


def normalised(weights: tuple[float, float, float]) -> tuple[float, float, float]:
    """(w_g, w_a, w_d) scaled to sum to one, as `RankAggregatedEviction` holds them."""
    total = sum(weights)
    return tuple(w / total for w in weights)


def percentile_rows(score: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Pi: percentile rank within each row's candidates, ties averaged, without reading the candidate count on the host."""
    r, n = score.shape
    out = torch.zeros_like(score, dtype=torch.float32)
    n_candidates = candidates.sum(-1)
    v = score.float().masked_fill(~candidates, float("inf"))
    sorted_v, order = v.sort(dim=-1)
    idx = torch.arange(n, device=score.device, dtype=torch.float32).expand(r, n)
    start = torch.ones_like(sorted_v, dtype=torch.bool)
    start[:, 1:] = sorted_v[:, 1:] != sorted_v[:, :-1]
    end = torch.zeros_like(start)
    end[:, :-1] = start[:, 1:]
    end[:, -1] = True
    first = torch.where(start, idx, torch.zeros_like(idx)).cummax(dim=-1).values
    last = torch.where(end, idx, torch.full_like(idx, float(n))).flip(-1).cummin(dim=-1).values.flip(-1)
    denom = (n_candidates.float() - 1.0).clamp(min=1.0).unsqueeze(-1)
    ranks = torch.zeros_like(sorted_v)
    ranks.scatter_(-1, order, (first + last) / 2.0 / denom)
    single = (n_candidates == 1).unsqueeze(-1)
    return torch.where(candidates, torch.where(single, torch.ones_like(ranks), ranks), out)


def candidate_masks(pos: torch.Tensor, cur_end: torch.Tensor, n_scored: torch.Tensor, *, prefix: int,
                    reserve: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(counted, candidates), both (L, n_kv, W): slots counted toward M, and scored slots outside the newest `reserve` counted ones."""
    counted = (pos >= prefix) & (pos < cur_end)
    candidates = (pos >= prefix) & (pos < n_scored)
    if reserve > 0:
        n_newer = counted.flip(-1).cumsum(-1).flip(-1)
        candidates = candidates & ~(counted & (n_newer <= reserve))
    return counted, candidates


def aggregate_score(acc: torch.Tensor, gate_by_pos: torch.Tensor, pos: torch.Tensor, cur_end: torch.Tensor,
                  n_scored: torch.Tensor, candidates: torch.Tensor, weights: tuple[float, float, float]) -> torch.Tensor:
    """s = w_g Pi(log alpha) + w_a Pi(A) + w_d Pi(d), summed in that order, a channel of weight 0 is not ranked."""
    w_g, w_a, w_d = weights
    flat = (candidates.shape[0] * candidates.shape[1], candidates.shape[2])
    c = candidates.reshape(flat)
    score = torch.zeros(flat, device=candidates.device, dtype=torch.float32)
    if w_g:
        gate = gate_by_pos[pos.clamp(max=gate_by_pos.numel() - 1)]
        score = score + w_g * percentile_rows(torch.where(pos < n_scored, gate, torch.zeros_like(gate)).reshape(flat), c)
    if w_a:
        score = score + w_a * percentile_rows(acc.reshape(flat), c)
    if w_d:
        recency = -(cur_end - 1 - pos).clamp(min=0).to(torch.float32)   # d_j = -n_j
        score = score + w_d * percentile_rows(recency.reshape(flat), c)
    return score.reshape(candidates.shape)


def select_keep(score: torch.Tensor, counted: torch.Tensor, candidates: torch.Tensor, budget: int) -> torch.Tensor:
    """(L, n_kv, W) keep mask: the lowest-scored candidates beyond what M holds leave, ties by slot order."""
    n_candidates = candidates.sum(-1)
    n_keep = (budget - (counted.sum(-1) - n_candidates)).clamp(min=0)
    n_evict = (n_candidates - n_keep).clamp(min=0)
    order = score.masked_fill(~candidates, float("inf")).argsort(dim=-1, stable=True)
    rank = torch.arange(order.shape[-1], device=score.device).expand_as(order)
    victims = torch.zeros_like(candidates)
    victims.scatter_(-1, order, rank < n_evict.unsqueeze(-1))
    return ~victims


def kept_slots(keep: torch.Tensor, k: int) -> torch.Tensor:
    """(L, n_kv, k) the first k kept slots of every row in ascending slot order."""
    order = torch.argsort(keep.int(), dim=-1, descending=True, stable=True)
    return order[..., :k].sort(dim=-1).values


def gather_rows(x: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """(1, n_kv, W, d) gathered to (1, n_kv, len, d) by the per-head slot list `slots` (n_kv, len)."""
    index = slots[None, :, :, None].expand(x.shape[0], -1, -1, x.shape[-1])
    return x.gather(-2, index).contiguous()


class StaticState:
    """Slot-space state of one cache of fixed width k, in buffers that are updated in place."""

    def __init__(self, n_layers: int, n_kv: int, k: int, prefix: int, max_len: int, device: torch.device) -> None:
        self.k, self.prefix = k, prefix
        self.acc = torch.zeros(n_layers, n_kv, k, device=device)
        self.pos = torch.arange(k, device=device).expand(n_layers, n_kv, k).contiguous()
        self.gate_by_pos = torch.zeros(max_len, device=device)
        self.cur_end = torch.tensor(k, device=device, dtype=torch.int64)
        self.n_scored = self.cur_end.clone()

    def set_extent(self, cur_end: int, n_scored: int) -> None:
        """Stream extent before this step's rows and number of scored positions, written in place."""
        self.cur_end.fill_(cur_end)
        self.n_scored.fill_(n_scored)

    def step_inputs(self, q: int) -> tuple[torch.Tensor, torch.Tensor]:
        """acc and pos of the W = k + q columns a decision ranks: the cached k slots and the q input rows."""
        new_pos = self.cur_end + torch.arange(q, device=self.pos.device)
        pos = torch.cat([self.pos, new_pos.expand(*self.pos.shape[:2], q)], dim=-1)
        return torch.cat([self.acc, self.acc.new_zeros(*self.acc.shape[:2], q)], dim=-1), pos

    def policy_step(self, keys: list[torch.Tensor], values: list[torch.Tensor], q: int, *, budget: int,
                    weights: tuple[float, float, float], reserve: int = 0) -> None:
        """Decide, then compact the (1, n_kv, k, d) buffers of every layer to k - q rows and advance the state by q rows."""
        acc, pos = self.step_inputs(q)
        cur_end = self.cur_end + q
        counted, candidates = candidate_masks(pos, cur_end, self.n_scored, prefix=self.prefix, reserve=reserve)
        score = aggregate_score(acc, self.gate_by_pos, pos, cur_end, self.n_scored, candidates, weights)
        slots = kept_slots(select_keep(score, counted, candidates, budget), self.k)[..., : self.k - q]
        self.compact(keys, values, slots, acc, pos, q)

    def compact(self, keys: list[torch.Tensor], values: list[torch.Tensor], slots: torch.Tensor, acc: torch.Tensor,
                pos: torch.Tensor, q: int) -> None:
        """Move the kept k - q slots of every row to the first columns, then append the q input rows' positions."""
        for layer, (kb, vb) in enumerate(zip(keys, values)):
            kb[:, :, : self.k - q] = gather_rows(kb, slots[layer])
            vb[:, :, : self.k - q] = gather_rows(vb, slots[layer])
        new_pos = self.cur_end + torch.arange(q, device=pos.device)
        self.acc.copy_(torch.cat([acc.gather(-1, slots), acc.new_zeros(*acc.shape[:2], q)], dim=-1))
        self.pos.copy_(torch.cat([pos.gather(-1, slots), new_pos.expand(*pos.shape[:2], q)], dim=-1))
