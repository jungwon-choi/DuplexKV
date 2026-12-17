"""Rank-aggregated per-head eviction at inference (Sec. 4.3, Algorithm 3). Positions follow the order in which tokens are written."""

import torch


def percentile_rows(score: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Pi: percentile rank within each row's candidates, ties averaged."""
    r, n = score.shape
    out = torch.zeros_like(score, dtype=torch.float32)
    n_candidates = candidates.sum(-1)
    if int(n_candidates.max()) == 0:
        return out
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


class RankAggregatedEviction:
    """s = w_g Pi(log alpha) + w_a Pi(A) + w_d Pi(d), Top-M per KV head."""

    def __init__(self, n_layers: int, n_kv: int, budget: int,
                 weights: tuple[float, float, float]) -> None:
        total = sum(weights)
        self.w_g, self.w_a, self.w_d = (w / total for w in weights)
        self.n_layers, self.n_kv, self.budget = n_layers, n_kv, budget
        self.attn = torch.zeros(n_layers, n_kv, 0)
        self.log_alpha = torch.zeros(0)
        self.n_scored = 0

    @staticmethod
    def _grow(x: torch.Tensor, n: int) -> torch.Tensor:
        if x.shape[-1] >= n:
            return x
        return torch.cat([x, x.new_zeros(*x.shape[:-1], n - x.shape[-1])], dim=-1)

    def observe_attention(self, layer: int, probs: torch.Tensor, positions: torch.Tensor,
                          length: int) -> None:
        """A: probs (n_heads, q, S) over cache slots, summed over the step's queries and the
        query heads of each KV group. positions (n_kv, S) gives the write position of each slot."""
        rows = probs.float().sum(dim=1)
        rows = rows.unflatten(0, (self.n_kv, rows.shape[0] // self.n_kv)).sum(dim=1)
        by_pos = rows.new_zeros(self.n_kv, length).scatter_add_(-1, positions, rows)
        self.attn = self._grow(self.attn.to(rows.device), length)
        self.attn[layer, :, :length] += by_pos

    def observe_log_alpha(self, start: int, log_alpha: torch.Tensor) -> None:
        """Gate output for positions [start, start + n), from the final-norm hidden state."""
        end = start + log_alpha.numel()
        self.log_alpha = self._grow(self.log_alpha.to(log_alpha.device), end)
        self.log_alpha[start:end] = log_alpha.float()
        self.n_scored = max(self.n_scored, end)

    def decide(self, retained: torch.Tensor, cur_end: int, prefix: int) -> torch.Tensor:
        """(L, H, T) keep mask. New tokens without a gate score count toward M and are not candidates."""
        keep = retained.clone()
        t = retained.shape[-1]
        counted = retained.clone()
        counted[..., :prefix] = False
        counted[..., cur_end:] = False
        n_counted = counted.sum(-1)
        if int(n_counted.max()) <= self.budget:
            return keep

        candidates = retained.clone()
        candidates[..., :prefix] = False
        candidates[..., min(self.n_scored, cur_end):] = False

        flat = (self.n_layers * self.n_kv, t)
        c = candidates.reshape(flat)
        pos = torch.arange(t, device=retained.device, dtype=torch.float32)
        recency = -(cur_end - 1 - pos).clamp(min=0.0)   # d_j = -n_j
        gate = self._grow(self.log_alpha.to(retained.device), t)[:t]
        attn = self._grow(self.attn.to(retained.device), t)[..., :t]
        score = (self.w_g * percentile_rows(gate.expand(flat), c)
                 + self.w_a * percentile_rows(attn.reshape(flat), c)
                 + self.w_d * percentile_rows(recency.expand(flat), c)).reshape(retained.shape)

        n_candidates = candidates.sum(-1)
        n_evict = (n_candidates - (self.budget - (n_counted - n_candidates)).clamp(min=0)).clamp(min=0)
        order = score.masked_fill(~candidates, float("inf")).argsort(dim=-1)
        rank = torch.arange(t, device=retained.device).expand_as(order)
        victims = torch.zeros_like(keep)
        victims.scatter_(-1, order, rank < n_evict.unsqueeze(-1))
        return keep & ~victims


def compact(keys: torch.Tensor, values: torch.Tensor, keep: torch.Tensor,
            positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-head gather of one layer's cache (B, H, S, d). positions (H, S) gives the write position of each slot."""
    held = keep.gather(-1, positions)
    n = int(held.sum(-1)[0])
    assert bool((held.sum(-1) == n).all())
    take = held.float().argsort(dim=-1, descending=True, stable=True)[:, :n].sort(dim=-1).values
    idx = take[None, :, :, None].expand(keys.shape[0], -1, -1, keys.shape[-1])
    return keys.gather(2, idx), values.gather(2, idx), positions.gather(-1, take)
