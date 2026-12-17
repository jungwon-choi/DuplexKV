"""Budget mask of the second training pass (Sec. 4.2, Budget mask)."""

import torch


def budget_mask(step_of: torch.Tensor, log_alpha: torch.Tensor, valid: torch.Tensor,
                budget: int, recent_steps: int = 1, decision_of: torch.Tensor | None = None,
                dtype: torch.dtype = torch.bfloat16, eps: float = 1e-6) -> torch.Tensor:
    """(B, 1, T, T) additive mask. step_of is -1 on the prefix. decision_of defaults to step_of."""
    b, t = step_of.shape
    scored = valid & (step_of >= 0)
    decision = step_of if decision_of is None else decision_of
    n_decisions = int(decision.max().item()) + 1

    # K_t = Top_M(K_{t-1} U N_t ; log alpha)
    ranked_logit = log_alpha.masked_fill(~scored, float("-inf"))
    retained = scored.clone()
    retained_at = []
    for c in range(n_decisions):
        pool = retained & (decision <= c)
        if int(pool.sum(dim=1).max()) > budget:
            ranked = ranked_logit.masked_fill(~pool, float("-inf"))
            order = ranked.sort(dim=1, descending=True).values
            n_keep = torch.full((b,), min(budget, t), device=pool.device)
            cut = order.gather(1, (n_keep - 1).unsqueeze(1).clamp(min=0, max=t - 1))
            retained = retained & ((ranked >= cut) | ~pool)
        retained_at.append(retained.clone())
    retained_by_decision = torch.stack(retained_at, dim=1)
    hard = retained_by_decision.gather(1, decision.clamp(min=0).unsqueeze(-1).expand(-1, -1, t))

    # straight-through: hard z forward, sigmoid(log alpha) backward
    soft = torch.sigmoid(log_alpha)
    keep = soft[:, None, :] + (hard.to(soft.dtype) - soft[:, None, :]).detach()
    keep = torch.where(scored[:, None, :], keep, torch.ones_like(keep))

    # current and preceding step stay visible
    step = step_of.clamp(min=0)
    q_step = torch.where(scored, step, torch.full_like(step, -1))
    older = (q_step[:, :, None] - step[:, None, :]) > recent_steps
    vis = torch.where(older, keep, torch.ones_like(keep))

    additive = torch.log(vis.clamp(min=eps)).to(dtype)
    idx = torch.arange(t, device=step_of.device)
    allowed = (idx[None, :, None] >= idx[None, None, :]) & valid[:, None, :]
    return torch.where(allowed, additive,
                       torch.full_like(additive, float("-inf"))).unsqueeze(1)


class MaskInjector:
    """Adds the budget mask to each decoder layer's attention mask (forward pre-hook)."""

    def __init__(self) -> None:
        self.mask: torch.Tensor | None = None
        self._handles: list = []

    def _hook(self, module, args, kwargs):
        base = kwargs.get("attention_mask")
        positional = base is None and len(args) > 1
        if positional:
            base = args[1]
        if self.mask is None:
            return args, kwargs
        if base is None:
            raise RuntimeError("The layer received no attention mask. Load the model with eager attention.")
        merged = base + self.mask[..., : base.shape[-2], : base.shape[-1]].to(base.dtype)
        if positional:
            return (args[0], merged) + args[2:], kwargs
        kwargs["attention_mask"] = merged
        return args, kwargs

    def install(self, layers) -> None:
        for layer in layers:
            self._handles.append(layer.register_forward_pre_hook(self._hook, with_kwargs=True))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
