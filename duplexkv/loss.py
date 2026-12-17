"""L_0 term (Sec. 4.2, Objective) and JET term (Sec. 4.4, Objective)."""

import math

import torch
import torch.nn.functional as F

BETA, GAMMA, ZETA = 2.0 / 3.0, -0.1, 1.1


def l0_term(log_alpha: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
    """Mean over scored tokens of p_j = sigmoid(log alpha_j - beta log(-gamma / zeta))."""
    p = torch.sigmoid(log_alpha - BETA * math.log(-GAMMA / ZETA))
    m = scored.to(p.dtype)
    return (p * m).sum() / m.sum().clamp(min=1.0)


def jet_term(log_alpha: torch.Tensor, y: torch.Tensor, labeled: torch.Tensor) -> torch.Tensor:
    """Class-balanced BCE on sigmoid(log alpha). y_j = 1 keep, labeled = tokens in J."""
    w = labeled.to(log_alpha.dtype)
    pos = y >= 0.5
    w_keep, w_discard = (w * pos).sum(), (w * ~pos).sum()
    if w_keep > 0 and w_discard > 0:
        total = w_keep + w_discard
        w = w * torch.where(pos, total / (2 * w_keep), total / (2 * w_discard))
    bce = F.binary_cross_entropy_with_logits(log_alpha, y, reduction="none")
    return (w * bce).sum() / w.sum().clamp(min=1.0)
