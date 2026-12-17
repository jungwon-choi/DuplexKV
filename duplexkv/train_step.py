"""One training step (Sec. 4.2, Algorithm 1). JET adds eta * L_JET (Sec. 4.4, Algorithm 2)."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from duplexkv.gate import EvictionGate
from duplexkv.loss import jet_term, l0_term
from duplexkv.mask import budget_mask


@dataclass
class Layout:
    step_of: torch.Tensor                 # (B, T), -1 on the prefix
    valid: torch.Tensor                   # (B, T) bool
    decision_of: torch.Tensor | None = None   # None = one decision per step

    @property
    def scored(self) -> torch.Tensor:
        return self.valid & (self.step_of >= 0)


@dataclass
class StepConfig:
    budget: int
    lam: float
    recent_steps: int = 1
    eta: float = 1.0


def training_step(forward: Callable[[torch.Tensor | None], dict], gate: EvictionGate,
                  layout: Layout, cfg: StepConfig,
                  jet_y: torch.Tensor | None = None,
                  jet_labeled: torch.Tensor | None = None) -> torch.Tensor:
    """forward(mask) -> {"loss": L_LM, "hidden": last-layer states}. mask None = full cache.

    L_JET is added when judge labels (jet_y, jet_labeled) are given.
    """
    with torch.no_grad():
        full = forward(None)
    log_alpha = gate(full["hidden"])
    mask = budget_mask(layout.step_of, log_alpha, layout.valid, cfg.budget,
                       recent_steps=cfg.recent_steps, decision_of=layout.decision_of, dtype=full["hidden"].dtype)
    loss = forward(mask)["loss"] + cfg.lam * l0_term(log_alpha, layout.scored)
    if jet_y is not None:
        loss = loss + cfg.eta * jet_term(log_alpha, jet_y, jet_labeled & layout.scored)
    return loss
