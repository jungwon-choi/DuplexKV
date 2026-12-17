"""Amortized eviction gate (Sec. 4.1)."""

import torch
from torch import nn


class EvictionGate(nn.Module):
    """log alpha_j = g_phi(h_j): RMSNorm + one linear projection."""

    def __init__(self, hidden_size: int, init_log_alpha: float = 5.0) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.proj = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, init_log_alpha)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        h = hidden.detach().to(self.proj.weight.dtype)
        return self.proj(self.norm(h)).squeeze(-1)
