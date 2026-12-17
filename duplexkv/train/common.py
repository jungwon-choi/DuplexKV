"""The step module of both backbones: what the entry needs from a backbone, its windows and how it is sharded."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import Dataset

from duplexkv.gate import EvictionGate
from duplexkv.train.config import RunConfig
from duplexkv.train_step import Layout, training_step

DTYPE = torch.bfloat16


@dataclass
class Built:
    """What the entry needs from a backbone: the step module (forward(batch) is the training loss), its windows, the
    collate, the gate (kept outside the sharded module, None without a gate) and the decoder layer class that is one
    sharding unit."""

    module: nn.Module
    dataset: Dataset
    collate: Callable
    gate: EvictionGate | None
    wrap_cls: str


def set_trainable(model: nn.Module, names: tuple[str, ...]) -> str:
    """Freeze the backbone, then train the modules `names` (attributes of `model`). Returns the parameter counts."""
    model.requires_grad_(False)
    for name in names:
        getattr(model, name).requires_grad_(True)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return f"trainable {n_trainable:,} frozen {n_frozen:,}"


def make_gate(cfg: RunConfig, hidden_size: int, device: torch.device) -> EvictionGate | None:
    return EvictionGate(hidden_size, cfg.init_log_alpha).to(device) if cfg.gate else None


class TrainStep(nn.Module):
    """The backbone, the gate and the two passes as one module: forward(batch) is the training loss.

    A subclass gives the inputs of the backbone's forward (`prepare`) and the layout of the batch (`layout`).
    Without a gate the loss is that of one forward on the full cache.
    """

    def __init__(self, backbone: nn.Module, gate: EvictionGate | None, cfg: RunConfig, make_forward: Callable,
                 use_jet: bool) -> None:
        super().__init__()
        self.backbone = backbone
        self.gate = gate
        self.step_cfg = cfg.step_config()
        self.use_jet = use_jet
        self.inputs: dict = {}
        self.run, self.injector = make_forward(backbone, self.inputs)

    def prepare(self, batch: dict) -> dict:
        raise NotImplementedError

    def layout(self, batch: dict) -> Layout:
        raise NotImplementedError

    def forward(self, batch: dict) -> torch.Tensor:
        self.inputs.clear()
        self.inputs.update(self.prepare(batch))
        if self.gate is None:
            return self.run(None)["loss"]
        jet = (batch["jet_y"], batch["jet_labeled"]) if self.use_jet else (None, None)
        return training_step(self.run, self.gate, self.layout(batch), self.step_cfg, *jet)
