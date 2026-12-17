"""Run settings read from a config yaml (Appendix, hyperparameter table)."""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from duplexkv.loss import BETA, GAMMA, ZETA
from duplexkv.train_step import StepConfig

BACKBONES = {"MiniCPM-o 4.5": "minicpm", "Raon-SpeechChat": "raon"}
DECISIONS = {"minicpm": "per_input", "raon": "per_step"}


@dataclass(frozen=True)
class RunConfig:
    """One training stage. `kind` is "minicpm" or "raon", `trainable` the backbone modules that train (by attribute
    name), `gate` whether the gate and the budget mask are on, and `jet` the second stage when the config has one."""

    kind: str
    trainable: tuple[str, ...]
    window_sec: float
    steps: int
    gpus: int
    sessions_per_gpu: int
    weight_decay: float
    warmup_frac: float
    lr_backbone: float
    min_lr_ratio_backbone: float
    clip_norm: float
    seed: int
    loss_weights: dict[str, float] | None
    gate: bool
    lr_gate: float | None = None
    min_lr_ratio_gate: float | None = None
    init_log_alpha: float | None = None
    budget: int | None = None
    recent_steps: int | None = None
    lam: float | None = None
    eta: float = 1.0
    jet: "RunConfig | None" = None

    @property
    def warmup_steps(self) -> int:
        return int(round(self.warmup_frac * self.steps))

    def step_config(self) -> StepConfig | None:
        """The settings of the two-pass step, None for a run without a gate."""
        if not self.gate:
            return None
        return StepConfig(budget=self.budget, lam=self.lam, recent_steps=self.recent_steps, eta=self.eta)

    def with_steps(self, steps: int) -> "RunConfig":
        return replace(self, steps=steps)


def _expect(value, wanted, name: str) -> None:
    assert value == wanted, f"{name} is {value!r}, the training entry implements {wanted!r}"


def _train_part(raw: dict, kind: str, gate: bool) -> dict:
    t = raw["train"]
    _expect(raw["data"]["corpus"], "Behavior-SD", "data.corpus")
    _expect(t["optimizer"], "AdamW", "train.optimizer")
    _expect(t["schedule"], "cosine", "train.schedule")
    _expect(t["precision"], "bfloat16", "train.precision")
    assert 0.0 < t["warmup_frac"] < 1.0
    names = tuple(n for n in raw["trainable"] if n != "gate")
    assert ("gate" in raw["trainable"]) == gate, "trainable lists the gate exactly when the gate is on"
    return dict(kind=kind, trainable=names, window_sec=float(raw["data"]["window_sec"]),
                steps=int(t["steps"]), gpus=int(t["gpus"]),
                sessions_per_gpu=int(t["sessions_per_gpu"]),
                weight_decay=float(t["weight_decay"]), warmup_frac=float(t["warmup_frac"]),
                lr_backbone=float(t["lr_backbone"]),
                min_lr_ratio_backbone=float(t["min_lr_ratio_backbone"]),
                clip_norm=float(t["clip_norm"]), seed=int(t["seed"]),
                loss_weights=dict(t["loss_weights"]) if "loss_weights" in t else None)


def load_config(path: str | Path) -> RunConfig:
    """The first-stage run of the yaml, with its JET stage in `.jet` when the yaml has a `jet` section.
    A yaml with `gate: off` is the Full KV fine-tune: no gate and the full cache in training."""
    raw = yaml.safe_load(Path(path).read_text())
    kind = BACKBONES[raw["backbone"]]
    if raw["gate"] is False:
        assert raw["budget_mask"] is False and "objective" not in raw and "jet" not in raw
        return RunConfig(gate=False, **_train_part(raw, kind, gate=False))
    t = raw["train"]
    mask, objective = raw["budget_mask"], raw["objective"]
    _expect(mask["decisions"], DECISIONS[kind], "budget_mask.decisions")
    for name, value, fixed in (("beta", objective["beta"], BETA), ("gamma", objective["gamma"], GAMMA),
                               ("zeta", objective["zeta"], ZETA)):
        assert math.isclose(value, fixed, abs_tol=1e-4), f"objective.{name} is {value}, duplexkv.loss fixes {fixed}"
    stage1 = RunConfig(gate=True, lr_gate=float(t["lr_gate"]),
                       min_lr_ratio_gate=float(t["min_lr_ratio_gate"]),
                       init_log_alpha=float(raw["gate"]["init_log_alpha"]),
                       budget=int(mask["budget"]), recent_steps=int(mask["recent_steps"]),
                       lam=float(objective["lambda"]), **_train_part(raw, kind, gate=True))
    if "jet" not in raw:
        return stage1
    j = raw["jet"]
    assert j["trainable"] == ["gate"] and j["class_balanced"] is True
    stage2 = replace(stage1, trainable=(), steps=int(j["steps"]), lr_gate=float(j["lr_gate"]),
                     sessions_per_gpu=int(j["sessions_per_gpu"]), eta=float(j["eta"]))
    return replace(stage1, jet=stage2)
