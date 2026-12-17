"""Settings shared by the serving drivers of both backbones."""

from dataclasses import dataclass


@dataclass
class ServeConfig:
    model_dir: str
    gate_path: str | None = None
    budget: int = 64
    weights: tuple[float, float, float] = (1.0, 2.0, 3.0)
    reserve: int = 0
    full_kv: bool = False
    realtime: bool = False
    seed: int = 0
    trace_dir: str | None = None
    window: bool = False
