"""Training entry: the gate and the language model trained together (Sec. 4.2, Algorithm 1, Appendix hyperparameters).

    torchrun --nproc_per_node 8 -m duplexkv.train.run --config configs/minicpm.yaml \
        --model <backbone dir> --data <dir with records.jsonl> --out <dir>

The Raon-SpeechChat recipe runs the same entry on 16 GPUs over two nodes with `configs/raon.yaml`.
The Full KV fine-tune of Appendix L uses `configs/{minicpm,raon}_fullkv.yaml`: no gate, no budget mask.
JET (Sec. 4.4) trains the gate alone from a first-stage gate and backbone on judged windows:

    ... --jet-labels <labels.pt> --init-gate <gate.pt> --init-backbone <backbone.pt>

Outputs in `--out`, written at the end of the run:

    gate.pt         torch.save of `EvictionGate.state_dict()`: norm.weight, proj.weight, proj.bias (float32, 8,193 values).
    backbone.pt     torch.save of a flat dict {name: tensor} of the language-model tensors that trained, bfloat16, with the
                    names of `model.state_dict()` of the released model object (MiniCPM-o: `llm.*`, Raon-SpeechChat:
                    `text_model.*` and `lm_head.*`). Gathered from the FSDP full state dict on rank 0. Load it into the
                    released model with `load_state_dict(state, strict=False)` and check that no key is unexpected.
                    The Full KV fine-tune writes only this file.
    config.yaml     the config of the run.
    train_log.tsv   one row per step: step, loss of rank 0, learning rate of each parameter group (gate, then backbone), seconds.
"""

import argparse
import importlib
import math
import os
import random
import shutil
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch import nn
from torch.distributed.fsdp import (FullStateDictConfig, FullyShardedDataParallel, ShardingStrategy,
                                    StateDictType)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, DistributedSampler

from duplexkv.train.common import Built
from duplexkv.train.config import RunConfig, load_config

BACKENDS = {"minicpm": "duplexkv.train.minicpm", "raon": "duplexkv.train.raon"}
NUM_WORKERS = 2
GATE_FILE, BACKBONE_FILE = "gate.pt", "backbone.pt"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def init_distributed() -> tuple[int, int, torch.device]:
    """(rank, world size, device) under torchrun."""
    dist.init_process_group("nccl")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    return dist.get_rank(), dist.get_world_size(), torch.device("cuda", local)


def lr_factor(step: int, warmup: int, steps: int, floor: float) -> float:
    """Linear warmup, then one cosine from the peak to `floor` times the peak."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    span = max(1, steps - warmup)
    frac = 0.5 * (1.0 + math.cos(math.pi * min(step - warmup, span) / span))
    return floor + (1.0 - floor) * frac


def load_initial(built: Built, init_gate: Path, init_backbone: Path, rank: int) -> None:
    """Start the JET stage from the gate and the backbone tensors of a first-stage run."""
    state = torch.load(init_backbone, map_location="cpu", weights_only=True, mmap=True)
    missing, unexpected = built.module.backbone.load_state_dict(state, strict=False)
    assert not unexpected, f"{init_backbone} has keys the backbone does not: {unexpected[:5]}"
    built.gate.load_state_dict(torch.load(init_gate, map_location="cpu", weights_only=True))
    if rank == 0:
        print(f"INIT {len(state)} backbone tensors ({len(missing)} left at the released weights), gate", flush=True)


def shard(built: Built) -> FullyShardedDataParallel:
    """Shard the decoder layers over the ranks. The gate stays whole on every rank."""
    layer_cls = {type(m) for m in built.module.modules() if type(m).__name__ == built.wrap_cls}
    assert layer_cls, f"no module of class {built.wrap_cls} to shard"
    return FullyShardedDataParallel(
        built.module, sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=layer_cls),
        use_orig_params=True, ignored_modules=[built.gate] if built.gate is not None else [],
        device_id=torch.cuda.current_device())


def average_gradients(params: list[nn.Parameter], world: int) -> None:
    """The gate is outside the sharding, so its gradients are averaged over the ranks here."""
    for p in params:
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= world


def save_backbone(wrapped: FullyShardedDataParallel, names: tuple[str, ...], path: Path, rank: int) -> None:
    """Gather the trained modules `names` off the shards (every rank takes part) and write them from rank 0."""
    with FullyShardedDataParallel.state_dict_type(
            wrapped, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
        state = wrapped.state_dict()
    if rank == 0:
        heads = tuple(f"backbone.{n}." for n in names)
        out = {k[len("backbone."):]: v for k, v in state.items() if k.startswith(heads)}
        assert out and all(v.dtype == torch.bfloat16 for v in out.values()), "the trained tensors are bfloat16"
        torch.save(out, path)


def train(built: Built, cfg: RunConfig, out: Path, rank: int, world: int, device: torch.device) -> None:
    seed_everything(cfg.seed + rank)
    wrapped = shard(built)
    gate_params = list(built.gate.parameters()) if built.gate is not None else []
    gate_ids = {id(p) for p in gate_params}
    backbone_params = [p for p in wrapped.parameters() if p.requires_grad and id(p) not in gate_ids]
    groups, floors = [], []
    if gate_params:
        groups.append({"params": gate_params, "lr": cfg.lr_gate})
        floors.append(cfg.min_lr_ratio_gate)
    if backbone_params:
        groups.append({"params": backbone_params, "lr": cfg.lr_backbone})
        floors.append(cfg.min_lr_ratio_backbone)
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    warmup = cfg.warmup_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, [partial(lr_factor, warmup=warmup, steps=cfg.steps, floor=f) for f in floors])
    if rank == 0:
        n_gate, n_backbone = sum(p.numel() for p in gate_params), sum(p.numel() for p in backbone_params)
        print(f"TRAIN gate {n_gate:,} backbone {n_backbone:,} parameters, steps {cfg.steps}, warmup {warmup}, "
              f"{world} ranks x {cfg.sessions_per_gpu}", flush=True)

    sampler = DistributedSampler(built.dataset, shuffle=True, seed=cfg.seed)
    loader = DataLoader(built.dataset, batch_size=cfg.sessions_per_gpu, collate_fn=built.collate, sampler=sampler,
                        drop_last=True, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True,
                        prefetch_factor=2)
    it, epoch = iter(loader), 0
    log = (out / "train_log.tsv").open("a") if rank == 0 else None
    t0 = time.monotonic()
    for step in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        try:
            batch = next(it)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            it = iter(loader)
            batch = next(it)
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        loss = wrapped(batch)
        loss.backward()
        average_gradients(gate_params, world)
        wrapped.clip_grad_norm_(cfg.clip_norm)
        if gate_params:
            torch.nn.utils.clip_grad_norm_(gate_params, cfg.clip_norm)
        opt.step()
        sched.step()
        if rank == 0:
            row = [step + 1, f"{float(loss.detach()):.8f}"] + [f"{g['lr']:.6g}" for g in opt.param_groups]
            row.append(f"{time.monotonic() - t0:.1f}")
            log.write("\t".join(str(x) for x in row) + "\n")
            log.flush()
            print("STEP " + " ".join(str(x) for x in row), flush=True)
    if log is not None:
        log.close()
    if built.gate is not None and rank == 0:
        torch.save(built.gate.state_dict(), out / GATE_FILE)
    if cfg.trainable:
        save_backbone(wrapped, cfg.trainable, out / BACKBONE_FILE, rank)
    dist.barrier()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path, help="directory of the released backbone")
    p.add_argument("--data", required=True, type=Path, help="directory with records.jsonl")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", type=int, help="number of steps, default from the config")
    p.add_argument("--jet-labels", type=Path, help="JET labels file, selects the JET stage")
    p.add_argument("--init-gate", type=Path, help="first-stage gate, with --jet-labels")
    p.add_argument("--init-backbone", type=Path, help="first-stage backbone, with --jet-labels")
    a = p.parse_args()

    jet = a.jet_labels is not None
    assert jet == (a.init_gate is not None) == (a.init_backbone is not None), (
        "--jet-labels, --init-gate and --init-backbone go together")
    cfg = load_config(a.config)
    if jet:
        assert cfg.jet is not None, f"{a.config} has no jet section"
        cfg = cfg.jet
    if a.steps is not None:
        cfg = cfg.with_steps(a.steps)
    assert not (a.out / GATE_FILE).exists() and not (a.out / BACKBONE_FILE).exists(), (
        f"{a.out} already holds a finished run")

    rank, world, device = init_distributed()
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        shutil.copy(a.config, a.out / "config.yaml")
        print(f"RUN {cfg.kind} gate {cfg.gate} jet {jet} world {world} x {cfg.sessions_per_gpu} "
              f"(config gpus {cfg.gpus})", flush=True)
    dist.barrier()
    seed_everything(cfg.seed)
    built = importlib.import_module(BACKENDS[cfg.kind]).build(
        cfg, a.model, a.data, device, a.jet_labels)
    if jet:
        load_initial(built, a.init_gate, a.init_backbone, rank)
    train(built, cfg, a.out, rank, world, device)
    if rank == 0:
        print("TRAIN_DONE", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
