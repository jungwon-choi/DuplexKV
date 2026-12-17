"""Serving arguments shared by the evaluation and rollout entries, and the server of a backbone."""

import argparse
import importlib
import json
from pathlib import Path

from duplexkv.serving.config import ServeConfig

BACKBONES = ("minicpm", "raon")


def add_serving_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--model-dir", required=True, help="the released backbone checkpoint")
    parser.add_argument("--gate", help="trained gate, omitted for the Full KV cache")
    parser.add_argument("--weights", type=float, nargs=3, metavar=("W_G", "W_A", "W_D"),
                        help="channel weights, default of the backbone's serving configuration")
    parser.add_argument("--backbone-state", help="the backbone file of the training entry, for a backbone trained with the gate")
    parser.add_argument("--no-compile-audio", action="store_true",
                        help="Raon-SpeechChat: serve without compiling the audio modules, the outputs of a compiled run depend on the node")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trace-dir", help="write the per-step trace of every sample here")


def serve_config(args: argparse.Namespace, budget: int, **fields) -> ServeConfig:
    """The serving configuration of the backbone from the entry's arguments and the fields only the entry knows."""
    optional = {"weights": tuple(args.weights) if args.weights else None, "backbone_state": args.backbone_state,
                "compile_audio": False if args.no_compile_audio else None}
    chosen = {k: v for k, v in optional.items() if v is not None}
    module = importlib.import_module(f"duplexkv.serving.{args.backbone}")
    return module.Config(
        model_dir=args.model_dir, gate_path=args.gate, budget=budget, seed=args.seed, trace_dir=args.trace_dir,
        **chosen, **fields)


def load_server(backbone: str, cfg: ServeConfig):
    """The `Server` of `duplexkv.serving.<backbone>`."""
    return importlib.import_module(f"duplexkv.serving.{backbone}").load(cfg)


def serve_samples(server, samples: list[Path], out_root: Path) -> None:
    """Serve each sample directory into <out_root>/<name>. A sample with a cache summary is already served."""
    for sample in samples:
        dst = out_root / sample.name
        if (dst / "cache_summary.json").exists():
            continue
        summary = server.run_sample(sample, dst)
        (dst / "cache_summary.json").write_text(json.dumps(summary))
        print(f"{out_root.name}/{sample.name} served", flush=True)


def sample_dirs(root: Path, limit: int = 0) -> list[Path]:
    """The sample directories of root in name order, the first `limit` of them when limit is set."""
    samples = sorted(p for p in root.iterdir() if p.is_dir())
    return samples[:limit] if limit else samples
