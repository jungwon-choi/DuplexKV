"""Cost run of Appendix J: long sessions served with the realtime step and their per-step timing.

Each session directory holds `input.wav`, the user channel of a long recording. The server writes the model's
output and the cache summary, which carries the frame clock of the run, to <out>/<session>/. DuplexKV and
StreamingLLM differ in --weights, and --full-kv serves the Full KV cache.

    python -m duplexkv.eval.cost --backbone minicpm --model-dir <dir> --gate <gate> --budget 64 \
        --sessions <dir> --out <dir> [--weights 0 0 1] [--full-kv] [--limit N]
"""

import argparse
from pathlib import Path

from duplexkv.eval.serve import add_serving_arguments, load_server, sample_dirs, serve_config, serve_samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_serving_arguments(parser)
    parser.add_argument("--budget", type=int, default=64, help="M")
    parser.add_argument("--full-kv", action="store_true", help="keep the full cache")
    parser.add_argument("--sessions", type=Path, required=True, help="directory of session directories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="serve the first N sessions")
    args = parser.parse_args()
    server = load_server(args.backbone, serve_config(args, args.budget, full_kv=args.full_kv, realtime=True))
    serve_samples(server, sample_dirs(args.sessions, args.limit), args.out)


if __name__ == "__main__":
    main()
