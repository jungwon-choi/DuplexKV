#!/usr/bin/env bash
# FDB v1.0 evaluation of a served backbone (duplexkv.eval.fdb): generate, transcribe, score.
#
#   scripts/evaluate.sh <backbone> <backbone dir> <FDB v1.0 root> <out dir> [arguments of duplexkv.eval.fdb]
#
# Examples of the arguments: --gate <gate> --budget 64 --task synthetic_user_interruption
# --judge-model <name> [--judge-base-url <url>] [--full-kv] [--stages generate] [--shard i --num-shards n].
# The judge reads its key from OPENAI_API_KEY. ASR_PYTHON is the interpreter of environment/minicpm.yml
# (default: the current one), which runs the NeMo transcription of the Full-Duplex-Bench scorers.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKBONE="${1:?backbone: minicpm or raon}"
MODEL="${2:?backbone dir}"
FDB="${3:?FDB v1.0 root}"
OUT="${4:?output dir}"
shift 4

[ -d "$ROOT/external/full-duplex-bench" ] || { echo "run scripts/fetch_upstream.sh first" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/external/raon-speech/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec python -m duplexkv.eval.fdb --backbone "$BACKBONE" --model-dir "$MODEL" --fdb-root "$FDB" --out "$OUT" \
    ${ASR_PYTHON:+--asr-python "$ASR_PYTHON"} "$@"
