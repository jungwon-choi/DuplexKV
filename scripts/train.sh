#!/usr/bin/env bash
# Train the gate and the backbone (Algorithm 1) with the settings of configs/<config>.yaml.
#
#   scripts/train.sh <config> <backbone dir> <data dir> <out dir> [arguments of duplexkv.train.run]
#
# <config> is minicpm, raon, minicpm_fullkv or raon_fullkv. <backbone dir> is the --model of the training entry
# and <data dir> holds records.jsonl.
# One node: GPUS_PER_NODE (default 8). Several nodes: set NNODES, NODE_RANK, MASTER_ADDR and
# MASTER_PORT, the Raon-SpeechChat recipe uses two nodes of eight GPUs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:?config name}"
MODEL="${2:?backbone dir}"
DATA="${3:?data dir}"
OUT="${4:?output dir}"
shift 4

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/external/raon-speech/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec torchrun --nnodes "${NNODES:-1}" --node_rank "${NODE_RANK:-0}" --nproc_per_node "${GPUS_PER_NODE:-8}" \
    --master_addr "${MASTER_ADDR:-127.0.0.1}" --master_port "${MASTER_PORT:-29500}" \
    -m duplexkv.train.run --config "$ROOT/configs/$CONFIG.yaml" --model "$MODEL" --data "$DATA" --out "$OUT" "$@"
