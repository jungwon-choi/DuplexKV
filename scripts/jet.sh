#!/usr/bin/env bash
# The stages of judged eviction tuning (Sec. 4.4, Algorithm 2), run in this order.
#
#   scripts/jet.sh rollout <backbone> <backbone dir> <stage-1 gate> <data dir> <work dir> <rollouts dir> [arguments]
#   scripts/jet.sh judge   <rollouts dir> <verdicts dir> <base url> <served model name> [arguments]
#   scripts/jet.sh build   <backbone> <backbone dir> <data dir> <rollouts dir> <verdicts dir> <labels file>
#   scripts/jet.sh train   <config> <backbone dir> <data dir> <out dir> <labels file> <stage-1 gate> <stage-1 backbone>
#
# rollout runs the stage-1 gate at M = 32 over the dialogues of <data dir>/records.jsonl. judge asks an
# OpenAI-compatible endpoint serving the judge model (a local vLLM server for Qwen3.8-27B with thinking
# disabled) and reads its key from OPENAI_API_KEY. build moves the labels onto the training items of the backbone,
# so it runs in the environment of the backbone. train tunes the gate on the labels with the backbone of stage 1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/external/raon-speech/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
STAGE="${1:?stage: rollout, judge, build or train}"
shift

case "$STAGE" in
    rollout)
        BACKBONE="${1:?backbone}"; MODEL="${2:?backbone dir}"; GATE="${3:?gate}"
        DATA="${4:?data dir}"; WORK="${5:?work dir}"; OUT="${6:?rollouts dir}"
        shift 6
        exec python -m duplexkv.jet.rollout --backbone "$BACKBONE" --model-dir "$MODEL" --gate "$GATE" \
            --data-dir "$DATA" --work-dir "$WORK" --out "$OUT" "$@" ;;
    judge)
        ROLLOUTS="${1:?rollouts dir}"; VERDICTS="${2:?verdicts dir}"; URL="${3:?base url}"; NAME="${4:?model name}"
        shift 4
        exec python -m duplexkv.jet.judge --rollouts "$ROLLOUTS" --out "$VERDICTS" --base-url "$URL" --model "$NAME" "$@" ;;
    build)
        BACKBONE="${1:?backbone}"; MODEL="${2:?backbone dir}"; DATA="${3:?data dir}"
        ROLLOUTS="${4:?rollouts dir}"; VERDICTS="${5:?verdicts dir}"; LABELS="${6:?labels file}"
        exec python -m duplexkv.jet.build --backbone "$BACKBONE" --model-dir "$MODEL" --data-dir "$DATA" \
            --rollouts "$ROLLOUTS" --verdicts "$VERDICTS" --out "$LABELS" ;;
    train)
        CONFIG="${1:?config name}"; MODEL="${2:?backbone dir}"; DATA="${3:?data dir}"; OUT="${4:?out dir}"
        LABELS="${5:?labels file}"; GATE="${6:?stage-1 gate}"; BACKBONE_STATE="${7:?stage-1 backbone}"
        exec "$ROOT/scripts/train.sh" "$CONFIG" "$MODEL" "$DATA" "$OUT" \
            --jet-labels "$LABELS" --init-gate "$GATE" --init-backbone "$BACKBONE_STATE" ;;
    *)
        echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
