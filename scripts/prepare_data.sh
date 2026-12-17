#!/usr/bin/env bash
# Build the data of the entries (DATA.md). `align` runs in the environment of environment/align.yml, the other commands in
# the environment of environment/data.yml.
#
#   scripts/prepare_data.sh fetch    <Behavior-SD dir>                        download the Behavior-SD release (about 180 GB)
#   scripts/prepare_data.sh align    <Behavior-SD dir> <aligned dir> [options]  word times, one process per visible GPU (GPUS limits it)
#   scripts/prepare_data.sh records  <Behavior-SD dir> <aligned dir> <data dir> [options]  records.jsonl, validation.jsonl, test.jsonl, audio
#   scripts/prepare_data.sh sessions <otoSpeech dir> <sessions dir>          the five 20-minute sessions of the cost run
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
SESSIONS=(session_1b45cd88be0c01e8:1:1285.2 session_1b99c590ce49c199:0:1223.92 session_2bc2cc9e17e1a31b:1:1242.08
          session_34b23f8f8e975ea1:0:1258.48 session_35c977321847366e:0:1248.8)

case "${1:?fetch, align, records or sessions}" in
    fetch)
        hf download yhytoto12/behavior-sd --repo-type dataset --local-dir "${2:?Behavior-SD dir}" ;;
    align)
        corpus="${2:?Behavior-SD dir}"; out="${3:?aligned dir}"
        if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
            IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
        else
            mapfile -t devices < <(seq 0 $(($(nvidia-smi -L | wc -l) - 1)))
        fi
        gpus="${GPUS:-${#devices[@]}}"
        [ "$gpus" -gt 0 ] || { echo "no GPU for align" >&2; exit 1; }
        pids=()
        for i in $(seq 0 $((gpus - 1))); do
            CUDA_VISIBLE_DEVICES="${devices[$i]}" python -m duplexkv.data.align --corpus "$corpus" --out "$out" \
                --device cuda:0 --worker "$i" --num-workers "$gpus" "${@:4}" &
            pids+=($!)
        done
        status=0
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        exit $status ;;
    records)
        python -m duplexkv.data.prepare records --corpus "${2:?Behavior-SD dir}" --aligned "${3:?aligned dir}" \
            --out "${4:?data dir}" "${@:5}" ;;
    sessions)
        args=()
        for s in "${SESSIONS[@]}"; do args+=(--session "$s"); done
        python -m duplexkv.data.prepare sessions --dataset "${2:?otoSpeech dir}" --out "${3:?sessions dir}" "${args[@]}" ;;
    *)
        echo "unknown command $1" >&2; exit 1 ;;
esac
