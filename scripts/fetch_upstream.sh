#!/usr/bin/env bash
# Fetch the upstream sources of external/PINS at their pinned commits and apply patches/raon-speech.patch to
# Raon-Speech. The weights repositories on Hugging Face (MiniCPM-o 4.5 and Raon-SpeechChat-9B) are large (about
# 19 GB each) and are downloaded only with FETCH_WEIGHTS=1. The MiniCPM-o repository also holds the model code that
# the serving loads with trust_remote_code.
#
#   [FETCH_WEIGHTS=1] scripts/fetch_upstream.sh [destination]    (default: <repository root>/external)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/external}"

while read -r name url commit <&3; do
    [ -n "$name" ] || continue
    target="$DEST/$name"
    case "$url" in
        https://huggingface.co/*)
            [ "${FETCH_WEIGHTS:-0}" = 1 ] || { echo "skipped $name, set FETCH_WEIGHTS=1 to download it"; continue; } ;;
    esac
    if [ -e "$target" ]; then
        echo "$target exists, remove it or pass another destination" >&2
        exit 1
    fi
    case "$url" in
        https://huggingface.co/*)
            hf download "${url#https://huggingface.co/}" --revision "$commit" --local-dir "$target"
            echo "$name at $commit" ;;
        *)
            git init --quiet "$target"
            git -C "$target" remote add origin "$url"
            git -C "$target" fetch --quiet --depth 1 origin "$commit"
            git -C "$target" checkout --quiet FETCH_HEAD
            echo "$name at $(git -C "$target" rev-parse HEAD)" ;;
    esac
done 3< "$ROOT/external/PINS"

git -C "$DEST/raon-speech" apply "$ROOT/patches/raon-speech.patch"
echo "applied patches/raon-speech.patch"
