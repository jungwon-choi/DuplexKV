"""Word times of Behavior-SD from a forced aligner (Appendix, training data).

The release provides the text of every utterance and backchannel (`tts_text`), its span and its channel, and no word
times. Each text is aligned against the clip of its own channel, and the word times are moved back to conversation time.
The aligner is Qwen3-ForcedAligner-0.6B (the `qwen-asr` package, `environment/align.yml`) and runs on a GPU, five to seven
minutes for the 500 conversations of a shard.

    python -m duplexkv.data.align --corpus <Behavior-SD dir> --out <dir> [--device cuda:0] [--worker i --num-workers n]
        [--resample linear|polyphase]

Writes `<out>/<split>/<shard>.jsonl` for the shards `i, i + n, ...` that are not written yet. A line is one conversation:
`tar_member`, `scripts` (the words of each channel), `speak_first` and `events`, the input of `duplexkv.data.prepare records`.
A backchannel is said by the channel opposite to the utterance it lands in. The clips are resampled from 22.05 kHz to
16 kHz by linear interpolation, which reproduces the word times of the paper's records, or by a polyphase filter.
"""

import argparse
import io
import json
import tarfile
import time
from collections.abc import Iterator
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_asr import Qwen3ForcedAligner
from scipy.signal import resample_poly

from duplexkv.data.prepare import SPLITS, SR

MIN_SEC = 0.20
MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"


def linear_16k(x: np.ndarray, src: int) -> np.ndarray:
    """`x` at 16 kHz by linear interpolation."""
    n = int(round(x.shape[0] * SR / src))
    return np.interp(np.linspace(0, x.shape[0] - 1, n), np.arange(x.shape[0]), x).astype(np.float32)


def polyphase_16k(x: np.ndarray, src: int) -> np.ndarray:
    """`x` at 16 kHz by a band-limited polyphase filter."""
    g = gcd(SR, src)
    return resample_poly(x, SR // g, src // g).astype(np.float32)


RESAMPLERS = {"linear": linear_16k, "polyphase": polyphase_16k}


def spans(meta: dict) -> list[dict]:
    """Every utterance and backchannel with a text and at least MIN_SEC, as channel, start, end, text and kind."""
    out = []
    for u in meta["utterances"]:
        ch = int(u["speaker_idx"])
        if u["tts_text"].strip() and u["end_time"] - u["start_time"] >= MIN_SEC:
            out.append({"ch": ch, "start": float(u["start_time"]), "end": float(u["end_time"]),
                        "text": u["tts_text"].strip(), "kind": u.get("uttr_type") or "speech"})
        for b in u.get("backchannels", []):
            if b["tts_text"].strip() and b["end_time"] - b["start_time"] >= MIN_SEC:
                out.append({"ch": 1 - ch, "start": float(b["start_time"]), "end": float(b["end_time"]),
                            "text": b["tts_text"].strip(), "kind": "backchannel"})
    return sorted(out, key=lambda s: (s["ch"], s["start"]))


def read_shard(tar_path: Path) -> Iterator[tuple[str, dict, np.ndarray, int]]:
    """(stem, metadata, audio of shape (channels, samples), sample rate) per conversation of a tar, in one pass."""
    pending: dict[str, dict] = {}
    with tarfile.open(tar_path) as tar:
        for member in tar:
            stem, _, ext = member.name.rpartition(".")
            slot = pending.setdefault(stem, {})
            if ext == "json":
                slot["meta"] = json.load(tar.extractfile(member))
            elif ext == "flac":
                audio, sr = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32", always_2d=True)
                slot["audio"], slot["sr"] = audio.T, sr
            if "meta" in slot and "audio" in slot:
                yield stem, slot["meta"], slot["audio"], slot["sr"]
                del pending[stem]


def clips_of(found: list[dict], audio: np.ndarray, sr: int, resample: str) -> tuple[list[tuple[np.ndarray, int]], list[dict]]:
    """A 16 kHz clip per span from its own channel, and the spans whose clip the audio reaches."""
    clips, kept = [], []
    for s in found:
        cut = audio[s["ch"], int(s["start"] * sr): int(s["end"] * sr)]
        if cut.shape[0] >= int(MIN_SEC * sr):
            clips.append((cut.astype(np.float32, copy=False) if sr == SR else RESAMPLERS[resample](cut, sr), SR))
            kept.append(s)
    return clips, kept


def align_shard(aligner: Qwen3ForcedAligner, tar_path: Path, out_path: Path, batch: int,
                resample: str) -> tuple[int, int, int]:
    """Align a shard into out_path. Returns the conversations, the spans and the spans with an empty alignment."""
    n_conv = n_span = n_empty = 0
    part = out_path.with_suffix(".part")
    with part.open("w") as sink:
        for stem, meta, audio, sr in read_shard(tar_path):
            clips, kept = clips_of(spans(meta), audio, sr, resample)
            if not kept:
                continue
            words: list[list[dict]] = [[], []]
            for i in range(0, len(clips), batch):
                chunk = kept[i: i + batch]
                results = aligner.align(audio=clips[i: i + batch], text=[s["text"] for s in chunk], language="English")
                for s, result in zip(chunk, results):
                    n_empty += not result
                    words[s["ch"]].extend({"word": w.text, "start": round(s["start"] + float(w.start_time), 4),
                                           "end": round(s["start"] + float(w.end_time), 4)} for w in result)
            sink.write(json.dumps({
                "tar_member": f"{stem}.flac", "scripts": [sorted(side, key=lambda w: w["start"]) for side in words],
                "speak_first": [1, 0] if any(s["ch"] == 0 for s in kept) else [0, 1],
                "events": [{"ch": s["ch"], "start": s["start"], "end": s["end"], "kind": s["kind"]}
                           for s in kept if s["kind"] != "speech"]}) + "\n")
            n_conv += 1
            n_span += len(kept)
    assert n_empty <= 0.01 * max(n_span, 1), f"{n_empty} of {n_span} spans of {tar_path} have an empty alignment"
    part.rename(out_path)
    return n_conv, n_span, n_empty


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True, help="Behavior-SD directory with train, validation and test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--model", default=MODEL, help="the aligner, a hub id or a directory")
    parser.add_argument("--resample", choices=sorted(RESAMPLERS), default="linear", help="22.05 kHz to 16 kHz")
    args = parser.parse_args()

    shards = [(split, tar) for split in SPLITS for tar in sorted((args.corpus / split).glob("*.tar"))]
    aligner = Qwen3ForcedAligner.from_pretrained(
        args.model, dtype=torch.bfloat16 if args.device.startswith("cuda") else torch.float32, device_map=args.device)
    for split, tar in shards[args.worker::args.num_workers]:
        out_path = args.out / split / f"{tar.stem}.jsonl"
        if out_path.exists():
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        n_conv, n_span, n_empty = align_shard(aligner, tar, out_path, args.batch, args.resample)
        print(f"{split}/{tar.stem}: {n_conv} conversations, {n_span} spans, {n_empty} empty, "
              f"{time.monotonic() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
