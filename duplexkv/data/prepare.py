"""Records of the training entry from Behavior-SD and the session inputs of the cost run (Appendix, data).

`records` turns the Behavior-SD release and the word times of `duplexkv.data.align` into the data directory

    <data dir>/records.jsonl      the train split, read by the training entry
    <data dir>/validation.jsonl   the validation split, the episodes that select lambda and the inference weights
    <data dir>/test.jsonl         the test split
    <data dir>/audio/<split>/<shard>/<conversation>.flac

`train_excluded.txt` lists the 1,139 train conversations that the records of the paper lack, the tails of the shards 0079,
0093, 0098 and 0153. `records` leaves them out of `records.jsonl` unless `--keep-all` is given.

One record is one conversation: `audio_path` (relative to the data directory), `clip_sec`, `scripts` (the words of each
channel with start and end times in seconds), `speak_first`, `include_in_training`, `events` (the backchannel and interrupt
annotations of the corpus, absent when a conversation has none), `session_id`, `channel`, `language` and `timing`.

`sessions` writes `<out>/<session>/input.wav`, one channel of an otoSpeech session at 16 kHz mono and PCM_16, which is
the input of `duplexkv.eval.cost`.

    python -m duplexkv.data.prepare records --corpus <Behavior-SD dir> --aligned <dir> --out <data dir> [--keep-all] [--split train validation test]
    python -m duplexkv.data.prepare sessions --dataset <otoSpeech dir> --out <sessions dir> --session ID:CHANNEL:SECONDS ...
"""

import argparse
import io
import json
import tarfile
from collections.abc import Iterator
from pathlib import Path

import soundfile as sf
import soxr

SR = 16000
SPLITS = {"train": "records.jsonl", "validation": "validation.jsonl", "test": "test.jsonl"}
EXCLUDED = Path(__file__).with_name("train_excluded.txt")


def conversation_record(line: dict, split: str, shard: str) -> dict | None:
    """The record of one aligned conversation, or None when it has no word."""
    scripts = line["scripts"][:2]
    last = max((w["end"] for side in scripts for w in side), default=0.0)
    if last <= 0:
        return None
    stem = Path(line["tar_member"]).stem
    events = [e for e in line["events"] if e["start"] < last]
    return {"audio_path": f"audio/{split}/{shard}/{stem}.flac", "clip_sec": [0.0, last], "scripts": scripts,
            "speak_first": line["speak_first"], "include_in_training": [1, 1], "channel": "full_duplex",
            "language": "eng", "session_id": f"{stem}_0000", "timing": "qwen3_align",
            **({"events": events} if events else {})}


def aligned_lines(path: Path) -> Iterator[dict]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_split(corpus: Path, aligned: Path, out: Path, split: str, excluded: set[str]) -> int:
    """Write the records of one split, without the conversations `excluded`, and extract the audio of those that have one.

    Every shard of the corpus needs its aligned file. The records file is published when all shards are written."""
    shards = sorted(tar.stem for tar in (corpus / split).glob("*.tar"))
    missing = sorted(set(shards) - {path.stem for path in (aligned / split).glob("*.jsonl")})
    assert shards and not missing, f"{split}: no aligned shard for {missing or 'any shard'} of {corpus}"
    n = 0
    part = out / f"{SPLITS[split]}.part"
    with part.open("w") as sink:
        for shard in shards:
            records = {}
            for line in aligned_lines(aligned / split / f"{shard}.jsonl"):
                record = conversation_record(line, split, shard)
                if record is not None and Path(line["tar_member"]).stem not in excluded:
                    records[line["tar_member"]] = record
            audio_dir = out / "audio" / split / shard
            audio_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(corpus / split / f"{shard}.tar") as tar:
                for member in tar:
                    if member.name in records:
                        (audio_dir / member.name).write_bytes(tar.extractfile(member).read())
            assert all((out / r["audio_path"]).exists() for r in records.values()), f"{split}/{shard} lacks audio"
            sink.writelines(json.dumps(r) + "\n" for r in records.values())
            n += len(records)
    part.rename(out / SPLITS[split])
    return n


def write_sessions(dataset: Path, out: Path, wanted: dict[str, tuple[int, float]]) -> None:
    """Write input.wav of each session id in `wanted` ({id: (channel, seconds)}) from the shards of an otoSpeech dataset directory."""
    pending = dict(wanted)
    for shard in sorted((dataset / "data" / "train").glob("shard-*.tar")):
        if not pending:
            break
        with tarfile.open(shard) as tar:
            for member in tar:
                session = member.name.removesuffix(".flac")
                if not member.name.endswith(".flac") or session not in pending:
                    continue
                channel, seconds = pending.pop(session)
                audio, sr = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32", always_2d=True)
                wave = soxr.resample(audio[:, channel], sr, SR)[: int(seconds * SR)]
                assert len(wave) == int(seconds * SR), f"{session} is shorter than {seconds} s"
                (out / session).mkdir(parents=True, exist_ok=True)
                sf.write(out / session / "input.wav", wave, SR, subtype="PCM_16")
    assert not pending, f"not found in {dataset}: {sorted(pending)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("records")
    rec.add_argument("--corpus", type=Path, required=True, help="Behavior-SD directory with train, validation and test")
    rec.add_argument("--aligned", type=Path, required=True, help="output directory of duplexkv.data.align")
    rec.add_argument("--out", type=Path, required=True, help="the data directory")
    rec.add_argument("--keep-all", action="store_true", help="also keep the train conversations of train_excluded.txt")
    rec.add_argument("--split", nargs="+", choices=sorted(SPLITS), default=list(SPLITS), help="splits to write")
    ses = sub.add_parser("sessions")
    ses.add_argument("--dataset", type=Path, required=True, help="the otoSpeech dataset directory, with its data/train shards")
    ses.add_argument("--out", type=Path, required=True)
    ses.add_argument("--session", action="append", required=True, metavar="ID:CHANNEL:SECONDS",
                     help="session id, the channel that is the user and the length to keep")
    args = parser.parse_args()
    if args.command == "records":
        args.out.mkdir(parents=True, exist_ok=True)
        excluded = set() if args.keep_all else set(EXCLUDED.read_text().split())
        for split in args.split:
            n = write_split(args.corpus, args.aligned, args.out, split, excluded if split == "train" else set())
            print(f"{split}: {n} records", flush=True)
    else:
        items = [s.split(":") for s in args.session]
        write_sessions(args.dataset, args.out, {i: (int(c), float(sec)) for i, c, sec in items})


if __name__ == "__main__":
    main()
