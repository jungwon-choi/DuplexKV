"""JET: roll out the gate over recorded dialogues, one judged turn at a time (Sec. 4.4 Judged tokens, Algorithm 2).

A round is one judged turn of a dialogue. The user channel of the recording is the input, the cache holds the
recorded dialogue in full up to the window of the turn, the budget M applies inside the window while the agent
speaks the recorded words, and the cache is then frozen while the model generates the reply. From the retained
sets at the freeze a round keeps the judged tokens, their word items and the text of the judge document.
The conversations are the records of <data-dir>/records.jsonl described in `duplexkv.train.data`.

The server reads the sample directory of a round (`input.wav`, `window.json` with the window in seconds,
`model_words.json` with the recorded words of the agent) and writes `<round>.trace.pt` into the trace directory.
Its key `jet` holds `ids`, `token_type`, `time_sec`, `slot_sec`, `step` and `retained` (L, H, T) per cache
position, `n_tokens_at_freeze`, and the words the model spoke before (`model_words`) and after (`reply_words`)
the freeze. A round writes `<round>.json` (dialogue text, items, judged tokens, window record) and
`<round>.stream.pt` (ids and steps of the cache positions) to --out.

    python -m duplexkv.jet.rollout --backbone raon --model-dir <dir> --gate <gate> --data-dir <dir> \
        --work-dir <dir> --out <dir> [--budget 32] [--dialogues 1000] [--shard i --num-shards n]
"""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from duplexkv.eval.serve import add_serving_arguments, load_server, serve_config
from duplexkv.jet.documents import items_of, judged_tokens
from duplexkv.train.data import read_audio, records_for, words_in

SAMPLE_RATE = 24_000
STEP_SEC = {"minicpm": 1.0, "raon": 0.08}
ROLLOUT_BUDGET = 32
REPLY_TAIL_SEC = 15.0
MIN_TURN_WORDS = 3
TURN_MARGIN_SEC = 0.3


@dataclass
class Round:
    """One judged turn on its own clock, which starts at second t0 of the conversation. slot is the channel of the agent."""
    dialogue: str
    index: int
    source: dict
    t0: float
    slot: int
    user_turns: list[tuple[float, str, str]]
    user_words: list[dict]
    model_words: list[dict]
    open_sec: float
    close_sec: float

    @property
    def name(self) -> str:
        return f"{self.dialogue}_r{self.index}"


def user_channel(record: dict) -> int | None:
    """The channel of the user: the one that performs the recorded backchannels and interruptions."""
    channels = [e["ch"] for e in record.get("events", []) if "ch" in e]
    return max(set(channels), key=channels.count) if channels else None


def absorb(run: dict, other: dict) -> None:
    run["end"] = max(run["end"], other["end"])
    run["words"] += other["words"]


def turns_of(record: dict) -> list[dict]:
    """Alternating speaker runs. A run of fewer than MIN_TURN_WORDS words joins the previous run of its speaker."""
    words = sorted((w["start"], w["end"], ch, w["word"]) for ch in (0, 1) for w in record["scripts"][ch]
                   if w.get("start") is not None and w.get("end") is not None)
    runs: list[dict] = []
    for start, end, ch, word in words:
        entry = {"word": word, "start": start, "end": end}
        if runs and runs[-1]["ch"] == ch:
            runs[-1]["end"] = end
            runs[-1]["words"].append(entry)
        else:
            runs.append({"ch": ch, "start": start, "end": end, "words": [entry]})
    kept: list[dict] = []
    for run in runs:
        previous = next((k for k in reversed(kept) if k["ch"] == run["ch"]), None)
        if len(run["words"]) < MIN_TURN_WORDS and len(kept) > 1 and previous is not None:
            absorb(previous, run)
        else:
            kept.append(run)
    merged: list[dict] = []
    for run in kept:
        if merged and merged[-1]["ch"] == run["ch"]:
            absorb(merged[-1], run)
        else:
            merged.append(run)
    return merged


def words_of(turns: list[dict], user: int, of_user: bool, t0: float) -> list[dict]:
    """The words of the user's turns or of the agent's turns on the round's clock."""
    return [{"text": w["word"], "timestamp": [round(w["start"] - t0, 3), round(w["end"] - t0, 3)]}
            for t in turns if (t["ch"] == user) == of_user for w in t["words"]]


def rounds_of(record: dict, dialogue: str) -> list[Round]:
    """One round per user turn. Its window runs from the start of the agent turn before it to its end."""
    user = user_channel(record)
    if user is None:
        return []
    turns = turns_of(record)
    if not turns:
        return []
    t0 = max(0.0, turns[0]["start"] - TURN_MARGIN_SEC)
    rounds = []
    for index, upto in enumerate((i for i, t in enumerate(turns) if t["ch"] == user), 1):
        used = turns[:upto + 1]
        shifted = [(round(max(0.0, t["start"] - t0 - TURN_MARGIN_SEC), 3), "User", " ".join(w["word"] for w in t["words"]))
                   for t in used if t["ch"] == user]
        open_sec = round(max(0.0, turns[upto - 1]["start"] - t0), 3) if index > 1 else 0.0
        close_sec = round(turns[upto]["end"] + TURN_MARGIN_SEC - t0, 3)
        rounds.append(Round(dialogue, index, record, t0, 1 - user, shifted, words_of(used, user, True, t0),
                            words_of(used, user, False, t0), open_sec, close_sec))
    return rounds


def write_round(rnd: Round, track: np.ndarray, root: Path) -> Path:
    """The sample directory of a round: input.wav, window.json and model_words.json."""
    sample = root / rnd.name
    sample.mkdir(parents=True, exist_ok=True)
    audio = track[int(rnd.t0 * SAMPLE_RATE): int((rnd.t0 + rnd.close_sec) * SAMPLE_RATE)]
    sf.write(sample / "input.wav", np.concatenate([audio, np.zeros(int(REPLY_TAIL_SEC * SAMPLE_RATE), dtype="float32")]), SAMPLE_RATE)
    (sample / "window.json").write_text(json.dumps({"open_sec": rnd.open_sec, "close_sec": rnd.close_sec}))
    (sample / "model_words.json").write_text(json.dumps(rnd.model_words))
    return sample


def ordinals(step: torch.Tensor, token_type: list[str]) -> list[int]:
    """k of each token: its ordinal among the tokens of the same step and type, in write order."""
    seen: dict[tuple[int, str], int] = defaultdict(int)
    out = []
    for s, t in zip(step.tolist(), token_type):
        out.append(seen[(s, t)])
        seen[(s, t)] += 1
    return out


def model_turns(words: list[dict], step_sec: float) -> list[tuple[float, str, str]]:
    """The model's words as turns: entries that abut on the step grid are one turn, a silent step ends it."""
    turns: list[list] = []
    for w in sorted(words, key=lambda w: w["timestamp"][0]):
        text = w["text"].strip()
        if not text:
            continue
        t0, t1 = w["timestamp"]
        if turns and t0 - turns[-1][1] < step_sec * 0.5:
            turns[-1][1] = t1
            turns[-1][2].append(text)
        else:
            turns.append([t0, t1, [text]])
    return [(t0, "Model", " ".join(texts)) for t0, _, texts in turns]


def window_record(rnd: Round, backbone: str, last_step: int) -> dict:
    """The record of the conversation cut to the cache of the round: the steps from its start to the freeze."""
    end = rnd.t0 + (last_step + 1) * STEP_SEC[backbone]
    cut = [words_in(channel, rnd.t0, end) for channel in rnd.source["scripts"][:2]]
    return records_for(rnd.source, [(rnd.t0, end, cut)], rnd.dialogue)[0]


def rollout_record(rnd: Round, trace: dict, backbone: str, budget: int) -> tuple[dict, dict] | None:
    """The record of a judged turn and the stream of its cache, None when no word item is left to judge."""
    n = trace["n_tokens_at_freeze"]
    token_type = trace["token_type"][:n]
    time_sec, slot_sec, step = (trace[key][:n] for key in ("time_sec", "slot_sec", "step"))
    inside = [j for j in range(n) if token_type[j] != "prefix" and float(time_sec[j]) >= rnd.open_sec]
    if not inside:
        return None
    judged = judged_tokens(trace["retained"][..., :n], token_type, inside[0])
    k = ordinals(step, token_type)

    def tokens(kind: str) -> list[dict]:
        return [{"pos": j, "time_sec": float(time_sec[j]), "slot_sec": float(slot_sec[j])} for j in judged if token_type[j] == kind]

    items = sorted(items_of(tokens("user_audio"), rnd.user_words, "User") + items_of(tokens("agent_text"), trace["model_words"], "Model"),
                   key=lambda item: item["start_sec"])
    if not items:
        return None
    turns = rnd.user_turns + model_turns(trace["model_words"] + trace["reply_words"], STEP_SEC[backbone])
    last_step = int(step[n - 1])
    record = {"dialogue": rnd.dialogue, "round": rnd.index, "backbone": backbone, "budget": budget,
              "turns": sorted(turns), "reply_after": rnd.close_sec, "items": items,
              "judged": [{"pos": j, "step": int(step[j]), "token_type": token_type[j], "k": k[j]} for j in judged],
              "first_step": int(step[inside[0]]), "last_step": last_step, "length": n,
              "prefix_len": token_type.count("prefix"), "slot": rnd.slot,
              "window_record": window_record(rnd, backbone, last_step)}
    return record, {"ids": trace["ids"][:n].long(), "step": step.long()}


def dialogues(data_dir: Path, limit: int):
    """The first `limit` conversations of the records file with at least two user turns, as lists of rounds."""
    taken = 0
    with (data_dir / "records.jsonl").open() as lines:
        for line in lines:
            rounds = rounds_of(json.loads(line), str(taken))
            if len(rounds) < 2:
                continue
            yield taken, rounds
            taken += 1
            if taken == limit:
                return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_serving_arguments(parser)
    parser.add_argument("--data-dir", type=Path, required=True, help="directory of records.jsonl")
    parser.add_argument("--work-dir", type=Path, required=True, help="round sample directories and server outputs")
    parser.add_argument("--out", type=Path, required=True, help="directory of the judged-turn records")
    parser.add_argument("--budget", type=int, default=ROLLOUT_BUDGET, help="M of the rollout")
    parser.add_argument("--dialogues", type=int, default=1000)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    args.trace_dir = args.trace_dir or str(args.work_dir / "traces")
    server = load_server(args.backbone, serve_config(args, args.budget, window=True))
    args.out.mkdir(parents=True, exist_ok=True)
    for taken, rounds in dialogues(args.data_dir, args.dialogues):
        if taken % args.num_shards != args.shard:
            continue
        pending = [r for r in rounds if not (args.out / f"{r.name}.json").exists()]
        if not pending:
            continue
        user = 1 - rounds[0].slot
        track = read_audio(rounds[0].source, args.data_dir, SAMPLE_RATE)[user].numpy()
        for rnd in pending:
            server.run_sample(write_round(rnd, track, args.work_dir / "rounds"), args.work_dir / "outputs" / rnd.name)
            trace = torch.load(Path(args.trace_dir) / f"{rnd.name}.trace.pt", weights_only=True)["jet"]
            made = rollout_record(rnd, trace, args.backbone, args.budget)
            if made is not None:
                record, stream = made
                torch.save(stream, args.out / f"{rnd.name}.stream.pt")
                (args.out / f"{rnd.name}.json").write_text(json.dumps(record, ensure_ascii=False))
            print(f"{rnd.name}: {0 if made is None else len(made[0]['items'])} items", flush=True)


if __name__ == "__main__":
    main()
