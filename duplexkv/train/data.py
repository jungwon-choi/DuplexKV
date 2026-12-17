"""Training windows of a two-channel corpus: records reader, MiniCPM-o items and JET windows.

Records. `<data_dir>/records.jsonl` holds one JSON object per conversation: `audio_path`
(relative to `<data_dir>` or absolute), `clip_sec`, `scripts` (two per-channel word lists with
times in seconds), `speak_first`, `include_in_training`, `events` and `session_id`
(`duplexkv.data.prepare` writes it). A run cuts each conversation into windows of at most `span_sec`
seconds (Appendix, hyperparameter table). A window is an item of one backbone for each channel
that may be trained: that channel is the one the model speaks for, the other is the input audio.

MiniCPM-o items. One item is the id stream the language model is fed (`NO_TOKEN` on the rows the audio
encoder writes), the labels, and the input audio of one window, on a grid of steps of `STEP_SEC` seconds.
A step takes at most `SPEAK_CAP` tokens.

JET labels file (Sec. 4.4). `torch.save({"windows": [w, ...]}, path)`, read back with
`torch.load(path, weights_only=True)`. Each window `w` is

    record   dict, one records.jsonl line of the judged window, used as is
    slot     int, the channel the model speaks as (the other channel is the input audio)
    ids      LongTensor (T,), the item's input ids the targets were written about
    y        FloatTensor (T,), 1.0 keep and 0.0 discard at the labeled positions
    labeled  BoolTensor (T,), the judged tokens J

`ids` is checked against the ids of the item built from `record` and `slot`, so a target never
lands on another token. The items of a JET dataset carry `jet_y` and `jet_labeled`, and the
collates return them as (B, T) tensors padded with 0.0 and False.
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

STEP_SEC = 1.0
SR_IN = 16000
NO_TOKEN = -1
PAD_ID = -2
IGNORE = -100
AUDIO_ROWS_PER_STEP = 10
SPEAK_CAP = 20


def words_in(words: list[dict], start: float, end: float) -> list[dict]:
    """The words wholly inside [start, end), retimed to the window."""
    return [{**({"ids": w["ids"]} if "ids" in w else {}),
             **({"hold": True} if w.get("hold") else {}),
             "word": w["word"], "start": w["start"] - start, "end": w["end"] - start}
            for w in words if w["start"] >= start and w["end"] <= end]


def window_bounds(last_end: float, max_sec: float) -> list[tuple[float, float]]:
    """(start, end) of the fewest equal windows of at most `max_sec` that cover a conversation, cut on whole steps."""
    if last_end <= 0:
        return []
    n = max(1, math.ceil(last_end / max_sec))
    span = max(STEP_SEC, math.ceil(last_end / n / STEP_SEC) * STEP_SEC)
    return [(i * span, min(i * span + span, last_end)) for i in range(n) if i * span < last_end]


def last_word_end(scripts: list[list[dict]]) -> float:
    return max((w["end"] for ch in scripts[:2] for w in ch), default=0.0)


def records_for(rec: dict, spans: list[tuple[float, float, list[list[dict]]]], name: str) -> list[dict]:
    """One record per window, with the clip, words and events moved onto it."""
    base = float(rec.get("clip_sec", [0.0])[0])
    out = []
    for i, (start, end, cut) in enumerate(spans):
        events = [{**e, "start": e["start"] - start, "end": e["end"] - start}
                  for e in rec.get("events", []) if start <= e["start"] < end]
        out.append({
            "audio_path": rec["audio_path"],
            "clip_sec": [base + start, base + end],
            "scripts": cut,
            "speak_first": rec.get("speak_first", [0, 1]),
            "include_in_training": list(rec.get("include_in_training", [True, True])),
            "channel": "full_duplex",
            "language": rec.get("language", "eng"),
            "session_id": f"{name}_{i:04d}",
            "timing": rec.get("timing", "words.xml"),
            **({"events": events} if events else {}),
            **({"speaker_audio": rec["speaker_audio"]} if rec.get("speaker_audio") else {}),
        })
    return out


def split(rec: dict, max_sec: float) -> list[dict]:
    """`rec` as records of at most `max_sec` seconds."""
    name = rec.get("meeting_id") or rec.get("session_id") or "rec"
    spans = [(start, end, [words_in(ch, start, end) for ch in rec["scripts"][:2]])
             for start, end in window_bounds(last_word_end(rec["scripts"]), max_sec)]
    return records_for(rec, spans, name)


def audio_file(path: str, data_dir: Path) -> str:
    """`path` as given when absolute, else under `data_dir`."""
    p = Path(path)
    return str(p if p.is_absolute() else data_dir / p)


def read_audio(rec: dict, data_dir: Path, sample_rate: int) -> torch.Tensor:
    """(channels, samples) of the record's clip at `sample_rate`."""
    clip = rec.get("clip_sec")
    with sf.SoundFile(audio_file(rec["audio_path"], data_dir)) as f:
        src_sr = f.samplerate
        if clip is not None:
            f.seek(int(clip[0] * src_sr))
            data = f.read(int((clip[1] - clip[0]) * src_sr), dtype="float32", always_2d=True)
        else:
            data = f.read(dtype="float32", always_2d=True)
    audio = torch.from_numpy(data.T)
    if src_sr != sample_rate:
        audio = AF.resample(audio, orig_freq=src_sr, new_freq=sample_rate)
    return audio


class RecordReader:
    """Windows of `<data_dir>/records.jsonl`, read by byte offset one conversation at a time."""

    def __init__(self, data_dir: str | Path, span_sec: float = 0.0) -> None:
        self.path = Path(data_dir) / "records.jsonl"
        self.span_sec = float(span_sec or 0.0)
        self._offsets: list[int] = []
        self._keep: list[list[bool]] = []
        last_ends: list[float] = []
        offset = 0
        with open(self.path, "rb") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    self._offsets.append(offset)
                    self._keep.append(list(rec["include_in_training"]))
                    last_ends.append(last_word_end(rec["scripts"]))
                offset += len(line)
        if self.span_sec:
            self._items = [(i, k) for i, last in enumerate(last_ends)
                           for k in range(len(window_bounds(last, self.span_sec)))]
        else:
            self._items = [(i, 0) for i in range(len(self._offsets))]

    def __len__(self) -> int:
        return len(self._items)

    def keep_flags(self, idx: int) -> list[bool]:
        """`include_in_training` of the window."""
        return self._keep[self._items[idx][0]]

    def load(self, idx: int) -> dict:
        """The record of the window."""
        line, k = self._items[idx]
        with open(self.path, "rb") as f:
            f.seek(self._offsets[line])
            whole = json.loads(f.readline())
        return split(whole, self.span_sec)[k] if self.span_sec else whole


class Windows(Dataset):
    """The windows of the corpus as items of one backbone, one per channel in `slots` that may be trained."""

    def __init__(self, data_dir: str | Path, builder, slots: tuple[int, int], span_sec: float = 0.0) -> None:
        self.reader = RecordReader(data_dir, span_sec)
        self.builder = builder
        self.items = [(i, slot) for i in range(len(self.reader)) for slot in slots if self.reader.keep_flags(i)[slot]]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        index, slot = self.items[i]
        return self.builder.item(self.reader.load(index), slot)


@dataclass
class StepPlan:
    """One step of the MiniCPM-o grid and what the model says in it."""

    index: int
    listen: bool
    token_ids: list[int] = field(default_factory=list)
    words: list[str] = field(default_factory=list)
    pushed_from: list[int] = field(default_factory=list)
    close_turn: bool = False
    backchannel: bool = False
    hold_turn: bool = False
    refused_listen: bool = False


class Queued(NamedTuple):
    origin: int
    ids: list[int]
    word: str
    seconds: float
    backchannel: bool


def place(words: list[dict], n_steps: int, encode: Callable[[str], list[int]], listen_token_id: int,
          cap: int, speak_token_id: int | None = None,
          backchannel: list[bool] | None = None) -> list[StepPlan]:
    """Words of the model onto the step grid: a word belongs to the step its onset falls in,
    and a step stops taking words once the speech queued in it would play past its end.
    Words that carry `ids` are tokens already assigned to a step: they keep it and nothing moves them."""
    assert cap > 0, "a step that may hold no token can never be given a word"
    flags = list(backchannel) if backchannel is not None else [False] * len(words)
    assert len(flags) == len(words), "one backchannel flag per word or none at all"
    by_step: dict[int, list[Queued]] = {}
    pinned: dict[int, tuple[list[int], str]] = {}
    holds: set[int] = set()
    refused: set[int] = set()
    for w, is_backchannel in zip(words, flags):
        step = int(w["start"] // STEP_SEC)
        if "ids" in w:
            if 0 <= step < n_steps:
                ids, word = pinned.get(step, ([], ""))
                pinned[step] = (ids + [int(t) for t in w["ids"]], " ".join(x for x in (word, w.get("word", "")) if x))
                if w.get("hold"):
                    holds.add(step)
                if w.get("refused_listen"):
                    refused.add(step)
        elif step < n_steps:
            seconds = max(float(w["end"]) - float(w["start"]), 0.0)
            by_step.setdefault(step, []).append(Queued(step, encode(w["word"]), w["word"], seconds, is_backchannel))

    plans: list[StepPlan] = []
    pending: list[Queued] = []
    played = 0.0
    for i in range(n_steps):
        pending.extend(by_step.get(i, []))
        boundary = (i + 1) * STEP_SEC
        taken: list[Queued] = []
        room = cap
        while pending and len(pending[0].ids) <= room and not (taken and played + pending[0].seconds > boundary):
            item = pending.pop(0)
            taken.append(item)
            room -= len(item.ids)
            played += item.seconds
        if not taken and pending and room == cap:
            item = pending.pop(0)
            taken.append(item._replace(ids=item.ids[:cap]))
            played += item.seconds
        pin_ids, pin_word = pinned.get(i, ([], ""))
        ids = pin_ids + [t for q in taken for t in q.ids]
        speaks = bool(taken) or bool(pin_ids)
        if speaks and i in refused:
            ids = [listen_token_id] + ids
        elif speaks and speak_token_id is not None:
            ids = [speak_token_id] + ids
        plans.append(StepPlan(
            index=i,
            listen=not speaks,
            token_ids=ids,
            words=([pin_word] if pin_ids else []) + [q.word for q in taken],
            pushed_from=[q.origin for q in taken if q.origin != i],
            backchannel=bool(taken) and not pin_ids and all(q.backchannel for q in taken),
            hold_turn=i in holds and not speaks,
            refused_listen=speaks and i in refused,
        ))
    return plans


def backchannel_words(words: list[dict], events: list[dict], ch: int) -> list[bool]:
    """One flag per word: the corpus annotates it as a backchannel of channel `ch`."""
    spans = [(float(e["start"]), float(e["end"])) for e in events
             if e.get("kind") == "backchannel" and e.get("ch") == ch]
    return [any(lo <= float(w["start"]) < hi for lo, hi in spans) for w in words]


def takeover_steps(user_words: list[dict], events: list[dict], user_ch: int, n_steps: int) -> set[int]:
    """The steps in which the input side starts a turn of its own."""
    flags = backchannel_words(user_words, events, user_ch)
    return {int(float(w["start"]) // STEP_SEC) for w, is_backchannel in zip(user_words, flags)
            if not is_backchannel and 0 <= int(float(w["start"]) // STEP_SEC) < n_steps}


def mark_turn_ends(plans: list[StepPlan], takeover: set[int]) -> list[StepPlan]:
    """Flag the step that carries the turn-end token: the one after a turn's last word, once the other side took over."""
    n = len(plans)
    real = [i for i, u in enumerate(plans) if not u.listen and not u.backchannel]
    for u in plans:
        u.close_turn = False
    for k, i in enumerate(real):
        nxt = real[k + 1] if k + 1 < len(real) else n
        if not any(t in takeover for t in range(i + 1, nxt)):
            continue
        at = i + 1
        if at < n and not plans[at].listen and not plans[at].backchannel:
            at = i
        plans[at].close_turn = True
    return plans


class Vocab:
    """The ids the MiniCPM-o stream is written in, read off the checkpoint's tokenizer."""

    NAMES = {"step_open": "<unit>", "step_close": "</unit>", "tts_bos": "<|tts_bos|>",
             "listen": "<|listen|>", "speak": "<|speak|>", "step_eos": "<|chunk_eos|>",
             "turn_eos": "<|turn_eos|>"}

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        for attr, token in self.NAMES.items():
            ids = tokenizer.convert_tokens_to_ids(token)
            assert isinstance(ids, int) and ids >= 0, f"{token} is not in this tokenizer"
            setattr(self, attr, ids)

    def encode_word(self, word: str) -> list[int]:
        return self.tokenizer.encode(" " + word.strip(), add_special_tokens=False)


def tails(plans: list[StepPlan], v: Vocab) -> list[list[int]]:
    """The ids each step emits after its audio rows, in the order the streaming loop emits them."""
    out: list[list[int]] = []
    turn_open = False
    for u in plans:
        close = [v.turn_eos] if u.close_turn else []
        if not u.listen:
            out.append([v.tts_bos if u.refused_listen else v.speak,
                        *u.token_ids[1:], *close, v.step_eos, v.step_close])
            turn_open = (turn_open if u.backchannel else True) and not u.close_turn
        elif turn_open or u.hold_turn:
            out.append([v.tts_bos, *close, v.step_eos, v.step_close])
            turn_open = not u.close_turn
        else:
            out.append([v.listen, v.step_close])
    return out


def stream_and_labels(plans: list[StepPlan], v: Vocab, prefix_len: int) -> tuple[list[int], list[int]]:
    """The id of every row the language model is fed, and what each row is graded on.

    A token the loop writes in place of the model's own decision stays in the stream and is
    graded as the decision (a refused listen) or not at all (a terminator forced at the cap,
    step markers, audio rows and the prefix).
    """
    ids: list[int] = [NO_TOKEN] * prefix_len
    lab: list[int] = [IGNORE] * prefix_len
    for tail in tails(plans, v):
        ids += [v.step_open] + [NO_TOKEN] * AUDIO_ROWS_PER_STEP + tail
        lab += [IGNORE] * (1 + AUDIO_ROWS_PER_STEP)
        forced = len(tail) - 1 == SPEAK_CAP
        for t in tail:
            if t == v.tts_bos:
                lab.append(v.listen)
            elif t == v.step_close or (t == v.step_eos and forced):
                lab.append(IGNORE)
            else:
                lab.append(t)
    return ids, lab


class MiniCPMBuilder:
    """Builds the item of one record and one speaking channel."""

    def __init__(self, data_dir: str | Path, tokenizer, prefix_len: int) -> None:
        self.data_dir = Path(data_dir)
        self.vocab = Vocab(tokenizer)
        self.prefix_len = prefix_len

    def item(self, rec: dict, slot: int) -> dict:
        user_ch = 1 - slot
        audio = read_audio(rec, self.data_dir, SR_IN)
        assert audio.shape[0] >= 2, f"{rec['session_id']} has {audio.shape[0]} channel(s), a record has two"
        pcm = audio[:2][user_ch]
        n_steps = int(pcm.numel() // int(SR_IN * STEP_SEC))
        assert n_steps > 0, f"{rec['session_id']} is under one second of audio"
        words = [list(w) for w in rec["scripts"][:2]]
        events = list(rec.get("events", []))
        plans = place(words[slot], n_steps, self.vocab.encode_word, self.vocab.listen, max(SPEAK_CAP - 2, 1),
                      speak_token_id=self.vocab.speak,
                      backchannel=backchannel_words(words[slot], events, slot))
        mark_turn_ends(plans, takeover_steps(words[user_ch], events, user_ch, n_steps))
        ids, labels = stream_and_labels(plans, self.vocab, self.prefix_len)
        n = len(ids)
        return {"stream_ids": torch.tensor([ids]), "labels": torch.tensor([labels]),
                "attention_mask": torch.ones(1, n, dtype=torch.long),
                "position_ids": torch.arange(n).unsqueeze(0),
                "units": n_steps, "prefix": self.prefix_len,
                "audio": pcm[: n_steps * int(SR_IN * STEP_SEC)].unsqueeze(0)}


class MiniCPMWindows(Windows):
    """Windows of the corpus as MiniCPM-o items."""

    def __init__(self, data_dir: str | Path, tokenizer, prefix_len: int, span_sec: float = 0.0) -> None:
        super().__init__(data_dir, MiniCPMBuilder(data_dir, tokenizer, prefix_len), (1, 0), span_sec)


def pad_collate(rows: list[dict]) -> dict:
    """A batch of MiniCPM-o items right-padded to the longest. The audio stays a list of (N,) waveforms."""
    n = max(int(r["stream_ids"].shape[1]) for r in rows)
    prefix = {int(r["prefix"]) for r in rows}
    assert len(prefix) == 1, f"items disagree about the prompt prefix: {prefix}"

    def stack(key: str, fill: int) -> torch.Tensor:
        out = torch.full((len(rows), n), fill, dtype=torch.long)
        for i, r in enumerate(rows):
            v = r[key][0]
            out[i, : v.numel()] = v
        return out

    batch = {"stream_ids": stack("stream_ids", PAD_ID),
             "labels": stack("labels", IGNORE),
             "attention_mask": stack("attention_mask", 0),
             "position_ids": stack("position_ids", 0),
             "audio": [r["audio"][0] for r in rows],
             "units": [int(r["units"]) for r in rows],
             "prefix": prefix.pop()}
    if "jet_y" in rows[0]:
        batch.update(jet_collate(rows, n))
    return batch


def load_jet_windows(path: str | Path) -> list[dict]:
    """The windows of a JET labels file, checked for the fields and lengths the schema names."""
    windows = torch.load(path, map_location="cpu", weights_only=True)["windows"]
    for n, w in enumerate(windows):
        missing = {"record", "slot", "ids", "y", "labeled"} - set(w)
        assert not missing, f"{path} window {n} lacks {sorted(missing)}"
        assert w["slot"] in (0, 1), f"{path} window {n}: slot {w['slot']} is not a channel"
        sizes = {int(w[k].numel()) for k in ("ids", "y", "labeled")}
        assert len(sizes) == 1, f"{path} window {n}: ids, y and labeled differ in length"
    return windows


def check_ids(built: torch.Tensor, written: torch.Tensor, where: str) -> None:
    """Fail on the first position where the built item's ids differ from the ids the targets were written about."""
    built, written = built.reshape(-1), written.reshape(-1)
    if built.numel() != written.numel():
        raise ValueError(f"{where}: the built item has {built.numel()} ids, the labels were written about {written.numel()}")
    bad = (built != written).nonzero()
    if bad.numel():
        j = int(bad[0])
        raise ValueError(f"{where}: ids differ at position {j}: built {int(built[j])}, labels {int(written[j])}")


class JetWindows(Dataset):
    """Judged windows as items of one backbone. `make_item(record, slot)` builds a stage-1 item, a dict or a list of one dict."""

    def __init__(self, labels_path: str | Path, make_item: Callable[[dict, int], dict | list[dict]],
                 ids_key: str) -> None:
        self.path = labels_path
        self.windows = load_jet_windows(labels_path)
        self.make_item = make_item
        self.ids_key = ids_key

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> dict | list[dict]:
        w = self.windows[i]
        item = self.make_item(w["record"], w["slot"])
        channel = item[0] if isinstance(item, list) else item
        check_ids(channel[self.ids_key], w["ids"], f"{self.path} window {i}")
        channel["jet_y"] = w["y"].to(torch.float32)
        channel["jet_labeled"] = w["labeled"].to(torch.bool)
        return item


def jet_collate(channels: list[dict], length: int) -> dict:
    """(B, T) jet_y and jet_labeled of a batch of items, padded with 0.0 and False."""
    y = torch.zeros(len(channels), length, dtype=torch.float32)
    labeled = torch.zeros(len(channels), length, dtype=torch.bool)
    for i, c in enumerate(channels):
        y[i, : c["jet_y"].numel()] = c["jet_y"]
        labeled[i, : c["jet_labeled"].numel()] = c["jet_labeled"]
    return {"jet_y": y, "jet_labeled": labeled}


def minicpm_jet_windows(labels_path: str | Path, data_dir: str | Path, tokenizer,
                        prefix_len: int) -> JetWindows:
    """JET windows as MiniCPM-o items."""
    return JetWindows(labels_path, MiniCPMBuilder(data_dir, tokenizer, prefix_len).item, "stream_ids")
