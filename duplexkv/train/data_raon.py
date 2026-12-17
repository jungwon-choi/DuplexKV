"""Training windows of a two-channel corpus as Raon-SpeechChat items (Sec. 2, Appendix implementation).

The id sequence, labels and audio of a window come from the Raon-Speech sequence builder. This module adds
the backchannel label on the turn-start tokens the builder writes and cuts what follows the last output
placeholder. The records reader and the JET labels file are described in `duplexkv.train.data`.
"""

import math
import warnings
from pathlib import Path

import numpy as np
import torch
from raon.utils.duplex_data import (build_duplex_input_sequences, duplex_collate_fn,
                                    timeline_turns_to_metadata)
from raon.utils.processor import RaonProcessor
from raon.utils.special_tokens import LOSS_IGNORE_INDEX
from torch.utils.data import Dataset

from duplexkv.train.data import JetWindows, Windows, jet_collate, read_audio

ROWS_PER_SECOND = 28.8


def word_activity(words: list[list], n_frames: int, frame_sec: float) -> np.ndarray:
    """(2, n_frames) bool: the frames each side's words touch."""
    out = np.zeros((2, n_frames), dtype=bool)
    for row, side in enumerate(words):
        for w in side:
            lo = max(int(w.start / frame_sec), 0)
            hi = min(int(np.ceil(w.end / frame_sec)), n_frames)
            out[row, lo:hi] = True
    return out


def turns(activity: np.ndarray, frame_sec: float = 0.08, min_turn_sec: float = 0.3,
          hold_sec: float = 0.5) -> list[tuple[int, float, float]]:
    """(speaker, start, end) of each stretch one side held the floor.

    Overlap keeps the floor where it was, silence ends a turn after `hold_sec`, and a stretch
    under `min_turn_sec` is not a turn.
    """
    out: list[tuple[int, float, float]] = []
    holder: int | None = None
    start = 0
    silent_since: int | None = None
    hold = int(hold_sec / frame_sec)

    def close(end: int) -> None:
        if holder is not None and (end - start) * frame_sec >= min_turn_sec:
            out.append((holder, start * frame_sec, end * frame_sec))

    for i in range(activity.shape[1]):
        a, b = bool(activity[0, i]), bool(activity[1, i])
        if a and b:
            speaking = holder
        elif a:
            speaking = 0
        elif b:
            speaking = 1
        else:
            speaking = None

        if speaking is None:
            if silent_since is None:
                silent_since = i
            elif i - silent_since >= hold and holder is not None:
                close(silent_since)
                holder, silent_since = None, None
            continue

        if speaking != holder:
            close(silent_since if silent_since is not None else i)
            holder, start = speaking, i
        silent_since = None

    close(activity.shape[1] if silent_since is None else silent_since)
    return out


def stretches(words: list, gap_sec: float) -> list[tuple[float, float]]:
    """(start, end) of each run of words with less than `gap_sec` of silence between them."""
    out: list[tuple[float, float]] = []
    for w in sorted(words, key=lambda w: w.start):
        if out and w.start - out[-1][1] < gap_sec:
            out[-1] = (out[-1][0], max(out[-1][1], w.end))
        else:
            out.append((w.start, w.end))
    return out


def backchannel_onset_frames(words: list[list], frame_rate: float = 12.5, max_bc_sec: float = 1.5,
                             min_turn_sec: float = 0.3, hold_sec: float = 0.5) -> tuple[list[int], list[int]]:
    """Per channel, the frame each backchannel starts in, for a record without annotated events.

    A short stretch is a backchannel when the other side held the floor from before it began until after it ended.
    `words` are two lists of objects with `start` and `end` in seconds.
    """
    assert len(words) == 2, f"expected two channels, got {len(words)}"
    words = [[w for w in side if w.start < w.end] for side in words]
    frame_sec = 1.0 / frame_rate
    last = max((w.end for side in words for w in side), default=0.0)
    activity = word_activity(words, int(math.ceil(last / frame_sec)), frame_sec)
    floor = turns(activity, frame_sec=frame_sec, min_turn_sec=min_turn_sec, hold_sec=hold_sec)
    out: tuple[list[int], list[int]] = ([], [])
    for row in (0, 1):
        held = [(s, e) for who, s, e in floor if who != row]
        for start, end in stretches(words[row], hold_sec):
            if end - start > max_bc_sec:
                continue
            if any(s <= start and end <= e for s, e in held):
                out[row].append(math.floor(start * frame_rate))
    return out


def gold_onset_frames(events: list[dict], frame_rate: float = 12.5) -> tuple[list[int], list[int]]:
    """Per channel, the frame each annotated backchannel starts in."""
    out: tuple[list[int], list[int]] = ([], [])
    for e in events:
        if e.get("kind") != "backchannel":
            continue
        ch = int(e["ch"])
        assert ch in (0, 1), f"backchannel event on channel {ch}"
        out[ch].append(math.floor(float(e["start"]) * frame_rate))
    return out


def stamp_backchannel_onsets(input_ids: torch.Tensor, labels: torch.Tensor, onset_frames: set[int], *,
                             audio_input_token_id: int, epad_token_id: int, sil_token_id: int,
                             bc_token_id: int) -> int:
    """Turn the end-pad onset of each backchannel into a backchannel onset, in place. Returns how many.

    Only an onset whose previous frame predicts the silence token is stamped, because the
    backchannel token is reachable from the silence phase alone.
    """
    ids = input_ids.tolist()
    lab = labels.tolist()
    n = len(ids)
    stamped: set[int] = set()
    frame = -1
    for pos in range(n):
        if ids[pos] == audio_input_token_id:
            frame += 1
        if (pos + 1 < n and lab[pos + 1] == epad_token_id and frame + 2 in onset_frames
                and pos > 0 and lab[pos - 1] == sil_token_id):
            labels[pos + 1] = bc_token_id
            stamped.add(frame + 2)
        if ids[pos] == epad_token_id:
            leads = pos + 1 < n and ids[pos + 1] == audio_input_token_id
            if (frame + 2 if leads else frame + 1) in stamped:
                input_ids[pos] = bc_token_id
    return len(stamped)


def trim_after_last_audio_output(channel: dict, aop_id: int, ignore_index: int) -> int:
    """Mask out whatever follows the last audio output placeholder. Returns the rows cut."""
    ids = channel["input_ids"]
    row = ids[0] if ids.dim() > 1 else ids
    hit = (row == aop_id).nonzero().flatten()
    if hit.numel() == 0:
        return 0
    after = int(hit[-1]) + 1
    if after >= row.numel():
        return 0
    for key, fill in (("input_ids", 0), ("attention_mask", 0), ("labels", ignore_index)):
        t = channel[key]
        channel[key] = t.clone()
        channel[key][..., after:] = fill
    return int(row.numel()) - after


def one_frame_per_word(scripts: list[list[dict]], frame_rate: float) -> int:
    """Give every word a frame of its own by moving starts forward. Returns how many words moved."""
    step = 1.0 / frame_rate
    moved = 0
    for side in scripts:
        prev = None
        for w in side:
            if w.get("start") is None or w.get("end") is None:
                continue
            start, end = w["start"], w["end"]
            if prev is not None and start < prev + step:
                start = prev + step
            if end < start + step:
                end = start + step
            if (start, end) != (w["start"], w["end"]):
                w["start"], w["end"] = start, end
                moved += 1
            prev = start
    return moved


class ItemUnbuildable(Exception):
    """The window cannot be assembled. The next one might be."""


class RaonBuilder:
    """Builds the item of one record and one speaking channel."""

    def __init__(self, data_dir: str | Path, processor: RaonProcessor, max_seq_length: int,
                 repair_word_frames: bool = True) -> None:
        assert processor.text_lookahead == 0, "the recipe trains with no text lookahead"
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.max_seq_length = max_seq_length
        self.repair_word_frames = repair_word_frames

    def stamp_backchannels(self, script: list, channels: list[dict], record: dict) -> None:
        """Put the backchannel label on the onsets the builder stamped with the end-pad token."""
        p = self.processor
        if not p.use_backchannel_token:
            return
        assert not p.no_audio_in_sil, "no_audio_in_sil moves the onset frame the labels are keyed on"
        assert p.use_sil_token, "the backchannel token is reachable only out of the silence phase"
        events = record.get("events")
        if events:
            onsets = gold_onset_frames(events, frame_rate=p.frame_rate)
        else:
            onsets = backchannel_onset_frames(script, frame_rate=p.frame_rate)
        for ch in channels:
            stamp_backchannel_onsets(
                ch["input_ids"][0], ch["labels"][0], set(onsets[ch["sample_slot"]]),
                audio_input_token_id=p.audio_input_token_id,
                epad_token_id=p.duplex_end_pad_token_id,
                sil_token_id=p.duplex_sil_token_id,
                bc_token_id=p.duplex_bc_token_id)

    def item(self, rec: dict, slot: int) -> list[dict]:
        p = self.processor
        record = {**rec, "scripts": [[dict(w) for w in side] for side in rec["scripts"]]}
        audio = read_audio(record, self.data_dir, p.sampling_rate)
        per_frame = int(p.sampling_rate / p.frame_rate)
        rem = audio.shape[-1] % per_frame
        if rem:
            audio = torch.nn.functional.pad(audio, (0, per_frame - rem))
        if self.repair_word_frames:
            one_frame_per_word(record["scripts"], p.frame_rate)
        metadata = timeline_turns_to_metadata(record)
        channels = build_duplex_input_sequences(audio=audio, metadata=metadata, processor=p,
                                                loss_ignore_index=LOSS_IGNORE_INDEX)
        self.stamp_backchannels(metadata.script, channels, record)
        for ch in channels:
            trim_after_last_audio_output(ch, p.audio_output_token_id, LOSS_IGNORE_INDEX)
        for ch in channels:
            n = ch["input_ids"].shape[-1]
            assert n <= self.max_seq_length, (
                f"{record.get('session_id')} builds {n} rows against a max_seq_length of "
                f"{self.max_seq_length}. Cut the windows shorter: rows run about {ROWS_PER_SECOND} per "
                f"second, so {self.max_seq_length / ROWS_PER_SECOND:.0f} s is the span that fits.")
        picked = [ch for ch in channels if ch["sample_slot"] == slot]
        if not picked:
            raise ItemUnbuildable(f"{record.get('session_id')} has no sequence for slot {slot}")
        return picked


class RaonWindows(Windows):
    """Windows of the corpus as Raon items."""

    def __init__(self, data_dir: str | Path, processor: RaonProcessor, max_seq_length: int,
                 span_sec: float = 0.0, repair_word_frames: bool = True) -> None:
        super().__init__(data_dir, RaonBuilder(data_dir, processor, max_seq_length, repair_word_frames), (0, 1), span_sec)


class SkipBroken(Dataset):
    """Walks forward to the next window when one cannot be assembled, and warns for each one passed."""

    def __init__(self, inner: Dataset, tries: int = 20) -> None:
        self.inner = inner
        self.tries = tries

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, i: int):
        n = len(self.inner)
        for _ in range(self.tries):
            try:
                return self.inner[i]
            except ItemUnbuildable as e:
                warnings.warn(f"item {i} skipped: {e}", stacklevel=2)
                i = (i + 1) % n
        raise RuntimeError(f"{self.tries} consecutive items would not build, ending at index {i}")


def collate(samples: list[list[dict]]) -> dict:
    """The Raon-Speech collate, plus (B, T) jet_y and jet_labeled when the items carry them."""
    batch = duplex_collate_fn(samples)
    channels = [c for s in samples for c in s]
    if "jet_y" in channels[0]:
        batch.update(jet_collate(channels, batch["input_ids"].shape[1]))
    return batch


def raon_jet_windows(labels_path: str | Path, data_dir: str | Path, processor: RaonProcessor,
                     max_seq_length: int, repair_word_frames: bool = True) -> JetWindows:
    """JET windows as Raon items."""
    builder = RaonBuilder(data_dir, processor, max_seq_length, repair_word_frames)
    return JetWindows(labels_path, builder.item, "input_ids")


def load_processor(model_dir: str | Path) -> RaonProcessor:
    return RaonProcessor.from_pretrained(str(model_dir))
