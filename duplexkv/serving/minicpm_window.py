"""Eviction window of a JET rollout: the recorded words the model speaks and the record of the cache (Sec. 4.4, Algorithm 2).

A window sample holds `input.wav`, `window.json` ({"open_sec", "close_sec"}) and `model_words.json` (the recorded words of the
agent, {"text", "timestamp": [t0, t1]}). The cache is whole until the step that holds open_sec, from there the rows already written are
the prefix outside the budget and eviction at M runs until the step that holds close_sec, then the cache is frozen and the model generates.
"""

import json
from pathlib import Path

import torch

from duplexkv.train.data import place

STEP_SEC = 1.0


class RowTags:
    """Id, type and step of every row the stream decoder writes, read off the embeddings it is given."""

    REMEMBERED = 64

    def __init__(self, decoder, specials: dict[str, int], prefix: int) -> None:
        self.decoder = decoder
        self.unit = specials["unit"]
        self.control = {specials[name] for name in ("unit", "unit_end", "chunk_eos", "listen", "speak", "tts_bos")}
        self.ids = [-1] * prefix
        self.types = ["prefix"] * prefix
        self.steps = [-1] * prefix
        self._step = -1
        self._tagged: list[tuple[torch.Tensor, list[int]]] = []
        self._embed_token = decoder.embed_token

    def install(self) -> None:
        self.decoder.embed_token = self._remember

    def remove(self) -> None:
        del self.decoder.embed_token

    def _remember(self, token):
        embeds = self._embed_token(token)
        ids = token.reshape(-1).tolist() if torch.is_tensor(token) else [int(token)]
        self._tagged = (self._tagged + [(embeds, ids)])[-self.REMEMBERED:]
        return embeds

    def tag(self, embeds: torch.Tensor) -> None:
        """Record the rows of one input. Embeddings that did not come from a token are the audio encoder's rows."""
        ids = next((ids for held, ids in self._tagged if held is embeds), None)
        if ids is None:
            n = int(embeds.shape[0])
            self.ids += [-1] * n
            self.types += ["user_audio"] * n
            self.steps += [self._step] * n
            return
        for token in ids:
            if token == self.unit:
                self._step += 1
            self.ids.append(token)
            self.types.append("control" if token in self.control else "agent_text")
            self.steps.append(self._step)


def jet_record(tags: RowTags, retained: torch.Tensor, n_at_freeze: int, model_words: list[dict],
               reply_words: list[dict]) -> dict:
    """The record the rollout reads: per written row its id, type, step, time and slot, and the final retained set."""
    n = len(tags.ids)
    audio_rows: dict[int, int] = {}
    for step, kind in zip(tags.steps, tags.types):
        if kind == "user_audio":
            audio_rows[step] = audio_rows.get(step, 0) + 1
    time_sec, slot_sec, seen = [], [], {}
    for step, kind in zip(tags.steps, tags.types):
        if kind == "prefix":
            time_sec.append(0.0)
            slot_sec.append(0.0)
        elif kind == "user_audio":
            slot = STEP_SEC / audio_rows[step]
            time_sec.append(step * STEP_SEC + seen.get(step, 0) * slot)
            slot_sec.append(slot)
            seen[step] = seen.get(step, 0) + 1
        else:
            time_sec.append(step * STEP_SEC)
            slot_sec.append(STEP_SEC)
    return {"retained": retained[..., :n].cpu(), "token_type": list(tags.types),
            "time_sec": torch.tensor(time_sec), "slot_sec": torch.tensor(slot_sec),
            "step": torch.tensor(tags.steps, dtype=torch.long), "ids": torch.tensor(tags.ids, dtype=torch.long),
            "n_tokens_at_freeze": n_at_freeze, "model_words": model_words, "reply_words": reply_words}


class TeacherForcer:
    """Returns the planned token where the decoding loop would have sampled one.

    The loop still turns a listen token into tts_bos while the turn has not ended. A unit that has used its plan is
    closed with chunk_eos, which is legal in any turn state.
    """

    def __init__(self, duplex, plan: list) -> None:
        self.duplex = duplex
        self.plan = plan
        self.listen = int(duplex.listen_token_id)
        self.chunk_eos = int(duplex.chunk_eos_token_id)
        self._unit = 0
        self._pos = 0
        self.installed = False

    def install(self) -> None:
        self.duplex.decoder.decode = self._decode
        self.installed = True

    def remove(self) -> None:
        if self.installed:
            del self.duplex.decoder.decode
            self.installed = False

    def _decode(self, logits, **kwargs) -> torch.Tensor:
        return torch.tensor([self._next()], dtype=torch.long, device=self.duplex.device)

    def _next(self) -> int:
        if self._unit >= len(self.plan):
            return self.chunk_eos
        unit = self.plan[self._unit]
        ids = [self.listen] if unit.listen else unit.token_ids
        if self._pos < len(ids):
            self._pos += 1
            return ids[self._pos - 1]
        return self.chunk_eos

    @property
    def spent(self) -> bool:
        """Every planned unit has been closed."""
        return self._unit >= len(self.plan)

    def unit_closed(self) -> None:
        """Move to the next unit once the loop has closed this one, whether or not its plan was spent."""
        self._unit += 1
        self._pos = 0


class Window:
    """Opens and freezes eviction at the steps of a window sample and forces the recorded words up to the freeze.

    A sample without recorded words before the freeze forces nothing, the model speaks for itself.
    """

    def __init__(self, duplex, session, sample_dir: Path, words_cap: int) -> None:
        spec = json.loads((sample_dir / "window.json").read_text())
        words = json.loads((sample_dir / "model_words.json").read_text())
        self.session = session
        self.from_step = int(spec["open_sec"] // STEP_SEC)
        self.freeze_step = int(spec["close_sec"] // STEP_SEC) + 1
        if self.from_step >= self.freeze_step:
            raise ValueError(f"empty eviction window: from step {self.from_step}, until {self.freeze_step}")
        self.opened = self.from_step == 0
        self.n_at_freeze: int | None = None
        spoken = [{"word": w["text"], "start": w["timestamp"][0], "end": w["timestamp"][1]}
                  for w in words if w["timestamp"][0] < self.freeze_step * STEP_SEC]

        def encode(word: str) -> list[int]:
            return duplex.tokenizer.encode(" " + word.strip(), add_special_tokens=False)

        self.forcer = None
        if spoken:
            plan = place(spoken, self.freeze_step, encode, int(duplex.listen_token_id), max(words_cap - 2, 1),
                         speak_token_id=int(duplex.speak_token_id))
            self.forcer = TeacherForcer(duplex, plan)
            self.forcer.install()

    def before_step(self, step: int) -> None:
        session = self.session
        session.frozen = step < self.from_step or step >= self.freeze_step
        if not self.opened and step >= self.from_step:
            session.prefix = max(session.prefix, session.stream_end)
            self.opened = True
        if self.n_at_freeze is None and step >= self.freeze_step:
            self.n_at_freeze = session.stream_end

    def after_step(self) -> None:
        if self.forcer is not None and self.forcer.installed:
            self.forcer.unit_closed()
            if self.forcer.spent:
                self.forcer.remove()

    def close(self) -> None:
        if self.forcer is not None:
            self.forcer.remove()

    def spoken_words(self, decisions: list[dict], after_freeze: bool) -> list[dict]:
        """The text of every step the model spoke in, before the freeze (forced and generated words) or after it."""
        return [{"text": d["text"], "timestamp": [d["chunk"] * STEP_SEC, (d["chunk"] + 1) * STEP_SEC]}
                for d in decisions
                if (d["chunk"] >= self.freeze_step) == after_freeze and not d["listen"] and d["text"].strip()]
