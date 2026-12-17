"""Evaluation window of a JET round on Raon-SpeechChat: full cache, then eviction at M, then a frozen cache (Sec. 4.4)."""

import contextlib
import json
from pathlib import Path

import torch

from raon.utils.special_tokens import AUDIO_INPUT_PLACEHOLDER, AUDIO_OUTPUT_PLACEHOLDER

from duplexkv.serving.pipeline import shadowed
from duplexkv.serving.raon_forcing import TeacherForcer, frame_of, plan_frames
from duplexkv.serving.raon_session import EvictionSession

FRAME_SEC = 0.08


class Window:
    """The round of a sample directory: window.json {open_sec, close_sec} and model_words.json.

    Before open_sec nothing is evicted and the cache at open_sec becomes the prefix. From open_sec the budget M
    applies while the agent speaks the recorded words, one text token per frame. From close_sec the cache is
    frozen and the model speaks for itself. Frame i decides with the window of the step that reads it.
    """

    def __init__(self, model, tokenizer, session: EvictionSession, sample_dir: Path) -> None:
        window = json.loads((sample_dir / "window.json").read_text())
        words = json.loads((sample_dir / "model_words.json").read_text())
        self.model, self.tokenizer, self.session = model, tokenizer, session
        self._stack = contextlib.ExitStack()
        self.open_frame = int(window["open_sec"] / FRAME_SEC)
        self.freeze_frame = int(window["close_sec"] / FRAME_SEC) + 1
        assert self.open_frame < self.freeze_frame, f"empty window from frame {self.open_frame} to {self.freeze_frame}"
        self.frame = 0
        self.folded = False
        self.n_tokens_at_freeze: int | None = None
        rate = 1.0 / FRAME_SEC
        until = frame_of(window["close_sec"], rate) + 1
        spoken = [{"word": w["text"], "start": w["timestamp"][0]} for w in words
                  if frame_of(w["timestamp"][0], rate) < until]
        self.forcer: TeacherForcer | None = None
        self.dropped = 0
        if spoken:
            plan, self.dropped = plan_frames(
                spoken, lambda text: tokenizer(" " + text, add_special_tokens=False)["input_ids"],
                sil_id=model.duplex_sil_token_id, pad_id=model.duplex_pad_token_id,
                epad_id=model.duplex_end_pad_token_id, frame_rate=rate, until_frame=until)
            self.forcer = TeacherForcer(model, plan)

    def __enter__(self) -> "Window":
        self._stack.enter_context(shadowed(self.model, "duplex_decoding_step", self._wrap))
        if self.forcer is not None:
            self._stack.enter_context(self.forcer)
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()

    def _wrap(self, original):
        def step(state, audio_input):
            session, i = self.session, self.frame
            session.frozen = i < self.open_frame or i >= self.freeze_frame
            if self.open_frame > 0 and i >= self.open_frame and not self.folded:
                session.prefix = max(session.prefix, session.cur_end)
                self.folded = True
            if i >= self.freeze_frame and self.n_tokens_at_freeze is None:
                self.n_tokens_at_freeze = session.cur_end
            self.frame += 1
            return original(state=state, audio_input=audio_input)
        return step

    def report(self) -> dict:
        return {"open_frame": self.open_frame, "freeze_frame": self.freeze_frame, "words_dropped": self.dropped,
                **({} if self.forcer is None else {"forced": self.forcer.report()})}

    def record(self, sequences: torch.Tensor, tokens: list[list[int]]) -> dict:
        """What the rollout reads per cache position, in write order, prefix included (T positions at the end of the run)."""
        session, model = self.session, self.model
        n = session.cur_end
        ids = sequences[0, :n].cpu().long()
        user = ids == AUDIO_INPUT_PLACEHOLDER.id
        step = user.long().cumsum(0) - 1
        controls = {model.duplex_end_pad_token_id, model.duplex_bc_token_id, model.duplex_sil_token_id}
        token_type = ["prefix"] * session.prompt_rows
        for token in ids[session.prompt_rows:].tolist():
            if token == AUDIO_INPUT_PLACEHOLDER.id:
                token_type.append("user_audio")
            elif token == AUDIO_OUTPUT_PLACEHOLDER.id:
                token_type.append("agent_audio")
            else:
                token_type.append("control" if token in controls else "agent_text")
        # A row of the agent carries what the model chose one step before the frame that feeds it.
        chosen = torch.where(user, step, step - 1).double()
        body = torch.arange(n) >= session.prompt_rows
        zeros = torch.zeros(n, dtype=torch.float64)
        return {"ids": ids, "token_type": token_type, "step": step,
                "time_sec": torch.where(body, chosen * FRAME_SEC, zeros),
                "slot_sec": torch.where(body, zeros + FRAME_SEC, zeros),
                "retained": session.retained.cpu(),
                "n_tokens_at_freeze": n if self.n_tokens_at_freeze is None else self.n_tokens_at_freeze,
                "model_words": self.words(tokens, 0, self.freeze_frame),
                "reply_words": self.words(tokens, self.freeze_frame, len(tokens))}

    def words(self, tokens: list[list[int]], first: int, stop: int) -> list[dict]:
        """The text the model chose at frames first to stop (forced or generated), grouped into words.

        A token that starts with a space, or that does not follow the previous text token directly, opens a word.
        Its timestamp spans the frames of its tokens in seconds.
        """
        controls = {self.model.duplex_end_pad_token_id, self.model.duplex_bc_token_id}
        words: list[dict] = []
        for frame in range(first, min(stop, len(tokens))):
            row = tokens[frame]
            if len(row) != 3 or row[1] in controls:
                continue
            opens = not words or words[-1]["last"] != frame - 1 or self.tokenizer.decode([row[1]]).startswith(" ")
            if opens:
                words.append({"ids": [], "first": frame})
            words[-1]["ids"].append(row[1])
            words[-1]["last"] = frame
        return [{"text": self.tokenizer.decode(w["ids"]),
                 "timestamp": [round(w["first"] * FRAME_SEC, 3), round((w["last"] + 1) * FRAME_SEC, 3)]} for w in words]
