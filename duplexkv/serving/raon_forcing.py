"""The recorded words of a round as the agent's text stream (Sec. 4.4 JET rollout, Appendix JET)."""

import contextlib
import math

import torch

from duplexkv.serving.pipeline import shadowed

TURN_GAP_SEC = 0.8


def frame_of(sec: float, frame_rate: float) -> int:
    """The frame a time falls in: the product of the time and the frame rate, floored."""
    return math.floor(sec * frame_rate)


def plan_frames(words: list[dict], encode, sil_id: int, pad_id: int, epad_id: int, frame_rate: float,
                until_frame: int) -> tuple[list[int], int]:
    """One token per frame over [0, until_frame) and the number of words dropped for lack of a frame.

    A word starts at the frame of its onset and takes one frame per text token, after one EPAD frame that opens
    speech. A gap shorter than TURN_GAP_SEC is held with PAD, a longer one returns to SIL. A claimed frame pushes
    the next word forward.
    """
    plan = [sil_id] * max(0, until_frame)
    dropped = 0
    cursor, speaking = 0, False
    for word in sorted(words, key=lambda w: w["start"]):
        ids = encode(word["word"])
        if not ids:
            continue
        own = frame_of(word["start"], frame_rate)
        at = max(own, cursor)
        if speaking and (at - cursor) * (1.0 / frame_rate) >= TURN_GAP_SEC:
            speaking = False
        if speaking:
            plan[cursor:at] = [pad_id] * (at - cursor)
        if at + 1 + len(ids) > len(plan):
            dropped += 1
            continue
        plan[at] = epad_id
        plan[at + 1:at + 1 + len(ids)] = ids
        cursor, speaking = at + 1 + len(ids), True
    return plan, dropped


class TeacherForcer:
    """Writes the planned token over the state machine's logit mask, one token per frame, until the plan ends.

    The mask forbids the tokens the phase does not allow and the argmax is read after it, so the planned token
    is written over the mask's result. A token the mask forbids is left to the model and counted as illegal.
    """

    def __init__(self, model, plan: list[int]) -> None:
        self.model, self.plan = model, plan
        self.frame = 0
        self.applied = self.illegal = 0
        self._pending: int | None = None
        self._mask_original = None
        self._stack = contextlib.ExitStack()

    def __enter__(self) -> "TeacherForcer":
        self._stack.enter_context(shadowed(self.model, "duplex_decoding_step", self._wrap_step))
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()

    def _wrap_step(self, original):
        def step(state, audio_input):
            if self._mask_original is None:
                self._stack.enter_context(shadowed(self.model._state_manager, "apply_logit_mask", self._wrap_mask))
            self._pending = self.plan[self.frame] if self.frame < len(self.plan) else None
            self.frame += 1
            return original(state=state, audio_input=audio_input)
        return step

    def _wrap_mask(self, original):
        self._mask_original = original
        return self._mask

    def _mask(self, user_logits, machine_state, vocab_size):
        masked = self._mask_original(user_logits, machine_state, vocab_size)
        token, self._pending = self._pending, None
        if token is None:
            return masked
        if token >= masked.shape[-1] or not bool(torch.isfinite(masked[..., token]).any()):
            self.illegal += 1
            return masked
        forced = torch.full_like(masked, float("-inf"))
        forced[..., token] = 0.0
        self.applied += 1
        return forced

    def report(self) -> dict:
        return {"frames": len(self.plan), "applied": self.applied, "illegal": self.illegal}
