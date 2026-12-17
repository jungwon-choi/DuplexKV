"""Raon-SpeechChat: session layout and the forward of the two passes (Sec. 2, Appendix implementation)."""

import torch

from duplexkv.mask import MaskInjector
from duplexkv.train_step import Layout

AUDIO_INPUT_PLACEHOLDER = 151676     # opens an 80 ms frame


def layout_of(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Layout:
    """One step and one decision per frame."""
    step_of = (input_ids == AUDIO_INPUT_PLACEHOLDER).long().cumsum(dim=1) - 1
    return Layout(step_of=step_of, valid=attention_mask.bool())


def make_forward(model, batch: dict):
    """model: released Raon-SpeechChat with its text model on eager attention."""
    injector = MaskInjector()
    injector.install(model.text_model.layers)

    def forward(mask: torch.Tensor | None) -> dict:
        injector.mask = mask
        out = model(**batch, use_cache=False)
        return {"loss": out.loss, "hidden": out.text_last_hidden_state}

    return forward, injector
