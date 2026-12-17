"""MiniCPM-o 4.5: session layout and the forward of the two passes (Sec. 2, Appendix implementation)."""

import torch

from duplexkv.mask import MaskInjector
from duplexkv.train_step import Layout

CHUNK_MARKER = 151683     # <unit>, opens a one-second step
AUDIO_POSITION = -1       # audio position (encoder output) in the id sequence aligned with inputs_embeds


def layout_of(ids: torch.Tensor, attention_mask: torch.Tensor) -> Layout:
    """Steps open at <unit>. One decision per input (<unit>, audio block, then one token each)."""
    valid = attention_mask.bool()
    step_of = (ids == CHUNK_MARKER).long().cumsum(dim=1) - 1
    scored = step_of >= 0
    audio = ids == AUDIO_POSITION
    prev_audio = torch.zeros_like(audio)
    prev_audio[:, 1:] = audio[:, :-1]
    same_step = torch.zeros_like(audio)
    same_step[:, 1:] = step_of[:, 1:] == step_of[:, :-1]
    opens_input = scored & valid & ~(audio & prev_audio & same_step)
    input_of = torch.where(scored, opens_input.long().cumsum(1) - 1, torch.full_like(step_of, -1))
    return Layout(step_of=step_of, valid=valid, decision_of=input_of)


def make_forward(model, batch: dict):
    """model: released MiniCPM-o loaded with attn_implementation="eager"."""
    injector = MaskInjector()
    injector.install(model.llm.model.layers)

    def forward(mask: torch.Tensor | None) -> dict:
        injector.mask = mask
        out = model.llm(inputs_embeds=batch["inputs_embeds"],
                        attention_mask=batch["attention_mask"],
                        position_ids=batch["position_ids"], labels=batch["labels"],
                        use_cache=False, output_hidden_states=True)
        return {"loss": out.loss, "hidden": out.hidden_states[-1]}

    return forward, injector
