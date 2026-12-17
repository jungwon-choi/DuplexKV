"""MiniCPM-o 4.5 training: encoder rows, the step module and the model loader (Sec. 4.2, Appendix implementation)."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from duplexkv.backends.minicpm import layout_of, make_forward
from duplexkv.gate import EvictionGate
from duplexkv.train.common import DTYPE, Built, TrainStep, make_gate, set_trainable
from duplexkv.train.config import RunConfig
from duplexkv.train.data import (AUDIO_ROWS_PER_STEP, NO_TOKEN, PAD_ID, SR_IN, STEP_SEC, MiniCPMWindows,
                                 minicpm_jet_windows, pad_collate)
from duplexkv.train_step import Layout

WRAP_CLS = "Qwen3DecoderLayer"
REFERENCE_VOICE = Path("assets") / "HT_ref_audio.wav"


class DecoderTap:
    """Records the rows the streaming prefill hands to the language model and does not run it."""

    def __init__(self, decoder) -> None:
        self.decoder = decoder
        self.rows: list[torch.Tensor] = []
        self._original = decoder.feed

    def __enter__(self) -> "DecoderTap":
        def tap(embeds, return_logits: bool = False):
            self.rows.append(embeds if embeds.dim() > 1 else embeds.unsqueeze(0))
            return (None, None) if return_logits else None

        self.decoder.feed = tap
        return self

    def __exit__(self, *exc) -> None:
        self.decoder.feed = self._original

    def take(self) -> torch.Tensor:
        out = torch.cat(self.rows, dim=0)
        self.rows.clear()
        return out


class EncoderRows:
    """The rows the streaming audio encoder writes for one conversation, and the prompt prefix before them."""

    def __init__(self, model, ref_audio: np.ndarray, ref_path: str) -> None:
        self.model = model
        self.duplex = model.as_duplex()
        self.ref_audio, self.ref_path = ref_audio, ref_path
        self.prefix: torch.Tensor | None = None

    def prefix_len(self) -> int:
        """Rows of the system prompt and the reference voice."""
        if self.prefix is None:
            self(np.zeros(int(SR_IN * STEP_SEC), dtype=np.float32), 1)
        return int(self.prefix.shape[0])

    @torch.no_grad()
    def __call__(self, wave: np.ndarray, n_steps: int) -> torch.Tensor:
        """(n_steps * 10, H) rows of `wave`, which is n_steps whole steps of audio."""
        n = int(SR_IN * STEP_SEC)
        assert wave.shape[0] == n_steps * n, f"{wave.shape[0]} samples is not {n_steps} whole steps of {n}"
        self.model.audio_past_key_values = None
        with DecoderTap(self.duplex.decoder) as tap:
            self.duplex.prepare(prefix_system_prompt=None, ref_audio=self.ref_audio, prompt_wav_path=self.ref_path)
            prefix = tap.take()
            if self.prefix is None:
                self.prefix = prefix.detach()
            for k in range(n_steps):
                self.duplex.streaming_prefill(audio_waveform=wave[k * n: (k + 1) * n], frame_list=[],
                                              max_slice_nums=1, batch_vision_feed=False)
            fed = tap.take()
        # A step is its opener row, which the ids lay out, and then its encoder rows.
        per_step = AUDIO_ROWS_PER_STEP + 1
        assert fed.shape[0] == n_steps * per_step, f"{n_steps} prefills wrote {fed.shape[0]} rows, not {n_steps * per_step}"
        return fed.reshape(n_steps, per_step, -1)[:, 1:].reshape(-1, fed.shape[-1])


def scatter(ids: torch.Tensor, prefix: torch.Tensor, audio: torch.Tensor, embed_token) -> torch.Tensor:
    """(T, H) rows of one item: the prefix, the encoder rows at NO_TOKEN and the embedding of every other id."""
    n_prefix = int(prefix.shape[0])
    assert bool((ids[:n_prefix] == NO_TOKEN).all()) and int(ids[n_prefix]) >= 0, (
        f"the id stream does not start with the {n_prefix} prefix rows")
    is_audio = ids == NO_TOKEN
    is_audio[:n_prefix] = False
    assert int(is_audio.sum()) == audio.shape[0], (
        f"the ids hold {int(is_audio.sum())} encoder rows and the encoder wrote {audio.shape[0]}")
    out = torch.empty(ids.shape[0], prefix.shape[-1], dtype=prefix.dtype, device=prefix.device)
    out[:n_prefix] = prefix
    out[is_audio] = audio.to(out.dtype)
    rest = torch.zeros_like(is_audio)
    rest[n_prefix:] = ~is_audio[n_prefix:]
    out[rest] = embed_token(ids[rest]).to(out.dtype)
    return out


def scatter_batch(stream_ids: torch.Tensor, prefix: torch.Tensor, audio: list[torch.Tensor],
                  embed_token) -> torch.Tensor:
    """(B, T, H) from a right-padded batch of id streams and one encoder output per item. Padded rows stay zero."""
    b, t = stream_ids.shape
    assert len(audio) == b, f"{b} id streams and {len(audio)} encoder outputs"
    out = torch.zeros(b, t, prefix.shape[-1], dtype=prefix.dtype, device=prefix.device)
    for i in range(b):
        n = int((stream_ids[i] != PAD_ID).sum())
        out[i, :n] = scatter(stream_ids[i, :n], prefix, audio[i], embed_token)
    return out


class MiniCPMTrain(TrainStep):
    """The MiniCPM-o step module: the rows of the encoder and of the embedding table, scattered by the id stream."""

    def __init__(self, backbone, rows: EncoderRows, gate: EvictionGate | None, cfg: RunConfig, use_jet: bool) -> None:
        super().__init__(backbone, gate, cfg, make_forward, use_jet)
        self.rows = rows

    def prepare(self, batch: dict) -> dict:
        encoded = [self.rows(a.cpu().numpy(), u) for a, u in zip(batch["audio"], batch["units"])]
        embeds = scatter_batch(batch["stream_ids"], self.rows.prefix, encoded, self.backbone.llm.get_input_embeddings())
        return {"inputs_embeds": embeds.to(DTYPE), "attention_mask": batch["attention_mask"],
                "position_ids": batch["position_ids"], "labels": batch["labels"]}

    def layout(self, batch: dict) -> Layout:
        return layout_of(batch["stream_ids"], batch["attention_mask"])


def load_backbone(model_dir: str | Path, device: torch.device) -> nn.Module:
    """MiniCPM-o 4.5 on eager attention, which the budget mask is added to."""
    model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, attn_implementation="eager",
                                      torch_dtype=torch.bfloat16)
    model = model.to(device).eval()
    assert model.llm.config._attn_implementation == "eager", model.llm.config._attn_implementation
    return model


def build(cfg: RunConfig, model_dir: str | Path, data_dir: str | Path, device: torch.device,
          jet_labels: str | Path | None = None) -> Built:
    model = load_backbone(model_dir, device)
    print("MODEL", set_trainable(model, cfg.trainable), flush=True)
    ref_path = Path(model_dir) / REFERENCE_VOICE
    ref_audio, sr = sf.read(str(ref_path), dtype="float32")
    assert sr == SR_IN, f"the reference voice is {sr} Hz, not {SR_IN}"
    rows = EncoderRows(model, ref_audio, str(ref_path))
    prefix_len = rows.prefix_len()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if jet_labels is None:
        dataset = MiniCPMWindows(data_dir, tokenizer, prefix_len, cfg.window_sec)
    else:
        dataset = minicpm_jet_windows(jet_labels, data_dir, tokenizer, prefix_len)
    gate = make_gate(cfg, model.llm.config.hidden_size, device)
    module = MiniCPMTrain(model, rows, gate, cfg, use_jet=jet_labels is not None)
    return Built(module=module, dataset=dataset, collate=pad_collate, gate=gate, wrap_cls=WRAP_CLS)
