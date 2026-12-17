"""Raon-SpeechChat training: the step module and the model loader (Sec. 4.2, Appendix implementation)."""

import fcntl
import tempfile
from pathlib import Path

import torch
from raon.models.raon import RaonDuplexModel  # noqa: F401  registers the model type with AutoModel
from raon.modules.voxtral_encoder import VoxtralRealtimeSdpaAttention
from torch import nn
from transformers import AutoModel

from duplexkv.backends.raon import layout_of, make_forward
from duplexkv.gate import EvictionGate
from duplexkv.train.common import DTYPE, Built, TrainStep, make_gate, set_trainable
from duplexkv.train.config import RunConfig
from duplexkv.train.data_raon import RaonWindows, SkipBroken, collate, load_processor, raon_jet_windows
from duplexkv.train_step import Layout

WRAP_CLS = "Qwen3DecoderLayer"
MAX_SEQ_LENGTH = 4096
# The collate also carries lengths of other streams. Only these reach the model's forward.
FORWARD_KEYS = ("input_ids", "attention_mask", "audio_input", "audio_input_lengths", "audio_output",
                "audio_output_lengths", "audio_output_segments", "speaker_encoder_audio",
                "speaker_encoder_audio_lengths", "use_speaker_embedding")
SPEAKER_LOAD_LOCK = Path(tempfile.gettempdir()) / "duplexkv_raon_speaker_backend.lock"


def apply_loss_weights(model: nn.Module, weights: dict[str, float]) -> None:
    """Set the per-token-type loss weights of `train.loss_weights` on the model."""
    for name, value in weights.items():
        if name == "acoustic":
            model.acoustic_loss_weights = [value] * model.num_code_groups
            continue
        attr = f"{name}_loss_weight"
        assert hasattr(model, attr), f"{attr} is not a loss weight of this model"
        setattr(model, attr, value)


def load_backbone(model_dir: str | Path, weights: dict[str, float], device: torch.device) -> nn.Module:
    """Raon-SpeechChat with its text model on eager attention, which the budget mask is added to."""
    model = AutoModel.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16, trust_remote_code=False)
    model._set_attention_implementation("eager")
    # The audio encoder's attention is local and takes no mask. Its eager kernel would hold a (B, H, S, S) score tensor.
    encoder = model.audio_encoder.encoder
    for layer in encoder.layers:
        layer.self_attn.__class__ = VoxtralRealtimeSdpaAttention
    encoder.config._attn_implementation = "sdpa"
    model = model.to(device).eval()
    # The speaker encoder loads its backend on first use with a collective. Every rank loads it here, one at a time per node.
    if model.speaker_encoder is not None:
        with open(SPEAKER_LOAD_LOCK, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            model.speaker_encoder._ensure_backend_device()
            fcntl.flock(lock, fcntl.LOCK_UN)
    apply_loss_weights(model, weights)
    model.output_losses_only = False
    return model


class RaonTrain(TrainStep):
    """The Raon-SpeechChat step module."""

    def __init__(self, backbone, gate: EvictionGate | None, cfg: RunConfig, use_jet: bool) -> None:
        super().__init__(backbone, gate, cfg, make_forward, use_jet)

    def prepare(self, batch: dict) -> dict:
        inputs = {}
        for key in FORWARD_KEYS:
            if key in batch and batch[key] is not None:
                v = batch[key]
                inputs[key] = v.to(DTYPE) if torch.is_tensor(v) and v.is_floating_point() else v
        inputs["labels"] = batch["labels"]
        return inputs

    def layout(self, batch: dict) -> Layout:
        return layout_of(batch["input_ids"], batch["attention_mask"])


def build(cfg: RunConfig, model_dir: str | Path, data_dir: str | Path, device: torch.device,
          jet_labels: str | Path | None = None) -> Built:
    processor = load_processor(model_dir)
    if jet_labels is None:
        dataset = SkipBroken(RaonWindows(data_dir, processor, MAX_SEQ_LENGTH, cfg.window_sec))
    else:
        dataset = SkipBroken(raon_jet_windows(jet_labels, data_dir, processor, MAX_SEQ_LENGTH))
    model = load_backbone(model_dir, cfg.loss_weights, device)
    print("MODEL", set_trainable(model, cfg.trainable), flush=True)
    gate = make_gate(cfg, model.text_model.config.hidden_size, device)
    module = RaonTrain(model, gate, cfg, use_jet=jet_labels is not None)
    return Built(module=module, dataset=dataset, collate=collate, gate=gate, wrap_cls=WRAP_CLS)
