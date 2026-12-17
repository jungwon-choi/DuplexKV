"""Serving of Raon-SpeechChat with DuplexKV eviction on the thinker cache (Sec. 4.3, Appendix J)."""

import contextlib
import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel, DynamicCache

from raon import duplex_generate as dg
from raon.models.raon import RaonDuplexModel  # noqa: F401  registers raon_duplex with AutoModel
from raon.modules.concurrent_audio_decoder import ConcurrentAudioDecoder
from raon.modules.voxtral_wrapper import VoxtralStreamingState
from raon.utils.duplex_prompt_catalog import build_system_prompt
from raon.utils.processor import RaonProcessor

from duplexkv.gate import EvictionGate
from duplexkv.serving.config import ServeConfig
from duplexkv.serving.pipeline import FramePipeline, shadowed
from duplexkv.serving.raon_realtime import GraphedThinker
from duplexkv.serving.raon_session import EvictionSession
from duplexkv.serving.raon_window import Window

DEVICE = "cuda"
DTYPE = torch.bfloat16
DECODER_READY_SEC = 180.0
_START_ORIGINAL = ConcurrentAudioDecoder.start


@dataclass
class Config(ServeConfig):
    """Serving settings of Raon-SpeechChat.

    backbone_state is the backbone file of the training entry, a flat dict {name: tensor} of the trained language-model
    tensors under the names of the model's state dict. Its tensors are applied over the weights of model_dir.
    compile_audio compiles the audio modules. Compiled outputs depend on the node and are not bit reproducible, so
    False gives outputs that reproduce bit for bit.
    With realtime the thinker is served from a graph once the cache is full, verify_steps of its first steps
    are also run eagerly and compared. paced, pipelined and steady shape the frame loop of the cost runs.
    """

    backbone_state: str | None = None
    compile_audio: bool = True
    verify_steps: int = 0
    paced: bool = False
    pipelined: bool = False
    steady: bool = False


RaonServeConfig = Config


def _start_with_cpu_tokenizer(self, timeout: float = 5.0) -> None:
    """The audio decoder worker is spawned, so its tokenizer is pickled. A CUDA tokenizer would be rebuilt
    through CUDA IPC, which some containers forbid, so the worker gets a CPU copy and moves it itself."""
    inner = self.model.get_model()
    on_device = inner.audio_tokenizer
    inner.audio_tokenizer = copy.deepcopy(on_device).cpu()
    try:
        _START_ORIGINAL(self, timeout=max(timeout, DECODER_READY_SEC))
    finally:
        inner.audio_tokenizer = on_device


def _return_encoder_cache(model) -> None:
    """A compiled encoder takes its sliding-window caches from a pool, and a stream hands them back on free."""
    free = model.free_duplex_decoding_state

    def free_and_return(state) -> None:
        encoder_cache = state.audio_input_encoder_cache
        free(state)
        if isinstance(encoder_cache, VoxtralStreamingState):
            encoder_cache.reset()

    model.free_duplex_decoding_state = free_and_return


def _growable_cache(batch_size: int = 1, max_sequence_length: int | None = None, prev_cache=None) -> DynamicCache:
    """A cache whose width can shrink, in place of the fixed span the backbone allocates."""
    if prev_cache is not None:
        prev_cache.reset()
        return prev_cache
    return DynamicCache()


def _load_gate(path: str, hidden_size: int) -> EvictionGate:
    gate = EvictionGate(hidden_size)
    gate.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return gate.float().eval().requires_grad_(False)


def _apply_backbone_state(model, path: str) -> None:
    """Apply the backbone file of the training entry over the model's weights. Tensors the file leaves out stay."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    _, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"{path} holds keys the model does not have: {unexpected[:5]}")


def load(cfg: Config) -> "Server":
    if cfg.reserve and not cfg.realtime:
        raise ValueError("a reserve is kept out of the ranking by the fixed-width step of the realtime mode only")
    if cfg.window and (cfg.full_kv or cfg.realtime):
        raise ValueError("a window runs the eager session and evicts, so it excludes full_kv and realtime")
    if cfg.full_kv and cfg.realtime:
        raise ValueError("full_kv serves the vendor path and has no fixed-width step")
    if cfg.verify_steps and not cfg.realtime:
        raise ValueError("verify_steps compares graph replays and needs realtime")
    if cfg.gate_path is None and not cfg.full_kv and cfg.weights[0] != 0:
        raise ValueError("gate_path is required unless full_kv is set or the gate has weight 0")
    ConcurrentAudioDecoder.start = _start_with_cpu_tokenizer
    model = AutoModel.from_pretrained(cfg.model_dir, torch_dtype=DTYPE, trust_remote_code=False)
    assert model.config.sequence_mode == "uta", "every step is a frame that opens with the user-audio token"
    model._set_attention_implementation("eager")
    model = model.to(DEVICE).eval()
    if cfg.backbone_state is not None:
        _apply_backbone_state(model, cfg.backbone_state)
    model.init_past_key_values = _growable_cache
    _return_encoder_cache(model)
    if cfg.compile_audio:
        model.compile_audio_modules(duplex=False)
    gate = None if cfg.gate_path is None else _load_gate(cfg.gate_path, model.text_model.config.hidden_size)
    return Server(cfg, model, RaonProcessor.from_pretrained(cfg.model_dir), gate)


class Server:
    def __init__(self, cfg: Config, model, processor: RaonProcessor, gate: EvictionGate | None) -> None:
        self.cfg, self.model, self.processor, self.gate = cfg, model, processor, gate
        self.sampling_rate = processor.sampling_rate
        self.samples_per_frame = int(self.sampling_rate / processor.frame_rate)
        self.system_prompt = build_system_prompt(persona=None, context=None, name=None, deterministic=True)

    def run_sample(self, sample_dir: Path, out_dir: Path) -> dict:
        """Serve one task sample: output.wav is written and the stream's cache summary is returned."""
        sample_dir, out_dir = Path(sample_dir), Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = self.cfg
        audio = dg.load_audio(str(sample_dir / "input.wav"), self.sampling_rate, DEVICE, DTYPE)
        n_in = audio.shape[-1]
        n_frames = (n_in - self.samples_per_frame) // self.samples_per_frame + 1
        session = None if cfg.full_kv else EvictionSession(
            self.model.text_model, self.gate, cfg.budget, cfg.weights, trace=cfg.trace_dir is not None and not cfg.window)
        realtime = GraphedThinker(session, self.model, cfg.verify_steps, cfg.reserve) if cfg.realtime else None
        window = Window(self.model, self.processor.tokenizer, session, sample_dir) if cfg.window else None
        pipeline = None
        if cfg.paced or cfg.pipelined or cfg.steady or cfg.realtime:
            pipeline = FramePipeline(self.model, audio, self.samples_per_frame, 1.0 / self.processor.frame_rate,
                                     paced=cfg.paced, pipelined=cfg.pipelined, steady=cfg.steady)
        tokens: list[list[int]] = []
        last: list[torch.Tensor] = []
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        if session is not None:
            session.attach()
        try:
            with contextlib.ExitStack() as stack:
                for scope in (pipeline, realtime, window):
                    if scope is not None:
                        stack.enter_context(scope)
                if cfg.trace_dir is not None:
                    stack.enter_context(shadowed(self.model, "duplex_decoding_step",
                                                 lambda step: self._with_token_log(step, tokens, last)))
                dg.run_duplex_inference(
                    model=self.model, processor=self.processor, audio_input=audio, output_dir=out_dir,
                    system_prompt=self.system_prompt, speaker_embeds=None, device=DEVICE, dtype=DTYPE,
                    speak_first=False, do_sample=False)
        finally:
            if session is not None:
                session.detach()
        self._write_output(sample_dir, out_dir, n_in)
        if cfg.trace_dir is not None:
            Path(cfg.trace_dir).mkdir(parents=True, exist_ok=True)
            trace = {"steps": {"positions": [] if session is None else session.snapshots, "tokens": tokens}}
            if window is not None:
                trace["jet"] = window.record(last[0], tokens)
            torch.save(trace, Path(cfg.trace_dir) / f"{sample_dir.name}.trace.pt")
        summary = {"sample": sample_dir.name, "input_sec": n_in / self.sampling_rate, "frames": n_frames}
        if session is not None:
            summary.update(session.summary())
        if pipeline is not None:
            summary["frame_clock"] = {k: v.tolist() for k, v in pipeline.arrays().items()}
        if realtime is not None:
            summary.update(realtime.report())
        if window is not None:
            summary.update(window.report())
        return summary

    @staticmethod
    def _write_output(sample_dir: Path, out_dir: Path, n_in: int) -> None:
        """output.wav is the assistant stream padded to the input length, beside the sample's own json files."""
        assistant, rate = sf.read(out_dir / "assistant.wav", dtype="float32")
        if len(assistant) < n_in:
            assistant = np.pad(assistant, (0, n_in - len(assistant)))
        sf.write(out_dir / "output.wav", assistant[:n_in], rate)
        for meta in sample_dir.glob("*.json"):
            if meta.name != "output.json":
                (out_dir / meta.name).write_bytes(meta.read_bytes())

    @staticmethod
    def _with_token_log(step, tokens: list[list[int]], last: list[torch.Tensor]):
        """The step with the tokens it appended recorded, and the stream as it stands after it."""
        def logged(state, audio_input):
            new_state, decoded = step(state=state, audio_input=audio_input)
            tokens.append(new_state.sequences[0, state.sequences.shape[1]:].tolist())
            last[:] = [new_state.sequences]
            return new_state, decoded
        return logged
