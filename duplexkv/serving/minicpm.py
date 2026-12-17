"""MiniCPM-o 4.5 serving with DuplexKV eviction: one Full-Duplex-Bench sample per call (Sec. 4.3)."""

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoModel

from duplexkv.gate import EvictionGate
from duplexkv.inference import RankAggregatedEviction
from duplexkv.serving.config import ServeConfig
from duplexkv.serving.minicpm_realtime import RealtimeThinker
from duplexkv.serving.minicpm_session import EvictionSession
from duplexkv.serving.minicpm_tts import TtsClient
from duplexkv.serving.minicpm_window import RowTags, Window, jet_record

RATE_IN, RATE_OUT = 16_000, 24_000
SYSTEM_PROMPT = "Streaming Omni Conversation."
MAX_TOKENS_PER_CHUNK = 20


@dataclass
class Config(ServeConfig):
    """MiniCPM-o serving settings.

    backbone_state: flat state dict of the fine-tuned language model tensors, named as in the model's state dict.
    realtime: serve the thinker from a graph once the cache is full and the speech from a second process.
    verify_steps: number of first graphed steps that are also run eagerly and compared.
    gate_in_graph: score each step's rows inside the graph instead of after it.
    window: serve a rollout sample (window.json and model_words.json beside input.wav) and write its jet record instead of audio.
    """

    weights: tuple[float, float, float] = (0.2, 1.0, 1.0)
    backbone_state: str | None = None
    verify_steps: int = 0
    gate_in_graph: bool = True


def read_pcm(path: Path, channel: int | None, resample: bool) -> np.ndarray:
    """Mono 16 kHz waveform. channel None averages the channels (voice prompt)."""
    pcm, rate = sf.read(str(path), dtype="float32", always_2d=True)
    pcm = pcm.mean(axis=1) if channel is None else pcm[:, channel]
    if rate != RATE_IN:
        if not resample:
            raise ValueError(f"{path}: expected {RATE_IN} Hz, got {rate}")
        g = gcd(RATE_IN, rate)
        pcm = resample_poly(pcm, RATE_IN // g, rate // g).astype(np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def split_chunks(pcm: np.ndarray) -> list[np.ndarray]:
    """One second of audio per chunk, the last one zero-padded."""
    chunks = []
    for first in range(0, len(pcm), RATE_IN):
        chunk = pcm[first:first + RATE_IN]
        chunks.append(np.pad(chunk, (0, RATE_IN - len(chunk))))
    return chunks


def to_numpy(wav) -> np.ndarray:
    """A waveform as a flat float32 array."""
    wav = wav.detach().cpu().float().numpy() if torch.is_tensor(wav) else wav
    return np.asarray(wav, dtype=np.float32).reshape(-1)


def assemble(speech: list[tuple[int, np.ndarray]], n_out: int) -> np.ndarray:
    """The model's speech on the input clock: a chunk's waveform ends where the chunk ends."""
    out = np.zeros(n_out, dtype=np.float32)
    for chunk, wav in speech:
        start = (chunk + 1) * RATE_OUT
        if start < n_out:
            end = min(start + len(wav), n_out)
            out[start:end] = wav[:end - start]
    return out


class Server:
    """A loaded MiniCPM-o with the DuplexKV gate. run_sample serves one sample directory."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        if cfg.realtime and cfg.full_kv:
            raise ValueError("the realtime path serves the DuplexKV step, not the unevicted cache")
        if cfg.window and (cfg.realtime or cfg.full_kv):
            raise ValueError("a window sample is served by the eager session")
        if cfg.reserve and not cfg.realtime:
            raise ValueError("reserve is served by the realtime graph")
        self.tts = TtsClient(cfg.model_dir) if cfg.realtime else None
        model = AutoModel.from_pretrained(cfg.model_dir, trust_remote_code=True,
                                          attn_implementation="eager", torch_dtype=torch.bfloat16)
        if cfg.backbone_state is not None:
            state = torch.load(cfg.backbone_state, map_location="cpu", weights_only=True, mmap=True)
            _, unexpected = model.load_state_dict(state, strict=False)
            if unexpected:
                raise ValueError(f"{cfg.backbone_state} holds keys the model does not have: {unexpected[:5]}")
        self.model = model.eval().cuda()
        self.duplex = self.model.as_duplex()
        self.ref_path = str(Path(cfg.model_dir) / "assets" / "HT_ref_audio.wav")
        self.ref_audio = read_pcm(Path(self.ref_path), channel=None, resample=False)
        self.gate = None
        if not cfg.full_kv:
            if cfg.gate_path is None:
                raise ValueError("DuplexKV serving needs gate_path, or full_kv for the unevicted path")
            self.gate = EvictionGate(self.model.llm.config.hidden_size)
            self.gate.load_state_dict(torch.load(cfg.gate_path, map_location="cpu", weights_only=True))
            self.gate.eval().requires_grad_(False)
        if self.tts is not None:
            self.tts.wait_ready()

    def run_sample(self, sample_dir: Path, out_dir: Path) -> dict:
        cfg, duplex = self.cfg, self.duplex
        pcm = read_pcm(sample_dir / "input.wav", channel=0, resample=True)
        chunks = split_chunks(pcm)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        np.random.seed(cfg.seed)
        self.model.audio_past_key_values = None
        duplex.generate_audio = not (cfg.realtime or cfg.window)
        duplex.prepare(prefix_system_prompt=SYSTEM_PROMPT, ref_audio=self.ref_audio,
                       prompt_wav_path=self.ref_path)
        session = realtime = window = None
        speech, decisions = [], []
        try:
            if not cfg.full_kv:
                session = self._attach()
            if cfg.realtime:
                realtime = self._install_realtime(session)
            if cfg.window:
                window = self._open_window(session, sample_dir)
            for index, chunk in enumerate(chunks):
                if window is not None:
                    window.before_step(index)
                duplex.streaming_prefill(audio_waveform=chunk, frame_list=[], max_slice_nums=1,
                                         batch_vision_feed=False)
                result = duplex.streaming_generate(prompt_wav_path=self.ref_path,
                                                   max_new_speak_tokens_per_chunk=MAX_TOKENS_PER_CHUNK,
                                                   decode_mode="greedy")
                listen = bool(result["is_listen"])
                if realtime is not None:
                    if not listen:
                        self.tts.submit(index, duplex.total_hidden[-1], bool(result["end_of_turn"]))
                    self.tts.poll()
                elif result["audio_waveform"] is not None and not listen:
                    speech.append((index, to_numpy(result["audio_waveform"])))
                decisions.append({"chunk": index, "listen": listen, "text": result["text"],
                                  "n_tokens": int(result["n_tokens"])})
                if window is not None:
                    window.after_step()
        finally:
            if window is not None:
                window.close()
            if session is not None and session.tags is not None:
                session.tags.remove()
            if realtime is not None:
                realtime.uninstall()
            if session is not None:
                session.detach()
        if realtime is not None:
            speech = [(index, to_numpy(wav)) for index, wav in sorted(self.tts.flush().items()) if wav is not None]
        out_dir.mkdir(parents=True, exist_ok=True)
        if window is None:
            sf.write(out_dir / "output.wav", assemble(speech, int(round(len(pcm) / RATE_IN * RATE_OUT))), RATE_OUT)
        for meta in sample_dir.glob("*.json"):
            if meta.name != "output.json":
                (out_dir / meta.name).write_bytes(meta.read_bytes())
        if cfg.trace_dir is not None:
            self._write_trace(Path(cfg.trace_dir), sample_dir.name, session, window, decisions)
        summary = {"chunks": len(chunks), "decisions": decisions}
        if session is None:
            return summary
        return {**session.summary(), **summary, **({} if realtime is None else realtime.report())}

    def close(self) -> None:
        if self.tts is not None:
            self.tts.stop()

    def _attach(self) -> EvictionSession:
        cfg, llm = self.cfg, self.model.llm
        rule = RankAggregatedEviction(len(llm.model.layers), llm.config.num_key_value_heads,
                                      cfg.budget, cfg.weights)
        session = EvictionSession(llm, self.duplex.decoder, self.gate, rule,
                                  record_positions=cfg.trace_dir is not None, reserve=cfg.reserve)
        session.attach()
        return session

    def _install_realtime(self, session: EvictionSession) -> RealtimeThinker:
        cfg = self.cfg
        realtime = RealtimeThinker(session, cfg.verify_steps, cfg.gate_in_graph)
        session.realtime = realtime
        realtime.install()
        self.tts.start_sample(cfg.seed, self.ref_path)
        return realtime

    def _open_window(self, session: EvictionSession, sample_dir: Path) -> Window:
        duplex = self.duplex
        specials = {"unit": duplex.unit_token_id, "unit_end": duplex.tokenizer.convert_tokens_to_ids("</unit>"),
                    "chunk_eos": duplex.chunk_eos_token_id, "listen": duplex.listen_token_id,
                    "speak": duplex.speak_token_id, "tts_bos": duplex.tts_bos_token_id}
        session.tags = RowTags(duplex.decoder, specials, session.prefix)
        session.tags.install()
        return Window(duplex, session, sample_dir, MAX_TOKENS_PER_CHUNK)

    def _write_trace(self, trace_dir: Path, name: str, session: EvictionSession | None, window: Window | None,
                     decisions: list[dict]) -> None:
        """Save the steps record (step extents, slot positions of every layer and KV head, token ids) and, for a window sample, the jet record."""
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace = {"steps": {"step_ends": None if session is None else session.step_ends,
                           "positions": None if session is None else session.position_trace,
                           "token_ids": list(self.duplex.total_ids)}}
        if window is not None:
            if window.n_at_freeze is None:
                raise ValueError(f"{name}: the sample ends before the step {window.freeze_step} that freezes the cache")
            trace["jet"] = jet_record(session.tags, session.retained, window.n_at_freeze,
                                      window.spoken_words(decisions, False), window.spoken_words(decisions, True))
        torch.save(trace, trace_dir / f"{name}.trace.pt")


def load(cfg: Config) -> Server:
    return Server(cfg)
