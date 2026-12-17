"""Paced arrival, per-frame instants and an overlapped audio encoder for the Raon frame loop (Appendix J)."""

import contextlib
import gc
import queue
import threading
import time

import numpy as np
import torch

RESERVE_GIB = 8.0
QUEUE_DEPTH = 2


def _thaw() -> None:
    """Undo the collector state of a steady run."""
    gc.enable()
    gc.unfreeze()


@contextlib.contextmanager
def shadowed(obj, name: str, make):
    """Rebind obj.name to make(original) for the duration of the block."""
    own = name in obj.__dict__
    original = getattr(obj, name)
    setattr(obj, name, make(original))
    try:
        yield
    finally:
        if own:
            setattr(obj, name, original)
        else:
            delattr(obj, name)


class FramePipeline:
    """Frame f of the input is complete at t0 + (f + 1) * frame_sec, with t0 the first step's start.

    paced: a step waits for its frame to arrive. pipelined: the user-audio encoder runs in a worker thread on its
    own CUDA stream, up to QUEUE_DEPTH frames ahead. steady: the garbage collector is frozen and RESERVE_GIB of
    device memory is placed in the allocator's pool before the first frame.
    """

    def __init__(self, model, audio: torch.Tensor, samples_per_frame: int, frame_sec: float, *,
                 paced: bool, pipelined: bool, steady: bool) -> None:
        self.model, self.audio, self.spf = model, audio, samples_per_frame
        self.frame_sec, self.paced, self.pipelined, self.steady = frame_sec, paced, pipelined, steady
        self.n_frames = (audio.shape[-1] - samples_per_frame) // samples_per_frame + 1
        self.t0: float | None = None
        self.frame = -1
        self.in_step = False
        self.arrival = np.full(self.n_frames, np.nan)
        self.start = np.full(self.n_frames, np.nan)
        self.end = np.full(self.n_frames, np.nan)
        self.allocated = np.full(self.n_frames, np.nan)
        self.reserved = np.full(self.n_frames, np.nan)
        self._results: queue.Queue = queue.Queue(maxsize=QUEUE_DEPTH)
        self._stop = threading.Event()
        self._stream = torch.cuda.Stream()
        self._worker: threading.Thread | None = None
        self._worker_error: BaseException | None = None
        self._stack = contextlib.ExitStack()
        self._step_orig = None
        self._encode_orig = None

    def __enter__(self) -> "FramePipeline":
        try:
            self._stack.enter_context(shadowed(self.model, "duplex_decoding_step", self._wrap_step))
            self._stack.enter_context(shadowed(
                self.model, "_streaming_get_audio_input_embeds_voxtral", self._wrap_encode))
            if self.steady:
                self._stack.callback(_thaw)
                gc.collect()
                gc.freeze()
                gc.disable()
                block = torch.empty(int(RESERVE_GIB * 2 ** 30), dtype=torch.uint8, device=self.audio.device)
                del block
        except BaseException:
            self._stack.close()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._worker is not None:
            while self._worker.is_alive():
                while not self._results.empty():
                    self._results.get_nowait()
                self._worker.join(timeout=0.5)
        self._stack.close()

    def _wrap_step(self, original):
        self._step_orig = original
        return self._step

    def _wrap_encode(self, original):
        self._encode_orig = original
        return self._encode

    def _arrival_time(self, frame: int) -> float:
        return self.t0 + (frame + 1) * self.frame_sec

    def _sleep_until(self, t: float) -> None:
        delay = t - time.perf_counter()
        if delay > 0:
            time.sleep(delay)

    def _step(self, state, audio_input):
        self.frame += 1
        f = self.frame
        if self.t0 is None:
            self.t0 = time.perf_counter()
        self.arrival[f] = self._arrival_time(f)
        if self.paced:
            self._sleep_until(self.arrival[f])
        self.start[f] = time.perf_counter()
        self.in_step = True
        try:
            out = self._step_orig(state=state, audio_input=audio_input)
        finally:
            self.in_step = False
        self.end[f] = time.perf_counter()
        self.allocated[f] = torch.cuda.memory_allocated()
        self.reserved[f] = torch.cuda.memory_reserved()
        return out

    def _encode(self, audio, audio_lengths, streaming_state):
        if not self.in_step or not self.pipelined:
            return self._encode_orig(audio=audio, audio_lengths=audio_lengths,
                                     streaming_state=streaming_state)
        f = self.frame
        if self._worker is None:
            ready = torch.cuda.Event()
            ready.record()
            self._worker = threading.Thread(target=self._run_worker, args=(streaming_state, f, ready), daemon=True)
            self._worker.start()
        while True:
            try:
                frame, embeds, mask, state = self._results.get(timeout=1.0)
                break
            except queue.Empty:
                if self._worker_error is not None:
                    raise RuntimeError("the encoder worker failed") from self._worker_error
        assert frame == f, f"the encoder delivered frame {frame} to the loop at frame {f}"
        current = torch.cuda.current_stream()
        embeds.record_stream(current)
        mask.record_stream(current)
        return embeds, mask, state

    def _run_worker(self, state, first: int, ready: torch.cuda.Event) -> None:
        try:
            self._stream.wait_event(ready)
            with torch.inference_mode(), torch.cuda.stream(self._stream):
                for f in range(first, self.n_frames):
                    if self._stop.is_set():
                        return
                    if self.paced:
                        self._sleep_until(self._arrival_time(f))
                    frame = self.audio[:, f * self.spf:(f + 1) * self.spf]
                    padded, lengths = self.model._pad_audio_input(audio_input=frame)
                    embeds, mask, state = self._encode_orig(
                        audio=padded, audio_lengths=lengths, streaming_state=state)
                    self._stream.synchronize()
                    item = (f, embeds, mask, state)
                    while not self._stop.is_set():
                        try:
                            self._results.put(item, timeout=1.0)
                            break
                        except queue.Full:
                            continue
        except BaseException as error:
            self._worker_error = error

    def arrays(self) -> dict[str, np.ndarray]:
        """Per-frame instants in seconds from t0 (NaN for frames that did not run) and allocator bytes."""
        return {"arrival": self.arrival - self.t0, "start": self.start - self.t0,
                "end": self.end - self.t0, "allocated": self.allocated, "reserved": self.reserved}
