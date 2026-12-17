"""The MiniCPM-o text-to-speech stage in a second process (Appendix J).

The language model writes each speaking unit's tokens and the TTS block turns the unit's last hidden rows
into audio. Nothing the TTS block writes is read by the language model, so the serving process runs with
audio generation off and sends every speaking unit to a worker that owns the TTS state. The worker holds
its own copy of the model without the language model and the two towers. Messages, serving process to
worker: ("start", epoch, seed, prompt wav), ("unit", epoch, chunk, hidden rows, end of turn) and ("stop",).
Worker to serving process: ("ready",), ("unit", epoch, chunk, waveform) and ("error", traceback text).
"""

import gc
import queue
import time
import traceback

import numpy as np
import torch
import torch.multiprocessing as mp
from transformers import AutoModel

from duplexkv.serving.tts_graph import TtsGraphDecoder

MAX_NEW_TOKEN = 26


def tts_unit(duplex, hidden_rows: list, end_of_turn: bool, prompt_wav_path: str):
    """The TTS block of `streaming_generate` for one speaking unit: the waveform or None."""
    condition = duplex._convert_results_to_tts_input(hidden_rows)
    min_tokens = 0 if end_of_turn else MAX_NEW_TOKEN
    force_flush = False
    if duplex.tts_text_start_pos == 0:
        min_tokens = 0
        force_flush = True
    if duplex.tts_current_turn_start_time is None:
        duplex.tts_current_turn_start_time = time.time()
    new_tokens, cache = duplex.model.tts.generate_chunk(
        inputs_embeds=condition, temperature=duplex.tts_temperature,
        repetition_penalty=duplex.tts_repetition_penalty, eos_token=duplex.tts_eos_token,
        force_no_stop=False, max_new_token=MAX_NEW_TOKEN, min_new_tokens=min_tokens,
        past_key_values=duplex.tts_past_key_values, logits_processors=duplex.tts_logits_processors,
        text_start_pos=duplex.tts_text_start_pos)
    if end_of_turn:
        duplex.tts_text_start_pos = 0
        duplex.tts_past_key_values = None
        duplex.tts_current_turn_start_time = None
    else:
        duplex.tts_past_key_values = cache
        duplex.tts_text_start_pos += condition.shape[1] + new_tokens.shape[1]
    waveform = duplex._generate_waveform_from_tokens(new_tokens, prompt_wav_path, end_of_turn,
                                                     force_flush=force_flush)
    if end_of_turn:
        duplex._reset_token2wav_for_new_turn()
    return waveform


def raise_on_error(message: tuple) -> tuple:
    """The worker's message, or an exception carrying the traceback the worker reported."""
    if message[0] == "error":
        raise RuntimeError("the TTS worker failed:\n" + message[1])
    return message


def serve(model_dir: str, inbox, outbox) -> None:
    """Load the TTS half of the model and serve units until told to stop."""
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, attn_implementation="eager",
                                      torch_dtype=torch.bfloat16)
    duplex = model.eval().cuda().as_duplex()
    duplex.decoder = None
    for name in ("llm", "vpm", "apm"):
        setattr(model, name, None)
    gc.collect()
    torch.cuda.empty_cache()
    tts = duplex.model.tts
    graph = TtsGraphDecoder(tts, max_new_token=MAX_NEW_TOKEN, repetition_penalty=duplex.tts_repetition_penalty)
    graph.warm()
    tts.generate_chunk = graph.generate_chunk
    outbox.put(("ready",))
    prompt_wav_path = None
    while True:
        message = inbox.get()
        if message[0] == "stop":
            return
        if message[0] == "start":
            _, _, seed, prompt_wav_path = message
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            duplex._reset_streaming_state()
            duplex._init_token2wav_cache(prompt_wav_path)
            duplex._reset_token2wav_for_new_turn()
        else:
            _, epoch, chunk, hidden_rows, end_of_turn = message
            rows = [[token, hidden.to("cuda"), eot] for token, hidden, eot in hidden_rows]
            outbox.put(("unit", epoch, chunk, tts_unit(duplex, rows, end_of_turn, prompt_wav_path)))


def worker_main(model_dir: str, inbox, outbox) -> None:
    """Entry of the worker process. A failure is sent to the serving process before the process exits."""
    try:
        serve(model_dir, inbox, outbox)
    except Exception:
        outbox.put(("error", traceback.format_exc()))
        raise


class TtsClient:
    """The serving process's end: start the worker, send units, collect the waveforms."""

    POLL_SEC = 5.0

    def __init__(self, model_dir: str) -> None:
        context = mp.get_context("spawn")
        self.inbox, self.outbox = context.Queue(), context.Queue()
        self.process = context.Process(target=worker_main, args=(model_dir, self.inbox, self.outbox), daemon=True)
        self.process.start()
        self.waveforms: dict[int, np.ndarray | None] = {}
        self.sent = 0
        self.epoch = 0

    def _get(self) -> tuple:
        """The next message of the worker. A worker that has exited or reported an error raises."""
        while True:
            try:
                message = self.outbox.get(timeout=self.POLL_SEC)
            except queue.Empty:
                if not self.process.is_alive():
                    raise RuntimeError(f"the TTS worker exited with code {self.process.exitcode}") from None
                continue
            return raise_on_error(message)

    def wait_ready(self) -> None:
        """Block until the worker has loaded its model and captured its graphs."""
        message = self._get()
        if message[0] != "ready":
            raise RuntimeError(f"expected ready from the TTS worker, got {message[0]}")

    def _take(self, message: tuple) -> None:
        if message[0] == "unit" and message[1] == self.epoch:
            self.waveforms[message[2]] = message[3]

    def start_sample(self, seed: int, prompt_wav_path: str) -> None:
        self.epoch += 1
        self.waveforms.clear()
        self.sent = 0
        self.inbox.put(("start", self.epoch, seed, prompt_wav_path))

    def submit(self, chunk: int, hidden_rows: list, end_of_turn: bool) -> None:
        """hidden_rows is the unit's [token, hidden, end of turn] list as the language model produced it."""
        host_rows = [[token, hidden.detach().cpu(), eot] for token, hidden, eot in hidden_rows]
        self.inbox.put(("unit", self.epoch, chunk, host_rows, end_of_turn))
        self.sent += 1

    def poll(self) -> None:
        """Take every reply that has already arrived."""
        while True:
            try:
                message = self.outbox.get_nowait()
            except queue.Empty:
                return
            self._take(raise_on_error(message))

    def flush(self) -> dict[int, np.ndarray | None]:
        """Wait for every unit sent in this sample and return the waveform of each chunk."""
        while len(self.waveforms) < self.sent:
            self._take(self._get())
        return dict(self.waveforms)

    def stop(self) -> None:
        self.inbox.put(("stop",))
        self.process.join(timeout=60)
