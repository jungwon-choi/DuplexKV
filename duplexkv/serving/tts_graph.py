"""CUDA-graphed autoregressive step of the MiniCPM-o text-to-speech language model (Appendix J)."""

import inspect

import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize as P
from transformers.cache_utils import Cache

WARMUP_STEPS = 3
PAST_WINDOW = 16
BUCKETS = (4096, 8192, 16384, 32768)


class PositionedCache(Cache):
    """Fixed per-layer buffers. update writes the step's rows at `index` and returns the first `width` rows."""

    def __init__(self, keys: list[torch.Tensor], values: list[torch.Tensor]) -> None:
        if "layers" not in inspect.signature(Cache.__init__).parameters:
            super().__init__()
        self.keys, self.values = keys, values
        self.index: torch.Tensor | None = None
        self.width = keys[0].shape[2]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self.keys[layer_idx].index_copy_(2, self.index, key_states)
        self.values[layer_idx].index_copy_(2, self.index, value_states)
        return self.keys[layer_idx][:, :, :self.width], self.values[layer_idx][:, :, :self.width]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.width


class TtsGraphDecoder:
    """Replaces `generate_chunk` of the TTS model: the condition runs eagerly, every later token is one graph replay.

    A unit attends over the first w rows of the buffers, w the smallest bucket that holds the turn up to the
    end of the unit, and an additive mask hides the rows not yet written. One graph per bucket holds the previous
    token's embedding, the layers, the head, the temperature, the repetition penalty over the last PAST_WINDOW
    tokens, the end-token mask, the draw, and the advance of the position and the step index. `pos` is the next row
    to write and its position id, `t` the step of the chunk being generated.
    """

    def __init__(self, tts, *, max_new_token: int, repetition_penalty: float,
                 buckets: tuple[int, ...] = BUCKETS) -> None:
        self.tts = tts
        self.max_new = max_new_token
        self.penalty = float(repetition_penalty)
        self.buckets = tuple(sorted(buckets))
        self.capacity = self.buckets[-1]
        cfg = tts.model.config
        self.device = next(tts.model.parameters()).device
        self.dtype = next(tts.model.parameters()).dtype
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        shape = (1, cfg.num_key_value_heads, self.capacity, head_dim)
        self.keys = [torch.zeros(shape, device=self.device, dtype=self.dtype) for _ in range(cfg.num_hidden_layers)]
        self.values = [torch.zeros(shape, device=self.device, dtype=self.dtype) for _ in range(cfg.num_hidden_layers)]
        self.cache = PositionedCache(self.keys, self.values)
        self.vocab = tts.num_audio_tokens
        if tts.num_vq != 1:
            raise ValueError("the graphed step draws one code per step")
        i64 = dict(device=self.device, dtype=torch.int64)
        self.pos = torch.zeros((), **i64)
        self.t = torch.zeros((), **i64)
        self.min_new = torch.zeros((), **i64)
        self.eos = torch.zeros((), **i64)
        self.tokens = torch.zeros(1, max_new_token, **i64)
        self.finish = torch.zeros((), device=self.device, dtype=torch.bool)
        self.temperature = torch.ones(1, 1, device=self.device, dtype=torch.float32)
        self.columns = torch.arange(self.capacity, device=self.device)
        self.window = torch.arange(PAST_WINDOW, device=self.device)
        self.next_row = 0
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def _mask(self, rows: torch.Tensor) -> torch.Tensor:
        """Additive mask (1, 1, q, width): the row at position p sees the columns up to p."""
        width = self.cache.width
        hidden = self.columns[None, :width] > rows[:, None]
        return torch.zeros(1, 1, rows.numel(), width, device=self.device, dtype=self.dtype).masked_fill(
            hidden[None, None], torch.finfo(self.dtype).min)

    def _forward(self, embeds: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        self.cache.index = rows
        out = self.tts.model(position_ids=rows[None, :], past_key_values=self.cache, inputs_embeds=embeds,
                             use_cache=True, output_attentions=False, attention_mask=self._mask(rows),
                             cache_position=rows)
        return out.last_hidden_state

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        with P.cached():
            logits = self.tts.head_code[0](hidden)
        return logits[:, -1].float() / self.temperature

    def _penalise(self, logits: torch.Tensor) -> torch.Tensor:
        """Repetition penalty over the tokens drawn so far, at most the last PAST_WINDOW."""
        index = self.t - 1 - self.window
        valid = index >= 0
        previous = self.tokens[0].index_select(0, index.clamp(min=0))
        freq = (F.one_hot(previous, self.vocab) * valid[:, None]).sum(0, keepdim=True)
        alpha = torch.pow(self.penalty, freq)
        return torch.where(logits < 0, logits * alpha, logits / alpha)

    def _draw(self, logits: torch.Tensor) -> None:
        """End-token mask, softmax and draw. The token and the end flag are written at step `t`."""
        eos = self.eos.view(1)
        logits = logits.index_copy(1, eos, torch.where(self.t < self.min_new, -torch.inf, logits[:, eos]))
        drawn = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        self.tokens.index_copy_(1, self.t.view(1), drawn.view(1, 1))
        self.finish.logical_or_((drawn == self.eos).any())

    def _step_body(self) -> None:
        previous = self.tokens.index_select(1, (self.t - 1).view(1))
        hidden = self._forward(self.tts.emb_code[0](previous), self.pos.view(1))
        self._draw(self._penalise(self._logits(hidden)))
        self.pos += 1
        self.t += 1

    def _capture(self, width: int) -> None:
        """Capture the step over the first `width` rows of the buffers."""
        self.cache.width = width
        saved = (self.pos.clone(), self.t.clone(), self.tokens.clone(), self.finish.clone(), self.min_new.clone())
        self.t.fill_(1)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(WARMUP_STEPS):
                self._step_body()
                self.t.fill_(1)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            self._step_body()
        self.graphs[width] = graph
        for buf, value in zip((self.pos, self.t, self.tokens, self.finish, self.min_new), saved):
            buf.copy_(value)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def generate_chunk(self, inputs_embeds, temperature, repetition_penalty, eos_token, force_no_stop=False,
                       max_new_token=500, min_new_tokens=0, past_key_values=None, logits_processors=None,
                       text_start_pos=None):
        """The inputs and outputs of the model's own `generate_chunk`. The handle returned as the cache is this decoder."""
        if max_new_token != self.max_new or float(repetition_penalty) != self.penalty:
            raise ValueError("max_new_token and repetition_penalty are fixed per decoder")
        if past_key_values is None:
            self.next_row = 0
        if text_start_pos != self.next_row:
            raise ValueError(f"the unit starts at row {text_start_pos}, the cache holds {self.next_row}")
        condition = inputs_embeds.shape[1]
        needed = self.next_row + condition + self.max_new
        if needed > self.capacity:
            raise ValueError(f"the turn needs {needed} rows, the cache holds {self.capacity}")
        width = next(b for b in self.buckets if b >= needed)
        self.cache.width = width
        self.temperature.copy_(temperature.reshape(1, 1))
        self.eos.copy_(eos_token.reshape(()))
        self.min_new.fill_(self.max_new + 1 if force_no_stop else min_new_tokens)
        self.tokens.zero_()
        self.finish.zero_()
        self.pos.fill_(self.next_row)
        self.t.zero_()
        rows = torch.arange(self.next_row, self.next_row + condition, device=self.device)
        hidden = self._forward(inputs_embeds, rows)
        self._draw(self._logits(hidden))
        self.pos.fill_(self.next_row + condition)
        self.t.fill_(1)
        if bool(self.finish):
            return self.tokens[:, :0, None].clone(), self._advance(condition, 0)
        if width not in self.graphs:
            self._capture(width)
        steps = 0
        for t in range(1, self.max_new):
            self.graphs[width].replay()
            steps = t
            if bool(self.finish):
                break
        return self.tokens[:, :steps, None].clone(), self._advance(condition, steps)

    @torch.inference_mode()
    def warm(self) -> None:
        """Capture the graph of every bucket with throwaway units, so that no served unit pays for a capture."""
        hidden_size = self.tts.config.hidden_size
        for bucket in self.buckets:
            self.next_row = bucket - 8 - self.max_new
            self.generate_chunk(torch.randn(1, 8, hidden_size, device=self.device, dtype=self.dtype),
                                torch.ones(1, device=self.device), self.penalty,
                                torch.tensor([self.vocab - 1], device=self.device), force_no_stop=True,
                                max_new_token=self.max_new, min_new_tokens=0, past_key_values=self.cache,
                                text_start_pos=self.next_row)
        self.next_row = 0

    def _advance(self, condition: int, tokens: int):
        self.next_row += condition + tokens
        return self
