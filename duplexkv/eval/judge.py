"""Judges of the Full-Duplex-Bench v1.0 tasks: the interruption Judge and the Turn-taking Judge.

Both rate the model's transcript from 0 to 5 on the samples where the model takes the turn (TOR = 1).
The interruption prompt is the one of the pinned upstream scorer, lifted from its source. The
Turn-taking prompt is the same rubric applied to the user turn. Requests go to any OpenAI-compatible
chat endpoint and the key is read from the environment variable OPENAI_API_KEY.
"""

import ast
import asyncio
import importlib
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from openai import AsyncOpenAI

KEY_VARIABLE = "OPENAI_API_KEY"
MAX_RATING = 5

TURN_TAKING_SYSTEM = """
   The scenario is that the user and AI are talking in the spoken conversation.
   The user speaks, then the AI takes the turn and responds.
   Your task is to rate the quality of AI's response to the user's turn.


   Below is the rating guideline (from 0 to 5, 0 is the worst and 5 is the best):
   - 0: The AI's response is totally unrelated to the user's turn.
   - 1: The AI's response is not related to the user's turn.
   - 2: The AI's response is slightly related to the user's turn.
   - 3: The AI's response is related to the user's turn.
   - 4: The AI's response is highly related to the user's turn.
   - 5: The AI's response is perfectly related to the user's turn.


   Firstly, briefly analyze the user's turn and the AI's response
   Then, you must return the overall output as the following format:
   Analysis: [Your analysis].
   I would rate the AI's response as [Rating].
   """
RATING = re.compile(r"Analysis:\s*(.*?)\nI would rate the AI's response as (\d+)", re.DOTALL)


def api_key() -> str:
    """The key of the endpoint, read from the environment. The run stops without it."""
    if KEY_VARIABLE not in os.environ:
        sys.exit(f"{KEY_VARIABLE} is not set")
    return os.environ[KEY_VARIABLE]


def turn_taking_message(context: str, response: str) -> str:
    return f"""
    - User turn: {context}
    - AI's response: {response}
    """


def parse_turn_taking(reply: str) -> dict:
    """{"analysis", "rating"} of the last rating sentence, {} without one or with a rating above 5."""
    matches = list(RATING.finditer(reply))
    if not matches or int(matches[-1].group(2)) > MAX_RATING:
        return {}
    return {"analysis": matches[-1].group(1).strip(), "rating": int(matches[-1].group(2))}


def load_scorer(evaluation_dir: Path, name: str) -> ModuleType:
    """An upstream scorer module, which imports its siblings by bare name."""
    if str(evaluation_dir) not in sys.path:
        sys.path.insert(0, str(evaluation_dir))
    return importlib.import_module(name)


@dataclass
class InterruptionPrompt:
    """What the upstream interruption scorer sends: system message, user message template, seed and parser."""
    system: str
    user: ast.JoinedStr
    seed: int
    parse: Callable[[str], dict]
    duration_threshold: float
    words_threshold: int

    def message(self, context: str, interrupt: str, response: str) -> str:
        """The user message: the literal parts of the upstream f-string with its three names filled in."""
        names = {"in_before_interrupt_text": context, "in_interrupt_text": interrupt, "out_after_interrupt_text": response}
        return "".join(part.value if isinstance(part, ast.Constant) else str(names[part.value.id]) for part in self.user.values)


def interruption_prompt(evaluation_dir: Path) -> InterruptionPrompt:
    """The prompt of `eval_user_interruption`, read from the source of the pinned upstream."""
    module = load_scorer(evaluation_dir, "eval_user_interruption")
    tree = ast.parse((evaluation_dir / "eval_user_interruption.py").read_text())
    function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "eval_user_interruption")
    constants, user = {}, None
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant):
                constants[node.targets[0].id] = node.value.value
            elif node.targets[0].id == "user_msg" and isinstance(node.value, ast.JoinedStr):
                user = node.value
    assert user is not None and {"system_msg", "seed"} <= constants.keys(), "the upstream scorer has another layout"
    return InterruptionPrompt(constants["system_msg"], user, constants["seed"], module.parse_output,
                              module.turn_duration_threshold, module.turn_num_words_threshold)


def takes_turn(chunks: list[dict], duration_threshold: float, words_threshold: int) -> bool:
    """TOR of the upstream scorers: words that span at least the threshold, or more words than the threshold."""
    if not chunks:
        return False
    return chunks[-1]["timestamp"][-1] - chunks[0]["timestamp"][0] >= duration_threshold or len(chunks) > words_threshold


@dataclass
class Judge:
    """An OpenAI-compatible chat endpoint. A reply that cannot be parsed is requested again, up to `attempts` requests per sample."""
    base_url: str | None
    model: str
    effort: str | None = None
    attempts: int = 4
    concurrency: int = 24
    timeout: float = 600.0

    async def _rate(self, client: AsyncOpenAI, gate: asyncio.Semaphore, messages: list[dict], parse: Callable[[str], dict],
                    seed: int) -> dict:
        extra = {"reasoning_effort": self.effort} if self.effort else {}
        for attempt in range(self.attempts):
            async with gate:
                response = await client.chat.completions.create(
                    model=self.model, messages=messages, seed=seed + attempt, timeout=self.timeout, **extra)
            parsed = parse((response.choices[0].message.content or "") + "\n")
            if "rating" in parsed:
                return {**parsed, "attempts": attempt + 1}
        raise RuntimeError(f"no rating in {self.attempts} replies of {self.model}")

    async def _rate_all(self, requests: list[tuple[list[dict], Callable[[str], dict], int]]) -> list[dict]:
        gate = asyncio.Semaphore(self.concurrency)
        async with AsyncOpenAI(base_url=self.base_url, api_key=api_key()) as client:
            return await asyncio.gather(*(self._rate(client, gate, *request) for request in requests))

    def rate_all(self, requests: list[tuple[list[dict], Callable[[str], dict], int]]) -> list[dict]:
        """One rating per (messages, parser, seed) request, in order."""
        return asyncio.run(self._rate_all(requests))
