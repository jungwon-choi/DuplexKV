"""JET: the judge document of each rolled-out turn to keep/discard verdicts (Sec. 4.4 Verdicts, Appendix JET).

Each request is one user message holding the document of `documents.render`. The endpoint is any
OpenAI-compatible chat server, and the key is read from the environment variable OPENAI_API_KEY.
A reply that cannot be parsed is requested again with the next seed.

    python -m duplexkv.jet.judge --rollouts <dir> --out <dir> --base-url http://localhost:8000/v1 --model <served name>
"""

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

from openai import AsyncOpenAI

from duplexkv.eval.judge import api_key
from duplexkv.jet.documents import render
from duplexkv.jet.labels import parse_verdicts

NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


def document_of(rollout: dict) -> str:
    """The judge document of one rollout record."""
    turns = [tuple(turn) for turn in rollout["turns"]]
    return render(turns, rollout["items"], rollout["reply_after"])


async def ask(client: AsyncOpenAI, document: str, n_items: int, model: str, seed: int,
              attempts: int, timeout: float) -> dict:
    """Verdicts {item: y} of one document and the reply they were parsed from, None where no attempt parsed."""
    reply = ""
    for attempt in range(attempts):
        response = await client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": document}],
            seed=seed + attempt, timeout=timeout, extra_body=NO_THINKING)
        reply = response.choices[0].message.content or ""
        verdicts = parse_verdicts(reply, n_items)
        if verdicts is not None:
            return {"verdicts": {str(i): y for i, y in sorted(verdicts.items())},
                    "reply": reply, "attempts": attempt + 1}
    return {"verdicts": None, "reply": reply, "attempts": attempts}


def answered(path: Path) -> bool:
    return path.exists() and json.loads(path.read_text())["verdicts"] is not None


async def run(rollouts: list[Path], out: Path, args: argparse.Namespace) -> int:
    """Judge every rollout without a verdict file. Returns the number of documents that stayed unparsed."""
    gate = asyncio.Semaphore(args.concurrency)
    failed = 0

    async def one(client: AsyncOpenAI, path: Path) -> None:
        nonlocal failed
        rollout = json.loads(path.read_text())
        document = document_of(rollout)
        async with gate:
            got = await ask(client, document, len(rollout["items"]), args.model, args.seed,
                            args.attempts, args.timeout)
        failed += got["verdicts"] is None
        (out / path.name).write_text(json.dumps({
            "name": path.stem, "model": args.model, "seed": args.seed,
            "document_sha256": hashlib.sha256(document.encode()).hexdigest(), **got}, indent=1))

    async with AsyncOpenAI(base_url=args.base_url, api_key=api_key()) as client:
        await asyncio.gather(*(one(client, p) for p in rollouts))
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollouts", type=Path, required=True, help="directory of the records `duplexkv.jet.rollout` writes")
    parser.add_argument("--out", type=Path, required=True, help="directory of the verdict files, one per record")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True, help="model name the endpoint serves")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=10, help="requests per document while the reply cannot be parsed")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per request")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mine = sorted(args.rollouts.glob("*.json"))[args.shard::args.num_shards]
    todo = [p for p in mine if not answered(args.out / p.name)]
    print(f"{len(mine)} documents in this shard, {len(mine) - len(todo)} answered, {len(todo)} to ask", flush=True)
    failed = asyncio.run(run(todo, args.out, args))
    if failed:
        sys.exit(f"{failed} documents stayed unparsed after {args.attempts} requests")


if __name__ == "__main__":
    main()
