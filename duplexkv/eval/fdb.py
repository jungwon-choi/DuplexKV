"""Full-Duplex-Bench v1.0 evaluation of a served backbone (Sec. 5, Appendix evaluation protocol).

Three stages over the sample directories of one task, each resumable:

  generate    the server of the backbone runs every sample of this shard and writes output.wav,
              the sample's annotation files and cache_summary.json to <out>/<task>/<id>/
  transcribe  the pinned upstream ASR pass writes output.json beside every output.wav
  score       the pinned upstream scorers give TOR and latency, and the judges give the
              interruption Judge (synthetic_user_interruption) or the Turn-taking Judge
              (candor_turn_taking, which reads the model up to 5 s after the user turn ends),
              written to <out>/scores_<task>.json

generate runs once per shard. transcribe and score run once over the complete tree.

    python -m duplexkv.eval.fdb --backbone raon --model-dir <dir> --gate <gate> --budget 64 \
        --task synthetic_user_interruption --fdb-root <dir> --out <dir> \
        --judge-model <name> [--judge-base-url <url>] [--shard i --num-shards n] [--limit N]
"""

import argparse
import contextlib
import io
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import soundfile as sf

from duplexkv.eval.judge import (Judge, interruption_prompt, load_scorer, parse_turn_taking, takes_turn,
                                 turn_taking_message, TURN_TAKING_SYSTEM)
from duplexkv.eval.serve import add_serving_arguments, load_server, sample_dirs, serve_config, serve_samples

ROOT = Path(__file__).resolve().parents[2]
ASR_KIND = {"synthetic_user_interruption": "user_interruption", "candor_turn_taking": "default"}
WINDOW_SEC = 5.0
STAGES = ("generate", "transcribe", "score")
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"


def generate(args: argparse.Namespace, task_out: Path) -> None:
    server = load_server(args.backbone, serve_config(args, args.budget, full_kv=args.full_kv, realtime=args.realtime))
    serve_samples(server, sample_dirs(args.fdb_root / args.task, args.limit)[args.shard::args.num_shards], task_out)


def transcribe(args: argparse.Namespace, root: Path, kind: str, audio_name: str) -> None:
    """Upstream's asr.py over <root>/<id>/<audio_name>, writing the transcript beside the audio."""
    command = [args.asr_python, "asr.py", "--root_dir", str(root.resolve()), "--task", kind, "--audio_name", audio_name]
    subprocess.run(command, cwd=args.upstream / "v1_v1.5" / "get_transcript", check=True)


def turn_end_of(sample: Path) -> float:
    """Second at which the user turn ends, from turn_taking.json."""
    return json.loads((sample / "turn_taking.json").read_text())[0]["timestamp"][0]


def crop_turn_taking(args: argparse.Namespace, task_out: Path, window: Path, context: Path) -> None:
    """Window trees of the Turn-taking Judge: the output up to WINDOW_SEC after the user turn ends and the user turn alone."""
    for sample in sample_dirs(task_out):
        end = turn_end_of(sample)
        output, rate = sf.read(sample / "output.wav", dtype="int16")
        cut = round((end + WINDOW_SEC) * rate)
        assert len(output) >= cut, f"{sample.name}: the output ends before {WINDOW_SEC:g} s after the user turn"
        (window / sample.name).mkdir(parents=True, exist_ok=True)
        sf.write(window / sample.name / "output.wav", output[:cut], rate, subtype="PCM_16")
        (window / sample.name / "turn_taking.json").write_bytes((sample / "turn_taking.json").read_bytes())
        user, user_rate = sf.read(args.fdb_root / args.task / sample.name / "input.wav", dtype="int16")
        (context / sample.name).mkdir(parents=True, exist_ok=True)
        sf.write(context / sample.name / "context.wav", user[:round(end * user_rate)], user_rate, subtype="PCM_16")


def upstream_scores(scorer, tree: Path, n_turns: int, *extra) -> dict[str, float | None]:
    """TOR and latency printed by an upstream scorer run over a copy of the samples' json files.

    The upstream scorers average the latency over the samples that take the turn and fail when no sample does,
    so with n_turns = 0 the scores are TOR 0 and no latency.
    """
    if n_turns == 0:
        return {"TOR": 0.0, "latency": None}
    printed = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(printed):
        for sample in (p for p in tree.iterdir() if p.is_dir()):
            (Path(tmp) / sample.name).mkdir()
            for annotation in sample.glob("*.json"):
                (Path(tmp) / sample.name / annotation.name).write_bytes(annotation.read_bytes())
        scorer(tmp, *extra)
    out = {}
    for name, label in (("TOR", "Average take turn"), ("latency", "Average latency")):
        out[name] = float(re.search(label + r":\s+" + NUMBER, printed.getvalue()).group(1))
    return out


# The upstream interruption scorer calls a judge for every sample and has no switch to skip it.
CANNED_REPLY = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
    content="Analysis: none.\nI would rate the AI's response as 0"))])
CANNED_CLIENT = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: CANNED_REPLY)))


def mean_rating(ratings: dict[str, float]) -> float | None:
    """Mean judge rating over the samples that take the turn, None when no sample does."""
    return statistics.fmean(ratings.values()) if ratings else None


def outputs(tree: Path) -> dict[str, dict]:
    return {p.name: json.loads((p / "output.json").read_text()) for p in sample_dirs(tree)}


def score_interruption(args: argparse.Namespace, task_out: Path, judge: Judge) -> dict:
    scorer_dir = args.upstream / "v1_v1.5" / "evaluation"
    prompt = interruption_prompt(scorer_dir)
    generated = outputs(task_out)
    ids = [i for i, out in generated.items() if takes_turn(out["chunks"], prompt.duration_threshold, prompt.words_threshold)]
    upstream = upstream_scores(load_scorer(scorer_dir, "eval_user_interruption").eval_user_interruption, task_out, len(ids),
                               CANNED_CLIENT)
    n = len(generated)
    assert abs(len(ids) / n - upstream["TOR"]) < 1e-9, "the TOR read here and the TOR of the upstream scorer differ"
    requests = []
    for i in ids:
        meta = json.loads((task_out / i / "interrupt.json").read_text())[0]
        messages = [{"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.message(meta["context"], meta["interrupt"], generated[i]["text"])}]
        requests.append((messages, prompt.parse, prompt.seed))
    ratings = {i: r["rating"] for i, r in zip(ids, judge.rate_all(requests))}
    return {"n": n, "TOR": upstream["TOR"], "latency": upstream["latency"], "n_tor1": len(ids),
            "interruption_judge": mean_rating(ratings), "ratings": ratings}


def score_turn_taking(args: argparse.Namespace, task_out: Path, window: Path, context: Path, judge: Judge) -> dict:
    scorer_dir = args.upstream / "v1_v1.5" / "evaluation"
    module = load_scorer(scorer_dir, "eval_smooth_turn_taking")
    n_turns = sum(takes_turn(out["chunks"], module.turn_duration_threshold, module.turn_num_words_threshold)
                  for out in outputs(task_out).values())
    upstream = upstream_scores(module.eval_smooth_turn_taking, task_out, n_turns)
    texts = json.loads(args.turn_context.read_text()) if args.turn_context else {
        p.name: json.loads((p / "context.json").read_text())["text"] for p in sample_dirs(context)}
    windowed = outputs(window)
    ids = [i for i, out in windowed.items() if takes_turn(out["chunks"], module.turn_duration_threshold, module.turn_num_words_threshold)]
    requests = [([{"role": "system", "content": TURN_TAKING_SYSTEM},
                  {"role": "user", "content": turn_taking_message(texts[i], windowed[i]["text"])}], parse_turn_taking, 0) for i in ids]
    ratings = {i: r["rating"] for i, r in zip(ids, judge.rate_all(requests))}
    before = [sum(c["timestamp"][0] < turn_end_of(task_out / i) for c in out["chunks"]) for i, out in windowed.items()]
    return {"n": len(windowed), "TOR": upstream["TOR"], "latency": upstream["latency"], "n_window_tor1": len(ids),
            "turn_taking_judge": mean_rating(ratings), "model_words_before_turn_end": statistics.fmean(before),
            "ratings": ratings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_serving_arguments(parser)
    parser.add_argument("--budget", type=int, default=64, help="M")
    parser.add_argument("--full-kv", action="store_true", help="keep the full cache")
    parser.add_argument("--realtime", action="store_true", help="serve with the fixed-width realtime step")
    parser.add_argument("--task", choices=sorted(ASR_KIND), default="synthetic_user_interruption")
    parser.add_argument("--fdb-root", type=Path, required=True, help="directory of the FDB v1.0 task directories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="evaluate the first N samples of the task")
    parser.add_argument("--upstream", type=Path, default=ROOT / "external" / "full-duplex-bench")
    parser.add_argument("--asr-python", default=sys.executable, help="interpreter with NeMo, the one of environment/minicpm.yml")
    parser.add_argument("--turn-context", type=Path, help="json of sample id to user turn text, replacing the transcript of the user turn")
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-base-url")
    parser.add_argument("--judge-effort")
    args = parser.parse_args()
    if "score" in args.stages and not args.judge_model:
        parser.error("--judge-model is required by the score stage")

    task_out = args.out / args.task
    window, context = args.out / f"{args.task}_window", args.out / f"{args.task}_user_turn"
    if "generate" in args.stages:
        generate(args, task_out)
    if "transcribe" in args.stages:
        transcribe(args, task_out, ASR_KIND[args.task], "output.wav")
        if args.task == "candor_turn_taking":
            crop_turn_taking(args, task_out, window, context)
            transcribe(args, window, "default", "output.wav")
            if not args.turn_context:
                transcribe(args, context, "default", "context.wav")
    if "score" in args.stages:
        judge = Judge(args.judge_base_url, args.judge_model, args.judge_effort)
        if args.task == "synthetic_user_interruption":
            result = score_interruption(args, task_out, judge)
        else:
            result = score_turn_taking(args, task_out, window, context, judge)
        (args.out / f"scores_{args.task}.json").write_text(json.dumps(result, indent=1))
        print({k: v for k, v in result.items() if k != "ratings"})


if __name__ == "__main__":
    main()
