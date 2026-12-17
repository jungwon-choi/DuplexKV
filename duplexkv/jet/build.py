"""JET: verdicts to per-token targets, one window per dialogue (Sec. 4.4 Verdicts, Appendix JET).

Every token of a judged word takes the verdict of the word, y_j = y_w(j), and the judged turns of a dialogue merge
into one window. The labels are written on the positions of the rollout's cache and moved onto the training item
of the window, which holds the same tokens in a layout of its own: the ids of each step are aligned and a label
follows its token. The labels file is the one `duplexkv.train.data` reads, a `torch.save` dict

    {"windows": [{"record": dict, "slot": int, "ids": long (T,), "y": float (T,), "labeled": bool (T,)}, ...],
     "backbone": str, "budget": int}

`record` is the conversation cut to the cache of the last judged turn, `slot` the channel the agent speaks
as, `ids` the id stream of its training item and `y` is 1 for keep and 0 for discard at the labeled positions.

    python -m duplexkv.jet.build --backbone minicpm --model-dir <dir> --data-dir <dir> \
        --rollouts <dir> --verdicts <dir> --out labels.pt
"""

import argparse
import difflib
import importlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer

from duplexkv.jet.labels import merge_turns, token_targets

RAON_MAX_ROWS = 4096
TEXT_WINDOW = 12


def turn_labels(rollout: dict, verdicts: dict[int, int]) -> list[dict]:
    """The labeled tokens of one judged turn: {pos, step, token_type, y}."""
    y, labeled = token_targets(rollout["items"], verdicts, rollout["length"])
    return [{"pos": t["pos"], "step": t["step"], "token_type": t["token_type"], "y": float(y[t["pos"]])}
            for t in rollout["judged"] if labeled[t["pos"]]]


def align(cache: dict, item_ids: list[int], item_step: list[int], text: set[int]) -> dict[int, int]:
    """Position of the cache -> position of the item for the rows both hold.

    The ids of a step of the cache are matched with those of the same step of the item. A text token without a match takes
    the nearest unused item row with its id within TEXT_WINDOW steps.
    """
    def by_step(step: list[int]) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = defaultdict(list)
        for j, s in enumerate(step):
            if s >= 0:
                groups[s].append(j)
        return groups

    ids, step = cache["ids"].tolist(), cache["step"].tolist()
    mapping = {}
    item_rows = by_step(item_step)
    for s, rows in by_step(step).items():
        matcher = difflib.SequenceMatcher(None, [ids[i] for i in rows], [item_ids[j] for j in item_rows.get(s, [])], autojunk=False)
        for a, b, size in matcher.get_matching_blocks():
            for i in range(size):
                mapping[rows[a + i]] = item_rows[s][b + i]
    taken = set(mapping.values())
    holding: dict[int, list[int]] = defaultdict(list)
    for j, token in enumerate(item_ids):
        holding[token].append(j)
    for pos in sorted(text - mapping.keys()):
        near = sorted((abs(item_step[j] - step[pos]), j) for j in holding[ids[pos]]
                      if j not in taken and item_step[j] >= 0 and abs(item_step[j] - step[pos]) <= TEXT_WINDOW)
        if near:
            mapping[pos] = near[0][1]
            taken.add(near[0][1])
    return mapping


class ItemBuilder:
    """The training item of a record, as `duplexkv.train` builds it for the backbone."""

    def __init__(self, backbone: str, model_dir: str, data_dir: str, prefix_len: int) -> None:
        self.backbone = backbone
        self.layout_of = importlib.import_module(f"duplexkv.backends.{backbone}").layout_of
        if backbone == "minicpm":
            data = importlib.import_module("duplexkv.train.data")
            self.builder = data.MiniCPMBuilder(data_dir, AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True), prefix_len)
        else:
            data = importlib.import_module("duplexkv.train.data_raon")
            self.builder = data.RaonBuilder(data_dir, data.load_processor(model_dir), RAON_MAX_ROWS)

    def item(self, record: dict, slot: int) -> tuple[list[int], list[int]]:
        """(ids, step) of the rows of the item."""
        if self.backbone == "minicpm":
            item = self.builder.item(record, slot)
            ids = item["stream_ids"]
        else:
            item = self.builder.item(record, slot)[0]
            ids = item["input_ids"]
        ids, mask = ids.reshape(1, -1), item["attention_mask"].reshape(1, -1)
        return ids[0].tolist(), self.layout_of(ids, mask).step_of[0].tolist()


def dialogue_window(rounds: list[dict], builder: ItemBuilder) -> tuple[dict, int, int]:
    """The window of a dialogue and the numbers of labeled tokens before and after the move onto the item."""
    merged = merge_turns([((r["first_step"], r["last_step"]), r["labels"]) for r in rounds])
    last = rounds[-1]
    item_ids, item_step = builder.item(last["window_record"], last["slot"])
    text = {t["pos"] for r in rounds for t in r["judged"] if t["token_type"] == "agent_text"}
    mapping = align(last["stream"], item_ids, item_step, text)
    y = torch.zeros(len(item_ids))
    labeled = torch.zeros(len(item_ids), dtype=torch.bool)
    moved = 0
    for label in merged:
        if label["pos"] in mapping:
            y[mapping[label["pos"]]] = label["y"]
            labeled[mapping[label["pos"]]] = True
            moved += 1
    window = {"record": last["window_record"], "slot": last["slot"], "ids": torch.tensor(item_ids), "y": y, "labeled": labeled}
    return window, len(merged), moved


def build(rollouts: Path, verdicts: Path, backbone: str, model_dir: str, data_dir: str) -> tuple[dict, int, int]:
    """The labels file of every dialogue under `rollouts` and the labeled tokens before and after the move onto the items."""
    by_dialogue: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(rollouts.glob("*.json")):
        rollout = json.loads(path.read_text())
        answer = json.loads((verdicts / path.name).read_text())
        rollout["labels"] = turn_labels(rollout, {int(i): y for i, y in answer["verdicts"].items()})
        rollout["stream"] = torch.load(rollouts / f"{path.stem}.stream.pt", weights_only=True)
        by_dialogue[rollout["dialogue"]].append(rollout)
    every = [r for rounds in by_dialogue.values() for r in rounds]
    assert {r["backbone"] for r in every} == {backbone}, f"the rollouts are of {sorted({r['backbone'] for r in every})}"
    budget = {r["budget"] for r in every}
    assert len(budget) == 1, f"rollouts at budgets {sorted(budget)}"
    assert len({r["prefix_len"] for r in every}) == 1, "the rollouts differ in the length of the prefix"
    builder = ItemBuilder(backbone, model_dir, data_dir, every[0]["prefix_len"])
    windows, before, after = [], 0, 0
    for rounds in by_dialogue.values():
        rounds.sort(key=lambda r: r["round"])
        window, n_before, n_after = dialogue_window(rounds, builder)
        windows.append(window)
        before, after = before + n_before, after + n_after
    return {"windows": windows, "backbone": backbone, "budget": budget.pop()}, before, after


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", choices=("minicpm", "raon"), required=True)
    parser.add_argument("--model-dir", required=True, help="the backbone directory, which holds the tokenizer or the processor")
    parser.add_argument("--data-dir", required=True, help="directory of records.jsonl and its audio")
    parser.add_argument("--rollouts", type=Path, required=True, help="records of `duplexkv.jet.rollout`")
    parser.add_argument("--verdicts", type=Path, required=True, help="verdict files of `duplexkv.jet.judge`")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    labels, before, after = build(args.rollouts, args.verdicts, args.backbone, args.model_dir, args.data_dir)
    torch.save(labels, args.out)
    keep = sum(float(w["y"][w["labeled"]].sum()) for w in labels["windows"])
    print(f"{len(labels['windows'])} windows, {after} of {before} labeled tokens found in the training items, {keep / after:.3f} keep")


if __name__ == "__main__":
    main()
