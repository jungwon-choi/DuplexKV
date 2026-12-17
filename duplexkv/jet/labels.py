"""JET: judge verdicts to per-token targets y_j = y_w(j) (Sec. 4.4 Verdicts, Appendix JET)."""

import json

import torch


def _objects(text: str) -> list[str]:
    out, depth, start, in_str, esc = [], 0, -1, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                out.append(text[start: i + 1])
    return out


def parse_verdicts(reply: str, n_items: int) -> dict[int, int] | None:
    """{item: y} with y = 1 keep, 0 discard, from the last "verdicts" object, or None if any item is missing."""
    for obj in reversed(_objects(reply)):
        try:
            verdicts = json.loads(obj).get("verdicts")
        except (json.JSONDecodeError, AttributeError):
            continue
        if not isinstance(verdicts, dict):
            continue
        out = {int(k): int(v == "keep") for k, v in verdicts.items()
               if str(k).isdigit() and v in ("keep", "discard")}
        return out if set(out) == set(range(1, n_items + 1)) else None
    return None


def token_targets(items: list[dict], verdicts: dict[int, int],
                  length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(y, labeled), each (length,)."""
    y = torch.zeros(length)
    labeled = torch.zeros(length, dtype=torch.bool)
    for i, item in enumerate(items, 1):
        for pos in item["positions"]:
            y[pos] = float(verdicts[i])
            labeled[pos] = True
    return y, labeled


LATER_TURN_OWNS = ("agent_text",)


def merge_turns(turns: list[tuple[tuple[int, int], list[dict]]]) -> list[dict]:
    """One record from a dialogue's judged turns, in order.

    turns: ((first_step, last_step) covered by the turn's rollout, labels {pos, step, token_type, y}).
    Where windows overlap, agent text is taken from the later turn and user audio from the earlier.
    """
    merged: dict[int, dict] = {}
    for (lo, hi), labels in turns:
        for pos in [p for p, v in merged.items()
                    if lo <= v["step"] <= hi and v["token_type"] in LATER_TURN_OWNS]:
            del merged[pos]
        for v in labels:
            if v["pos"] not in merged or v["token_type"] in LATER_TURN_OWNS:
                merged[v["pos"]] = v
    return [merged[p] for p in sorted(merged)]
