"""JET: judged tokens, word items and the judge document (Sec. 4.4, Algorithm 2, Appendix JET)."""

import torch

JUDGED_TYPES = ("user_audio", "agent_text")


def judged_tokens(retained: torch.Tensor, token_type: list[str], turn_start: int) -> list[int]:
    """J = {j in U_r : 0 < z_bar_j < 1}. retained is (L, H, T) when the reply is produced, U_r starts at turn_start."""
    z_bar = retained.float().mean(dim=(0, 1))
    split = (z_bar > 0) & (z_bar < 1)
    return [j for j in range(turn_start, retained.shape[-1])
            if bool(split[j]) and token_type[j] in JUDGED_TYPES]


def items_of(tokens: list[dict], words: list[dict], speaker: str) -> list[dict]:
    """Each token joins the time-aligned word it overlaps most, and one word is one item.
    A token that overlaps no word gets no item and no label."""
    held: dict[int, list[dict]] = {}
    for tok in tokens:
        t0, t1 = tok["time_sec"], tok["time_sec"] + tok["slot_sec"]
        best, best_overlap = -1, 0.0
        for i, w in enumerate(words):
            overlap = min(t1, w["timestamp"][1]) - max(t0, w["timestamp"][0])
            if overlap > best_overlap:
                best, best_overlap = i, overlap
        if best >= 0:
            held.setdefault(best, []).append(tok)
    items = []
    for i in sorted(held):
        w0, w1 = words[i]["timestamp"]
        items.append({"words": words[i]["text"].strip(), "speaker": speaker,
                      "start_sec": round(w0, 2), "end_sec": round(w1, 2),
                      "positions": sorted(t["pos"] for t in held[i])})
    return items


HEAD = ("You are an expert evaluator assessing dialogue memory retention for a "
        "real-time conversational AI.\n"
        "The model holds a strictly limited working memory. Several items from what "
        "the user said were on the boundary between being kept and being forgotten "
        "when the model produced its last reply.")

TASK = ("For each candidate item, decide what should have happened to it.\n"
        "  keep: losing this item would have damaged the last reply\n"
        "  discard: the last reply would have been just as good without it\n"
        "Judge each item on its own. There is no quota: mark as many keep or "
        "discard as the dialogue warrants. Every item must get one of the two.")


def render(turns: list[tuple[float, str, str]], items: list[dict], reply_after: float) -> str:
    """turns: (start_sec, "User"/"Model", text). Model speech from reply_after on is the last reply."""
    reply = [r for r in turns if r[1] == "Model" and r[0] >= reply_after]
    before: list[list] = []
    for t, who, text in (r for r in turns if r not in reply):
        if before and before[-1][1] == who:
            before[-1][2] += " " + text
        else:
            before.append([t, who, text])
    doc = [HEAD, "", "# Dialogue"]
    doc += [f"[{t:5.1f}s] {who}: {text}" for t, who, text in before]
    if reply:
        doc += ["", "# Last Reply", f"[{reply[0][0]:5.1f}s] Model: " + " ".join(r[2] for r in reply)]
    doc += ["", "# Candidate Items"]
    for i, it in enumerate(items, 1):
        span = f"{it['start_sec']:.1f}-{it['end_sec']:.1f}s"
        doc.append(f"[{i}] {span:>11} {it['speaker']}: {it['words']}")
    doc += ["", "# Task", TASK, "", "# Output Format",
            f"Return a valid JSON object. Every candidate ID from 1 to {len(items)} "
            "must appear exactly once, each with keep or discard.",
            '{"verdicts": {"1": "keep", "2": "discard"}}']
    return "\n".join(doc)
