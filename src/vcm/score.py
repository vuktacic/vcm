"""Totals for an evaluation run, built only from the files in its folder."""

import json
import math
from collections import Counter
from pathlib import Path

VERDICTS = (
    "no_solid",
    "not_checked",
    "wrong_shape",
    "wrong_orientation",
    "pending",
    "correct",
)
REQUIREMENTS = ("size", "holes", "no_extra_holes", "surfaces", "nothing_left_over")
# gpt-6.3-astra API prices in dollars per million tokens, December 2026.
PRICES = {"input": 8, "cached": 0.4, "cache_write": 10, "output": 40}


def interval(passed: int, total: int) -> tuple[float, float]:
    """The 95% Wilson interval for a pass rate."""
    z = 1.96
    rate, spread = passed / total, z * z / total
    centre = rate + spread / 2
    margin = z * math.sqrt(rate * (1 - rate) / total + spread / (4 * total))
    low, high = (centre - margin) / (1 + spread), (centre + margin) / (1 + spread)
    return max(0.0, low), min(1.0, high)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def verdict(result: dict | None, check: dict | None) -> str:
    if result is None:
        return "pending"
    if result["outcome"] != "ok":
        return "no_solid"
    if check is None or check["status"] != "checked":
        return "not_checked"
    if not check["shape_correct"]:
        return "wrong_shape"
    return "correct" if check["orientation_correct"] else "wrong_orientation"


def cost(usage: dict) -> float:
    cached = usage.get("cached_input_tokens", 0)
    written = usage.get("cache_write_input_tokens", 0)
    tokens = {
        "input": usage.get("input_tokens", 0) - cached - written,
        "cached": cached,
        "cache_write": written,
        "output": usage.get("output_tokens", 0),
    }
    return sum(PRICES[kind] * count for kind, count in tokens.items()) / 1e6


def totals(run: Path) -> dict:
    """Every part counts in every rate, including those that failed or have no verdict."""
    parts = json.loads((run / "run.json").read_text())["parts"]
    verdicts = Counter({name: 0 for name in VERDICTS})
    requirements = Counter({name: 0 for name in REQUIREMENTS})
    groups: dict[str, Counter] = {}
    hole_counts = Counter(matched=0, missed=0, extra=0)
    notes = Counter(parts=0, shape_correct=0)
    valid = near_miss = unfinished = 0
    checkers = set()
    overlaps, size_errors, seconds, usage = [], [], 0.0, Counter()
    for part in parts:
        folder = run / "parts" / part["id"]
        result, check = load(folder / "result.json"), load(folder / "check.json")
        this = verdict(result, check)
        shape = this in ("correct", "wrong_orientation")
        verdicts[this] += 1
        group = groups.setdefault(part["bucket"], Counter(parts=0, shape_correct=0, correct=0))
        group.update(parts=1, shape_correct=shape, correct=this == "correct")
        if result:
            valid += result["outcome"] == "ok"
            seconds += result["seconds"]
            usage.update(result["usage"])
            if result["unresolved"]:
                notes.update(parts=1, shape_correct=shape)
        # Without a finished check, even a failed conversion's missed holes are unknown.
        unfinished += check is None or check["status"] == "not_checked"
        if check:
            checkers.add(check["checker_commit"])
            hole_counts.update({k: check.get(f"holes_{k}", 0) for k in hole_counts})
        overlap = 0.0
        if check and check["status"] == "checked":
            overlap = check["iou"]
            near_miss += check["near_miss_shape_correct"]
            size_errors += check["size_error_mm"]
            requirements.update(r["name"] for r in check["requirements"] if r["passed"])
        if overlap is not None:
            overlaps.append(overlap)
    return {
        "parts": len(parts),
        "unfinished": unfinished,
        "checkers": sorted(checkers),
        "verdicts": dict(verdicts),
        "valid": valid,
        "shape_correct": verdicts["correct"] + verdicts["wrong_orientation"],
        "correct": verdicts["correct"],
        "near_miss": near_miss,
        "requirements": dict(requirements),
        "groups": {name: dict(counts) for name, counts in groups.items()},
        "holes": dict(hole_counts),
        "with_notes": dict(notes),
        "mean_overlap": sum(overlaps) / len(overlaps) if overlaps else 0,
        "mean_size_error_mm": sum(size_errors) / len(size_errors) if size_errors else None,
        "seconds": seconds,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "api_cost_usd": cost(usage),
    }


def rate(passed: int, total: int) -> str:
    low, high = interval(passed, total)
    return (
        f"{passed} of {total} ({100 * passed / total:.0f}%, "
        f"95% range {100 * low:.0f}–{100 * high:.0f}%)"
    )


def summarise(t: dict) -> str:
    lines = [
        f"shape correct: {rate(t['shape_correct'], t['parts'])}",
        f"shape and orientation correct: {rate(t['correct'], t['parts'])}",
        f"valid solids: {rate(t['valid'], t['parts'])}",
    ]
    if t["unfinished"]:
        lines.append(f"{t['unfinished']} parts are not fully checked, so this is not final")
    return "\n".join(lines)
