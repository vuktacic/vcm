"""Totals for an evaluation run, built only from the files in its folder."""

import csv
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
# API prices in dollars per million tokens, December 2026. Models run locally have none.
PRICES = {"gpt-6.3-astra": {"input": 8, "cached": 0.4, "cache_write": 10, "output": 40}}
ERRORS = ("volume_error_percent", "surface_mean_mm", "surface_p95_mm", "surface_max_mm")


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


def cost(usage: dict, model: str) -> float | None:
    if model not in PRICES:
        return None
    cached = usage.get("cached_input_tokens", 0)
    written = usage.get("cache_write_input_tokens", 0)
    tokens = {
        "input": usage.get("input_tokens", 0) - cached - written,
        "cached": cached,
        "cache_write": written,
        "output": usage.get("output_tokens", 0),
    }
    return sum(PRICES[model][kind] * count for kind, count in tokens.items()) / 1e6


def middle(values: list[float], share: float = 0.5) -> float | None:
    """The value that this share of the list falls at or below."""
    return sorted(values)[math.ceil(share * len(values)) - 1] if values else None


def _rates(parts: int, counts: Counter) -> dict:
    return {"parts": parts, **{k: counts[k] for k in ("ran", "valid", "shape_correct", "correct")}}


def averages(groups: dict[str, dict], key: str) -> dict:
    """Micro: every part counts the same. Macro: every family counts the same."""
    total = sum(g["parts"] for g in groups.values())
    return {
        "micro": sum(g[key] for g in groups.values()) / total,
        "macro": sum(g[key] / g["parts"] for g in groups.values()) / len(groups),
    }


def part_row(part: dict, folder: Path) -> dict:
    """One part's results on one line, for the CSV file."""
    result, check = load(folder / "result.json"), load(folder / "check.json")
    row = {k: part[k] for k in ("id", "family", "bucket")} | {"verdict": verdict(result, check)}
    result, check = result or {}, check or {}
    usage = result.get("usage", {})
    return row | {
        "outcome": result.get("outcome"),
        "near_miss": check.get("near_miss_shape_correct"),
        "mirrored": check.get("mirrored"),
        "failed": " ".join(r["name"] for r in check.get("requirements", []) if not r["passed"]),
        "overlap": check.get("iou"),
        **{k: (check.get("error") or {}).get(k) for k in ERRORS},
        "seconds": result.get("seconds"),
        "model_seconds": result.get("model_seconds"),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "notes": len(result.get("unresolved", [])),
    }


def totals(run: Path) -> dict:
    """Every part counts in every rate, including those that failed or have no verdict."""
    record = json.loads((run / "run.json").read_text())
    parts = record["parts"]
    verdicts = Counter({name: 0 for name in VERDICTS})
    requirements = Counter({name: 0 for name in REQUIREMENTS})
    groups: dict[str, Counter] = {}
    families: dict[str, Counter] = {}
    latencies: list[float] = []
    errors: dict[str, dict[str, list[float]]] = {
        "correct_shape": {k: [] for k in ERRORS},
        "wrong_shape": {k: [] for k in ERRORS},
    }
    hole_counts = Counter(matched=0, missed=0, extra=0)
    notes = Counter(parts=0, shape_correct=0)
    ran = valid = near_miss = unfinished = 0
    checkers = set()
    overlaps, size_errors, seconds, usage = [], [], 0.0, Counter()
    for part in parts:
        folder = run / "parts" / part["id"]
        result, check = load(folder / "result.json"), load(folder / "check.json")
        this = verdict(result, check)
        shape = this in ("correct", "wrong_orientation")
        verdicts[this] += 1
        made = result is not None and result["outcome"] == "ok"
        # An invalid solid still came from a script that ran.
        runs = result is not None and result["outcome"] in ("ok", "invalid_solid")
        for table, name in ((groups, part["bucket"]), (families, part["family"])):
            table.setdefault(name, Counter()).update(
                parts=1, ran=runs, valid=made, shape_correct=shape, correct=this == "correct"
            )
        if result:
            ran += runs
            valid += made
            if "model_seconds" in result:
                latencies.append(result["model_seconds"])
            seconds += result["seconds"]
            usage.update(result["usage"])
            if result["unresolved"]:
                notes.update(parts=1, shape_correct=shape)
        # Without a finished check, even a failed conversion's missed holes are unknown.
        unfinished += check is None or check["status"] == "not_checked"
        if check:
            checkers.add(check.get("checker_sha256", check["checker_commit"]))
            hole_counts.update({k: check.get(f"holes_{k}", 0) for k in hole_counts})
        overlap = 0.0
        if check and check["status"] == "checked":
            overlap = check["iou"]
            near_miss += check["near_miss_shape_correct"]
            for name, value in (check.get("error") or {}).items():
                errors["correct_shape" if shape else "wrong_shape"][name].append(value)
            size_errors += check["size_error_mm"]
            requirements.update(r["name"] for r in check["requirements"] if r["passed"])
        if overlap is not None:
            overlaps.append(overlap)
    by_family = {name: _rates(c["parts"], c) for name, c in sorted(families.items())}
    model = record["settings"]["model"]
    return {
        "benchmark": record.get("benchmark") or "narrow",
        "model": model,
        "parts": len(parts),
        "ran": ran,
        "unfinished": unfinished,
        "checkers": sorted(checkers),
        "verdicts": dict(verdicts),
        "valid": valid,
        "shape_correct": verdicts["correct"] + verdicts["wrong_orientation"],
        "correct": verdicts["correct"],
        "near_miss": near_miss,
        "requirements": dict(requirements),
        "groups": {name: _rates(c["parts"], c) for name, c in groups.items()},
        "families": by_family,
        "averages": {k: averages(by_family, k) for k in ("valid", "shape_correct", "correct")},
        "errors": {
            which: {
                name: {"parts": len(v), "median": middle(v), "p90": middle(v, 0.9)}
                for name, v in table.items()
            }
            for which, table in errors.items()
        },
        "model_seconds": {
            "parts": len(latencies),
            "median": middle(latencies),
            "p90": middle(latencies, 0.9),
            "total": sum(latencies),
        },
        "holes": dict(hole_counts),
        "with_notes": dict(notes),
        "mean_overlap": sum(overlaps) / len(overlaps) if overlaps else 0,
        "mean_size_error_mm": sum(size_errors) / len(size_errors) if size_errors else None,
        "seconds": seconds,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "api_cost_usd": cost(usage, model),
    }


def save(run: Path) -> dict:
    """Write the totals and one line per part, so results can be compared without this code."""
    found = totals(run)
    (run / "scores.json").write_text(json.dumps(found, indent=2) + "\n")
    parts = json.loads((run / "run.json").read_text())["parts"]
    rows = [part_row(part, run / "parts" / part["id"]) for part in parts]
    with (run / "parts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return found


def rate(passed: int, total: int) -> str:
    low, high = interval(passed, total)
    return (
        f"{passed} of {total} ({100 * passed / total:.0f}%, "
        f"95% range {100 * low:.0f}–{100 * high:.0f}%)"
    )


def summarise(t: dict) -> str:
    lines = [
        f"{t['benchmark']} benchmark, {t['model']}",
        f"shape correct: {rate(t['shape_correct'], t['parts'])}; "
        f"average over families {100 * t['averages']['shape_correct']['macro']:.0f}%",
        f"shape and orientation correct: {rate(t['correct'], t['parts'])}",
        f"valid solids: {rate(t['valid'], t['parts'])}",
    ]
    if t["unfinished"]:
        lines.append(f"{t['unfinished']} parts are not fully checked, so this is not final")
    return "\n".join(lines)
