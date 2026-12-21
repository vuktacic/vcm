"""Side-by-side comparison of evaluation runs on the same frozen benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from vcm import score
from vcm.convert import InputError


def _latest_part_mtime(run: Path) -> float:
    parts_dir = run / "parts"
    if not parts_dir.is_dir():
        return 0.0
    latest = 0.0
    for name in ("result.json", "check.json"):
        for path in parts_dir.glob(f"*/{name}"):
            latest = max(latest, path.stat().st_mtime)
    return latest


def _is_fresh(cache: Path, latest_part_mtime: float) -> bool:
    return cache.is_file() and cache.stat().st_mtime >= latest_part_mtime


def _prompt_fingerprint(run: Path, record: dict) -> str | None:
    prompt_file = run / "prompt.md"
    if prompt_file.is_file():
        return hashlib.sha256(prompt_file.read_bytes()).hexdigest()
    return record.get("settings", {}).get("prompt_sha256")


def _schema_fingerprint(run: Path, record: dict) -> str | None:
    schema_file = run / "response.schema.json"
    if schema_file.is_file():
        return hashlib.sha256(schema_file.read_bytes()).hexdigest()
    return record.get("settings", {}).get("schema_sha256")


@dataclass(frozen=True)
class LoadedRun:
    path: Path
    label: str
    benchmark: str
    record: dict
    totals: dict
    rows: dict[str, dict]  # keyed by part id


def _load_rows(run: Path, record: dict, latest_mtime: float) -> dict[str, dict]:
    csv_path = run / "parts.csv"
    if _is_fresh(csv_path, latest_mtime):
        with csv_path.open(newline="") as f:
            return {row["id"]: row for row in csv.DictReader(f)}
    return {
        part["id"]: score.part_row(part, run / "parts" / part["id"]) for part in record["parts"]
    }


def load_run(run: Path, label: str | None = None) -> LoadedRun:
    run_file = run / "run.json"
    if not run_file.is_file():
        raise InputError(f"{run} has no run.json")
    record = json.loads(run_file.read_text())
    if record.get("kind", "smoke") != "eval":
        raise InputError(f"{run} is not an eval run")
    latest_mtime = _latest_part_mtime(run)
    scores_file = run / "scores.json"
    totals = (
        json.loads(scores_file.read_text())
        if _is_fresh(scores_file, latest_mtime)
        else score.totals(run)
    )
    settings = record.get("settings", {})
    default_label = f"{settings.get('model', run.name)} ({settings.get('effort', '?')})"
    return LoadedRun(
        path=run,
        label=label or default_label,
        benchmark=record.get("benchmark") or "narrow",
        record=record,
        totals=totals,
        rows=_load_rows(run, record, latest_mtime),
    )


def mcnemar_exact_p(gained: int, lost: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant paired outcomes."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _is_shape_pass(row: dict) -> bool:
    return row.get("verdict") in ("correct", "wrong_orientation")


def _is_full_pass(row: dict) -> bool:
    return row.get("verdict") == "correct"


def _paired_diff(base: LoadedRun, cand: LoadedRun, pred) -> dict:
    both_pass = both_fail = 0
    gained: list[str] = []
    lost: list[str] = []
    for pid in sorted(base.rows):
        b_ok = pred(base.rows[pid])
        c_ok = pred(cand.rows[pid])
        if b_ok and c_ok:
            both_pass += 1
        elif not b_ok and not c_ok:
            both_fail += 1
        elif c_ok:
            gained.append(pid)
        else:
            lost.append(pid)
    return {
        "both_pass": both_pass,
        "both_fail": both_fail,
        "gained_count": len(gained),
        "lost_count": len(lost),
        "net_delta": len(gained) - len(lost),
        "mcnemar_p": round(mcnemar_exact_p(len(gained), len(lost)), 4),
        "gained": gained,
        "lost": lost,
    }


def _failure_breakdown(run: LoadedRun) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in run.rows.values():
        verdict = row.get("verdict") or "pending"
        if verdict == "no_solid":
            outcome = row.get("outcome") or "no_solid"
            counts[f"no_solid:{outcome}"] += 1
        else:
            counts[verdict] += 1
    return dict(sorted(counts.items()))


def compare_runs(runs: list[LoadedRun]) -> dict:
    """Validate comparability and compute side-by-side + paired comparison statistics."""
    if len(runs) < 2:
        raise InputError("need at least 2 eval runs to compare")

    ref = runs[0]
    ref_settings = ref.record.get("settings", {})
    warnings: list[str] = []

    for other in runs[1:]:
        if other.benchmark != ref.benchmark:
            raise InputError(
                f"refusing to compare different benchmarks: {ref.benchmark!r} vs "
                f"{other.benchmark!r}"
            )
        o_settings = other.record.get("settings", {})
        for key in ("parts_sha256", "drawings_sha256"):
            if ref_settings.get(key) != o_settings.get(key):
                raise InputError(f"{other.path} has a different {key} than {ref.path}")
        if _prompt_fingerprint(ref.path, ref.record) != _prompt_fingerprint(
            other.path, other.record
        ):
            warnings.append(f"{other.label} used a different prompt than {ref.label}")
        if _schema_fingerprint(ref.path, ref.record) != _schema_fingerprint(
            other.path, other.record
        ):
            warnings.append(f"{other.label} used a different response schema than {ref.label}")

    for r in runs:
        if r.totals.get("unfinished"):
            warnings.append(f"{r.label} has {r.totals['unfinished']} unfinished parts")

    checker_sets = {tuple(r.totals.get("checkers", [])) for r in runs}
    if len(checker_sets) > 1:
        warnings.append("runs were scored with different checker versions")

    summaries = []
    for r in runs:
        t = r.totals
        parts = t["parts"]
        s_low, s_high = score.interval(t["shape_correct"], parts)
        c_low, c_high = score.interval(t["correct"], parts)
        summaries.append(
            {
                "label": r.label,
                "path": str(r.path),
                "model": t["model"],
                "effort": r.record.get("settings", {}).get("effort"),
                "parts": parts,
                "unfinished": t["unfinished"],
                "valid": t["valid"],
                "shape_correct": t["shape_correct"],
                "shape_ci95": [round(100 * s_low, 1), round(100 * s_high, 1)],
                "shape_macro_pct": round(100 * t["averages"]["shape_correct"]["macro"], 1),
                "correct": t["correct"],
                "correct_ci95": [round(100 * c_low, 1), round(100 * c_high, 1)],
                "near_miss": t["near_miss"],
                "mean_overlap": round(float(t["mean_overlap"]), 4),
                "wrong_surface_median_mm": (
                    t.get("errors", {})
                    .get("wrong_shape", {})
                    .get("surface_mean_mm", {})
                    .get("median")
                ),
                "model_seconds_median": t.get("model_seconds", {}).get("median"),
                "failures": _failure_breakdown(r),
            }
        )

    paired = []
    for cand in runs[1:]:
        paired.append(
            {
                "baseline": ref.label,
                "candidate": cand.label,
                "shape_correct": _paired_diff(ref, cand, _is_shape_pass),
                "correct": _paired_diff(ref, cand, _is_full_pass),
            }
        )

    all_families = sorted(ref.totals["families"])
    by_family = {
        fam: {
            "parts": ref.totals["families"][fam]["parts"],
            "runs": [
                {
                    "label": r.label,
                    "shape_correct": r.totals["families"][fam]["shape_correct"],
                    "correct": r.totals["families"][fam]["correct"],
                    "valid": r.totals["families"][fam]["valid"],
                }
                for r in runs
            ],
        }
        for fam in all_families
    }

    return {
        "benchmark": ref.benchmark,
        "parts": ref.totals["parts"],
        "warnings": warnings,
        "runs": summaries,
        "paired_vs_baseline": paired,
        "by_family": by_family,
    }


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def render_markdown(report: dict) -> str:
    """Format a comparison report as clean GitHub-flavored Markdown."""
    lines = [
        f"# Benchmark comparison: `{report['benchmark']}` ({report['parts']} parts)",
        "",
    ]
    if report["warnings"]:
        lines.append("> **Notes:**")
        for w in report["warnings"]:
            lines.append(f"> - {w}")
        lines.append("")

    lines.extend(
        [
            "## Overall scores",
            "",
            "| Run | Valid | Shape correct (95% CI) | Macro shape | Shape + orient (95% CI) "
            "| Near miss | Mean IoU | Med latency (s) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in report["runs"]:
        n = r["parts"]
        shape_str = f"{r['shape_correct']}/{n} ({r['shape_ci95'][0]:.0f}–{r['shape_ci95'][1]:.0f}%)"
        corr_str = f"{r['correct']}/{n} ({r['correct_ci95'][0]:.0f}–{r['correct_ci95'][1]:.0f}%)"
        lines.append(
            f"| {r['label']} | {r['valid']}/{n} | {shape_str} | {r['shape_macro_pct']:.1f}% "
            f"| {corr_str} | {r['near_miss']}/{n} | {r['mean_overlap']:.3f} "
            f"| {_fmt_num(r['model_seconds_median'], 1)} |"
        )

    lines.extend(["", "## Paired flips vs baseline", ""])
    lines.extend(
        [
            "| Comparison | Metric | Gained | Lost | Net | McNemar p |",
            "|---|---|---|---|---|---|",
        ]
    )
    for pair in report["paired_vs_baseline"]:
        for metric in ("shape_correct", "correct"):
            d = pair[metric]
            lines.append(
                f"| {pair['candidate']} vs {pair['baseline']} | `{metric}` "
                f"| +{d['gained_count']} | -{d['lost_count']} | {d['net_delta']:+d} "
                f"| {d['mcnemar_p']:.4f} |"
            )

    lines.extend(["", "## Per-family shape correct", ""])
    headers = " | ".join(r["label"] for r in report["runs"])
    sep = "|".join("---" for _ in report["runs"])
    lines.append(f"| Family | Parts | {headers} |")
    lines.append(f"|---|---|{sep}|")
    for fam, info in report["by_family"].items():
        cells = " | ".join(f"{r['shape_correct']}/{info['parts']}" for r in info["runs"])
        lines.append(f"| {fam} | {info['parts']} | {cells} |")

    lines.extend(["", "## Failure breakdown", ""])
    all_keys = sorted({k for r in report["runs"] for k in r["failures"]})
    f_headers = " | ".join(r["label"] for r in report["runs"])
    lines.append(f"| Outcome | {f_headers} |")
    lines.append(f"|---|{sep}|")
    for key in all_keys:
        cells = " | ".join(str(r["failures"].get(key, 0)) for r in report["runs"])
        lines.append(f"| `{key}` | {cells} |")

    return "\n".join(lines) + "\n"
