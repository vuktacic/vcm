"""Tests for side-by-side benchmark run comparison and paired McNemar statistics."""

import csv
import json
from pathlib import Path

import pytest

from vcm import compare
from vcm.convert import InputError


def _write_fake_eval_run(
    run_dir: Path,
    *,
    model: str,
    benchmark: str = "broad",
    parts_sha: str = "parts-hash",
    drawings_sha: str = "drawings-hash",
    prompt_sha: str = "prompt-hash",
    verdicts: dict[str, tuple[str, str]],
) -> Path:
    """Create a minimal eval run folder with run.json, scores.json, and parts.csv."""
    run_dir.mkdir(parents=True)
    parts = [
        {"id": pid, "part_id": pid[:-3], "family": pid.split("-")[0], "bucket": pid.split("-")[0]}
        for pid in verdicts
    ]
    record = {
        "kind": "eval",
        "benchmark": benchmark,
        "settings": {
            "model": model,
            "effort": "no thinking",
            "parts_sha256": parts_sha,
            "drawings_sha256": drawings_sha,
            "prompt_sha256": prompt_sha,
            "schema_sha256": "schema-hash",
        },
        "parts": parts,
    }
    (run_dir / "run.json").write_text(json.dumps(record))

    families: dict[str, dict] = {}
    valid = shape = correct = 0
    rows = []
    for p in parts:
        v, outcome = verdicts[p["id"]]
        fam = families.setdefault(
            p["family"], {"parts": 0, "ran": 0, "valid": 0, "shape_correct": 0, "correct": 0}
        )
        fam["parts"] += 1
        is_valid = outcome == "ok"
        is_shape = v in ("correct", "wrong_orientation")
        is_corr = v == "correct"
        fam["ran"] += int(is_valid)
        fam["valid"] += int(is_valid)
        fam["shape_correct"] += int(is_shape)
        fam["correct"] += int(is_corr)
        valid += int(is_valid)
        shape += int(is_shape)
        correct += int(is_corr)
        rows.append(
            {
                "id": p["id"],
                "family": p["family"],
                "bucket": p["bucket"],
                "verdict": v,
                "outcome": outcome,
            }
        )

    n = len(parts)
    macro_shape = sum(f["shape_correct"] / f["parts"] for f in families.values()) / len(families)
    scores = {
        "benchmark": benchmark,
        "model": model,
        "parts": n,
        "unfinished": 0,
        "checkers": ["chk1"],
        "valid": valid,
        "shape_correct": shape,
        "correct": correct,
        "near_miss": shape,
        "families": families,
        "averages": {"shape_correct": {"micro": shape / n, "macro": macro_shape}},
        "errors": {"wrong_shape": {"surface_mean_mm": {"median": 0.4}}},
        "model_seconds": {"median": 12.3},
        "mean_overlap": shape / n,
    }
    (run_dir / "scores.json").write_text(json.dumps(scores))
    with (run_dir / "parts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return run_dir


def test_compare_runs_computes_paired_flips_and_markdown(tmp_path):
    base = _write_fake_eval_run(
        tmp_path / "base",
        model="qwen3.5:2b",
        verdicts={
            "plate-1-d0": ("no_solid", "script_error"),
            "plate-2-d0": ("wrong_shape", "ok"),
            "disc-1-d0": ("correct", "ok"),
            "disc-2-d0": ("wrong_orientation", "ok"),
        },
    )
    tuned = _write_fake_eval_run(
        tmp_path / "tuned",
        model="vcm-qwen3.5-2b-sft",
        verdicts={
            "plate-1-d0": ("correct", "ok"),
            "plate-2-d0": ("correct", "ok"),
            "disc-1-d0": ("correct", "ok"),
            "disc-2-d0": ("correct", "ok"),
        },
    )
    report = compare.compare_runs(
        [compare.load_run(base, "2B base"), compare.load_run(tuned, "2B SFT")]
    )
    pair = report["paired_vs_baseline"][0]
    assert pair["shape_correct"]["gained_count"] == 2
    assert pair["shape_correct"]["lost_count"] == 0
    assert pair["correct"]["gained_count"] == 3
    assert pair["correct"]["lost_count"] == 0
    assert report["warnings"] == []

    md = compare.render_markdown(report)
    assert "2B base" in md and "2B SFT" in md
    assert "`no_solid:script_error`" in md
    assert "| plate | 2 | 0/2 | 2/2 |" in md


def test_compare_refuses_different_benchmarks_or_part_hashes(tmp_path):
    verdicts = {"plate-1-d0": ("correct", "ok")}
    r_broad = _write_fake_eval_run(tmp_path / "b", model="m1", benchmark="broad", verdicts=verdicts)
    r_narrow = _write_fake_eval_run(
        tmp_path / "n", model="m2", benchmark="narrow", verdicts=verdicts
    )
    with pytest.raises(InputError, match="different benchmarks"):
        compare.compare_runs([compare.load_run(r_broad), compare.load_run(r_narrow)])

    r_other = _write_fake_eval_run(
        tmp_path / "o", model="m2", benchmark="broad", parts_sha="different", verdicts=verdicts
    )
    with pytest.raises(InputError, match="parts_sha256"):
        compare.compare_runs([compare.load_run(r_broad), compare.load_run(r_other)])


def test_mcnemar_exact_p_values():
    assert compare.mcnemar_exact_p(0, 0) == 1.0
    assert compare.mcnemar_exact_p(5, 5) == 1.0
    assert compare.mcnemar_exact_p(10, 0) < 0.002


def test_compare_uses_prompt_md_bytes_avoiding_codex_vs_ollama_false_warning(tmp_path):
    verdicts = {"plate-1-d0": ("correct", "ok")}
    r1 = _write_fake_eval_run(
        tmp_path / "codex", model="gpt-6.3-astra", prompt_sha="codex-hash", verdicts=verdicts
    )
    r2 = _write_fake_eval_run(
        tmp_path / "ollama", model="qwen3.5:4b", prompt_sha="ollama-hash", verdicts=verdicts
    )
    for r in (r1, r2):
        (r / "prompt.md").write_text("identical prompt")
        (r / "response.schema.json").write_text("{}")

    report = compare.compare_runs([compare.load_run(r1), compare.load_run(r2)])
    assert report["warnings"] == []
    md = compare.render_markdown(report)
    assert "|---|---|---|---|" in md
