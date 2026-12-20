"""Held-out evaluation: selection, totals and the command, with a fake Codex and real sandbox."""

import json
import os
from pathlib import Path

import pytest
from conftest import BOX, reply

from vcm import benchmark, cli, dataset, score
from vcm.report import write_report

PNG = b"\x89PNG\r\n\x1a\n" + b"fake image data"
OK = {"reply": reply()}
TURNED = {"reply": reply(BOX.replace("10, 20, 30", "20, 10, 30"))}
WRONG = {"reply": reply(BOX.replace("30", "31"), unresolved=["height unclear"])}
BROKEN = {"reply": reply("1/0")}


def rows(per_bucket=30, split="test"):
    meta = json.dumps({"part": {"complexity_terms": {}}, "drawing": {}})
    return [
        {
            "id": f"{bucket}-{n}-d{drawing}",
            "part_id": f"{bucket}-{n}",
            "drawing_idx": drawing,
            "family": "plate",
            "bucket": bucket,
            "split": split,
            "dirty": False,
            "meta": meta,
        }
        for bucket in dataset.EVAL_COUNTS
        for n in range(per_bucket)
        for drawing in (0, 1)
    ]


def test_selection():
    parts = dataset.select_eval_parts(rows())
    assert len(parts) == len({p.part_id for p in parts}) == 100
    counts = {b: sum(p.bucket == b for p in parts) for b in dataset.EVAL_COUNTS}
    assert counts == {
        "plate_all": 25,
        "plate_lugs": 25,
        "plate_edges": 20,
        "linearblock": 20,
        "plate_holes": 5,
        "plate_holes_edges": 5,
    }
    assert parts == dataset.select_eval_parts(list(reversed(rows())))


def test_selection_problems():
    with pytest.raises(dataset.DatasetError, match="plate_all"):
        dataset.select_eval_parts(rows(per_bucket=20))
    with pytest.raises(ValueError, match="test"):
        dataset.select_eval_parts(rows(split="train"))


def test_tracked_parts_are_held_out():
    held_out = dataset.load_manifest(Path("configs/eval_parts.json"))
    smoke = dataset.load_manifest(Path("configs/smoke_parts.json"))
    assert len(held_out) == 100
    assert not {p.part_id for p in held_out} & {p.part_id for p in smoke}


def family_rows(per_bucket=8, split="test", terms=(), same_shape=False):
    return [
        {
            "id": f"{family}-{kind}{n}-d0",
            "part_id": f"{family}-{kind}{n}",
            "drawing_idx": 0,
            "family": family,
            "bucket": f"{family}_{kind}",
            "split": split,
            "dirty": False,
            "meta": json.dumps(
                {
                    "part": {"complexity_terms": dict.fromkeys(terms, 1)},
                    "drawing": {},
                    "check": {
                        "volume_mm3": 1 if same_shape else 1 + n + 100 * (kind == "b"),
                        "bbox_mm": [0, 0, 0, 1, 1, 1],
                    },
                }
            ),
        }
        for family in dataset.FAMILIES
        for kind in "ab"
        for n in range(per_bucket)
    ]


def test_broad_selection_is_even_and_avoids_used_parts():
    def choose(rows, used=()):
        return dataset.select_by_family(rows, "test", dataset.BROAD_COUNTS, set(used), 1)

    parts = choose(family_rows())
    assert len(parts) == len({p.part_id for p in parts}) == 100
    for family, count in dataset.BROAD_COUNTS.items():
        kinds = [p.bucket for p in parts if p.family == family]
        assert len(kinds) == count
        assert abs(kinds.count(f"{family}_a") - kinds.count(f"{family}_b")) <= 1
    assert parts == choose(list(reversed(family_rows())))
    used = {p.part_id for p in parts}
    assert not used & {p.part_id for p in choose(family_rows(), used)}
    with pytest.raises(dataset.DatasetError, match="conrod"):
        choose(family_rows(terms=["thread"]))
    with pytest.raises(dataset.DatasetError, match="conrod has 1"):
        choose(family_rows(same_shape=True))


def test_broad_parts_are_held_out():
    broad = dataset.load_manifest(Path("configs/broad_parts.json"))
    assert len({p.part_id for p in broad}) == 100
    assert {p.family for p in broad} == set(dataset.FAMILIES)
    ours = {p.part_id for p in broad}
    assert not ours & dataset.used_test_parts()
    for name in (
        "eval",
        "smoke",
        "pilot",
        "checker",
        "checker_confirm",
        "checker_confirm2",
        "checker_confirm3",
    ):
        others = dataset.load_manifest(Path(f"configs/{name}_parts.json"))
        assert not ours & {p.part_id for p in others}


def test_interval():
    assert score.interval(80, 100) == pytest.approx((0.711, 0.867), abs=0.001)
    assert score.interval(0, 10)[0] == 0
    assert score.interval(10, 10)[1] == 1


@pytest.fixture
def evaluate(fake_codex, tmp_path, monkeypatch):
    sources = tmp_path / "parts"
    parts = [dataset.Part(f"part-{x}", f"part-{x}", "plate", "plate_all") for x in "abcd"]
    for part in parts:
        folder = sources / part.id
        folder.mkdir(parents=True)
        (folder / "drawing.png").write_bytes(PNG)
        (folder / "reference.py").write_text(
            BOX.replace("False)", "False).faces('>Z').workplane(origin=(3, 4)).hole(2)")
        )
        check = {"volume_mm3": 6000 - 94.2478, "bbox_mm": [0, 0, 0, 10, 20, 30]}
        (folder / "meta.json").write_text(json.dumps({"check": check}))
    monkeypatch.setattr(cli, "PARTS", sources)
    ours = benchmark.Benchmark(tmp_path / "manifest.json", "test parts")
    monkeypatch.setitem(benchmark.BENCHMARKS, "narrow", ours)
    monkeypatch.setattr(benchmark, "FROZEN", tmp_path / "benchmarks.json")
    monkeypatch.setattr(cli, "EVAL_RUNS", tmp_path / "runs")
    monkeypatch.setenv("PATH", f"{Path(fake_codex.bin).parent}:{os.environ['PATH']}")

    def _evaluate(*steps, options=()):
        if steps:
            count = len(steps)
            dataset.write_manifest(parts[:count], tmp_path / "manifest.json")
            benchmark.freeze("narrow", parts[:count], sources)
            fake_codex.plays(*steps)
        return cli.main(["eval", "narrow", *map(str, options)])

    return _evaluate


def with_hole(step):
    script = json.loads(step["reply"])
    script["script"] = script["script"].replace(
        "centered=False)", "centered=False).faces('>Z').workplane(origin=(3, 4)).hole(2)"
    )
    return {"reply": json.dumps(script)}


def turned_hole():
    script = with_hole(OK)["reply"].replace("result = ", "part = ")
    body = json.loads(script)
    body["script"] += "result = part.rotate((0, 0, 0), (0, 0, 1), 90)\n"
    return {"reply": json.dumps(body)}


def the_run(tmp_path):
    (run,) = (tmp_path / "runs").iterdir()
    return run


def test_evaluation(evaluate, tmp_path, fake_codex, capsys):
    assert evaluate(with_hole(OK), turned_hole(), with_hole(WRONG), BROKEN) == 0
    run = the_run(tmp_path)
    totals = score.totals(run)
    assert totals["verdicts"] == {
        "correct": 1,
        "wrong_orientation": 1,
        "wrong_shape": 1,
        "no_solid": 1,
        "not_checked": 0,
        "pending": 0,
    }
    assert (totals["parts"], totals["valid"], totals["shape_correct"]) == (4, 3, 2)
    # The failed conversion's hole is missed. The 31 mm part's hole has the wrong depth.
    assert totals["holes"] == {"matched": 2, "missed": 2, "extra": 1}
    assert totals["requirements"]["size"] == 2
    assert totals["with_notes"] == {"parts": 1, "shape_correct": 0}
    page = (run / "report.html").read_text()
    assert "2 of 4" in page and "Z is 31 mm, expected 30" in page
    assert page.index("part-d") < page.index("part-a")  # failures come first
    assert "2 of 4" in capsys.readouterr().out

    fake_codex.record.unlink()
    assert evaluate(options=["--rescore", run]) == 0
    assert fake_codex.calls == []
    assert (run / "parts/part-a/check-1.json").exists()
    assert score.totals(run) == totals


def test_resume_checks_an_unchecked_part(evaluate, tmp_path, fake_codex):
    evaluate(with_hole(OK))
    run = the_run(tmp_path)
    (run / "parts/part-a/check.json").unlink()
    assert score.totals(run)["verdicts"]["not_checked"] == 1
    fake_codex.record.unlink()
    assert evaluate(options=["--resume", run]) == 0
    assert fake_codex.calls == []
    assert score.totals(run)["verdicts"]["correct"] == 1


def test_no_verdict_stays_in_the_total(evaluate, tmp_path, monkeypatch, capsys):
    unknown = {"status": "not_checked", "detail": "crashed"}
    monkeypatch.setattr("vcm.smoke.check_pair", lambda *_: unknown)
    assert evaluate(with_hole(OK)) == 1
    totals = score.totals(the_run(tmp_path))
    assert (totals["parts"], totals["shape_correct"]) == (1, 0)
    assert totals["verdicts"]["not_checked"] == 1
    assert "not final" in capsys.readouterr().out


def test_unknown_hole_count_is_not_final(evaluate, monkeypatch, capsys):
    """A failed conversion's reference holes must count as missed, so they must be known."""
    unknown = {"status": "not_checked", "detail": "crashed"}
    monkeypatch.setattr("vcm.smoke.check_pair", lambda *_: unknown)
    assert evaluate(BROKEN) == 1
    assert "not final" in capsys.readouterr().out


def test_interrupted_rescore_loses_nothing(evaluate, tmp_path, monkeypatch):
    evaluate(with_hole(OK), with_hole(WRONG))
    run = the_run(tmp_path)
    before = score.totals(run)

    def interrupted(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr("vcm.smoke.check_pair", interrupted)
    (run / "report.html").unlink()
    assert evaluate(options=["--rescore", run]) == 130
    assert score.totals(run) == before
    assert (run / "report.html").exists()


def test_report_warns_about_mixed_checkers(evaluate, tmp_path):
    evaluate(with_hole(OK), with_hole(WRONG))
    run = the_run(tmp_path)
    assert "different versions of the checker" not in (run / "report.html").read_text()
    path = run / "parts/part-a/check.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "checker_sha256": "0" * 64}))
    write_report(run)
    assert "different versions of the checker" in (run / "report.html").read_text()


def test_rescore_needs_a_run(evaluate, tmp_path):
    assert evaluate(options=["--rescore", tmp_path]) == 2


def test_a_changed_benchmark_is_refused(evaluate, tmp_path, fake_codex, capsys):
    evaluate(with_hole(OK))
    fake_codex.record.unlink()
    (tmp_path / "parts/part-a/drawing.png").write_bytes(PNG + b"edited")
    assert evaluate() == 2
    assert fake_codex.calls == []
    assert "drawing.png differ" in capsys.readouterr().err
    with pytest.raises(dataset.DatasetError, match="already frozen"):
        benchmark.freeze("narrow", [], tmp_path)


def test_the_benchmark_must_be_named(capsys):
    assert cli.main(["eval"]) == 2
    assert "narrow or broad" in capsys.readouterr().err


def test_metrics_and_saved_files(evaluate, tmp_path):
    flat = with_hole({"reply": reply(BOX.replace("30", "30.5"))})
    evaluate(with_hole(OK), flat, BROKEN)
    run = the_run(tmp_path)
    totals = score.totals(run)
    assert totals["benchmark"] == "narrow"
    assert (totals["ran"], totals["valid"], totals["shape_correct"]) == (2, 2, 1)
    right, wrong = totals["errors"]["correct_shape"], totals["errors"]["wrong_shape"]
    assert right["surface_max_mm"]["median"] < 0.001
    assert wrong["surface_max_mm"]["median"] == pytest.approx(0.5, abs=0.001)
    assert wrong["volume_error_percent"]["median"] == pytest.approx(100 / 60, rel=0.01)
    assert totals["model_seconds"]["parts"] == 3
    assert json.loads((run / "scores.json").read_text()) == totals
    assert len((run / "parts.csv").read_text().splitlines()) == 4
    for name in ("prompt.md", "parts/part-a/events.jsonl", "parts/part-a/response.json"):
        assert (run / name).exists()
    check = json.loads((run / "parts/part-a/check.json").read_text())
    assert len(check["checker_sha256"]) == 64


def test_averages():
    groups = {
        "many": {"parts": 8, "shape_correct": 8},
        "few": {"parts": 2, "shape_correct": 0},
    }
    assert score.averages(groups, "shape_correct") == {"micro": 0.8, "macro": 0.5}


def test_only_listed_models_have_a_price():
    usage = {"input_tokens": 1_000_000, "cached_input_tokens": 500_000, "output_tokens": 100_000}
    assert score.cost(usage, "gpt-6.3-astra") == pytest.approx(4 + 0.2 + 4)
    assert score.cost(usage, "qwen3.5:4b") is None


def test_rebuild_runs_the_saved_scripts_again(evaluate, tmp_path, fake_codex):
    evaluate(with_hole(OK), BROKEN)
    run = the_run(tmp_path)
    before = score.totals(run)
    folder = run / "parts/part-a"
    (folder / "generated.step").unlink()
    fake_codex.record.unlink()
    assert evaluate(options=["--rescore", run, "--rebuild"]) == 0
    assert fake_codex.calls == []
    assert (folder / "generated.step").exists() and (folder / "result-1.json").exists()
    assert score.totals(run) == before
    assert evaluate(options=["--rebuild"]) == 2
