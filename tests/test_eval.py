"""Held-out evaluation: selection, totals and the command, with a fake Codex and real sandbox."""

import json
import os
from pathlib import Path

import pytest
from conftest import BOX, reply

from vcm import cli, dataset, score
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
    monkeypatch.setattr(cli, "EVAL_MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(cli, "EVAL_RUNS", tmp_path / "runs")
    monkeypatch.setenv("PATH", f"{Path(fake_codex.bin).parent}:{os.environ['PATH']}")

    def _evaluate(*steps, options=()):
        if steps:
            count = len(steps)
            dataset.write_manifest(parts[:count], tmp_path / "manifest.json")
            fake_codex.plays(*steps)
        return cli.main(["eval", *map(str, options)])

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
    path.write_text(json.dumps({**json.loads(path.read_text()), "checker_commit": "0" * 40}))
    write_report(run)
    assert "different versions of the checker" in (run / "report.html").read_text()


def test_rescore_needs_a_run(evaluate, tmp_path):
    assert evaluate(options=["--rescore", tmp_path]) == 2
