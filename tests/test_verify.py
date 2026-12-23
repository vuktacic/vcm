"""Verify turns: the solid summary, and convert() showing a valid solid its own measurements."""

from pathlib import Path

import cadquery as cq
import pytest
from conftest import BOX
from test_repair import FakeRepairModel

from vcm.build import BuildResult, Measurements, Outcome
from vcm.convert import InputError, convert
from vcm.model import ModelReply
from vcm.solid_summary import describe, summarize
from vcm.verify import format_verify_message, scripts_match, summarize_generated

OK = BuildResult(Outcome.OK, "", Measurements(1, True, 6000.0, [0, 0, 0, 10, 20, 30]))
OTHER = "import cadquery as cq\nresult = cq.Workplane('XY').box(10, 20, 31, centered=False)\n"


def plate_with_hole(x=30, y=10):
    plate = cq.Workplane("XY").box(100, 50, 4, centered=False)
    hole = cq.Workplane("XY").center(x, y).circle(3).extrude(4)
    return plate.cut(hole).val()


def test_summary_gives_hole_distances_from_each_edge():
    text = describe(summarize(plate_with_hole()))
    assert text.startswith("Overall size: 100 x 50 x 4 mm")
    assert "Holes: 1." in text
    assert (
        "Ø6 through, depth 4, along Z. In the top view: 30 from the left edge, "
        "70 from the right edge; 10 from the bottom edge, 40 from the top edge"
    ) in text


def test_summary_names_the_view_for_side_holes_and_lists_round_outer_surfaces():
    shaft = cq.Workplane("YZ").circle(10).extrude(40)  # along X, from x = 0 to 40
    side = cq.Workplane("XZ", origin=(15, 0, 0)).circle(2).extrude(10)  # y = 0 down to -10
    text = describe(summarize(shaft.cut(side).val()))
    assert (
        "Ø4 blind, depth 10, along Y. In the front view: 15 from the left edge, "
        "25 from the right edge; 10 from the bottom edge, 10 from the top edge"
    ) in text
    assert "Ø20, along X, from X = 0 to 40" in text


def test_summarize_generated_runs_in_the_sandbox(tmp_path):
    cq.exporters.export(cq.Workplane(obj=plate_with_hole()), str(tmp_path / "generated.step"))
    text = summarize_generated(tmp_path)
    assert "40 from the top edge" in text
    assert (tmp_path / "generated-summary.txt").read_text() == text


def test_scripts_match_ignores_trailing_whitespace_only():
    assert scripts_match("a = 1  \nb = 2\n", "a = 1\nb = 2")
    assert not scripts_match("a = 1", "a = 2")
    assert not scripts_match(None, "a = 1")


def _fake_build(results):
    built = iter(results)

    def fake(script: Path, out: Path, side: str) -> BuildResult:
        (out / f"{side}.step").write_text(script.read_text())  # stands in for the solid
        return next(built)

    return fake


@pytest.fixture
def no_sandbox(monkeypatch):
    monkeypatch.setattr("vcm.convert.require_tools", lambda: None)
    monkeypatch.setattr("vcm.convert.summarize_generated", lambda out: "Overall size: 10 x 20 x 30")


def _ok(script):
    return ModelReply(Outcome.OK, "", script, [], {"input_tokens": 10, "output_tokens": 5})


def test_verify_stops_when_the_model_keeps_its_script(drawing, tmp_path, monkeypatch, no_sandbox):
    monkeypatch.setattr("vcm.convert.build", _fake_build([OK]))
    fake = FakeRepairModel([_ok(BOX), _ok(BOX + "\n")])
    res = convert(drawing, tmp_path / "out", fake, max_repairs=2, verify=True)
    assert res["outcome"] == Outcome.OK
    assert res["repairs_used"] == 1
    assert res["settings"]["verify"] is True
    assert res["repair_history"] == [
        {"attempt": 1, "kind": "verify", "outcome": "ok", "detail": "", "result": "kept"}
    ]
    message = fake.calls[1][1][-1]["content"]
    assert message == format_verify_message("Overall size: 10 x 20 x 30")


def test_verify_keeps_a_change_that_builds(drawing, tmp_path, monkeypatch, no_sandbox):
    monkeypatch.setattr("vcm.convert.build", _fake_build([OK, OK]))
    fake = FakeRepairModel([_ok(BOX), _ok(OTHER), _ok(OTHER)])
    out = tmp_path / "out"
    res = convert(drawing, out, fake, max_repairs=2, verify=True)
    assert [h["result"] for h in res["repair_history"]] == ["changed", "kept"]
    assert (out / "generated.py").read_text() == OTHER
    assert (out / "attempt-1" / "generated.py").read_text() == BOX


def test_verify_undoes_a_change_that_breaks_the_solid(drawing, tmp_path, monkeypatch, no_sandbox):
    broken = BuildResult(Outcome.SCRIPT_ERROR, "NameError: x")
    monkeypatch.setattr("vcm.convert.build", _fake_build([OK, broken]))
    fake = FakeRepairModel([_ok(BOX), _ok("result = x")])
    out = tmp_path / "out"
    res = convert(drawing, out, fake, max_repairs=2, verify=True)
    assert res["outcome"] == Outcome.OK
    assert res["repair_history"][0]["result"] == "undone (script_error)"
    assert (out / "generated.py").read_text() == BOX
    assert (out / "generated.step").read_text() == BOX
    assert (out / "attempt-1-undone" / "generated.py").read_text() == "result = x"
    assert len(fake.calls) == 2


def test_verify_without_turns_is_refused(drawing, tmp_path):
    with pytest.raises(InputError, match="--repairs 1"):
        convert(drawing, tmp_path / "out", FakeRepairModel([]), verify=True)


def test_without_verify_a_valid_solid_gets_no_turn(drawing, tmp_path, monkeypatch, no_sandbox):
    monkeypatch.setattr("vcm.convert.build", _fake_build([OK]))
    fake = FakeRepairModel([_ok(BOX)])
    res = convert(drawing, tmp_path / "out", fake, max_repairs=2)
    assert res["repairs_used"] == 0
    assert "verify" not in res["settings"]
