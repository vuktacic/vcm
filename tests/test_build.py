"""End-to-end builds in the real sandbox."""

import shutil

import pytest

from vcm import sandbox
from vcm.build import BuildResult, Measurements, Outcome, build, mismatch, reference_problem
from vcm.sandbox import Limits
from vcm.workers.inspect_step import to_view

VIEWS = ("iso", "top", "front", "right")


@pytest.fixture
def run(tmp_path):
    def _run(source, **limits):
        script = tmp_path / "input.py"
        script.write_text("import cadquery as cq\n" + source)
        out = tmp_path / "out"
        out.mkdir()
        return build(script, out, "generated", Limits(**limits)), out

    return _run


def test_box(run):
    result, out = run("result = cq.Workplane('XY').box(10, 20, 30, centered=False)")
    assert result.outcome is Outcome.OK
    assert result.measurements.solid_count == 1
    assert result.measurements.volume_mm3 == pytest.approx(6000, abs=0.01)
    assert result.measurements.bbox_mm == pytest.approx([0, 0, 0, 10, 20, 30], abs=0.01)
    assert (out / "generated.step").read_text().startswith("ISO-10303-21")
    assert "box(10, 20, 30" in (out / "generated.py").read_text()
    for view in VIEWS:
        assert "<path" in (out / f"generated-{view}.svg").read_text()


def test_view_failure_is_not_an_invalid_solid(run, tmp_path, monkeypatch):
    workers = tmp_path / "workers"
    shutil.copytree(sandbox.WORKERS, workers)
    inspect = workers / "inspect_step.py"
    source = inspect.read_text()
    assert "cq.exporters.export(" in source
    inspect.write_text(source.replace("cq.exporters.export(", "sys.exit('no view') or print("))
    monkeypatch.setattr(sandbox, "WORKERS", workers)
    result, _ = run("result = cq.Workplane('XY').box(10, 20, 30)")
    assert result.outcome is Outcome.OK
    assert result.measurements.volume_mm3 == pytest.approx(6000, abs=0.01)
    assert result.note == "some views could not be drawn: no view"


def test_bbox_keeps_the_original_position(run):
    result, _ = run("result = cq.Workplane('XY').box(10, 20, 30)")
    assert result.measurements.bbox_mm == pytest.approx([-5, -10, -15, 5, 10, 15], abs=0.01)


def test_curved_bbox_is_tight(run):
    result, _ = run("result = cq.Workplane('XY').circle(12.5).extrude(4)")
    assert result.measurements.bbox_mm == pytest.approx([-12.5, -12.5, 0, 12.5, 12.5, 4], abs=0.01)


def test_two_solids(run):
    result, _ = run("result = cq.Workplane('XY').pushPoints([(0, 0), (50, 0)]).box(1, 1, 1)")
    assert result.outcome is Outcome.INVALID_SOLID
    assert "2 solids" in result.detail


def test_sketch_only(run):
    result, _ = run("result = cq.Workplane('XY').rect(5, 5)")
    assert result.outcome in (Outcome.NO_RESULT, Outcome.INVALID_SOLID)


def test_result_is_not_a_shape(run):
    result, _ = run("result = 'done'")
    assert result.outcome is Outcome.NO_RESULT


def test_script_error_detail(run):
    result, out = run("raise ValueError('bad radius')")
    assert result.outcome is Outcome.SCRIPT_ERROR
    assert result.detail == "ValueError: bad radius"
    assert result.measurements is None
    assert not (out / "generated.step").exists()


@pytest.mark.parametrize(
    ("crash", "detail"),
    [
        ("os.kill(os.getpid(), signal.SIGSEGV)", "crashed with SIGSEGV"),
        ("os._exit(3)", "ended with exit code 3"),
    ],
)
def test_silent_crash_is_explained_and_is_not_a_match(run, crash, detail):
    result, _ = run("import os, signal\n" + crash)
    assert (result.outcome, result.detail) == (Outcome.SCRIPT_ERROR, detail)
    assert detail in reference_problem(result, CHECK)


def test_failed_reference_is_never_a_match():
    assert reference_problem(BuildResult(Outcome.SCRIPT_ERROR), CHECK)


def test_timeout_and_memory_outcomes(run, tmp_path):
    result, out = run("while True: pass", wall_s=4)
    assert result.outcome is Outcome.TIMEOUT
    out.rename(tmp_path / "first")
    result, _ = run("raise MemoryError")
    assert result.outcome is Outcome.MEMORY_LIMIT


@pytest.mark.parametrize("ending", ["os._exit(0)", "sys.exit(0)"])
def test_symlinked_step(run, ending):
    result, out = run(
        "import os, sys\nos.symlink('/etc/hostname', sys.argv[2] + '/model.step')\n" + ending
    )
    assert result.outcome in (Outcome.NO_RESULT, Outcome.SCRIPT_ERROR)
    assert not (out / "generated.step").exists()


@pytest.mark.parametrize(
    ("view", "right_up"), [("top", (1, 2)), ("front", (1, 3)), ("right", (2, 3))]
)
def test_view_axes(view, right_up):
    assert to_view(view, (1, 2, 3))[:2] == pytest.approx(right_up)


def test_isometric_view_is_upright_and_from_the_front_right():
    assert to_view("iso", (0, 0, 1))[1] > 0  # Z points up the page
    assert to_view("iso", (0, 0, 1))[0] == pytest.approx(0)
    toward_viewer = [to_view("iso", p)[2] for p in ((1, 0, 0), (0, -1, 0), (0, 0, 1))]
    assert all(depth > 0 for depth in toward_viewer)


CHECK = {"volume_mm3": 10_000.0, "bbox_mm": [0.0, 0.0, 0.0, 100.0, 10.0, 10.0]}


@pytest.mark.parametrize(
    ("volume", "xmax", "expected"),
    [
        (10_000.0, 100.0, ""),
        (10_009.0, 100.009, ""),
        (10_011.0, 100.0, "volume"),
        (9_989.0, 100.0, "volume"),
        (10_000.0, 100.011, "bounding box"),
    ],
)
def test_mismatch_tolerances(volume, xmax, expected):
    measured = Measurements(1, True, volume, [0, 0, 0, xmax, 10, 10])
    problem = mismatch(measured, CHECK)
    assert expected in problem
    assert bool(problem) is bool(expected)
