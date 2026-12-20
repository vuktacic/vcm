"""Checking a pair of STEP files in the real sandbox."""

import cadquery as cq
import pytest

from vcm import check, cli
from vcm.sandbox import Limits


@pytest.fixture
def step(tmp_path):
    def _step(name, part):
        path = tmp_path / f"{name}.step"
        cq.exporters.export(part, str(path))
        return path

    return _step


def plate(hole=5):
    return cq.Workplane("XY").box(40, 30, 10).faces(">Z").workplane().center(8, 4).hole(hole)


def run(*files):
    return cli.main(["check", *map(str, files)])


def test_correct_part(step, capsys):
    assert run(step("a", plate()), step("b", plate())) == 0
    assert "shape: correct" in capsys.readouterr().out


def test_wrong_hole_is_explained(step, capsys):
    assert run(step("a", plate()), step("b", plate(hole=6))) == 1
    out = capsys.readouterr().out
    assert "shape: wrong" in out and "measured Ø6" in out


def test_wrong_orientation_is_not_a_wrong_shape(step, capsys):
    turned = plate().rotate((0, 0, 0), (1, 0, 0), 90)
    assert run(step("a", plate()), step("b", turned)) == 1
    out = capsys.readouterr().out
    assert "shape: correct" in out and "orientation: wrong" in out


def test_unusable_files(step, tmp_path, capsys):
    good = step("a", plate())
    assert run(good, tmp_path / "absent.step") == 2
    junk = tmp_path / "junk.step"
    junk.write_text("not a model")
    assert run(good, junk) == 2
    two = cq.Workplane().box(1, 1, 1).add(cq.Workplane().box(1, 1, 1).translate((5, 0, 0)))
    assert run(good, step("two", two.combine())) == 2


def test_timeout_is_not_a_verdict(step, tmp_path, monkeypatch):
    monkeypatch.setattr(check, "LIMITS", Limits(wall_s=0.2))
    a = step("a", plate())
    result = check.check_pair(a, a, tmp_path / "log")
    assert result == {"status": "not_checked", "detail": "stopped after 0.2 s"}


def test_crash_is_not_a_verdict(step, tmp_path):
    a, junk = step("a", plate()), tmp_path / "junk.step"
    junk.write_text("not a model")
    result = check.check_pair(a, junk, tmp_path / "log")
    assert result["status"] == "not_checked" and result["detail"]


def test_error_of_a_bent_bar_is_not_overstated(tmp_path):
    """OpenCascade's own distance search is up to millimetres wrong on this shape."""
    from test_geometry import crank

    bar = crank()
    for name, solid in (("reference", bar), ("generated", bar.translate((5, 0, 0)))):
        cq.exporters.export(cq.Workplane(obj=solid), str(tmp_path / f"{name}.step"))
    error = check.measure_error(tmp_path, [[1, 0, 0], [0, 0, 1]])
    assert error["surface_max_mm"] < 0.01
    assert error["volume_error_percent"] < 0.001
