"""Turn a CadQuery script into a validated, measured and rendered STEP model."""

import json
import shutil
import signal
import stat
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from vcm.sandbox import Limits, SandboxResult, run_worker
from vcm.workers import run_script
from vcm.workers.inspect_step import VIEWS


class Outcome(StrEnum):
    OK = "ok"
    MODEL_CALL_FAILED = "model_call_failed"
    BAD_RESPONSE = "bad_response"
    TOOL_USE = "tool_use"
    SCRIPT_ERROR = "script_error"
    TIMEOUT = "timeout"
    MEMORY_LIMIT = "memory_limit"
    NO_RESULT = "no_result"
    INVALID_SOLID = "invalid_solid"


@dataclass(frozen=True)
class Measurements:
    solid_count: int
    valid: bool
    volume_mm3: float
    bbox_mm: list[float]  # xmin, ymin, zmin, xmax, ymax, zmax as the script placed it


@dataclass(frozen=True)
class BuildResult:
    outcome: Outcome
    detail: str = ""
    measurements: Measurements | None = None
    note: str = ""  # a problem on our side that doesn't change the outcome


def _is_regular_file(path: Path) -> bool:
    """False for symlinks: a script could otherwise point us at a host file."""
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except FileNotFoundError:
        return False


def _last_line(log: Path) -> str:
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 4096))
        lines = f.read().decode(errors="replace").splitlines()
    return next((line.strip()[:500] for line in reversed(lines) if line.strip()), "")


def _ending(exit_code: int) -> str:
    """Explain a process that died without printing anything."""
    number = exit_code - 128 if exit_code > 128 else -exit_code
    if number in set(signal.Signals):
        return f"crashed with {signal.Signals(number).name}"
    return f"ended with exit code {exit_code}"


def _failure(result: SandboxResult, log: Path, limits: Limits) -> BuildResult | None:
    if result.timed_out:
        return BuildResult(Outcome.TIMEOUT, f"stopped after {limits.wall_s:g} s")
    if result.oom or result.exit_code == run_script.OUT_OF_MEMORY:
        return BuildResult(Outcome.MEMORY_LIMIT, f"needed more than {limits.memory_mb} MB")
    if result.exit_code == run_script.NO_RESULT:
        return BuildResult(Outcome.NO_RESULT, _last_line(log))
    if result.exit_code != 0:
        return BuildResult(Outcome.SCRIPT_ERROR, _last_line(log) or _ending(result.exit_code))
    return None


def explain_failure(result: SandboxResult, log: Path, limits: Limits) -> str:
    """Why one of our own workers failed, or "" if it didn't."""
    failure = _failure(result, log, limits)
    return failure.detail if failure else ""


def build(script: Path, out: Path, side: str, limits: Limits | None = None) -> BuildResult:
    """Run script, then validate, measure and render its result into out/<side>*."""
    limits = limits or Limits()
    kept_script, step, log = (out / f"{side}{ext}" for ext in (".py", ".step", ".log"))
    if script != kept_script:
        shutil.copyfile(script, kept_script)

    exact = out / f"{side}.brep"
    exact.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="vcm-") as tmp:
        ran = Path(tmp, "ran")
        ran.mkdir()
        if failure := _failure(
            run_worker("run_script", kept_script, ran, log, limits), log, limits
        ):
            return failure
        if not _is_regular_file(ran / "model.step"):
            return BuildResult(Outcome.NO_RESULT, "the script ended without producing a model")
        shutil.copyfile(ran / "model.step", step)
        if _is_regular_file(ran / "model.brep"):
            shutil.copyfile(ran / "model.brep", exact)

    last = _last_line(log)
    note = last if last.startswith(run_script.WARNING) else ""
    if exact.exists():
        # The solid itself comes first, because a STEP file can come back different.
        result = _inspect(exact, out, side, limits, note)
        if result.outcome is Outcome.OK:
            return result
        exact.unlink()
    # OpenCascade sometimes repairs a faulty solid on its way through a STEP file.
    return _inspect(step, out, side, limits, note)


def _inspect(model: Path, out: Path, side: str, limits: Limits, note: str) -> BuildResult:
    """Measure and draw a saved model, and decide whether it is one valid solid."""
    with tempfile.TemporaryDirectory(prefix="vcm-") as tmp:
        inspected, log = Path(tmp), out / f"{side}-inspect.log"
        ran = run_worker("inspect_step", model, inspected, log, limits)
        failure = explain_failure(ran, log, limits)
        if not (inspected / "measurements.json").exists():
            return BuildResult(Outcome.INVALID_SOLID, f"inspection failed: {failure}")
        measured = Measurements(**json.loads((inspected / "measurements.json").read_text()))
        if failure:
            note = "; ".join(filter(None, (note, f"some views could not be drawn: {failure}")))
        for view in VIEWS:
            if (inspected / f"{view}.svg").exists():
                shutil.copyfile(inspected / f"{view}.svg", out / f"{side}-{view}.svg")

    if measured.solid_count != 1:
        problem = f"expected 1 solid, found {measured.solid_count} solids"
    elif not measured.valid:
        problem = "the solid fails OpenCascade's validity check"
    elif measured.volume_mm3 <= 0:
        problem = f"the solid's volume is {measured.volume_mm3:g} mm³"
    else:
        return BuildResult(Outcome.OK, "", measured, note)
    return BuildResult(Outcome.INVALID_SOLID, problem, measured, note)


def mismatch(measured: Measurements, check: dict) -> str:
    """Why a reference build disagrees with DraftForge's published values, or ""."""
    volume = check["volume_mm3"]
    if abs(measured.volume_mm3 - volume) > 0.001 * volume:
        return f"volume is {measured.volume_mm3:.3f} mm³, published {volume:.3f}"
    if any(abs(a - b) > 0.01 for a, b in zip(measured.bbox_mm, check["bbox_mm"], strict=True)):
        box = [round(v, 3) for v in measured.bbox_mm]
        return f"bounding box is {box}, published {check['bbox_mm']}"
    return ""


def reference_problem(result: BuildResult, check: dict) -> str:
    """Why a reference model can't be trusted, or "" when it was built and matches."""
    if result.outcome is not Outcome.OK:
        return f"{result.outcome}: {result.detail}"
    return mismatch(result.measurements, check)
