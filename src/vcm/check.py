"""Check a generated STEP model against its reference, in the sandbox."""

import json
import shutil
import tempfile
from pathlib import Path

from vcm.build import explain_failure
from vcm.model import sha256
from vcm.sandbox import WORKERS, Limits, run_worker

LIMITS = Limits(wall_s=180)
GEOMETRY = Path(__file__).with_name("geometry.py")
MODULES = (GEOMETRY, WORKERS / "pair_files.py")


def best_file(folder: Path, name: str) -> Path:
    """The exact solid or, for parts saved before those were kept, the STEP file."""
    exact = folder / f"{name}.brep"
    return exact if exact.exists() else folder / f"{name}.step"


def check_pair(reference: Path, generated: Path, log: Path) -> dict:
    """The comparison as a dict, or why there is no verdict. A crash is never a verdict."""
    with tempfile.TemporaryDirectory(prefix="vcm-") as tmp:
        pair, out = Path(tmp, "pair"), Path(tmp, "out")
        pair.mkdir()
        out.mkdir()
        shutil.copyfile(reference, pair / f"reference{reference.suffix}")
        shutil.copyfile(generated, pair / f"generated{generated.suffix}")
        ran = run_worker("check_pair", pair, out, log, LIMITS, modules=MODULES)
        if failure := explain_failure(ran, log, LIMITS):
            return {"status": "not_checked", "detail": failure}
        return {"status": "checked", **json.loads((out / "check.json").read_text())}


def checker_version() -> dict:
    """Identifies the code and limits behind a verdict, whatever commit it sits in."""
    files = (*MODULES, WORKERS / "check_pair.py")
    return {
        "checker_sha256": sha256(*(f.read_text() for f in files)),
        "error_sha256": sha256((WORKERS / "measure_error.py").read_text()),
    }


def measure_error(folder: Path, rotation: list) -> dict | None:
    """How far a checked part is from its reference, or None if that couldn't be measured."""
    with tempfile.TemporaryDirectory(prefix="vcm-") as tmp:
        pair, out = Path(tmp, "pair"), Path(tmp, "out")
        pair.mkdir()
        out.mkdir()
        for name in ("reference", "generated"):
            exact = best_file(folder, name)
            shutil.copyfile(exact, pair / exact.name)
        (pair / "rotation.json").write_text(json.dumps(rotation))
        ran = run_worker("measure_error", pair, out, folder / "error.log", LIMITS, modules=MODULES)
        if explain_failure(ran, folder / "error.log", LIMITS):
            return None
        return json.loads((out / "error.json").read_text())


def overlap_text(iou: float | None) -> str:
    return "could not be measured" if iou is None else f"{iou:.4f}"


def describe(result: dict) -> str:
    """The verdicts and every problem, for the terminal."""
    if result["status"] != "checked":
        return f"not checked: {result['detail']}"
    shape = "correct" if result["shape_correct"] else "wrong"
    lines = [f"shape: {shape}" + (" (mirrored)" if result["mirrored"] else "")]
    if result["shape_correct"]:
        lines.append(f"orientation: {'correct' if result['orientation_correct'] else 'wrong'}")
    for requirement in result["requirements"]:
        verdict = "pass" if requirement["passed"] else "FAIL"
        lines.append(f"  {verdict}  {requirement['name'].replace('_', ' ')}")
        lines += [f"        {problem}" for problem in requirement["problems"]]
    lines.append(f"overlap: {overlap_text(result['iou'])}")
    return "\n".join(lines)
