"""Check a generated STEP model against its reference, in the sandbox."""

import json
import shutil
import tempfile
from pathlib import Path

from vcm.build import explain_failure
from vcm.sandbox import Limits, run_worker

LIMITS = Limits(wall_s=180)
GEOMETRY = Path(__file__).with_name("geometry.py")


def check_pair(reference: Path, generated: Path, log: Path) -> dict:
    """The comparison as a dict, or why there is no verdict. A crash is never a verdict."""
    with tempfile.TemporaryDirectory(prefix="vcm-") as tmp:
        pair, out = Path(tmp, "pair"), Path(tmp, "out")
        pair.mkdir()
        out.mkdir()
        shutil.copyfile(reference, pair / "reference.step")
        shutil.copyfile(generated, pair / "generated.step")
        ran = run_worker("check_pair", pair, out, log, LIMITS, modules=(GEOMETRY,))
        if failure := explain_failure(ran, log, LIMITS):
            return {"status": "not_checked", "detail": failure}
        return {"status": "checked", **json.loads((out / "check.json").read_text())}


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
