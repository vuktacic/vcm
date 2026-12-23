"""Verify turns: show a model what its own solid measures, so it can fix what the drawing
contradicts.

The summary is taken from the generated solid only. A reference is never read here, because a
real drawing doesn't come with one.
"""

import tempfile
from pathlib import Path

from vcm.build import explain_failure
from vcm.check import GEOMETRY, LIMITS, best_file
from vcm.sandbox import run_worker

SOLID_SUMMARY = Path(__file__).with_name("solid_summary.py")
MODULES = (GEOMETRY, SOLID_SUMMARY)


def summarize_generated(out: Path) -> str:
    """The text summary of out's generated solid, or "" if it couldn't be measured."""
    solid = best_file(out, "generated")
    if not solid.exists():
        return ""
    log = out / "generated-summary.log"
    with tempfile.TemporaryDirectory(prefix="vcm-") as tmp:
        ran = run_worker("summarize_solid", solid, Path(tmp), log, LIMITS, modules=MODULES)
        if explain_failure(ran, log, LIMITS) or not Path(tmp, "summary.txt").exists():
            return ""
        text = Path(tmp, "summary.txt").read_text()
    (out / "generated-summary.txt").write_text(text)
    return text


def format_verify_message(summary: str) -> str:
    """Ask the model to check its solid's measurements against the drawing."""
    return "\n\n".join(
        [
            "Your script ran and built one valid solid. This is what it measures:",
            summary,
            "Compare every number above with the dimensions printed on the drawing, "
            "including which edge or feature each dimension is measured from. "
            "If everything matches the drawing, return the same script unchanged. "
            "If anything differs, fix it and return the complete corrected JSON object.",
        ]
    )


def scripts_match(a: str | None, b: str | None) -> bool:
    """Whether two scripts are the same apart from whitespace at line ends."""
    if a is None or b is None:
        return False
    return _tidy(a) == _tidy(b)


def _tidy(script: str) -> str:
    return "\n".join(line.rstrip() for line in script.strip().splitlines())
