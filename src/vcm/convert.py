"""One drawing in, one CadQuery script and STEP model (or a named failure) out."""

import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from vcm.build import BuildResult, Outcome, build
from vcm.codex import Codex
from vcm.model import Model
from vcm.sandbox import require_tools

SIGNATURES = {b"\x89PNG\r\n\x1a\n": ".png", b"\xff\xd8\xff": ".jpg"}


class InputError(Exception):
    """The drawing or output folder can't be used."""


def image_suffix(path: Path) -> str:
    """ ".png" or ".jpg" from the file's contents; its name may be wrong."""
    if not path.is_file():
        raise InputError(f"drawing not found: {path}")
    with path.open("rb") as f:
        start = f.read(16)
    for signature, suffix in SIGNATURES.items():
        if start.startswith(signature):
            return suffix
    if start.startswith(b"%PDF"):
        raise InputError(f"{path} is a PDF, which isn't supported yet; export the page as PNG")
    raise InputError(f"{path} is not a PNG or JPEG image")


def write_json(path: Path, data: dict) -> None:
    """Write atomically, so a file that exists is always complete."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)


def convert(drawing: Path, out: Path, model: Model | None = None) -> dict:
    """Convert drawing into out. result.json is written last and marks completion."""
    started = time.monotonic()
    suffix = image_suffix(drawing)
    require_tools()
    model = model or Codex()
    settings = model.settings()
    out.mkdir(parents=True, exist_ok=True)
    kept_drawing = out / f"drawing{suffix}"
    shutil.copyfile(drawing, kept_drawing)

    asked = time.monotonic()
    reply = model.generate(kept_drawing, out)
    model_seconds = time.monotonic() - asked
    if reply.outcome is Outcome.OK:
        script = out / "generated.py"
        script.write_text(reply.script)
        built = build(script, out, "generated")
    else:
        built = BuildResult(reply.outcome, reply.detail)

    result = {
        "outcome": built.outcome,
        "detail": built.detail,
        "note": built.note,
        "unresolved": reply.unresolved,
        "usage": reply.usage,
        "seconds": round(time.monotonic() - started, 1),
        "model_seconds": round(model_seconds, 1),
        "measurements": asdict(built.measurements) if built.measurements else None,
        "settings": settings,
    }
    write_json(out / "result.json", result)
    return result
