"""One drawing in, one CadQuery script and STEP model (or a named failure) out."""

import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from vcm.build import BuildResult, Outcome, build
from vcm.codex import Codex
from vcm.model import REPAIRABLE_OUTCOMES, Model, ModelReply, format_repair_message
from vcm.sandbox import require_tools
from vcm.verify import format_verify_message, scripts_match, summarize_generated

SIGNATURES = {b"\x89PNG\r\n\x1a\n": ".png", b"\xff\xd8\xff": ".jpg"}
_ARCHIVE_FILES = ("response.json", "events.jsonl")


class InputError(Exception):
    """The drawing or output folder can't be used."""


def _read_log_tail(path: Path, max_bytes: int = 8192) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - max_bytes))
        return f.read().decode(errors="replace")


def _attempt_files(folder: Path) -> list[Path]:
    """Everything one attempt leaves behind: the reply, the script and its built solid."""
    found = [folder / name for name in _ARCHIVE_FILES] + sorted(folder.glob("generated*"))
    return [path for path in found if path.is_file()]


def _archive_attempt(out: Path, attempt: int) -> Path:
    folder = out / f"attempt-{attempt}"
    folder.mkdir(exist_ok=True)
    for src in _attempt_files(out):
        shutil.copyfile(src, folder / src.name)
    return folder


def _restore_attempt(folder: Path, out: Path) -> None:
    """Put an archived attempt back, dropping whatever the later attempt left."""
    for path in _attempt_files(out):
        path.unlink()
    for src in _attempt_files(folder):
        shutil.copyfile(src, out / src.name)


def _merge_usage(total: dict, extra: dict) -> dict:
    merged = dict(total)
    for key, val in extra.items():
        if isinstance(val, (int, float)) and isinstance(merged.get(key, 0), (int, float)):
            merged[key] = merged.get(key, 0) + val
        elif key not in merged:
            merged[key] = val
    return merged


def _run_reply(reply: ModelReply, out: Path) -> BuildResult:
    if reply.outcome is Outcome.OK:
        assert reply.script is not None
        script = out / "generated.py"
        script.write_text(reply.script)
        return build(script, out, "generated")
    return BuildResult(reply.outcome, reply.detail)


def _prior_assistant_text(out: Path, reply: ModelReply) -> str:
    resp_file = out / "response.json"
    if resp_file.is_file():
        text = resp_file.read_text()
        if text.strip():
            return text
    if reply.script is not None:
        return json.dumps({"script": reply.script, "unresolved": reply.unresolved})
    return ""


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


def convert(
    drawing: Path,
    out: Path,
    model: Model | None = None,
    *,
    max_repairs: int = 0,
    verify: bool = False,
) -> dict:
    """Convert drawing into out. result.json is written last and marks completion.

    When max_repairs > 0 and the model implements ``repair()``, repairable failures
    (script errors, invalid solids, missing result, bad response) are fed back with
    their Python/CadQuery traceback up to ``max_repairs`` times.

    With verify, a valid solid also gets a turn: the model is shown what its own solid measures
    and either returns the script unchanged, which ends the turns, or a corrected one. A
    correction that no longer builds a valid solid is undone.
    """
    if max_repairs < 0:
        raise InputError("--repairs must be non-negative")
    if verify and max_repairs < 1:
        raise InputError("--verify needs --repairs 1 or more")
    started = time.monotonic()
    suffix = image_suffix(drawing)
    require_tools()
    model = model or Codex()
    settings = dict(model.settings())
    if max_repairs > 0:
        settings["max_repairs"] = max_repairs
    if verify:
        settings["verify"] = True
    out.mkdir(parents=True, exist_ok=True)
    kept_drawing = out / f"drawing{suffix}"
    shutil.copyfile(drawing, kept_drawing)

    asked = time.monotonic()
    reply = model.generate(kept_drawing, out)
    model_seconds = time.monotonic() - asked
    total_usage = dict(reply.usage)
    built = _run_reply(reply, out)

    repair_history: list[dict] = []
    history: list[dict[str, str]] = []
    repairs_used = 0
    repair_fn = getattr(model, "repair", None)
    while repairs_used < max_repairs and callable(repair_fn):
        if built.outcome in REPAIRABLE_OUTCOMES:
            kind = "repair"
            log_tail = _read_log_tail(out / "generated.log")
            if not log_tail and built.outcome is Outcome.INVALID_SOLID:
                log_tail = _read_log_tail(out / "generated-inspect.log")
            message = format_repair_message(built.outcome, built.detail, log_tail)
        elif verify and built.outcome is Outcome.OK:
            kind = "verify"
            summary = summarize_generated(out)
            if not summary:
                break
            message = format_verify_message(summary)
        else:
            break
        attempt = repairs_used + 1
        entry = {"attempt": attempt, "kind": kind, "outcome": str(built.outcome)}
        entry["detail"] = built.detail
        repair_history.append(entry)
        prior_text = _prior_assistant_text(out, reply)
        archived = _archive_attempt(out, attempt)

        if prior_text:
            history.append({"role": "assistant", "content": prior_text})
        history.append({"role": "user", "content": message})

        asked = time.monotonic()
        previous_reply, previous_built = reply, built
        reply = repair_fn(kept_drawing, out, history=history)
        model_seconds += time.monotonic() - asked
        total_usage = _merge_usage(total_usage, reply.usage)
        repairs_used += 1
        if kind == "verify" and scripts_match(reply.script, previous_reply.script):
            entry["result"] = "kept"  # the solid on disk is already this script's
            built = previous_built
            break
        built = _run_reply(reply, out)
        if kind == "verify" and built.outcome is not Outcome.OK:
            entry["result"] = f"undone ({built.outcome})"
            undone = out / f"attempt-{attempt}-undone"
            undone.mkdir(exist_ok=True)
            for src in _attempt_files(out):
                shutil.copyfile(src, undone / src.name)
            _restore_attempt(archived, out)
            reply, built = previous_reply, previous_built
            break
        entry["result"] = "changed" if kind == "verify" else str(built.outcome)

    result: dict = {
        "outcome": built.outcome,
        "detail": built.detail,
        "note": built.note,
        "unresolved": reply.unresolved,
        "usage": total_usage,
        "seconds": round(time.monotonic() - started, 1),
        "model_seconds": round(model_seconds, 1),
        "measurements": asdict(built.measurements) if built.measurements else None,
        "settings": settings,
    }
    if max_repairs > 0:
        result["repairs_used"] = repairs_used
        result["repair_history"] = repair_history
    write_json(out / "result.json", result)
    return result
