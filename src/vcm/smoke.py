"""Run every selected part once, keeping each result so a stopped run can continue."""

import hashlib
import json
import subprocess
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from vcm import codex, dataset
from vcm.build import build, reference_problem
from vcm.convert import InputError, convert, write_json
from vcm.report import write_report
from vcm.sandbox import Limits, require_tools


class ReferenceMismatch(Exception):
    """A reference model doesn't match its published size, so the pipeline is at fault."""


def _git(*args: str) -> str:
    here = Path(__file__).parent
    return subprocess.run(
        ["git", *args], cwd=here, capture_output=True, text=True, check=True
    ).stdout.strip()


def _settings(parts: list[dataset.Part], sources: Path, codex_bin: str) -> dict:
    """Everything that must stay the same from a run's first part to its last."""
    part_list = json.dumps([asdict(p) for p in parts], sort_keys=True)
    drawings = hashlib.sha256()
    for part in parts:
        drawings.update(hashlib.sha256((sources / part.id / "drawing.png").read_bytes()).digest())
    return {
        **codex.settings(codex_bin),
        "limits": asdict(Limits()),
        "cadquery": version("cadquery"),
        "dataset_revision": dataset.REVISION,
        "drawings_sha256": drawings.hexdigest(),
        "parts_sha256": hashlib.sha256(part_list.encode()).hexdigest(),
    }


def _start(runs: Path, parts: list[dataset.Part], settings: dict) -> Path:
    run = runs / datetime.now().strftime("%Y-%m-%d-%H%M%S")
    run.mkdir(parents=True)
    record = {
        "settings": settings,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "parts": [asdict(p) for p in parts],
    }
    write_json(run / "run.json", record)
    return run


def _check_unchanged(run: Path, settings: dict) -> None:
    if not (run / "run.json").is_file():
        raise InputError(f"{run} is not a smoke run")
    before = json.loads((run / "run.json").read_text())["settings"]
    if changed := sorted(k for k in before | settings if before.get(k) != settings.get(k)):
        raise InputError(
            f"can't continue {run}: {', '.join(changed)} changed since it started. "
            "Start a new run instead."
        )


def _set_aside_interrupted(folder: Path) -> None:
    leftovers = [p for p in folder.iterdir() if not p.name.startswith("interrupted-")]
    if leftovers:
        number = 1 + sum(p.name.startswith("interrupted-") for p in folder.iterdir())
        aside = folder / f"interrupted-{number}"
        aside.mkdir()
        for path in leftovers:
            path.rename(aside / path.name)


def _run_part(source: Path, folder: Path, codex_bin: str) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    _set_aside_interrupted(folder)
    reference = build(source / "reference.py", folder, "reference")
    check = json.loads((source / "meta.json").read_text())["check"]
    problem = reference_problem(reference, check)
    if problem:
        raise ReferenceMismatch(f"reference model for {source.name} is wrong: {problem}")
    write_json(folder / "reference.json", asdict(reference.measurements))
    return convert(source / "drawing.png", folder, codex_bin)


def run_smoke(
    parts: list[dataset.Part],
    sources: Path,
    runs: Path,
    resume: Path | None = None,
    codex_bin: str = "codex",
) -> Path:
    """Convert each part once and write the report, even if the run stops early."""
    require_tools()
    settings = _settings(parts, sources, codex_bin)
    if resume:
        _check_unchanged(resume, settings)
    run = resume or _start(runs, parts, settings)
    print(f"run folder: {run}", flush=True)
    try:
        for number, part in enumerate(parts, 1):
            folder = run / "parts" / part.id
            label = f"[{number}/{len(parts)}] {part.id}"
            if (folder / "result.json").exists():
                print(f"{label}: already done", flush=True)
                continue
            # Codex can update itself between parts.
            _check_unchanged(run, _settings(parts, sources, codex_bin))
            print(f"{label}: working", flush=True)
            result = _run_part(sources / part.id, folder, codex_bin)
            detail = f" ({result['detail']})" if result["detail"] else ""
            print(f"{label}: {result['outcome']}{detail}, {result['seconds']:.0f} s", flush=True)
        _check_unchanged(run, _settings(parts, sources, codex_bin))
    except (codex.RunPaused, KeyboardInterrupt):
        print(f"continue later with: vcm smoke --resume {run}", flush=True)
        raise
    finally:
        write_report(run)
    return run
