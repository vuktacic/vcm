"""Convert every selected part once, keeping each result so a stopped run can continue."""

import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from vcm import dataset, model
from vcm.build import build, reference_problem
from vcm.check import best_file, check_pair, checker_version, measure_error
from vcm.codex import Codex
from vcm.convert import InputError, convert, write_json
from vcm.model import Model, RunPaused
from vcm.report import write_report
from vcm.sandbox import Limits, require_tools


class ReferenceMismatch(Exception):
    """A reference model doesn't match its published size, so the pipeline is at fault."""


def _git(*args: str) -> str:
    here = Path(__file__).parent
    return subprocess.run(
        ["git", *args], cwd=here, capture_output=True, text=True, check=True
    ).stdout.strip()


def _settings(
    parts: list[dataset.Part],
    sources: Path,
    tested: Model,
    max_repairs: int = 0,
    verify: bool = False,
) -> dict:
    """Everything that must stay the same from a run's first part to its last."""
    part_list = json.dumps([asdict(p) for p in parts], sort_keys=True)
    drawings = hashlib.sha256()
    for part in parts:
        drawings.update(hashlib.sha256((sources / part.id / "drawing.png").read_bytes()).digest())
    base = {
        **tested.settings(),
        "limits": asdict(Limits()),
        "cadquery": version("cadquery"),
        "dataset_revision": dataset.REVISION,
        "drawings_sha256": drawings.hexdigest(),
        "parts_sha256": hashlib.sha256(part_list.encode()).hexdigest(),
    }
    if max_repairs > 0:
        base["max_repairs"] = max_repairs
    if verify:
        base["verify"] = True
    return base


def _start(
    runs: Path, parts: list[dataset.Part], settings: dict, kind: str, benchmark: str | None
) -> Path:
    run = runs / datetime.now().strftime("%Y-%m-%d-%H%M%S")
    run.mkdir(parents=True)
    record = {
        "kind": kind,
        "benchmark": benchmark,
        "settings": settings,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "checker": checker_version(),
        "parts": [asdict(p) for p in parts],
    }
    # The exact question, so the run can be understood without this version of the code.
    shutil.copyfile(model.PROMPT, run / "prompt.md")
    shutil.copyfile(model.SCHEMA, run / "response.schema.json")
    write_json(run / "run.json", record)
    return run


def _require_run(run: Path, kind: str) -> None:
    record = run / "run.json"
    # Runs made before there were two kinds are all smoke runs.
    if not record.is_file() or json.loads(record.read_text()).get("kind", "smoke") != kind:
        raise InputError(f"{run} is not {'an' if kind == 'eval' else 'a'} {kind} run")


def _check_unchanged(run: Path, settings: dict) -> None:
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


def _run_part(
    source: Path,
    run: Path,
    settings: dict,
    tested: Model,
    max_repairs: int = 0,
    verify: bool = False,
) -> dict:
    """Convert one part, rejecting the result if the model changed since the run started."""
    folder = run / "parts" / source.name
    folder.mkdir(parents=True, exist_ok=True)
    _set_aside_interrupted(folder)
    check = json.loads((source / "meta.json").read_text())["check"]
    _build_reference(source / "reference.py", folder, check)
    result = convert(source / "drawing.png", folder, tested, max_repairs=max_repairs, verify=verify)
    try:
        _check_unchanged(run, {**settings, **result["settings"]})
    except InputError:
        (folder / "result.json").rename(folder / "rejected-result.json")
        raise
    return result


def _check_part(folder: Path) -> Path:
    """Compare the part with its reference. An earlier check is kept, under another name."""
    reference, generated = best_file(folder, "reference"), best_file(folder, "generated")
    outcome = json.loads((folder / "result.json").read_text())["outcome"]
    if outcome == "ok":
        checked = check_pair(reference, generated, folder / "check.log")
    else:
        # Nothing to compare, but the reference's holes still count as missed.
        checked = check_pair(reference, reference, folder / "check.log")
        if checked["status"] == "checked":
            checked = {"status": "no_solid", "holes_missed": checked["holes_matched"]}
    error = None
    if checked["status"] == "checked":
        error = measure_error(folder, checked["rotation"])
    current = folder / "check.json"
    if current.exists():
        _keep_copy(current)
    write_json(
        current,
        {
            **checked,
            "error": error,
            **checker_version(),
            "checker_commit": _git("rev-parse", "HEAD"),
        },
    )
    return folder


def _keep_copy(path: Path) -> None:
    number = 1 + len(list(path.parent.glob(f"{path.stem}-*.json")))
    shutil.copyfile(path, path.with_name(f"{path.stem}-{number}.json"))


def _build_reference(script: Path, folder: Path, check: dict) -> None:
    built = build(script, folder, "reference")
    if problem := reference_problem(built, check):
        raise ReferenceMismatch(f"reference model for {folder.name} is wrong: {problem}")
    write_json(folder / "reference.json", asdict(built.measurements))


def _rebuild_part(folder: Path, sources: Path) -> None:
    """Run the saved scripts again. The earlier result is kept, under another name."""
    check = json.loads((sources / folder.name / "meta.json").read_text())["check"]
    _build_reference(folder / "reference.py", folder, check)
    if not (folder / "generated.py").exists():
        return  # the model gave no script
    built = build(folder / "generated.py", folder, "generated")
    result = json.loads((folder / "result.json").read_text())
    _keep_copy(folder / "result.json")
    result |= {
        "outcome": built.outcome,
        "detail": built.detail,
        "note": built.note,
        "measurements": asdict(built.measurements) if built.measurements else None,
        "rebuilt_commit": _git("rev-parse", "HEAD"),
    }
    write_json(folder / "result.json", result)


def rescore(run: Path, rebuild_from: Path | None = None) -> None:
    """Check every converted part again. Never calls the model.

    With rebuild_from, the folder of source parts, the saved scripts are run again first.
    """
    _require_run(run, "eval")
    require_tools()
    parts = json.loads((run / "run.json").read_text())["parts"]
    folders = [run / "parts" / p["id"] for p in parts]
    folders = [f for f in folders if (f / "result.json").exists()]

    def again(folder: Path) -> Path:
        if rebuild_from:
            _rebuild_part(folder, rebuild_from)
        return _check_part(folder)

    try:
        with ThreadPoolExecutor(4) as pool:
            for number, folder in enumerate(pool.map(again, folders), 1):
                print(f"[{number}/{len(folders)}] {folder.name}: checked again", flush=True)
    finally:
        write_report(run)


def run_parts(
    parts: list[dataset.Part],
    sources: Path,
    runs: Path,
    resume: Path | None = None,
    tested: Model | None = None,
    kind: str = "smoke",
    benchmark: str | None = None,
    max_repairs: int = 0,
    verify: bool = False,
) -> Path:
    """Convert each part once and write the report, even if the run stops early.

    An "eval" run also checks each part against its reference.
    """
    require_tools()
    tested = tested or Codex()
    if resume:
        _require_run(resume, kind)
    settings = _settings(parts, sources, tested, max_repairs=max_repairs, verify=verify)
    if resume:
        _check_unchanged(resume, settings)
    run = resume or _start(runs, parts, settings, kind, benchmark)
    print(f"run folder: {run}", flush=True)
    try:
        for number, part in enumerate(parts, 1):
            folder = run / "parts" / part.id
            label = f"[{number}/{len(parts)}] {part.id}"
            if (folder / "result.json").exists():
                print(f"{label}: already converted", flush=True)
            else:
                # Codex can update itself, and drawings can be edited, between parts.
                _check_unchanged(
                    run, _settings(parts, sources, tested, max_repairs=max_repairs, verify=verify)
                )
                print(f"{label}: working", flush=True)
                result = _run_part(
                    sources / part.id,
                    run,
                    settings,
                    tested,
                    max_repairs=max_repairs,
                    verify=verify,
                )
                detail = f" ({result['detail']})" if result["detail"] else ""
                repaired = (
                    f" [repaired x{result['repairs_used']}]" if result.get("repairs_used") else ""
                )
                outcome = f"{result['outcome']}{detail}{repaired}, {result['seconds']:.0f} s"
                print(f"{label}: {outcome}", flush=True)
            if kind == "eval" and not (folder / "check.json").exists():
                _check_part(folder)
    except (RunPaused, KeyboardInterrupt):
        print(f"continue later with: vcm {kind} --resume {run}", flush=True)
        raise
    finally:
        write_report(run)
    return run
