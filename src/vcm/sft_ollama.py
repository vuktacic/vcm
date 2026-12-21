"""Generate baseline-matched Qwen3.5 Modelfiles and import exported GGUFs into Ollama."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from vcm.convert import InputError

# Exact sampling and renderer settings shipped by Ollama's qwen3.5:2b / qwen3.5:4b baselines.
QWEN35_PARAMETERS = (
    ("temperature", "1"),
    ("top_k", "20"),
    ("top_p", "0.95"),
    ("presence_penalty", "1.5"),
)
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def find_gguf_files(export_dir: Path) -> tuple[Path, Path | None]:
    """Locate the primary model GGUF and optional vision projector (mmproj) GGUF."""
    if not export_dir.is_dir():
        raise InputError(f"export folder not found: {export_dir}")
    ggufs = sorted(export_dir.glob("*.gguf"))
    mmprojs = [p for p in ggufs if "mmproj" in p.name.lower()]
    models = [p for p in ggufs if "mmproj" not in p.name.lower()]
    if len(models) != 1:
        raise InputError(
            f"expected exactly 1 model .gguf in {export_dir}, found {len(models)}: "
            f"{[p.name for p in models]}"
        )
    if len(mmprojs) > 1:
        raise InputError(
            f"expected at most 1 mmproj .gguf in {export_dir}, found {[p.name for p in mmprojs]}"
        )
    return models[0], (mmprojs[0] if mmprojs else None)


def render_modelfile(
    model_gguf: Path,
    mmproj_gguf: Path | None,
    *,
    relative_to: Path | None = None,
) -> str:
    """Render an Ollama Modelfile matching the baseline Qwen3.5 vision configuration."""

    def _ref(path: Path) -> str:
        if relative_to is not None:
            return f"./{path.relative_to(relative_to).as_posix()}"
        return path.as_posix()

    lines = [f"FROM {_ref(model_gguf)}"]
    if mmproj_gguf is not None:
        lines.append(f"FROM {_ref(mmproj_gguf)}")
    lines.extend(
        [
            "TEMPLATE {{ .Prompt }}",
            "RENDERER qwen3.5",
            "PARSER qwen3.5",
        ]
    )
    for key, value in QWEN35_PARAMETERS:
        lines.append(f"PARAMETER {key} {value}")
    return "\n".join(lines) + "\n"


def write_modelfile(export_dir: Path, *, require_mmproj: bool = True) -> Path:
    """Write Modelfile into export_dir after verifying the required GGUF files exist."""
    model_gguf, mmproj_gguf = find_gguf_files(export_dir)
    if require_mmproj and mmproj_gguf is None:
        raise InputError(
            f"no mmproj*.gguf found in {export_dir}; vision models need mmproj to read drawings. "
            "Export mmproj alongside the model GGUF, or pass --allow-no-mmproj for text-only tests."
        )
    modelfile = export_dir / "Modelfile"
    modelfile.write_text(render_modelfile(model_gguf, mmproj_gguf, relative_to=export_dir))
    return modelfile


def import_to_ollama(
    export_dir: Path,
    name: str,
    *,
    require_mmproj: bool = True,
    runner=subprocess.run,
) -> dict:
    """Register an exported GGUF directory in local Ollama and record import metadata."""
    if not TAG_RE.match(name):
        raise InputError(f"invalid Ollama model name: {name!r}")
    model_gguf, mmproj_gguf = find_gguf_files(export_dir)
    modelfile = write_modelfile(export_dir, require_mmproj=require_mmproj)
    try:
        completed = runner(
            ["ollama", "create", name, "-f", modelfile.name],
            cwd=export_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as error:
        raise InputError("`ollama` CLI not found in PATH") from error
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise InputError(f"ollama create failed ({completed.returncode}): {detail}")

    record = {
        "ollama_name": name,
        "model_gguf": model_gguf.name,
        "model_gguf_sha256": _sha256_file(model_gguf),
        "mmproj_gguf": mmproj_gguf.name if mmproj_gguf else None,
        "mmproj_gguf_sha256": _sha256_file(mmproj_gguf) if mmproj_gguf else None,
        "modelfile": modelfile.read_text(),
    }
    (export_dir / "ollama_import.json").write_text(json.dumps(record, indent=2) + "\n")
    return record
