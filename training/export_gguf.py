"""Merge a trained Qwen3.5 LoRA adapter and export GGUF + mmproj + Ollama Modelfile."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from vcm import sft_ollama


def _collect_gguf_outputs(out_dir: Path) -> None:
    """Move GGUF files from Unsloth's sibling ``<out_dir>_gguf`` directory into ``out_dir``."""
    if any(out_dir.glob("*.gguf")):
        return
    sibling = out_dir.parent / f"{out_dir.name}_gguf"
    if not sibling.is_dir():
        return
    for gguf in sorted(sibling.glob("*.gguf")):
        dest = out_dir / gguf.name
        if not dest.exists():
            shutil.move(str(gguf), str(dest))


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_export_inputs(
    *,
    train_run: Path | None,
    adapter_dir: Path | None,
    quantization: str | None,
) -> tuple[Path, str, dict]:
    """Resolve adapter path, GGUF quantization method, and provenance metadata."""
    meta: dict = {}
    if train_run is not None:
        record = json.loads(train_run.read_text())
        meta = {
            "train_run": str(train_run),
            "train_git_commit": record.get("git_commit"),
            "base_model": record.get("config", {}).get("model_name"),
            "dataset_preset": record.get("dataset_info", {}).get("preset"),
            "dataset_sha256": record.get("dataset_info", {}).get("sha256"),
            "finetune_vision_layers": record.get("config", {}).get("finetune_vision_layers"),
        }
        resolved_adapter = adapter_dir or Path(record["adapter_dir"])
        resolved_quant = quantization or record.get("config", {}).get("gguf_quantization", "q8_0")
        return resolved_adapter, resolved_quant, meta
    if adapter_dir is None:
        raise ValueError("pass either --train-run or --adapter")
    return adapter_dir, quantization or "q8_0", meta


def export_checkpoint(
    adapter_dir: Path,
    out_dir: Path,
    *,
    quantization: str = "q8_0",
    save_merged_16bit: bool = False,
    provenance: dict | None = None,
) -> dict:
    """Merge LoRA weights and export GGUF (+ optional 16-bit HF weights for vLLM)."""
    from unsloth import FastVisionModel

    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"adapter directory not found: {adapter_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastVisionModel.from_pretrained(
        str(adapter_dir),
        load_in_4bit=False,
    )

    merged_dir: Path | None = None
    if save_merged_16bit:
        merged_dir = out_dir / "merged_16bit"
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")

    model.save_pretrained_gguf(
        str(out_dir),
        tokenizer,
        quantization_method=quantization,
    )
    _collect_gguf_outputs(out_dir)

    model_gguf, mmproj_gguf = sft_ollama.find_gguf_files(out_dir)
    modelfile_written = False
    warning = ""
    if mmproj_gguf is not None:
        sft_ollama.write_modelfile(out_dir, require_mmproj=True)
        modelfile_written = True
    else:
        warning = (
            "No mmproj*.gguf was produced by save_pretrained_gguf. "
            "Export the vision projector (mmproj) from merged_16bit via llama.cpp "
            "convert_hf_to_gguf.py --mmproj before importing into Ollama."
        )

    info = {
        "adapter_dir": str(adapter_dir),
        "quantization": quantization,
        "model_gguf": model_gguf.name,
        "model_gguf_sha256": _sha256_file(model_gguf),
        "mmproj_gguf": mmproj_gguf.name if mmproj_gguf else None,
        "mmproj_gguf_sha256": _sha256_file(mmproj_gguf) if mmproj_gguf else None,
        "merged_16bit_dir": str(merged_dir) if merged_dir else None,
        "modelfile_written": modelfile_written,
        "warning": warning,
        "provenance": provenance or {},
    }
    (out_dir / "export_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter and export GGUF + Ollama Modelfile."
    )
    parser.add_argument("--train-run", type=Path, help="Path to train_run.json from train_sft.py")
    parser.add_argument("--adapter", type=Path, help="Direct path to saved LoRA adapter directory")
    parser.add_argument("--out", type=Path, required=True, help="Export output directory")
    parser.add_argument("--quantization", help="GGUF quantization (e.g. q8_0, q4_k_m, f16)")
    parser.add_argument(
        "--save-merged-16bit",
        action="store_true",
        help="Also save merged 16-bit HF weights for direct vLLM / llama-server evaluation",
    )
    args = parser.parse_args(argv)
    adapter_dir, quant, provenance = resolve_export_inputs(
        train_run=args.train_run,
        adapter_dir=args.adapter,
        quantization=args.quantization,
    )
    info = export_checkpoint(
        adapter_dir,
        args.out,
        quantization=quant,
        save_merged_16bit=args.save_merged_16bit,
        provenance=provenance,
    )
    print(f"exported {info['model_gguf']} (mmproj={info['mmproj_gguf']}) to {args.out}")
    if info["warning"]:
        print(f"warning: {info['warning']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
