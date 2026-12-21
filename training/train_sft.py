"""Config-driven Unsloth / PyTorch LoRA trainer for Qwen3.5 vision models on DraftForge.

Supports:
  --dry-run   Validate config, bundle hashes, formatting, and length budget on CPU (no torch).
  --smoke     Run a short fixed-step benchmark recording VRAM, RAM, throughput, and GPU cost.
  (default)   Run full SFT with validation loss logging and full provenance in train_run.json.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import io
import json
import math
import resource
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vcm import model as vcm_model
from vcm import sft_data

# Reference cloud hourly prices (USD/hr, approximate) for smoke-test cost projection.
GPU_HOURLY_USD = {
    "local_rtx4050": 0.0,
    "gcp_t4": 0.35,
    "gcp_l4": 0.80,
    "gcp_a100_40gb": 1.80,
}

# Approximate vision patch area (28x28 px per Qwen3.5 visual token) + text char/token estimate.
APPROX_PX_PER_VISION_TOKEN = 28 * 28
APPROX_CHARS_PER_TOKEN = 3.5


@dataclass(frozen=True)
class TrainConfig:
    name: str
    target_hardware: str
    model_name: str
    load_in_4bit: bool = False
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    finetune_vision_layers: bool = True
    finetune_language_layers: bool = True
    finetune_attention_modules: bool = True
    finetune_mlp_modules: bool = True
    max_seq_length: int = 8192
    max_image_pixels: int | None = 2_150_000
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_train_epochs: float = 3.0
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    optim: str = "adamw_8bit"
    logging_steps: int = 5
    eval_steps: int = 50
    save_steps: int = 100
    smoke_max_steps: int = 20
    seed: int = 20261220
    gguf_quantization: str = "q8_0"


def load_config(path: Path) -> TrainConfig:
    data = json.loads(path.read_text())
    cfg = TrainConfig(**data)
    if cfg.lora_r <= 0 or cfg.lora_alpha <= 0:
        raise ValueError("lora_r and lora_alpha must be positive")
    if cfg.per_device_train_batch_size <= 0 or cfg.gradient_accumulation_steps <= 0:
        raise ValueError("batch size and gradient_accumulation_steps must be positive")
    if cfg.max_seq_length < 1024:
        raise ValueError("max_seq_length is too small for drawing + CadQuery scripts")
    if cfg.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    return cfg


def resize_dimensions(width: int, height: int, max_pixels: int | None) -> tuple[int, int]:
    """Compute aspect-preserving dimensions within max_pixels without ever upscaling."""
    if not max_pixels or width <= 0 or height <= 0 or width * height <= max_pixels:
        return width, height
    scale = math.sqrt(max_pixels / (width * height))
    return max(28, int(round(width * scale))), max(28, int(round(height * scale)))


def resize_for_budget(image: Any, max_pixels: int | None) -> Any:
    """Downscale a PIL image only if it exceeds max_pixels, preserving legibility via LANCZOS."""
    if not max_pixels:
        return image
    w, h = image.size
    new_w, new_h = resize_dimensions(w, h, max_pixels)
    if (new_w, new_h) == (w, h):
        return image
    from PIL import Image

    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def format_assistant_target(assistant_json: str, thinking: str = "") -> str:
    """Build assistant turn text matching Qwen3.5 thinking/no-thinking conventions."""
    thinking = (thinking or "").strip()
    if thinking:
        return f"<think>\n{thinking}\n</think>\n{assistant_json}"
    return assistant_json


def row_to_conversation(row: dict, image: Any) -> dict:
    """Convert one SFT bundle row into an Unsloth multimodal conversation dict."""
    target = format_assistant_target(row["assistant"], row.get("thinking", ""))
    return {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": row["system"]}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": row["prompt"]},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": target}]},
        ]
    }


def estimate_row_tokens(row: dict, max_image_pixels: int | None) -> int:
    """Rough upper-bound token estimate used in dry-run checks before GPU tokenization."""
    w, h = resize_dimensions(
        int(row.get("image_width") or 1600),
        int(row.get("image_height") or 1200),
        max_image_pixels,
    )
    vision_tokens = math.ceil((w * h) / APPROX_PX_PER_VISION_TOKEN)
    text_chars = (
        len(row["system"])
        + len(row["prompt"])
        + len(row.get("thinking") or "")
        + len(row["assistant"])
    )
    text_tokens = math.ceil(text_chars / APPROX_CHARS_PER_TOKEN) + 64
    return vision_tokens + text_tokens


def estimate_gpu_costs(sec_per_step: float, total_steps: int) -> dict[str, dict[str, float]]:
    """Project wall time and cloud GPU cost for a full run from smoke-test step timing."""
    hours = (sec_per_step * total_steps) / 3600.0
    return {
        gpu: {"estimated_hours": round(hours, 3), "estimated_usd": round(hours * rate, 2)}
        for gpu, rate in GPU_HOURLY_USD.items()
    }


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _effective_steps(num_rows: int, cfg: TrainConfig) -> int:
    eff_batch = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    steps_per_epoch = max(1, math.ceil(num_rows / eff_batch))
    return max(1, math.ceil(steps_per_epoch * cfg.num_train_epochs))


def dry_run(
    cfg: TrainConfig,
    dataset_dir: Path,
    out_dir: Path,
    *,
    check_prompt: bool = True,
) -> dict:
    """Validate config, bundle integrity, JSON targets, and length budget on CPU."""
    import pyarrow.parquet as pq

    info = sft_data.verify_bundle(dataset_dir, check_prompt=check_prompt)
    train_rows = pq.read_table(
        dataset_dir / "train.parquet",
        columns=[
            "id",
            "part_id",
            "family",
            "system",
            "prompt",
            "thinking",
            "assistant",
            "image_width",
            "image_height",
            "script_chars",
        ],
    ).to_pylist()
    val_rows = pq.read_table(
        dataset_dir / "val.parquet",
        columns=["id", "part_id", "family", "system", "prompt", "thinking", "assistant"],
    ).to_pylist()

    if not train_rows or not val_rows:
        raise ValueError("train.parquet and val.parquet must both be non-empty")

    est_tokens: list[int] = []
    over_budget_ids: list[str] = []
    for row in train_rows:
        script, unresolved = vcm_model.parse_reply(row["assistant"])
        if not script.strip() or unresolved != []:
            raise ValueError(f"unexpected assistant payload in {row['id']}")
        toks = estimate_row_tokens(row, cfg.max_image_pixels)
        est_tokens.append(toks)
        if toks > cfg.max_seq_length:
            over_budget_ids.append(row["id"])
    for row in val_rows:
        vcm_model.parse_reply(row["assistant"])

    sample_convo = row_to_conversation(train_rows[0], image="<PIL.Image placeholder>")
    est_tokens.sort()
    eff_steps = _effective_steps(len(train_rows), cfg)
    report = {
        "mode": "dry_run",
        "config": asdict(cfg),
        "dataset_dir": str(dataset_dir),
        "dataset_preset": info["preset"],
        "thinking_mode": info["thinking_mode"],
        "enable_thinking": info["thinking_mode"] != "none",
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "estimated_total_steps": eff_steps,
        "estimated_tokens": {
            "min": est_tokens[0],
            "median": est_tokens[len(est_tokens) // 2],
            "p95": est_tokens[int(0.95 * (len(est_tokens) - 1))],
            "max": est_tokens[-1],
        },
        "over_max_seq_length_count": len(over_budget_ids),
        "over_max_seq_length_sample": over_budget_ids[:10],
        "sample_roles": [m["role"] for m in sample_convo["messages"]],
        "dataset_sha256": info["sha256"],
        "prompt_sha256": info["prompt_sha256"],
        "schema_sha256": info["schema_sha256"],
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dry_run_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


class LazyVisionDataset(Sequence):
    """Sequence of multimodal conversations that decodes PIL images on the fly.

    Keeps only compressed PNG/JPEG bytes in a PyArrow table (~90 MB for 1,000 drawings
    instead of ~3.8 GB of uncompressed RGB buffers), preventing CPU RAM OOMs on 7.4 GB hosts.
    """

    def __init__(
        self,
        parquet_path: Path,
        max_image_pixels: int | None,
        *,
        limit: int | None = None,
    ) -> None:
        import pyarrow.parquet as pq

        table = pq.read_table(
            parquet_path,
            columns=["id", "system", "prompt", "thinking", "assistant", "image_bytes"],
        )
        if limit is not None:
            table = table.slice(0, min(limit, table.num_rows))
        self._table = table
        self._max_image_pixels = max_image_pixels
        self._cols = {name: table.column(name) for name in table.column_names}

    def __len__(self) -> int:
        return self._table.num_rows

    def _decode_one(self, idx: int) -> dict:
        from PIL import Image

        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        row = {
            "id": self._cols["id"][idx].as_py(),
            "system": self._cols["system"][idx].as_py(),
            "prompt": self._cols["prompt"][idx].as_py(),
            "thinking": self._cols["thinking"][idx].as_py(),
            "assistant": self._cols["assistant"][idx].as_py(),
        }
        raw = self._cols["image_bytes"][idx].as_py()
        with Image.open(io.BytesIO(raw)) as opened:
            img = opened.convert("RGB")
        img = resize_for_budget(img, self._max_image_pixels)
        return row_to_conversation(row, img)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self._decode_one(i) for i in range(*index.indices(len(self)))]
        return self._decode_one(index)


def _load_vision_examples(
    parquet_path: Path,
    max_image_pixels: int | None,
    *,
    limit: int | None = None,
) -> LazyVisionDataset:
    return LazyVisionDataset(parquet_path, max_image_pixels, limit=limit)


QWEN35_INSTRUCTION_PART = "<|im_start|>user\n"
# Verified against unsloth/Qwen3.5-2B/chat_template.jinja:
# - enable_thinking=False prefills `<|im_start|>assistant\n<think>\n\n</think>\n\n`
# - enable_thinking=True  prefills `<|im_start|>assistant\n<think>\n`
QWEN35_RESPONSE_PART_NO_THINK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN35_RESPONSE_PART_THINK = "<|im_start|>assistant\n<think>\n"


def response_part_for_mode(*, enable_thinking: bool) -> str:
    """Exact assistant prefix to mask up to for Qwen3.5 train_on_responses_only."""
    return QWEN35_RESPONSE_PART_THINK if enable_thinking else QWEN35_RESPONSE_PART_NO_THINK


def inspect_smoke_output(raw_text: str) -> dict:
    """Check whether a post-smoke sample reply is valid JSON and syntactically valid Python."""
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    result = {
        "valid_json": False,
        "valid_python_syntax": False,
        "assigns_result": False,
        "parse_error": "",
        "syntax_error": "",
    }
    try:
        script, _unresolved = vcm_model.parse_reply(text)
        result["valid_json"] = True
    except ValueError as err:
        result["parse_error"] = str(err)
        return result
    try:
        tree = ast.parse(script)
        result["valid_python_syntax"] = True
    except SyntaxError as err:
        result["syntax_error"] = f"line {err.lineno}: {err.msg}"
        return result
    result["assigns_result"] = any(
        isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "result" for t in node.targets)
        for node in ast.walk(tree)
    )
    return result


def _build_collator(
    model: Any,
    tokenizer: Any,
    *,
    enable_thinking: bool,
    max_seq_length: int,
) -> Any:
    from unsloth.trainer import UnslothVisionDataCollator

    sig = inspect.signature(UnslothVisionDataCollator.__init__)
    kwargs: dict[str, Any] = {}
    if "max_seq_length" in sig.parameters:
        kwargs["max_seq_length"] = max_seq_length
    if "train_on_responses_only" in sig.parameters:
        kwargs["train_on_responses_only"] = True
        if "instruction_part" in sig.parameters:
            kwargs["instruction_part"] = QWEN35_INSTRUCTION_PART
        if "response_part" in sig.parameters:
            kwargs["response_part"] = response_part_for_mode(enable_thinking=enable_thinking)
    if "chat_template_kwargs" in sig.parameters:
        kwargs["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    elif "enable_thinking" in sig.parameters:
        kwargs["enable_thinking"] = enable_thinking
    return UnslothVisionDataCollator(model, tokenizer, **kwargs)


def _verify_collator_masking(collator: Any, sample: dict) -> dict:
    """Fail fast before step 0 if response-only masking masks everything or nothing."""
    batch = collator([sample])
    labels = batch["labels"]
    total = int(labels.numel())
    masked = int((labels == -100).sum().item())
    supervised = total - masked
    if supervised <= 0:
        raise RuntimeError(
            "response-only masking left 0 supervised tokens — check response_part vs chat template"
        )
    if masked <= 0:
        raise RuntimeError("response-only masking masked 0 prompt tokens — check instruction_part")
    return {"total_tokens": total, "masked_tokens": masked, "supervised_tokens": supervised}


def _run_smoke_decode(
    model: Any,
    tokenizer: Any,
    sample: dict,
    *,
    enable_thinking: bool,
    out_dir: Path,
) -> dict:
    """Run one post-smoke inference decode on a validation drawing to verify end-to-end output."""
    import torch
    from unsloth import FastVisionModel

    FastVisionModel.for_inference(model)
    prompt_messages = sample["messages"][:2]
    image = prompt_messages[1]["content"][0]["image"]
    text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer(image, text, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            use_cache=True,
        )
    prompt_len = inputs["input_ids"].shape[1]
    decoded = tokenizer.decode(generated[0][prompt_len:], skip_special_tokens=True)
    (out_dir / "smoke_sample.txt").write_text(decoded)
    return {
        "output_chars": len(decoded),
        "sample_file": "smoke_sample.txt",
        **inspect_smoke_output(decoded),
    }


def run_training(
    cfg: TrainConfig,
    dataset_dir: Path,
    out_dir: Path,
    *,
    smoke: bool = False,
    max_steps_override: int | None = None,
    check_prompt: bool = True,
) -> dict:
    """Execute Unsloth LoRA fine-tuning (or smoke benchmark) on GPU."""
    # Lazy ML imports keep CPU dry-run and the core sandbox venv free of torch/unsloth.
    import torch
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel

    info = sft_data.verify_bundle(dataset_dir, check_prompt=check_prompt)
    enable_thinking = info["thinking_mode"] != "none"

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training; use --dry-run on CPU")

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)

    t0 = time.monotonic()
    model, tokenizer = FastVisionModel.from_pretrained(
        cfg.model_name,
        load_in_4bit=cfg.load_in_4bit,
        use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=cfg.finetune_vision_layers,
        finetune_language_layers=cfg.finetune_language_layers,
        finetune_attention_modules=cfg.finetune_attention_modules,
        finetune_mlp_modules=cfg.finetune_mlp_modules,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        random_state=cfg.seed,
        use_rslora=False,
    )

    train_data = _load_vision_examples(dataset_dir / "train.parquet", cfg.max_image_pixels)
    val_data = _load_vision_examples(
        dataset_dir / "val.parquet",
        cfg.max_image_pixels,
        limit=8 if smoke else None,
    )

    FastVisionModel.for_training(model)
    max_steps = (
        max_steps_override
        if max_steps_override is not None
        else (cfg.smoke_max_steps if smoke else -1)
    )
    bf16 = bool(torch.cuda.is_bf16_supported())

    sft_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=max_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type=cfg.lr_scheduler_type,
        optim=cfg.optim,
        fp16=not bf16,
        bf16=bf16,
        logging_steps=1 if smoke else cfg.logging_steps,
        eval_strategy="steps" if not smoke else "no",
        eval_steps=cfg.eval_steps,
        save_strategy="steps" if not smoke else "no",
        save_steps=cfg.save_steps,
        save_total_limit=3,
        seed=cfg.seed,
        report_to="none",
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=cfg.max_seq_length,
    )
    collator = _build_collator(
        model,
        tokenizer,
        enable_thinking=enable_thinking,
        max_seq_length=cfg.max_seq_length,
    )
    mask_check = _verify_collator_masking(collator, train_data[0])
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=collator,
        train_dataset=train_data,
        eval_dataset=val_data if not smoke else None,
        args=sft_args,
    )

    train_start = time.monotonic()
    stats = trainer.train()
    train_seconds = time.monotonic() - train_start

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    smoke_decode = None
    if smoke and len(val_data) > 0:
        smoke_decode = _run_smoke_decode(
            model,
            tokenizer,
            val_data[0],
            enable_thinking=enable_thinking,
            out_dir=out_dir,
        )

    steps_done = max(1, int(stats.global_step))
    sec_per_step = train_seconds / steps_done
    full_steps = _effective_steps(len(train_data), cfg)
    peak_vram_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    peak_vram_reserved_mib = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    telemetry = {
        "mode": "smoke" if smoke else "full",
        "gpu": gpu_name,
        "gpu_total_mib": gpu_total_mib,
        "peak_vram_allocated_mib": peak_vram_alloc_mib,
        "peak_vram_reserved_mib": peak_vram_reserved_mib,
        "peak_cpu_rss_mib": peak_rss_mib,
        "collator_mask_check": mask_check,
        "total_seconds": round(time.monotonic() - t0, 2),
        "train_seconds": round(train_seconds, 2),
        "steps_completed": steps_done,
        "sec_per_step": round(sec_per_step, 3),
        "samples_per_second": round(float(stats.metrics.get("train_samples_per_second", 0.0)), 3),
        "final_train_loss": round(float(stats.training_loss), 5),
        "projected_full_run_steps": full_steps,
        "projected_full_run_costs": estimate_gpu_costs(sec_per_step, full_steps),
        "smoke_decode": smoke_decode,
    }
    (out_dir / "telemetry.json").write_text(json.dumps(telemetry, indent=2) + "\n")

    record = {
        "mode": "smoke" if smoke else "full",
        "config": asdict(cfg),
        "dataset_dir": str(dataset_dir),
        "dataset_info": info,
        "enable_thinking": enable_thinking,
        "adapter_dir": str(adapter_dir),
        "telemetry": telemetry,
        "log_history": trainer.state.log_history,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
    }
    (out_dir / "train_run.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a Qwen3.5 LoRA checkpoint for VCM.")
    parser.add_argument("--config", type=Path, required=True, help="JSON training config file")
    parser.add_argument("--dataset", type=Path, required=True, help="Prepared SFT bundle folder")
    parser.add_argument("--out", type=Path, required=True, help="Output folder for logs & adapter")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="CPU validation only; never trains")
    mode.add_argument("--smoke", action="store_true", help="Short GPU benchmark run")
    parser.add_argument("--max-steps", type=int, help="Override max training steps")
    parser.add_argument(
        "--skip-prompt-check",
        action="store_true",
        help="Skip comparing bundle prompt_sha256 against current repo prompt.md",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.dry_run:
        report = dry_run(cfg, args.dataset, args.out, check_prompt=not args.skip_prompt_check)
        print(
            f"dry-run ok: {report['train_rows']} train / {report['val_rows']} val rows, "
            f"est median {report['estimated_tokens']['median']} tok "
            f"(max {report['estimated_tokens']['max']}, "
            f"over {cfg.max_seq_length}: {report['over_max_seq_length_count']})"
        )
        return 0
    record = run_training(
        cfg,
        args.dataset,
        args.out,
        smoke=args.smoke,
        max_steps_override=args.max_steps,
        check_prompt=not args.skip_prompt_check,
    )
    t = record["telemetry"]
    print(
        f"{record['mode']} finished in {t['train_seconds']}s: "
        f"loss={t['final_train_loss']}, peak VRAM={t['peak_vram_reserved_mib']} MiB, "
        f"adapter={record['adapter_dir']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
