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

# Reference cloud hourly prices (USD/hr, approximate) and Colab Compute Unit burn rates.
GPU_HOURLY_USD = {
    "local_rtx4050": 0.0,
    "gcp_t4": 0.35,
    "gcp_l4_spot": 0.30,
    "gcp_l4": 0.80,
    "gcp_a100_spot": 2.15,
    "gcp_a100_40gb": 3.67,
}
COLAB_CU_PER_HOUR = {
    "colab_t4": 1.7,
    "colab_l4": 2.73,
    "colab_a100": 12.5,
}
SCALE_SCENARIOS = (
    ("starter_1k_3ep", 1000, 3.0),
    ("medium_5k_2ep", 5000, 2.0),
    ("full_18k_1ep", 18000, 1.0),
)

# Qwen3.5 uses patch_size=16, spatial_merge_size=2 -> 32x32 px per visual token.
APPROX_PX_PER_VISION_TOKEN = 32 * 32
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
    """Project wall time, Colab CU, and cloud GPU cost for a run from step timing."""
    hours = (sec_per_step * total_steps) / 3600.0
    out = {
        gpu: {"estimated_hours": round(hours, 3), "estimated_usd": round(hours * rate, 2)}
        for gpu, rate in GPU_HOURLY_USD.items()
    }
    for tier, cu_hr in COLAB_CU_PER_HOUR.items():
        out[tier] = {"estimated_hours": round(hours, 3), "estimated_cu": round(hours * cu_hr, 2)}
    return out


def estimate_scale_projections(steady_sec_per_step: float, eff_batch: int) -> dict[str, dict]:
    """Project time, Colab L4/A100 CU, and GCP USD across starter/medium/full dataset scales."""
    projections: dict[str, dict] = {}
    for label, rows, epochs in SCALE_SCENARIOS:
        steps = max(1, math.ceil(math.ceil(rows / max(1, eff_batch)) * epochs))
        hours = (steady_sec_per_step * steps) / 3600.0
        projections[label] = {
            "rows": rows,
            "epochs": epochs,
            "steps": steps,
            "estimated_hours": round(hours, 3),
            "colab_l4_cu": round(hours * COLAB_CU_PER_HOUR["colab_l4"], 2),
            "colab_a100_cu": round(hours * COLAB_CU_PER_HOUR["colab_a100"], 2),
            "gcp_l4_usd": round(hours * GPU_HOURLY_USD["gcp_l4"], 2),
        }
    return projections


def summarize_step_records(records: list[dict]) -> dict:
    """Separate step-1 JIT warmup from steady-state step timing and check loss/grad health."""
    if not records:
        return {
            "steps_logged": 0,
            "warmup_step1_sec": None,
            "steady_sec_per_step": None,
            "min_step_sec": None,
            "max_step_sec": None,
            "loss_start": None,
            "loss_end": None,
            "loss_min": None,
            "max_grad_norm": None,
            "nan_or_inf_steps": 0,
        }
    step_secs = [float(r["step_sec"]) for r in records if r.get("step_sec") is not None]
    steady_pool = sorted(step_secs[1:] if len(step_secs) > 1 else step_secs)
    steady = steady_pool[len(steady_pool) // 2] if steady_pool else None

    losses = [float(r["loss"]) for r in records if r.get("loss") is not None]
    finite_losses = [x for x in losses if math.isfinite(x)]
    grads = [
        float(r["grad_norm"])
        for r in records
        if r.get("grad_norm") is not None and math.isfinite(float(r["grad_norm"]))
    ]
    bad_steps = sum(
        1
        for r in records
        if (r.get("loss") is not None and not math.isfinite(float(r["loss"])))
        or (r.get("grad_norm") is not None and not math.isfinite(float(r["grad_norm"])))
    )
    return {
        "steps_logged": len(records),
        "warmup_step1_sec": round(step_secs[0], 3) if step_secs else None,
        "steady_sec_per_step": round(steady, 3) if steady is not None else None,
        "min_step_sec": round(min(step_secs), 3) if step_secs else None,
        "max_step_sec": round(max(step_secs), 3) if step_secs else None,
        "loss_start": round(finite_losses[0], 5) if finite_losses else None,
        "loss_end": round(finite_losses[-1], 5) if finite_losses else None,
        "loss_min": round(min(finite_losses), 5) if finite_losses else None,
        "max_grad_norm": round(max(grads), 4) if grads else None,
        "nan_or_inf_steps": bad_steps,
    }


def render_smoke_report(record: dict) -> str:
    """Render a scannable Markdown diagnostic report for a smoke or full training run."""
    t = record["telemetry"]
    cfg = record["config"]
    pf = t.get("preflight", {})
    mc = t.get("collator_mask_check", {})
    st = t.get("step_summary", {})
    vram_pct = (
        round(100.0 * t["peak_vram_reserved_mib"] / t["gpu_total_mib"], 1)
        if t.get("gpu_total_mib")
        else 0.0
    )
    lines = [
        f"# VCM Training Report ({record['mode']} — `{cfg['name']}`)",
        "",
        "## Hardware & Model",
        f"- **GPU:** {t['gpu']} ({t['gpu_total_mib']} MiB total)",
        f"- **Model:** `{cfg['model_name']}` (4-bit: `{cfg['load_in_4bit']}`, "
        f"thinking: `{record['enable_thinking']}`, LoRA r={cfg['lora_r']}, "
        f"vision LoRA: `{cfg['finetune_vision_layers']}`)",
        f"- **Dataset:** `{record['dataset_info']['preset']}` "
        f"({record['dataset_info']['counts']['train_rows']} train / "
        f"{record['dataset_info']['counts']['val_rows']} val)",
        f"- **Versions:** torch={pf.get('torch')}, transformers={pf.get('transformers')}, "
        f"trl={pf.get('trl')}, unsloth={pf.get('unsloth')}, "
        f"fla={pf.get('flash_linear_attention')}, causal_conv1d={pf.get('causal_conv1d')}",
    ]
    if params := pf.get("params"):
        lines.append(
            f"- **Trainable params:** {params['trainable']:,} / {params['total']:,} "
            f"({params['trainable_pct']:.2f}%) — vision/proj: {params['vision_trainable']:,}, "
            f"language: {params['language_trainable']:,}"
        )

    lines.extend(
        [
            "",
            "## Masking & Token Audit",
            f"- **Samples checked:** {mc.get('samples_checked', 1)} — "
            f"total med/max: {mc.get('total_tokens_median')} / {mc.get('total_tokens_max')}, "
            f"vision med/max: {mc.get('vision_tokens_median')} / {mc.get('vision_tokens_max')}, "
            f"supervised med/max: {mc.get('supervised_tokens_median')} / "
            f"{mc.get('supervised_tokens_max')}",
            f"- **Vision grid sample [T,H,W]:** `{mc.get('vision_grid_sample')}` "
            f"(Unsloth `image_size`: `{mc.get('collator_image_size')}`)",
            f"- **Last masked text:** `{mc.get('last_masked_preview', '')}`",
            f"- **First supervised text:** `{mc.get('first_supervised_preview', '')}`",
            "",
            "## Memory & Speed",
            f"- **Post-load VRAM:** {pf.get('post_load_vram_mib')} MiB",
            f"- **Peak VRAM reserved:** {t['peak_vram_reserved_mib']} MiB "
            f"({vram_pct}% of {t['gpu_total_mib']} MiB); allocated: "
            f"{t['peak_vram_allocated_mib']} MiB",
            f"- **Peak CPU RAM (RSS):** {t['peak_cpu_rss_mib']} MiB",
            f"- **Step timing:** step 1 warmup = {st.get('warmup_step1_sec')}s, "
            f"steady median = {st.get('steady_sec_per_step')}s/step "
            f"(min {st.get('min_step_sec')}s / max {st.get('max_step_sec')}s)",
            "",
            "## Loss & Stability",
            f"- **Train loss:** {st.get('loss_start')} → {st.get('loss_end')} "
            f"(min {st.get('loss_min')}, avg {t['final_train_loss']})",
            f"- **Val loss (smoke subset):** {t.get('pre_val_loss')} → {t.get('post_val_loss')}",
            f"- **Max grad norm:** {st.get('max_grad_norm')} | "
            f"**NaN/Inf steps:** {st.get('nan_or_inf_steps')}",
        ]
    )

    if dec := t.get("smoke_decode"):
        lines.extend(["", "## Sample Decode Check (val[0])"])
        for phase in ("before", "after"):
            item = dec.get(phase)
            if item:
                lines.append(
                    f"- **{phase.title()}:** chars={item['output_chars']}, "
                    f"valid_json=`{item['valid_json']}`, "
                    f"valid_python=`{item['valid_python_syntax']}`, "
                    f"assigns_result=`{item['assigns_result']}`"
                    + (f" ({item['parse_error']})" if item.get("parse_error") else "")
                )

    if proj := t.get("scale_projections"):
        lines.extend(
            [
                "",
                "## Projected Compute Budgets (from steady-state step time on this GPU)",
                "",
                "| Scenario | Steps | Est. Hours | Colab L4 CU | Colab A100 CU | GCP L4 USD |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, p in proj.items():
            lines.append(
                f"| `{name}` | {p['steps']} | {p['estimated_hours']:.2f} h | "
                f"{p['colab_l4_cu']:.1f} CU | {p['colab_a100_cu']:.1f} CU | "
                f"${p['gcp_l4_usd']:.2f} |"
            )

    return "\n".join(lines) + "\n"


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


def _find_subsequence(haystack: list[int], needle: list[int]) -> int:
    """Return the end index (exclusive) of the last occurrence of needle in haystack, or -1."""
    if not needle or len(needle) > len(haystack):
        return -1
    for i in range(len(haystack) - len(needle), -1, -1):
        if haystack[i : i + len(needle)] == needle:
            return i + len(needle)
    return -1


class ResponseOnlyVisionCollator:
    """Wrap UnslothVisionDataCollator so ALL tokens up through response_part are masked to -100.

    Unsloth's built-in train_on_responses_only masks between instruction_part and response_part,
    which leaves system messages before `<|im_start|>user\\n` unmasked. Locating response_part
    directly masks system, user, image tokens, and empty `<think>` prefill unambiguously.
    """

    def __init__(self, base_collator: Any, tokenizer: Any, response_part: str) -> None:
        text_tok = getattr(tokenizer, "tokenizer", tokenizer)
        self._base = base_collator
        self._response_part = response_part
        self._response_ids = text_tok.encode(response_part, add_special_tokens=False)
        if not self._response_ids:
            raise ValueError(f"response_part {response_part!r} tokenized to empty sequence")

    def __call__(self, examples: list[dict]) -> dict:
        batch = self._base(examples)
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        for row_idx in range(len(input_ids)):
            seq = input_ids[row_idx].tolist()
            end_pos = _find_subsequence(seq, self._response_ids)
            if end_pos < 0:
                raise RuntimeError(
                    f"could not find response_part {self._response_part!r} in tokenized sample"
                )
            labels[row_idx][:end_pos] = -100
        return batch


def _init_accepts_param(cls: type, name: str) -> bool:
    """Check whether cls.__init__ (walking MRO past *args/**kwargs wrappers) accepts `name`."""
    for base in cls.__mro__:
        if base is object:
            continue
        init = base.__dict__.get("__init__")
        if init is None:
            continue
        params = inspect.signature(init).parameters
        if name in params:
            return True
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            continue
        return False
    return False


def _build_collator(
    model: Any,
    tokenizer: Any,
    *,
    enable_thinking: bool,
    max_seq_length: int,
    collator_cls: type | None = None,
) -> Any:
    if collator_cls is None:
        from unsloth.trainer import UnslothVisionDataCollator

        collator_cls = UnslothVisionDataCollator

    kwargs: dict[str, Any] = {}
    if _init_accepts_param(collator_cls, "max_seq_length"):
        kwargs["max_seq_length"] = max_seq_length
    # LazyVisionDataset already resizes via max_image_pixels; keep Unsloth from shrinking to 512px.
    if _init_accepts_param(collator_cls, "resize"):
        kwargs["resize"] = "max"
    if _init_accepts_param(collator_cls, "chat_template_kwargs"):
        kwargs["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    elif _init_accepts_param(collator_cls, "enable_thinking"):
        kwargs["enable_thinking"] = enable_thinking
    base = collator_cls(model, tokenizer, **kwargs)
    if getattr(base, "image_size", None) is not None:
        raise RuntimeError(
            f"UnslothVisionDataCollator kept image_size={base.image_size!r} despite resize='max'; "
            "refusing to silently downscale engineering drawings"
        )
    return ResponseOnlyVisionCollator(
        base, tokenizer, response_part_for_mode(enable_thinking=enable_thinking)
    )


def _count_trainable_params(model: Any) -> dict:
    total = trainable = vision_trainable = language_trainable = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
            low = name.lower()
            if any(k in low for k in ("visual", "vision", "merger", "projector")):
                vision_trainable += n
            else:
                language_trainable += n
    pct = (100.0 * trainable / total) if total else 0.0
    return {
        "total": total,
        "trainable": trainable,
        "trainable_pct": round(pct, 3),
        "vision_trainable": vision_trainable,
        "language_trainable": language_trainable,
    }


def _pkg_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def _extract_expected_target(sample: dict, *, enable_thinking: bool) -> tuple[str, str]:
    """Return (expected_prefix, expected_script) from a conversation sample."""
    raw_target = sample["messages"][2]["content"][0]["text"]
    if enable_thinking:
        if "</think>" not in raw_target:
            raise ValueError("thinking sample is missing </think> marker")
        think_part, json_part = raw_target.split("</think>", 1)
        think_body = think_part.split("<think>", 1)[-1].lstrip("\n")
        expected_prefix = think_body[:24]
        expected_script, _ = vcm_model.parse_reply(json_part.strip())
    else:
        expected_prefix = raw_target.lstrip()[:24]
        expected_script, _ = vcm_model.parse_reply(raw_target.strip())
    return expected_prefix, expected_script


def _strip_eos_tokens(text: str, text_tok: Any) -> str:
    cleaned = text.strip()
    for token in (getattr(text_tok, "eos_token", None), "<|im_end|>", "<|endoftext|>"):
        if token and cleaned.endswith(token):
            cleaned = cleaned[: -len(token)].rstrip()
    return cleaned


def _verify_collator_masking(
    collator: Any,
    tokenizer: Any,
    samples: list[dict],
    *,
    enable_thinking: bool,
    max_seq_length: int,
) -> dict:
    """Fail fast before step 0 if masking or truncation corrupts the target JSON/script."""
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    totals: list[int] = []
    maskeds: list[int] = []
    supervised_list: list[int] = []
    vision_list: list[int] = []
    vision_grid_sample: list[int] | None = None
    last_masked_preview = ""
    first_supervised_preview = ""

    for idx, sample in enumerate(samples):
        batch = collator([sample])
        labels = batch["labels"][0]
        input_ids = batch["input_ids"][0]
        if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
            grid = batch["image_grid_thw"][0].tolist()
            # Qwen3.5 spatial_merge_size=2 -> 4 patches per visual token.
            vision_tokens = int(grid[0] * (grid[1] // 2) * (grid[2] // 2))
            vision_list.append(vision_tokens)
            if idx == 0:
                vision_grid_sample = [int(x) for x in grid]
        total = int(labels.numel())
        masked = int((labels == -100).sum().item())
        supervised = total - masked
        if supervised <= 0:
            raise RuntimeError(
                "response-only masking left 0 supervised tokens — check response_part vs template"
            )
        if masked <= 0:
            raise RuntimeError(
                "response-only masking masked 0 prompt tokens — check instruction_part"
            )
        if total >= max_seq_length:
            raise RuntimeError(
                f"sample {idx} hit max_seq_length ({total} >= {max_seq_length}); "
                "target would be truncated"
            )

        sup_positions = (labels != -100).nonzero(as_tuple=False).flatten().tolist()
        first_pos, last_pos = sup_positions[0], sup_positions[-1]
        sup_ids = input_ids[first_pos : last_pos + 1].tolist()
        sup_text = _strip_eos_tokens(text_tok.decode(sup_ids, skip_special_tokens=False), text_tok)

        expected_prefix, expected_script = _extract_expected_target(
            sample, enable_thinking=enable_thinking
        )
        if not sup_text.lstrip().startswith(expected_prefix):
            raise RuntimeError(
                f"sample {idx} supervised tokens do not start with expected target: "
                f"expected prefix {expected_prefix!r}, got {sup_text[:60]!r}"
            )

        json_part = sup_text
        if enable_thinking:
            if "</think>" not in sup_text:
                raise RuntimeError(
                    f"sample {idx} supervised tokens missing </think> (likely truncated)"
                )
            json_part = sup_text.split("</think>", 1)[1].strip()
        try:
            decoded_script, unresolved = vcm_model.parse_reply(json_part)
        except ValueError as err:
            raise RuntimeError(
                f"sample {idx} supervised tokens are not a complete valid JSON target "
                f"(possible truncation): {err}"
            ) from err
        if decoded_script.strip() != expected_script.strip() or unresolved != []:
            raise RuntimeError(
                f"sample {idx} supervised script does not match ground truth "
                f"(decoded {len(decoded_script)} chars vs expected {len(expected_script)} chars)"
            )

        totals.append(total)
        maskeds.append(masked)
        supervised_list.append(supervised)
        if idx == 0:
            pre_ids = input_ids[max(0, first_pos - 24) : first_pos].tolist()
            last_masked_preview = repr(text_tok.decode(pre_ids, skip_special_tokens=False)[-80:])
            first_supervised_preview = repr(sup_text[:100])

    totals.sort()
    maskeds.sort()
    supervised_list.sort()
    vision_list.sort()
    mid = len(totals) // 2
    base_collator = getattr(collator, "_base", collator)
    return {
        "samples_checked": len(totals),
        "exact_target_verified": True,
        "collator_image_size": getattr(base_collator, "image_size", None),
        "vision_grid_sample": vision_grid_sample,
        "vision_tokens_median": vision_list[len(vision_list) // 2] if vision_list else None,
        "vision_tokens_max": vision_list[-1] if vision_list else None,
        "total_tokens": totals[0],
        "masked_tokens": maskeds[0],
        "supervised_tokens": supervised_list[0],
        "total_tokens_median": totals[mid],
        "total_tokens_max": totals[-1],
        "masked_tokens_median": maskeds[mid],
        "supervised_tokens_median": supervised_list[mid],
        "supervised_tokens_max": supervised_list[-1],
        "last_masked_preview": last_masked_preview,
        "first_supervised_preview": first_supervised_preview,
    }


def _run_smoke_decode(
    model: Any,
    tokenizer: Any,
    sample: dict,
    *,
    enable_thinking: bool,
    out_dir: Path,
    filename: str = "smoke_sample.txt",
) -> dict:
    """Run one inference decode on a validation drawing to verify end-to-end output."""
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
        # Match Qwen3.5's recommended non-greedy sampling so it doesn't enter greedy repeat loops.
        generated = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            use_cache=True,
        )
    prompt_len = inputs["input_ids"].shape[1]
    decoded = tokenizer.decode(generated[0][prompt_len:], skip_special_tokens=True)
    (out_dir / filename).write_text(decoded)
    return {
        "output_chars": len(decoded),
        "sample_file": filename,
        **inspect_smoke_output(decoded),
    }


def _make_telemetry_callback(step_log_path: Path, step_records: list[dict]) -> Any:
    """Build a HuggingFace TrainerCallback that streams per-step VRAM, timing, and loss to JSONL."""
    import torch
    from transformers import TrainerCallback

    class TelemetryCallback(TrainerCallback):
        def __init__(self) -> None:
            self._run_t0 = time.monotonic()
            self._step_t0 = time.monotonic()

        def _flush_jsonl(self) -> None:
            with step_log_path.open("w") as f:
                for item in step_records:
                    f.write(json.dumps(item) + "\n")

        def on_step_begin(self, args, state, control, **kwargs):
            self._step_t0 = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            now = time.monotonic()
            rec = {
                "step": int(state.global_step),
                "wall_sec": round(now - self._run_t0, 2),
                "step_sec": round(now - self._step_t0, 3),
                "loss": None,
                "grad_norm": None,
                "learning_rate": None,
                "vram_alloc_mib": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
                "vram_reserved_mib": round(torch.cuda.memory_reserved() / (1024 * 1024), 1),
                "vram_peak_mib": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1),
                "cpu_rss_mib": round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1
                ),
            }
            step_records.append(rec)
            self._flush_jsonl()

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or "loss" not in logs:
                return
            if step_records and step_records[-1]["step"] == int(state.global_step):
                rec = step_records[-1]
                rec["loss"] = logs.get("loss")
                rec["grad_norm"] = logs.get("grad_norm")
                rec["learning_rate"] = logs.get("learning_rate")
                self._flush_jsonl()
                print(
                    f"[step {rec['step']:>3}] {rec['step_sec']:.2f}s | "
                    f"loss={rec['loss']} | grad={rec['grad_norm']} | "
                    f"VRAM={rec['vram_reserved_mib']:.0f}/{rec['vram_peak_mib']:.0f} MiB | "
                    f"RSS={rec['cpu_rss_mib']:.0f} MiB",
                    flush=True,
                )

    return TelemetryCallback()


def _trainer_tokenizer_kwarg(trainer_cls: Any, tokenizer: Any) -> dict[str, Any]:
    """Use `processing_class` on current TRL and fall back to `tokenizer` on older TRL."""
    params = inspect.signature(trainer_cls.__init__).parameters
    key = "processing_class" if "processing_class" in params else "tokenizer"
    return {key: tokenizer}


def _sft_config_max_len_kwarg(config_cls: Any, max_seq_length: int) -> dict[str, int]:
    """Use `max_length` on current TRL and fall back to `max_seq_length` on older TRL."""
    params = inspect.signature(config_cls.__init__).parameters
    key = "max_length" if "max_length" in params else "max_seq_length"
    return {key: max_seq_length}


def check_collator_cpu(
    cfg: TrainConfig,
    dataset_dir: Path,
    *,
    num_samples: int = 5,
    check_prompt: bool = True,
) -> dict:
    """Verify real Qwen3.5 processor + ResponseOnlyVisionCollator on CPU (no weights, no GPU).

    Mirrors UnslothVisionDataCollator(resize='max') directly via AutoProcessor so image grids,
    vision token counts, and exact JSON response masking can be audited without a CUDA GPU.
    """
    from transformers import AutoProcessor

    info = sft_data.verify_bundle(dataset_dir, check_prompt=check_prompt)
    enable_thinking = info["thinking_mode"] != "none"
    processor = AutoProcessor.from_pretrained(cfg.model_name)

    class _DirectProcessorCollator:
        image_size = None

        def __call__(self, examples: list[dict]) -> dict:
            texts, images = [], []
            for ex in examples:
                msgs = ex["messages"]
                texts.append(
                    processor.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=False,
                        enable_thinking=enable_thinking,
                    )
                )
                images.append([msgs[1]["content"][0]["image"]])
            batch = processor(
                text=texts,
                images=images,
                padding=True,
                truncation=True,
                max_length=cfg.max_seq_length,
                return_tensors="pt",
                add_special_tokens=False,
            )
            batch["labels"] = batch["input_ids"].clone()
            return batch

    collator = ResponseOnlyVisionCollator(
        _DirectProcessorCollator(),
        processor,
        response_part_for_mode(enable_thinking=enable_thinking),
    )
    train_data = _load_vision_examples(
        dataset_dir / "train.parquet", cfg.max_image_pixels, limit=num_samples
    )
    samples = [train_data[i] for i in range(len(train_data))]
    return _verify_collator_masking(
        collator,
        processor,
        samples,
        enable_thinking=enable_thinking,
        max_seq_length=cfg.max_seq_length,
    )


def run_training(
    cfg: TrainConfig,
    dataset_dir: Path,
    out_dir: Path,
    *,
    smoke: bool = False,
    max_steps_override: int | None = None,
    save_steps_override: int | None = None,
    resume_from_checkpoint: Path | None = None,
    check_prompt: bool = True,
) -> dict:
    """Execute Unsloth LoRA fine-tuning (or smoke benchmark) on GPU."""
    # Unsloth MUST be imported before trl/transformers/peft so its patches take effect.
    from unsloth import FastVisionModel  # noqa: I001
    import torch  # noqa: I001
    from trl import SFTConfig, SFTTrainer  # noqa: I001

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

    post_load_vram_mib = round(torch.cuda.memory_reserved() / (1024 * 1024), 1)
    preflight = {
        "torch": _pkg_version("torch"),
        "transformers": _pkg_version("transformers"),
        "trl": _pkg_version("trl"),
        "peft": _pkg_version("peft"),
        "unsloth": _pkg_version("unsloth"),
        "flash_linear_attention": _pkg_version("flash-linear-attention"),
        "causal_conv1d": _pkg_version("causal-conv1d"),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "post_load_vram_mib": post_load_vram_mib,
        "params": _count_trainable_params(model),
    }

    train_data = _load_vision_examples(dataset_dir / "train.parquet", cfg.max_image_pixels)
    val_data = _load_vision_examples(
        dataset_dir / "val.parquet",
        cfg.max_image_pixels,
        limit=8 if smoke else None,
    )

    smoke_decode: dict[str, Any] | None = {} if smoke else None
    if smoke and len(val_data) > 0:
        smoke_decode["before"] = _run_smoke_decode(
            model,
            tokenizer,
            val_data[0],
            enable_thinking=enable_thinking,
            out_dir=out_dir,
            filename="smoke_sample_before.txt",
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
        per_device_eval_batch_size=1,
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
        save_steps=save_steps_override if save_steps_override is not None else cfg.save_steps,
        save_total_limit=3,
        seed=cfg.seed,
        report_to="none",
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        **_sft_config_max_len_kwarg(SFTConfig, cfg.max_seq_length),
    )
    collator = _build_collator(
        model,
        tokenizer,
        enable_thinking=enable_thinking,
        max_seq_length=cfg.max_seq_length,
    )
    audit_samples = [train_data[i] for i in range(min(5 if smoke else 1, len(train_data)))]
    mask_check = _verify_collator_masking(
        collator,
        tokenizer,
        audit_samples,
        enable_thinking=enable_thinking,
        max_seq_length=cfg.max_seq_length,
    )

    step_records: list[dict] = []
    step_log_path = out_dir / "step_metrics.jsonl"
    if step_log_path.exists():
        step_log_path.unlink()

    trainer = SFTTrainer(
        model=model,
        data_collator=collator,
        train_dataset=train_data,
        eval_dataset=val_data,
        args=sft_args,
        callbacks=[_make_telemetry_callback(step_log_path, step_records)],
        **_trainer_tokenizer_kwarg(SFTTrainer, tokenizer),
    )

    pre_val_loss = None
    if smoke and len(val_data) > 0:
        pre_val = trainer.evaluate()
        pre_val_loss = round(float(pre_val["eval_loss"]), 5)

    train_start = time.monotonic()
    stats = trainer.train(
        resume_from_checkpoint=str(resume_from_checkpoint) if resume_from_checkpoint else None
    )
    train_seconds = time.monotonic() - train_start

    post_val_loss = None
    if smoke and len(val_data) > 0:
        post_val = trainer.evaluate()
        post_val_loss = round(float(post_val["eval_loss"]), 5)

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    if smoke and smoke_decode is not None and len(val_data) > 0:
        smoke_decode["after"] = _run_smoke_decode(
            model,
            tokenizer,
            val_data[0],
            enable_thinking=enable_thinking,
            out_dir=out_dir,
            filename="smoke_sample_after.txt",
        )

    steps_done = max(1, int(stats.global_step))
    sec_per_step = train_seconds / steps_done
    step_summary = summarize_step_records(step_records)
    steady_sec = step_summary["steady_sec_per_step"] or sec_per_step
    eff_batch = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    full_steps = _effective_steps(len(train_data), cfg)
    peak_vram_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    peak_vram_reserved_mib = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    telemetry = {
        "mode": "smoke" if smoke else "full",
        "gpu": gpu_name,
        "gpu_total_mib": gpu_total_mib,
        "preflight": preflight,
        "peak_vram_allocated_mib": peak_vram_alloc_mib,
        "peak_vram_reserved_mib": peak_vram_reserved_mib,
        "peak_cpu_rss_mib": peak_rss_mib,
        "collator_mask_check": mask_check,
        "step_summary": step_summary,
        "total_seconds": round(time.monotonic() - t0, 2),
        "train_seconds": round(train_seconds, 2),
        "steps_completed": steps_done,
        "sec_per_step": round(sec_per_step, 3),
        "steady_sec_per_step": round(steady_sec, 3),
        "samples_per_second": round(float(stats.metrics.get("train_samples_per_second", 0.0)), 3),
        "final_train_loss": round(float(stats.training_loss), 5),
        "pre_val_loss": pre_val_loss,
        "post_val_loss": post_val_loss,
        "projected_full_run_steps": full_steps,
        "projected_full_run_costs": estimate_gpu_costs(steady_sec, full_steps),
        "scale_projections": estimate_scale_projections(steady_sec, eff_batch),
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
    report_md = render_smoke_report(record)
    (out_dir / "smoke_report.md").write_text(report_md)
    print("\n" + report_md, flush=True)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a Qwen3.5 LoRA checkpoint for VCM.")
    parser.add_argument("--config", type=Path, required=True, help="JSON training config file")
    parser.add_argument("--dataset", type=Path, required=True, help="Prepared SFT bundle folder")
    parser.add_argument("--out", type=Path, required=True, help="Output folder for logs & adapter")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="CPU validation only; never trains")
    mode.add_argument(
        "--check-collator",
        action="store_true",
        help="Verify real processor + UnslothVisionDataCollator masking & image grid on CPU",
    )
    mode.add_argument("--smoke", action="store_true", help="Short GPU benchmark run")
    parser.add_argument("--max-steps", type=int, help="Override max training steps")
    parser.add_argument("--save-steps", type=int, help="Override checkpoint save interval")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        help="Resume training from a saved Trainer checkpoint directory",
    )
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
    if args.check_collator:
        audit = check_collator_cpu(cfg, args.dataset, check_prompt=not args.skip_prompt_check)
        print(json.dumps(audit, indent=2))
        return 0
    record = run_training(
        cfg,
        args.dataset,
        args.out,
        smoke=args.smoke,
        max_steps_override=args.max_steps,
        save_steps_override=args.save_steps,
        resume_from_checkpoint=args.resume_from_checkpoint,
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
