"""CPU unit tests for the SFT trainer config, formatting, resizing, and dry-run."""

import importlib.util
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from vcm import dataset, sft_data

TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "training" / "train_sft.py"
CONFIG_DIR = Path(__file__).resolve().parents[1] / "training" / "configs"


def _load_train_module():
    spec = importlib.util.spec_from_file_location("vcm_train_sft", TRAIN_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_all_shipped_configs_load_cleanly():
    mod = _load_train_module()
    configs = sorted(CONFIG_DIR.glob("*.json"))
    assert len(configs) >= 4
    for path in configs:
        cfg = mod.load_config(path)
        assert cfg.model_name.startswith("unsloth/Qwen3.5-")
        assert cfg.lora_r >= 8


def test_resize_dimensions_preserves_aspect_and_never_upscales():
    mod = _load_train_module()
    assert mod.resize_dimensions(800, 600, 1_000_000) == (800, 600)
    w, h = mod.resize_dimensions(1660, 1283, 1_280_000)
    assert w * h <= 1_290_000
    assert abs((w / h) - (1660 / 1283)) < 0.01


def test_conversation_formatting_for_no_thinking_and_thinking():
    mod = _load_train_module()
    assistant_json = sft_data.format_assistant_json("import cadquery as cq\nresult = None\n")
    row_plain = {
        "system": "sys",
        "prompt": "usr",
        "thinking": "",
        "assistant": assistant_json,
    }
    convo = mod.row_to_conversation(row_plain, image="IMG")
    assert [m["role"] for m in convo["messages"]] == ["system", "user", "assistant"]
    assert convo["messages"][2]["content"][0]["text"] == assistant_json

    row_think = {**row_plain, "thinking": "Projection: first-angle."}
    convo_t = mod.row_to_conversation(row_think, image="IMG")
    text = convo_t["messages"][2]["content"][0]["text"]
    assert text.startswith("<think>\nProjection: first-angle.\n</think>\n")
    assert text.endswith(assistant_json)


def test_estimate_gpu_costs():
    mod = _load_train_module()
    costs = mod.estimate_gpu_costs(sec_per_step=18.0, total_steps=200)
    assert costs["local_rtx4050"]["estimated_usd"] == 0.0
    assert costs["gcp_l4"]["estimated_hours"] == 1.0
    assert costs["gcp_l4"]["estimated_usd"] == 0.8
    assert costs["colab_l4"]["estimated_cu"] == 2.73

    proj = mod.estimate_scale_projections(steady_sec_per_step=10.0, eff_batch=16)
    assert proj["starter_1k_3ep"]["steps"] == 189
    assert proj["starter_1k_3ep"]["colab_l4_cu"] > 0


def test_summarize_step_records_and_render_smoke_report():
    mod = _load_train_module()
    records = [
        {"step": 1, "step_sec": 30.0, "loss": 2.4, "grad_norm": 1.8},
        {"step": 2, "step_sec": 6.0, "loss": 1.9, "grad_norm": 1.2},
        {"step": 3, "step_sec": 6.2, "loss": 1.5, "grad_norm": 0.9},
        {"step": 4, "step_sec": 5.8, "loss": 1.2, "grad_norm": 0.7},
    ]
    summary = mod.summarize_step_records(records)
    assert summary["warmup_step1_sec"] == 30.0
    assert summary["steady_sec_per_step"] == 6.0
    assert summary["loss_start"] == 2.4
    assert summary["loss_end"] == 1.2
    assert summary["nan_or_inf_steps"] == 0

    fake_record = {
        "mode": "smoke",
        "enable_thinking": False,
        "config": {
            "name": "qwen35_2b_cloud_bf16",
            "model_name": "unsloth/Qwen3.5-2B",
            "load_in_4bit": False,
            "lora_r": 16,
            "finetune_vision_layers": True,
        },
        "dataset_info": {"preset": "smoke", "counts": {"train_rows": 60, "val_rows": 54}},
        "telemetry": {
            "gpu": "NVIDIA L4",
            "gpu_total_mib": 23034.0,
            "preflight": {
                "torch": "2.6",
                "transformers": "4.57",
                "trl": "0.15",
                "unsloth": "2026.12",
                "post_load_vram_mib": 5200.0,
                "params": {
                    "total": 2_000_000_000,
                    "trainable": 20_000_000,
                    "trainable_pct": 1.0,
                    "vision_trainable": 4_000_000,
                    "language_trainable": 16_000_000,
                },
            },
            "collator_mask_check": {
                "samples_checked": 5,
                "total_tokens_median": 3200,
                "total_tokens_max": 3800,
                "supervised_tokens_median": 420,
                "supervised_tokens_max": 700,
                "last_masked_preview": "'<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'",
                "first_supervised_preview": '\'{"script": "import math\'',
            },
            "step_summary": summary,
            "peak_vram_allocated_mib": 11000.0,
            "peak_vram_reserved_mib": 12500.0,
            "peak_cpu_rss_mib": 4100.0,
            "final_train_loss": 1.6,
            "pre_val_loss": 2.3,
            "post_val_loss": 1.3,
            "smoke_decode": {
                "before": {
                    "output_chars": 120,
                    "valid_json": False,
                    "valid_python_syntax": False,
                    "assigns_result": False,
                    "parse_error": "Expecting value",
                },
                "after": {
                    "output_chars": 450,
                    "valid_json": True,
                    "valid_python_syntax": True,
                    "assigns_result": True,
                    "parse_error": "",
                },
            },
            "scale_projections": mod.estimate_scale_projections(6.0, 16),
        },
    }
    md = mod.render_smoke_report(fake_record)
    assert "NVIDIA L4" in md
    assert "vision/proj: 4,000,000" in md
    assert "2.3 → 1.3" in md
    assert "`starter_1k_3ep`" in md


def test_dry_run_validates_bundle_without_torch(tmp_path):
    mod = _load_train_module()
    ds_root = tmp_path / "draftforge"
    rows = []
    for n in range(1, 10):
        part_id = f"plate-{n:04d}"
        meta = {
            "part": {
                "family": "plate",
                "complexity_terms": {},
                "present": {"taps": [], "screws": [], "slots": 0},
            },
            "variables": {"w": 10 + n},
            "check": {"volume_mm3": float(100 * n), "bbox_mm": [0, 0, 0, 10 + n, 10, 1]},
            "drawing": {
                "projection": "first",
                "n_views": 2,
                "image": {"width": 1600, "height": 1200},
                "sheet": {"paper": "A4"},
            },
            "views": [{"name": "top"}, {"name": "front"}],
            "annotations": [],
        }
        box_script = "import cadquery as cq\nresult = cq.Workplane('XY').box(10, 10, 1)\n"
        rows.append(
            {
                "id": f"{part_id}-d0",
                "part_id": part_id,
                "drawing_idx": 0,
                "family": "plate",
                "bucket": "plate_std",
                "split": "train",
                "dirty": False,
                "clean_id": None,
                "script": box_script,
                "script_variant": box_script,
                "image": {"bytes": b"\x89PNG\r\n\x1a\nfake", "path": f"{part_id}.png"},
                "meta": json.dumps(meta),
            }
        )
    shard = ds_root / "data" / "plate" / "train-00000.parquet"
    shard.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), shard)

    val_manifest = tmp_path / "val.json"
    dataset.write_manifest(
        [dataset.Part("plate-0001-d0", "plate-0001", "plate", "plate_std")],
        val_manifest,
    )
    bundle_dir = tmp_path / "bundle"
    sft_data.prepare_bundle(
        ds_root,
        bundle_dir,
        preset="full",
        families=("plate",),
        val_manifest=val_manifest,
        never_train=tmp_path / "missing_never.json",
        benchmark_manifests=(),
    )

    cfg = mod.load_config(CONFIG_DIR / "qwen35_2b_local_4bit.json")
    out_dir = tmp_path / "dry_out"
    report = mod.dry_run(cfg, bundle_dir, out_dir)
    assert report["train_rows"] == 8
    assert report["val_rows"] == 1
    assert report["enable_thinking"] is False
    assert (out_dir / "dry_run_report.json").is_file()

    # Invalid config fails fast.
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text(
        json.dumps(
            {**json.loads((CONFIG_DIR / "qwen35_2b_local_4bit.json").read_text()), "lora_r": 0}
        )
    )
    with pytest.raises(ValueError, match="lora_r"):
        mod.load_config(bad_cfg)


def test_lazy_vision_dataset_decodes_and_resizes_on_demand(tmp_path):
    import io

    from PIL import Image

    mod = _load_train_module()
    buf = io.BytesIO()
    Image.new("RGB", (200, 100), color=(255, 255, 255)).save(buf, format="PNG")
    png = buf.getvalue()

    assistant_json = sft_data.format_assistant_json("import cadquery as cq\nresult = None\n")
    rows = [
        {
            "id": f"plate-{i}-d0",
            "system": "sys",
            "prompt": "usr",
            "thinking": "",
            "assistant": assistant_json,
            "image_bytes": png,
        }
        for i in range(4)
    ]
    pq_path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows), pq_path)

    ds = mod.LazyVisionDataset(pq_path, max_image_pixels=5000, limit=3)
    assert len(ds) == 3
    item = ds[0]
    img = item["messages"][1]["content"][0]["image"]
    assert img.size[0] * img.size[1] <= 5100
    assert img.size[0] > img.size[1]
    assert len(ds[:2]) == 2
    assert ds[-1]["messages"][2]["content"][0]["text"] == assistant_json


def test_qwen35_response_part_and_smoke_output_checker():
    mod = _load_train_module()
    assert mod.response_part_for_mode(enable_thinking=False) == (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert mod.response_part_for_mode(enable_thinking=True) == "<|im_start|>assistant\n<think>\n"

    good = sft_data.format_assistant_json(
        "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 1, 1)\n"
    )
    checked = mod.inspect_smoke_output(good)
    assert checked["valid_json"] and checked["valid_python_syntax"] and checked["assigns_result"]

    with_think = f"<think>\nProjection: first.\n</think>\n\n{good}"
    assert mod.inspect_smoke_output(with_think)["assigns_result"] is True

    bad_py = sft_data.format_assistant_json("def broken(:\n")
    checked_bad = mod.inspect_smoke_output(bad_py)
    assert checked_bad["valid_json"] is True and checked_bad["valid_python_syntax"] is False

    assert mod.inspect_smoke_output("not json")["valid_json"] is False


def test_trainer_kwarg_helpers_handle_new_and_legacy_trl():
    mod = _load_train_module()

    class NewTrainer:
        def __init__(self, model, processing_class=None):
            pass

    class LegacyTrainer:
        def __init__(self, model, tokenizer=None):
            pass

    assert mod._trainer_tokenizer_kwarg(NewTrainer, "TOK") == {"processing_class": "TOK"}
    assert mod._trainer_tokenizer_kwarg(LegacyTrainer, "TOK") == {"tokenizer": "TOK"}


def test_verify_collator_masking_checks_exact_start_and_truncation():
    mod = _load_train_module()

    class FakeTensor:
        def __init__(self, data):
            self._data = list(data)

        def __getitem__(self, item):
            if isinstance(item, slice):
                return FakeTensor(self._data[item])
            return self._data[item]

        def numel(self):
            return len(self._data)

        def tolist(self):
            return list(self._data)

        def __eq__(self, value):
            return FakeTensor([x == value for x in self._data])

        def __ne__(self, value):
            return FakeTensor([x != value for x in self._data])

        def sum(self):
            return self

        def item(self):
            return sum(int(bool(x)) for x in self._data)

        def nonzero(self, as_tuple=False):
            return FakeTensor([i for i, x in enumerate(self._data) if x])

        def flatten(self):
            return self

    class CharTokenizer:
        eos_token = "<|im_end|>"

        def encode(self, text: str) -> list[int]:
            return [ord(c) for c in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(i) for i in ids)

    tok = CharTokenizer()
    script = "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 1, 1)\n"
    assistant_json = sft_data.format_assistant_json(script)
    sample = mod.row_to_conversation(
        {"system": "sys", "prompt": "usr", "thinking": "", "assistant": assistant_json},
        image="IMG",
    )

    def make_collator(prefix: str, target: str):
        def collate(_batch):
            pre_ids = tok.encode(prefix)
            sup_ids = tok.encode(target)
            ids = pre_ids + sup_ids
            labels = [-100] * len(pre_ids) + sup_ids
            return {"input_ids": [FakeTensor(ids)], "labels": [FakeTensor(labels)]}

        return collate

    # 1. Exact target passes.
    res = mod._verify_collator_masking(
        make_collator("<|im_start|>assistant\n<think>\n\n</think>\n\n", assistant_json),
        tok,
        [sample],
        enable_thinking=False,
        max_seq_length=8192,
    )
    assert res["exact_target_verified"] is True

    # 2. Leaked prompt/think prefix into supervised tokens fails fast.
    with pytest.raises(RuntimeError, match="do not start with expected target"):
        mod._verify_collator_masking(
            make_collator("<|im_start|>assistant\n", "<think>\n\n</think>\n\n" + assistant_json),
            tok,
            [sample],
            enable_thinking=False,
            max_seq_length=8192,
        )

    # 3. Truncated JSON target fails fast.
    with pytest.raises(RuntimeError, match="complete valid JSON"):
        mod._verify_collator_masking(
            make_collator("<|im_start|>assistant\n<think>\n\n</think>\n\n", assistant_json[:-10]),
            tok,
            [sample],
            enable_thinking=False,
            max_seq_length=8192,
        )

    # 4. Hitting max_seq_length fails fast.
    with pytest.raises(RuntimeError, match="max_seq_length"):
        mod._verify_collator_masking(
            make_collator("prefix", assistant_json),
            tok,
            [sample],
            enable_thinking=False,
            max_seq_length=len("prefix" + assistant_json),
        )


def test_unsloth_imported_before_trl_in_run_training():
    src = TRAIN_SCRIPT.read_text()
    start = src.index("def run_training(")
    body = src[start : start + 800]
    assert body.index("from unsloth import") < body.index("from trl import")


def test_response_only_vision_collator_masks_system_and_user_prompts():
    mod = _load_train_module()

    class CharTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(i) for i in ids)

    class ListRow(list):
        def tolist(self):
            return list(self)

        def __setitem__(self, key, value):
            if isinstance(key, slice):
                indices = range(*key.indices(len(self)))
                for i in indices:
                    super().__setitem__(i, value)
            else:
                super().__setitem__(key, value)

    tok = CharTok()
    response_part = mod.response_part_for_mode(enable_thinking=False)
    full = (
        "<|im_start|>system\nYou are an expert.<|im_end|>\n"
        "<|im_start|>user\nDraw<|im_end|>\n"
        f"{response_part}"
        '{"script": "x", "unresolved": []}<|im_end|>\n'
    )
    ids = tok.encode(full)

    def fake_base(_examples):
        return {"input_ids": [ListRow(ids)], "labels": [ListRow(ids)]}

    collator = mod.ResponseOnlyVisionCollator(fake_base, tok, response_part)
    batch = collator([{}])
    labels = batch["labels"][0]
    unmasked = [i for i in labels if i != -100]
    assert tok.decode(unmasked) == '{"script": "x", "unresolved": []}<|im_end|>\n'
    assert all(x == -100 for x in labels[: full.index('{"script"')])


def test_build_collator_passes_resize_max_through_kwargs_wrapper():
    mod = _load_train_module()
    seen = {}

    class BaseZooCollator:
        def __init__(
            self, model, processor, max_seq_length=None, resize="min", chat_template_kwargs=None
        ):
            seen["max_seq_length"] = max_seq_length
            seen["resize"] = resize
            seen["chat_template_kwargs"] = chat_template_kwargs
            self.image_size = None if resize == "max" else 512

    class WrappedTrainerCollator(BaseZooCollator):
        # Mirrors unsloth.trainer.UnslothVisionDataCollator's (*args, padding_free=False, **kwargs).
        def __init__(self, *args, padding_free=False, **kwargs):
            super().__init__(*args, **kwargs)

    class Tok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

    wrapped = mod._build_collator(
        model="M",
        tokenizer=Tok(),
        enable_thinking=False,
        max_seq_length=8192,
        collator_cls=WrappedTrainerCollator,
    )
    assert seen["resize"] == "max"
    assert seen["max_seq_length"] == 8192
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    assert wrapped._base.image_size is None
