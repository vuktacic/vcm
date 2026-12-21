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
    assert len(configs) == 3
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
