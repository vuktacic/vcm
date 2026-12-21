"""Tests for leak-proof SFT dataset selection, formatting, and bundle verification."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from vcm import dataset, model, sft_data
from vcm.dataset import DatasetError


def _make_meta(
    family: str,
    size: tuple[float, float, float],
    *,
    volume: float | None = None,
    projection: str = "first",
    terms: tuple[str, ...] = (),
    canary: bool = False,
) -> dict:
    w, h, t = size
    vol = volume if volume is not None else round(w * h * t, 2)
    meta: dict = {
        "part": {
            "family": family,
            "complexity_terms": dict.fromkeys(terms, 1),
            "present": {"taps": [], "screws": [], "slots": 0},
        },
        "variables": {"w": w, "h": h, "t": t},
        "check": {"volume_mm3": vol, "bbox_mm": [0.0, 0.0, 0.0, w, h, t]},
        "drawing": {
            "projection": projection,
            "n_views": 3,
            "image": {"width": 1600, "height": 1200},
            "sheet": {"paper": "A4"},
        },
        "views": [{"name": "top"}, {"name": "front"}, {"name": "right"}],
        "annotations": [
            {"kind": "linear", "text": str(w), "params": ["w"]},
            {"kind": "linear", "text": str(h), "params": ["h"]},
            {"kind": "label", "text": "A", "params": []},
        ],
    }
    if canary:
        meta["canary"] = f"BENCHMARK {sft_data.CANARY_GUID}"
    return meta


def _make_row(
    family: str,
    number: int,
    *,
    drawing_idx: int = 0,
    split: str = "train",
    dirty: bool = False,
    size: tuple[float, float, float] | None = None,
    script: str | None = None,
    script_variant: str | None = None,
    canary: bool = False,
) -> dict:
    part_id = f"{family}-{number:04d}"
    clean_id = f"{part_id}-d{drawing_idx}"
    row_id = f"{clean_id}-x" if dirty else clean_id
    dims = size or (10.0 + number, 20.0 + number, 5.0)
    box = f"cq.Workplane('XY').box({dims[0]}, {dims[1]}, {dims[2]})"
    src = script or f"import cadquery as cq\nresult = {box}\n"
    var = script_variant or f"import cadquery as cq\n# variant\nresult = {box}\n"
    return {
        "id": row_id,
        "part_id": part_id,
        "drawing_idx": drawing_idx,
        "family": family,
        "bucket": f"{family}_std",
        "split": split,
        "dirty": dirty,
        "clean_id": clean_id if dirty else None,
        "script": src,
        "script_variant": var,
        "image": {"bytes": b"\x89PNG\r\n\x1a\nfake", "path": f"{row_id}.png"},
        "meta": json.dumps(_make_meta(family, dims, canary=canary)),
    }


def _write_parquet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_canary_and_test_split_are_hard_rejected():
    with pytest.raises(DatasetError, match="non-train"):
        sft_data.assert_train_row_safe(_make_row("plate", 1, split="test"))
    with pytest.raises(DatasetError, match="canary"):
        sft_data.assert_train_row_safe(_make_row("plate", 2, canary=True))


def test_selection_excludes_forbidden_twins_and_dirty_copies():
    clean = [
        _make_row("plate", 1, size=(10, 20, 5)),  # forbidden by part_id
        _make_row("plate", 2, size=(50, 60, 7)),  # twin of benchmark shape
        *[_make_row("plate", n, size=(10 + n, 20, 5)) for n in range(10, 20)],
        *[_make_row("disc", n, size=(10 + n, 20, 5)) for n in range(10, 20)],
    ]
    dirty = [
        _make_row("plate", 1, dirty=True, size=(10, 20, 5)),
        _make_row("plate", 10, dirty=True, size=(20, 20, 5)),
        _make_row("plate", 11, dirty=True, size=(21, 20, 5)),  # val part
    ]
    bench_shape = dataset.shape_key("plate", _make_meta("plate", (50, 60, 7)))

    selected, audit = sft_data.select_train_rows(
        clean,
        dirty,
        val_part_ids={"plate-0011"},
        forbidden_part_ids={"plate-0001"},
        forbidden_shape_keys={bench_shape},
        preset="full",
        families=("plate", "disc"),
        include_dirty=True,
    )
    ids = {r.id for r in selected}
    pids = {r.part_id for r in selected}
    assert "plate-0001" not in pids
    assert "plate-0002" not in pids
    assert "plate-0011" not in pids
    assert "plate-0001-d0-x" not in ids
    assert "plate-0011-d0-x" not in ids
    assert "plate-0010-d0-x" in ids
    assert audit.excluded_forbidden_part == 2
    assert audit.excluded_benchmark_twin == 1
    assert audit.excluded_val_part == 2


def test_meta_checklist_omits_hidden_check_fields():
    meta = _make_meta("plate", (110.0, 50.0, 6.0), volume=33000.0)
    checklist = sft_data.build_meta_checklist(meta, "plate")
    assert "first-angle" in checklist
    assert "top, front, right" in checklist
    assert "110.0 -> w" in checklist
    assert "33000" not in checklist


def test_prepare_and_verify_bundle_end_to_end(tmp_path):
    ds_root = tmp_path / "draftforge"
    fams = ("plate", "disc")
    for fam in fams:
        train_rows = [_make_row(fam, n) for n in range(1, 25)]
        test_rows = [_make_row(fam, 900, split="test", size=(99.0, 88.0, 7.0))]
        # Inject one geometric twin of test_rows into train_rows.
        train_rows.append(_make_row(fam, 500, size=(99.0, 88.0, 7.0)))
        _write_parquet(train_rows, ds_root / "data" / fam / "train-00000.parquet")
        _write_parquet(test_rows, ds_root / "data" / fam / "test-00000.parquet")

    bench_manifest = tmp_path / "bench.json"
    dataset.write_manifest(
        [dataset.Part("plate-0900-d0", "plate-0900", "plate", "plate_std")],
        bench_manifest,
    )
    never_train = tmp_path / "never.json"
    never_train.write_text(
        json.dumps({"revision": dataset.REVISION, "parts": {"plate-0001": ["plate-0900"]}})
    )
    val_manifest = tmp_path / "val.json"
    dataset.write_manifest(
        [
            dataset.Part("plate-0002-d0", "plate-0002", "plate", "plate_std"),
            dataset.Part("disc-0002-d0", "disc-0002", "disc", "disc_std"),
        ],
        val_manifest,
    )

    out_dir = tmp_path / "bundle"
    info = sft_data.prepare_bundle(
        ds_root,
        out_dir,
        preset="full",
        families=fams,
        script_variant="mix",
        thinking_mode="meta-checklist",
        val_manifest=val_manifest,
        never_train=never_train,
        benchmark_manifests=(bench_manifest,),
    )

    assert info["counts"]["val_rows"] == 2
    assert info["audit"]["excluded_forbidden_part"] == 1
    assert info["audit"]["excluded_benchmark_twin"] == 1
    assert info["audit"]["excluded_val_part"] == 2
    assert info["prompt_sha256"] == model.sha256(model.INSTRUCTIONS, model.PROMPT.read_text())

    verified = sft_data.verify_bundle(out_dir)
    assert verified["sha256"] == info["sha256"]

    train_table = pq.read_table(out_dir / "train.parquet").to_pylist()
    assert all(r["part_id"] not in {"plate-0001", "plate-0500", "plate-0002"} for r in train_table)
    assert {r["script_source"] for r in train_table} == {"canonical", "variant"}
    assert all(r["thinking"] for r in train_table)
    for row in train_table[:3]:
        script, unresolved = model.parse_reply(row["assistant"])
        assert "result =" in script and unresolved == []

    # Tampering with a parquet file fails verification.
    (out_dir / "train.parquet").write_bytes(b"corrupted")
    with pytest.raises(DatasetError, match="sha256"):
        sft_data.verify_bundle(out_dir)
