import json
import random

import pytest

from vcm.dataset import SHARDS, DatasetError, ensure_shards, is_eligible, select_parts

BUCKETS = ("plate_holes", "plate_holes_edges", "plate_edges", "linearblock")


def make_meta(*, taps=(), screws=(), slots=0, terms=(), projection="first", sheet=True):
    return {
        "part": {
            "complexity_terms": dict.fromkeys(terms, 1),
            "present": {
                "taps": list(taps),
                "screws": [{"spec": s, "n": 1} for s in screws],
                "slots": slots,
            },
        },
        "drawing": {"projection": projection, "sheet": {"paper": "A3"} if sheet else None},
    }


def make_row(bucket, number, *, drawing_idx=0, split="train", dirty=False, **meta):
    part_id = f"{bucket}-{number:03d}"
    return {
        "id": f"{part_id}-d{drawing_idx}",
        "part_id": part_id,
        "drawing_idx": drawing_idx,
        "family": "linearblock" if bucket == "linearblock" else "plate",
        "bucket": bucket,
        "split": split,
        "dirty": dirty,
        "meta": json.dumps(make_meta(**meta)),
    }


def make_rows():
    """Twelve parts per bucket; slots, counterbores and bare sheets are each a minority."""
    rows = []
    for bucket in BUCKETS:
        for n in range(12):
            edges = bucket == "plate_edges"
            features = {
                "projection": "third" if n % 3 == 0 else "first",
                "sheet": n != 5,
                "slots": 1 if edges and n in (1, 2) else 0,
                "screws": ["M6 cbore"] if edges and n in (2, 7) else [],
            }
            rows.append(make_row(bucket, n, **features))
            rows.append(make_row(bucket, n, drawing_idx=1, **features))
    return rows


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        (make_meta(), True),
        (make_meta(screws=["M6 cbore"]), True),
        (make_meta(taps=["M6"]), False),
        (make_meta(screws=["M8 csk"]), False),
        (make_meta(screws=["M6 cbore", "M8 csk"]), False),
        (make_meta(terms=["tapped"]), False),
        (make_meta(terms=["lube"]), False),
        (make_meta(terms=["adjustable"]), False),
    ],
)
def test_ineligible_features(meta, expected):
    assert is_eligible(meta) is expected


def test_eligible_without_plate_feature_summary():
    meta = make_meta()
    del meta["part"]["present"]  # linearblock rows have no such key
    assert is_eligible(meta) is True


def test_selection_mix():
    rows = make_rows()
    rows += [make_row("plate_lugs", n) for n in range(5)]
    parts = select_parts(rows)

    assert [p.bucket for p in parts] == [b for b in BUCKETS for _ in range(4)]
    assert len({p.part_id for p in parts}) == 16
    by_id = {r["id"]: json.loads(r["meta"]) for r in rows}
    metas = [by_id[p.id] for p in parts]
    assert {m["drawing"]["projection"] for m in metas} == {"first", "third"}
    assert any(m["drawing"]["sheet"] is None for m in metas)
    assert any(m["part"]["present"]["slots"] for m in metas)
    assert any("cbore" in s["spec"] for m in metas for s in m["part"]["present"]["screws"])


def test_selection_skips_ineligible_parts():
    rows = make_rows() + [make_row("plate_holes", 900 + n, taps=["M6"]) for n in range(200)]
    assert all(int(p.part_id.rsplit("-", 1)[1]) < 900 for p in select_parts(rows))


def test_selection_is_deterministic():
    rows = make_rows()
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    assert select_parts(shuffled) == select_parts(rows)


@pytest.mark.parametrize("bad", [{"split": "test"}, {"dirty": True}])
def test_selection_rejects_test_split(bad):
    with pytest.raises(ValueError, match="plate_holes-099-d0"):
        select_parts([*make_rows(), make_row("plate_holes", 99, **bad)])


def test_selection_fails_when_mix_is_impossible():
    rows = [r for r in make_rows() if json.loads(r["meta"])["part"]["present"]["slots"] == 0]
    with pytest.raises(DatasetError, match="mix"):
        select_parts(rows)


def test_bad_shard_is_not_overwritten(tmp_path):
    name = next(iter(SHARDS))
    shard = tmp_path / name
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"not the pinned file")
    with pytest.raises(DatasetError, match=shard.name):
        ensure_shards(tmp_path)
    assert shard.read_bytes() == b"not the pinned file"
