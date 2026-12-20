"""Pinned DraftForge data: verify shards, choose the smoke-test parts, extract them."""

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

REPO = "dattasid/draftforge-cad-engineering-drawings"
REVISION = "3bd33b9146f7e784f68197bdb2c3c10d20596e04"  # tag v2.0
SHARDS = {
    "data/plate/train-00001-of-00005.parquet": (
        "bb1b0e1935e03696ae8f2c41adc5052f42c85b561f5a9badf55de2e6b18ea3c1"
    ),
    "data/linearblock/train-00001-of-00002.parquet": (
        "8819d04f8b56106b09969c59dd80e976aa135e25774405964f4d3685e83b03d2"
    ),
}
# The held-out split. Read only to choose, build and score the evaluation parts.
EVAL_SHARDS = {
    "data/plate/test-00000-of-00001.parquet": (
        "8e4e44af5ef41a8ab627c902cf9b57a4d0fad2ecdc8e38ce00b7d808b31294d8"
    ),
    "data/linearblock/test-00000-of-00001.parquet": (
        "36f9a5392ca648fc6ec6513056fef420f76996bc5bf450eb2753b2a422a56585"
    ),
}
EVAL_COUNTS = {
    "plate_all": 25,
    "plate_lugs": 25,
    "plate_edges": 20,
    "linearblock": 20,
    "plate_holes": 5,
    "plate_holes_edges": 5,
}
BUCKETS = ("plate_holes", "plate_holes_edges", "plate_edges", "linearblock")
PARTS_PER_BUCKET = 4
# "adjustable" is a precaution: those blocks may use a threaded adjuster.
EXCLUDED_TERMS = {"tapped", "lube", "adjustable"}
MAX_DRAWS = 10_000
SELECTION_COLUMNS = [
    "id",
    "part_id",
    "drawing_idx",
    "family",
    "bucket",
    "split",
    "dirty",
    "meta",
]


class DatasetError(Exception):
    """The pinned data is missing, altered, or can't satisfy the selection."""


@dataclass(frozen=True)
class Part:
    id: str
    part_id: str
    family: str
    bucket: str


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure_shards(root: Path, shards: dict[str, str] = SHARDS) -> list[Path]:
    """Return the pinned shards under root, downloading only those that are absent."""
    paths = []
    for name, expected in shards.items():
        path = root / name
        if not path.exists():
            from huggingface_hub import hf_hub_download

            print(f"downloading {name}", flush=True)
            hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=root)
        if _sha256(path) != expected:
            raise DatasetError(
                f"{path} does not match DraftForge v2.0. It was left unchanged; "
                "move it away and run fetch again."
            )
        paths.append(path)
    return paths


def _screw_specs(meta: dict) -> list[str]:
    return [s["spec"] for s in meta["part"].get("present", {}).get("screws", [])]


def is_eligible(meta: dict) -> bool:
    """True when the part has no threads, countersinks or lubrication holes."""
    part = meta["part"]
    return not (
        part.get("present", {}).get("taps")
        or any("csk" in spec for spec in _screw_specs(meta))
        or EXCLUDED_TERMS & part["complexity_terms"].keys()
    )


def _has_required_mix(metas: list[dict]) -> bool:
    return (
        {m["drawing"]["projection"] for m in metas} == {"first", "third"}
        and any(m["drawing"].get("sheet") is None for m in metas)
        and any(m["part"].get("present", {}).get("slots") for m in metas)
        and any("cbore" in spec for m in metas for spec in _screw_specs(m))
    )


def _candidates(rows: list[dict], split: str, buckets) -> dict[str, dict[str, tuple[dict, dict]]]:
    """Eligible parts by bucket, with one drawing and its metadata for each."""
    candidates: dict[str, dict[str, tuple[dict, dict]]] = {bucket: {} for bucket in buckets}
    for row in sorted(rows, key=lambda r: r["id"]):
        if row["split"] != split or row["dirty"]:
            raise ValueError(f"{row['id']} is not a clean {split} row")
        if row["bucket"] not in candidates:
            continue
        meta = json.loads(row["meta"])
        if is_eligible(meta):
            # Sorted ids put the lowest drawing_idx first.
            candidates[row["bucket"]].setdefault(row["part_id"], (row, meta))
    return candidates


def select_parts(rows: list[dict], seed: int = 20261219) -> list[Part]:
    """Choose four parts per bucket, redrawing until the required variety is present."""
    candidates = _candidates(rows, "train", BUCKETS)
    for bucket in BUCKETS:
        if len(candidates[bucket]) < PARTS_PER_BUCKET:
            raise DatasetError(f"not enough eligible parts in {bucket}")

    rng = random.Random(seed)
    for _ in range(MAX_DRAWS):
        chosen = []
        for bucket in BUCKETS:
            drawn = rng.sample(list(candidates[bucket].values()), PARTS_PER_BUCKET)
            chosen += sorted(drawn, key=lambda pair: pair[0]["id"])
        if _has_required_mix([meta for _, meta in chosen]):
            return [Part(r["id"], r["part_id"], r["family"], r["bucket"]) for r, _ in chosen]
    raise DatasetError(f"no draw met the required feature mix in {MAX_DRAWS} tries")


def select_eval_parts(rows: list[dict], seed: int = 20261219) -> list[Part]:
    """Choose the held-out parts, with a fixed number from each bucket."""
    candidates = _candidates(rows, "test", EVAL_COUNTS)
    rng = random.Random(seed)
    chosen = []
    for bucket, count in EVAL_COUNTS.items():
        available = [row for row, _ in candidates[bucket].values()]
        if len(available) < count:
            raise DatasetError(f"{bucket} has {len(available)} eligible parts, need {count}")
        chosen += sorted(rng.sample(available, count), key=lambda r: r["id"])
    return [Part(r["id"], r["part_id"], r["family"], r["bucket"]) for r in chosen]


def read_rows(shards: list[Path]) -> list[dict]:
    import pyarrow.parquet as pq

    return [r for s in shards for r in pq.read_table(s, columns=SELECTION_COLUMNS).to_pylist()]


def write_manifest(parts: list[Part], path: Path) -> None:
    manifest = {"dataset": REPO, "revision": REVISION, "parts": [asdict(p) for p in parts]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def load_manifest(path: Path) -> list[Part]:
    manifest = json.loads(path.read_text())
    if manifest["revision"] != REVISION:
        raise DatasetError(f"{path} was made for a different dataset revision")
    return [Part(**p) for p in manifest["parts"]]


def extract(parts: list[Part], shards: list[Path], out: Path) -> None:
    """Write each part's drawing, reference script and metadata to its own folder."""
    import pyarrow.parquet as pq

    wanted = {p.id for p in parts}
    for shard in shards:
        table = pq.read_table(
            shard,
            columns=["id", "image", "script", "meta"],
            filters=[("id", "in", sorted(wanted))],
        )
        for row in table.to_pylist():
            folder = out / row["id"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "drawing.png").write_bytes(row["image"]["bytes"])
            (folder / "reference.py").write_text(row["script"])
            (folder / "meta.json").write_text(row["meta"])
            wanted.discard(row["id"])
    if wanted:
        raise DatasetError(f"parts missing from the shards: {', '.join(sorted(wanted))}")
