"""Pinned DraftForge data: verify shards, choose the smoke-test parts, extract them."""

import hashlib
import json
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import zip_longest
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
# The broad benchmark draws about equally from every family that has suitable parts.
FAMILIES = (
    "conrod",
    "disc",
    "flangehousing",
    "graphlink",
    "hexnut",
    "key",
    "knob",
    "lever",
    "link",
    "locknut",
    "masterrod",
    "pillowblock",
    "pin",
    "plate",
    "shaft",
    "square_nut",
    "wingnut",
)
BROAD_COUNTS = {family: 5 if family in ("disc", "square_nut") else 6 for family in FAMILIES}
# Its reference script makes an invalid solid in this version of CadQuery.
BAD_REFERENCES = {"flangehousing-2000646"}
BUCKETS = ("plate_holes", "plate_holes_edges", "plate_edges", "linearblock")
PARTS_PER_BUCKET = 4
# "adjustable" is a precaution: those blocks may use a threaded adjuster.
EXCLUDED_TERMS = {"tapped", "lube", "adjustable"}
MAX_DRAWS = 10_000
SHARD_PINS = Path("configs/shards.json")
USED_TEST_PARTS = Path("configs/used_test_parts.json")
BROAD_SEED = 20261220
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


def shape_key(family: str, meta: dict) -> str:
    """The same for two parts of a family with one size and volume: in practice, one shape."""
    check = meta["check"]
    box = check["bbox_mm"]
    size = [round(box[i + 3] - box[i], 2) for i in range(3)]
    return json.dumps([family, float(f"{check['volume_mm3']:.5g}"), size])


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


def select_by_family(
    rows: list[dict], split: str, counts: dict[str, int], used: set[str], seed: int
) -> list[Part]:
    """Choose a fixed number of parts per family, taking its buckets in turn.

    Parts in used are never chosen, nor are two of the same shape. Parts with a marked external
    thread are left out.
    """
    buckets = sorted({r["bucket"] for r in rows if r["family"] in counts})
    candidates = _candidates(rows, split, buckets)
    families = {r["bucket"]: r["family"] for r in rows}
    rng, chosen = random.Random(seed), []
    shapes = {
        row["part_id"]: shape_key(row["family"], meta)
        for pairs in candidates.values()
        for row, meta in pairs.values()
    }
    for family, count in counts.items():
        piles = []
        for bucket in (b for b in buckets if families[b] == family):
            pile = [
                row
                for part_id, (row, meta) in candidates[bucket].items()
                if part_id not in used and "thread" not in meta["part"]["complexity_terms"]
            ]
            rng.shuffle(pile)
            # Left out after shuffling, so finding another bad one replaces only that part.
            piles.append([row for row in pile if row["part_id"] not in BAD_REFERENCES])
        rng.shuffle(piles)
        # Simple parts repeat, so only the first of each shape counts.
        mixed = [row for turn in zip_longest(*piles) for row in turn if row]
        drawn = list({shapes[row["part_id"]]: row for row in reversed(mixed)}.values())[::-1][
            :count
        ]
        if len(drawn) < count:
            raise DatasetError(f"{family} has {len(drawn)} suitable parts, need {count}")
        chosen += sorted(drawn, key=lambda r: r["id"])
    return [Part(r["id"], r["part_id"], r["family"], r["bucket"]) for r in chosen]


def read_rows(shards: list[Path]) -> list[dict]:
    import pyarrow.parquet as pq

    return [r for s in shards for r in pq.read_table(s, columns=SELECTION_COLUMNS).to_pylist()]


def family_shards(split: str, families: Iterable[str] = FAMILIES) -> dict[str, str]:
    """The pinned files holding one split of these families."""
    pins = json.loads(SHARD_PINS.read_text())
    if pins["revision"] != REVISION:
        raise DatasetError(f"{SHARD_PINS} was made for a different dataset revision")
    return {
        name: digest
        for name, digest in pins["sha256"].items()
        if name.split("/")[1] in families and name.split("/")[2].startswith(split)
    }


def used_test_parts() -> set[str]:
    """Test parts that were already scored or looked at, so are no longer a fair test."""
    return set(json.loads(USED_TEST_PARTS.read_text())["parts"])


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
        if not wanted:
            break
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
