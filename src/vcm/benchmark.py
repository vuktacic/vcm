"""The permanent benchmarks. Their parts and the files behind them never change.

Scores from different benchmarks are never combined.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from vcm import dataset

FROZEN = Path("configs/benchmarks.json")


@dataclass(frozen=True)
class Benchmark:
    manifest: Path
    about: str


BENCHMARKS = {
    "narrow": Benchmark(Path("configs/eval_parts.json"), "80 plates and 20 linear bearing blocks"),
    "broad": Benchmark(Path("configs/broad_parts.json"), "100 parts from 17 families"),
}


def shards(name: str) -> dict[str, str]:
    return dataset.EVAL_SHARDS if name == "narrow" else dataset.family_shards("test")


def select(name: str, paths: list[Path]) -> list[dataset.Part]:
    rows = dataset.read_rows(paths)
    if name == "narrow":
        return dataset.select_eval_parts(rows)
    taken = {p.part_id for p in dataset.load_manifest(BENCHMARKS["narrow"].manifest)}
    return dataset.select_by_family(
        rows,
        "test",
        dataset.BROAD_COUNTS,
        taken | dataset.used_test_parts(),
        dataset.BROAD_SEED,
    )


def fingerprint(parts: list[dataset.Part], sources: Path) -> dict:
    """Changes if any part, drawing, reference script or published size does."""
    digests = {"parts": hashlib.sha256(json.dumps([asdict(p) for p in parts]).encode())}
    for name in ("drawing.png", "reference.py", "meta.json"):
        digests[name] = hashlib.sha256()
        for part in parts:
            content = (sources / part.id / name).read_bytes()
            digests[name].update(hashlib.sha256(content).digest())
    return {name: digest.hexdigest() for name, digest in digests.items()}


def freeze(name: str, parts: list[dataset.Part], sources: Path) -> None:
    """Record a benchmark's contents. It can be done once."""
    frozen = json.loads(FROZEN.read_text()) if FROZEN.exists() else {}
    if name in frozen:
        raise dataset.DatasetError(f"the {name} benchmark is already frozen")
    frozen[name] = {"about": BENCHMARKS[name].about, **fingerprint(parts, sources)}
    FROZEN.write_text(json.dumps(frozen, indent=2) + "\n")


def require_frozen(name: str, parts: list[dataset.Part], sources: Path) -> None:
    frozen = json.loads(FROZEN.read_text()).get(name, {}) if FROZEN.exists() else {}
    found = fingerprint(parts, sources)
    if changed := [key for key, digest in found.items() if frozen.get(key) != digest]:
        raise dataset.DatasetError(
            f"the {name} benchmark doesn't match {FROZEN}: {', '.join(changed)} differ"
        )
