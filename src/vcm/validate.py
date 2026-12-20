"""Test the checker on training parts with known answers, before trusting it on a benchmark."""

import json
import random
import re
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vcm.convert import write_json
from vcm.dataset import Part
from vcm.sandbox import Limits, run_worker

GEOMETRY = Path(__file__).with_name("geometry.py")
LIMITS = Limits(wall_s=1800)
WORKERS = 8
VALUES_PER_PART = 4
TINY_MM = 0.004  # well inside the 0.01 mm tolerance, so it must pass
WRONG_MM = (0.05, 0.2, 1.0)
WRONG_DEGREES = (0.5, 2.0)
NO_CHANGE_MM = 1e-6

# The first pattern found in a value's name says what kind of mistake changing it is.
KINDS = (
    ("count", r"^n_|_n$"),
    ("angle", r"angle|deg|draft|tilt"),
    ("fillet or chamfer", r"fillet|chamfer|corner|root_r|round|lobe_r"),
    ("position", r"(_|^)(x|y|z|dx|dy|dz)\d?$|spacing|pcd|offset|reach|gap"),
    ("hole or bore size", r"(hole|bore|drill|tap|seat|pin|eye|cbore|csk|groove)\w*_?d\d?$"),
    ("diameter or radius", r"_(d|r)\d?$|radius|diam"),
    ("length", r""),
)


def kind_of(name: str) -> str:
    return next(kind for kind, pattern in KINDS if re.search(pattern, name))


def plan(variables: dict, seed: str) -> list[dict]:
    """Which of a script's values to change, and by how much, with kinds as mixed as possible."""
    rng = random.Random(seed)
    names = [n for n, v in variables.items() if type(v) in (int, float)]
    rng.shuffle(names)
    seen: Counter = Counter()
    order = []
    for name in names:
        order.append((seen[kind_of(name)], name))
        seen[kind_of(name)] += 1
    changes = []
    for _, name in sorted(order, key=lambda pair: pair[0])[:VALUES_PER_PART]:
        kind = kind_of(name)
        if kind == "count":
            steps = [(kind, 1)]
        elif kind == "angle":
            steps = [(kind, by) for by in WRONG_DEGREES]
        else:
            steps = [("tiny", TINY_MM), *((kind, by) for by in WRONG_MM)]
        changes += [{"name": name, "kind": k, "by": by} for k, by in steps]
    return changes


def _try_part(part: Part, sources: Path, out: Path) -> list[dict]:
    folder = out / part.id
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "tries.jsonl").exists():
        with tempfile.TemporaryDirectory(prefix="vcm-") as tmp:
            work, made = Path(tmp, "work"), Path(tmp, "made")
            work.mkdir()
            made.mkdir()
            source = sources / part.id
            (work / "reference.py").write_text((source / "reference.py").read_text())
            variables = json.loads((source / "meta.json").read_text())["variables"]
            write_json(work / "plan.json", plan(variables, part.id))
            run_worker("try_checker", work, made, folder / "log.txt", LIMITS, modules=(GEOMETRY,))
            tries = made / "tries.jsonl"
            (folder / "tries.jsonl").write_text(tries.read_text() if tries.exists() else "")
    lines = [json.loads(t) for t in (folder / "tries.jsonl").read_text().splitlines()]
    if not lines or lines[-1]["kind"] != "end":
        lines.append({"kind": "unfinished", "name": "worker stopped", "status": "no verdict"})
    return [
        line | {"part": part.id, "family": part.family} for line in lines if line["kind"] != "end"
    ]


def judge(line: dict) -> str:
    """Whether the checker's answer was right, given how the copy was made."""
    if line["status"] != "checked":
        return line["status"]
    unchanged = line["moved_mm"] <= NO_CHANGE_MM
    if line["kind"] == "same" or unchanged:
        return "right" if line["shape_correct"] else "false reject"
    if line["kind"] == "tiny":
        return "right" if line["shape_correct"] else "tiny change rejected"
    return "false accept" if line["shape_correct"] else "right"


def validate(parts: list[Part], sources: Path, out: Path) -> dict:
    lines = []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = pool.map(lambda part: _try_part(part, sources, out), parts)
        for number, (part, found) in enumerate(zip(parts, jobs, strict=True), 1):
            for line in found:
                line["verdict"] = judge(line)
            lines += found
            bad = [x for x in found if x["verdict"] not in ("right", "not made")]
            notes = "; ".join(f"{x['name']}: {x['verdict']}" for x in bad)
            print(f"[{number}/{len(parts)}] {part.id}: {len(found)} tries. {notes}", flush=True)
    tables: dict[str, dict] = {"by_kind": defaultdict(Counter), "by_family": defaultdict(Counter)}
    for line in lines:
        kind = (
            f"{line['kind']}: {line['name']}"
            if line["kind"] in ("same", "damage")
            else (
                line["kind"]
                if line["kind"] in ("count", "unfinished")
                else f"{line['kind']} {line['name'].split()[-1]}"
            )
        )
        tables["by_kind"][kind][line["verdict"]] += 1
        tables["by_family"][line["family"]][line["verdict"]] += 1
    summary = {
        "parts": len(parts),
        "totals": dict(Counter(line["verdict"] for line in lines)),
        **{name: {k: dict(v) for k, v in sorted(t.items())} for name, t in tables.items()},
        "to_review": [x for x in lines if x["verdict"] not in ("right", "not made")],
    }
    write_json(out / "summary.json", summary)
    return summary
