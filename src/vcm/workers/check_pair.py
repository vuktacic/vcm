"""Sandboxed: compare generated.step with reference.step. Never runs model code.

Usage: check_pair.py FOLDER OUT_DIR
Writes check.json.
"""

import json
import sys
from dataclasses import asdict

folder, out_dir = sys.argv[1:]
open(f"{out_dir}/.started", "w").close()
sys.path.insert(0, "/work")  # geometry.py is mounted there

import cadquery as cq  # noqa: E402
from geometry import compare  # noqa: E402


def load(name: str) -> cq.Solid:
    solids = cq.importers.importStep(f"{folder}/{name}.step").combine().val().Solids()
    if len(solids) != 1:
        raise ValueError(f"the {name} file has {len(solids)} solids, expected 1")
    return solids[0]


result = asdict(compare(load("reference"), load("generated")))
with open(f"{out_dir}/check.json", "w") as f:
    json.dump(result, f)
