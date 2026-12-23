"""Sandboxed: describe the model's own solid for a verify turn. Never runs model code.

Usage: summarize_solid.py FILE OUT_DIR
Writes summary.json and summary.txt.
"""

import json
import sys

path, out_dir = sys.argv[1:]
open(f"{out_dir}/.started", "w").close()
sys.path.insert(0, "/work")  # geometry.py and solid_summary.py are mounted there

import cadquery as cq  # noqa: E402
from solid_summary import describe, summarize  # noqa: E402

if path.endswith(".brep"):
    loaded = cq.Workplane(obj=cq.Shape.importBrep(path))
else:
    loaded = cq.importers.importStep(path)
solids = loaded.combine().val().Solids()
if len(solids) != 1:
    raise SystemExit(f"expected 1 solid, found {len(solids)}")
summary = summarize(solids[0])
with open(f"{out_dir}/summary.json", "w") as f:
    json.dump(summary, f)
with open(f"{out_dir}/summary.txt", "w") as f:
    f.write(describe(summary))
