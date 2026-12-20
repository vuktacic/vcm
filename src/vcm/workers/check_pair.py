"""Sandboxed: compare a generated part with its reference. Never runs model code.

Usage: check_pair.py FOLDER OUT_DIR
Writes check.json.
"""

import json
import sys
from dataclasses import asdict

folder, out_dir = sys.argv[1:]
open(f"{out_dir}/.started", "w").close()
sys.path.insert(0, "/work")  # geometry.py and pair_files.py are mounted there

from geometry import compare  # noqa: E402
from pair_files import load  # noqa: E402

result = asdict(compare(load(folder, "reference"), load(folder, "generated")))
with open(f"{out_dir}/check.json", "w") as f:
    json.dump(result, f)
