"""Sandboxed: turn a STEP file into a binary STL for display. Never runs model code.

Usage: mesh.py STEP OUT_DIR
"""

import sys

step, out_dir = sys.argv[1:]
open(f"{out_dir}/.started", "w").close()

import cadquery as cq  # noqa: E402

shape = cq.importers.importStep(step).val()
shape.exportStl(f"{out_dir}/model.stl", tolerance=0.05, angularTolerance=0.1, ascii=False)
