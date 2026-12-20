"""Sandbox B: load a STEP or BREP file, measure it and draw four views. Never runs model code.

Usage: inspect_step.py FILE OUT_DIR
Writes measurements.json and, when there is exactly one solid, <view>.svg files.
"""

import json
import math
import sys

# Each view's right, up and toward-viewer axes in model coordinates.
_R2, _R3, _R6 = math.sqrt(2), math.sqrt(3), math.sqrt(6)
VIEWS = {
    "top": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "front": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "right": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "iso": (
        (1 / _R2, 1 / _R2, 0),
        (-1 / _R6, 1 / _R6, 2 / _R6),
        (1 / _R3, -1 / _R3, 1 / _R3),
    ),
}
SVG_OPTIONS = {
    "width": 260,
    "height": None,  # as tall as the part needs
    "marginLeft": 8,
    "marginTop": 8,
    "showAxes": False,
    "showHidden": True,
    "projectionDir": (0, 0, 1),
    "strokeWidth": -1,  # scale with the drawing
    "strokeColor": (20, 20, 20),
    "hiddenColor": (170, 170, 170),
}


def to_view(view: str, point: tuple[float, float, float]) -> tuple[float, ...]:
    """Coordinates of a model point as (right, up, toward viewer)."""
    return tuple(sum(a * p for a, p in zip(axis, point, strict=True)) for axis in VIEWS[view])


def main() -> None:
    path, out_dir = sys.argv[1:]
    open(f"{out_dir}/.started", "w").close()

    import cadquery as cq

    if path.endswith(".brep"):
        loaded = cq.Workplane(obj=cq.Shape.importBrep(path))
    else:
        loaded = cq.importers.importStep(path)
    shape = loaded.combine().val()
    solids = shape.Solids()
    measurements = {"solid_count": len(solids), "valid": False, "volume_mm3": 0, "bbox_mm": []}
    if len(solids) == 1:
        solid = solids[0]
        box = solid.BoundingBox()
        measurements |= {
            "valid": solid.isValid(),
            "volume_mm3": solid.Volume(),
            "bbox_mm": [box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax],
        }
    # Written before drawing: a view that fails says nothing about the solid.
    with open(f"{out_dir}/measurements.json", "w") as f:
        json.dump(measurements, f)
    if len(solids) == 1:
        placed = solid.translate(cq.Vector(-box.xmin, -box.ymin, -box.zmin))
        for view, (right, _up, toward) in VIEWS.items():
            # Turn the solid so CadQuery always looks down +Z; left to itself it picks
            # its own in-plane rotation for other directions.
            plane = cq.Plane(origin=(0, 0, 0), xDir=right, normal=toward)
            turned = placed.moved(cq.Location(plane).inverse)
            cq.exporters.export(turned, f"{out_dir}/{view}.svg", opt=SVG_OPTIONS)


if __name__ == "__main__":
    main()
