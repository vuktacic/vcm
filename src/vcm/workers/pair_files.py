"""Load a pair of parts from a folder. Mounted beside the workers that compare them."""

from pathlib import Path

import cadquery as cq


def load(folder: str, name: str) -> cq.Solid:
    """The one solid in NAME.brep or, without that, NAME.step."""
    exact = Path(folder, f"{name}.brep")
    if exact.exists():
        loaded = cq.Workplane(obj=cq.Shape.importBrep(str(exact)))
    else:
        loaded = cq.importers.importStep(str(Path(folder, f"{name}.step")))
    solids = loaded.combine().val().Solids()
    if len(solids) != 1:
        raise ValueError(f"the {name} file has {len(solids)} solids, expected 1")
    return solids[0]
