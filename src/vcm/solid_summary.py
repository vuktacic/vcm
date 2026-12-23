"""Describe a solid in the drawing's own terms, so a model can compare it with the drawing.

Runs inside the sandbox beside geometry.py. It only ever reads the model's own solid: nothing
here may come from a reference part, which a real drawing doesn't have.
"""

import cadquery as cq

try:  # in the sandbox, geometry.py is mounted beside this file
    from geometry import _all_round_steps, _number, holes, surfaces
except ImportError:
    from vcm.geometry import _all_round_steps, _number, holes, surfaces

MAX_ITEMS = 30
AXES = {"X": cq.Vector(1, 0, 0), "Y": cq.Vector(0, 1, 0), "Z": cq.Vector(0, 0, 1)}
# The view that looks down each axis, and its (right, up) axes, as the prompt defines them.
VIEWS = {"Z": ("top", "X", "Y"), "Y": ("front", "X", "Z"), "X": ("right", "Y", "Z")}
EDGE_WORDS = {"X": ("left", "right"), "Y": ("bottom", "top"), "Z": ("bottom", "top")}
FRONT_Y_WORDS = ("front", "back")  # Y seen from the front view's side is depth, not height


def _axis_name(direction: cq.Vector) -> str | None:
    for name, axis in AXES.items():
        if abs(abs(direction.dot(axis)) - 1) < 1e-6:
            return name
    return None


def _coordinate(point: cq.Vector, name: str) -> float:
    return getattr(point, name.lower())


def _edges(point: cq.Vector, name: str, low: dict, high: dict, view: str) -> str:
    """How far a point is from the part's two outer edges along one axis."""
    value = _coordinate(point, name)
    near, far = EDGE_WORDS[name]
    if view == "right" and name == "Y":
        near, far = FRONT_Y_WORDS
    return (
        f"{_number(value - low[name])} from the {near} edge, "
        f"{_number(high[name] - value)} from the {far} edge"
    )


def summarize(solid: cq.Solid) -> dict:
    """The solid's size, holes and round outer surfaces, as plain data."""
    box = solid.BoundingBox()
    low = {"X": box.xmin, "Y": box.ymin, "Z": box.zmin}
    high = {"X": box.xmax, "Y": box.ymax, "Z": box.zmax}
    found = []
    for hole in holes(solid):
        start = min(s.start for s in hole.steps)
        end = max(s.end for s in hole.steps)
        found.append(
            {
                "diameters": [s.diameter for s in hole.steps],
                "kind": {0: "closed", 1: "blind", 2: "through"}[hole.open_ends],
                "depth": end - start,
                "axis": _axis_name(hole.axis),
                "direction": list(hole.axis.toTuple()),
                "point": list(hole.point.toTuple()),
            }
        )
    rounds = []
    for surface in surfaces(solid):
        if surface.kind != "cylinder" or surface.inward:
            continue
        for step in _all_round_steps(surface):
            rounds.append(
                {
                    "diameter": step.diameter,
                    "axis": _axis_name(surface.direction),
                    "direction": list(surface.direction.toTuple()),
                    "point": list(surface.at.toTuple()),
                    "start": step.start,
                    "end": step.end,
                }
            )
    return {
        "bbox_mm": [box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax],
        "low": low,
        "high": high,
        "holes": found,
        "rounds": rounds,
    }


def _hole_line(hole: dict, low: dict, high: dict) -> str:
    diameters = "/".join(f"Ø{_number(d)}" for d in hole["diameters"])
    head = f"{diameters} {hole['kind']}, depth {_number(hole['depth'])}"
    point = cq.Vector(*hole["point"])
    if hole["axis"] is None:
        direction = ", ".join(_number(c) for c in hole["direction"])
        place = ", ".join(_number(c) for c in hole["point"])
        return f"{head}, tilted along ({direction}), centre at ({place})"
    view, right, up = VIEWS[hole["axis"]]
    return (
        f"{head}, along {hole['axis']}. In the {view} view: "
        f"{_edges(point, right, low, high, view)}; {_edges(point, up, low, high, view)}"
    )


def _round_line(item: dict) -> str:
    head = f"Ø{_number(item['diameter'])}"
    if item["axis"] is None:
        direction = ", ".join(_number(c) for c in item["direction"])
        return f"{head}, along ({direction}), length {_number(item['end'] - item['start'])}"
    name = item["axis"]
    return f"{head}, along {name}, from {name} = {_number(item['start'])} to {_number(item['end'])}"


def describe(summary: dict) -> str:
    """The summary as short text, in the words the prompt uses for views and axes."""
    low, high = summary["low"], summary["high"]
    size = [high[n] - low[n] for n in "XYZ"]
    corner = ", ".join(_number(low[n]) for n in "XYZ")
    lines = [
        f"Overall size: {' x '.join(_number(s) for s in size)} mm (X x Y x Z), "
        f"minimum corner at ({corner})."
    ]
    found = summary["holes"]
    lines.append(f"Holes: {len(found)}." if found else "Holes: none.")
    lines += [f"- {_hole_line(h, low, high)}" for h in found[:MAX_ITEMS]]
    if len(found) > MAX_ITEMS:
        lines.append(f"- ... and {len(found) - MAX_ITEMS} more")
    rounds = summary["rounds"]
    if rounds:
        lines.append(f"Round outer surfaces: {len(rounds)}.")
        lines += [f"- {_round_line(r)}" for r in rounds[:MAX_ITEMS]]
        if len(rounds) > MAX_ITEMS:
            lines.append(f"- ... and {len(rounds) - MAX_ITEMS} more")
    return "\n".join(lines)
