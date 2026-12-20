"""Sandboxed: try the checker on copies of one reference whose right answer is already known.

Usage: try_checker.py FOLDER OUT_DIR
FOLDER holds reference.py and plan.json. Writes one line per copy to tries.jsonl.

Copies that are the same part must pass. Damaged ones must fail. Most damage is one changed
number in the reference's own script, so what is wrong is known without asking the checker.
Whether a change did anything is decided from volume, area, centre and inertia.
"""

import ast
import json
import math
import sys
import time

folder, out_dir = sys.argv[1:]
open(f"{out_dir}/.started", "w").close()
sys.path.insert(0, "/work")  # geometry.py is mounted there

import cadquery as cq  # noqa: E402
import geometry  # noqa: E402
from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert  # noqa: E402
from OCP.BRepGProp import BRepGProp  # noqa: E402
from OCP.GProp import GProp_GProps  # noqa: E402

V = cq.Vector
SOURCE = open(f"{folder}/reference.py").read()
PLAN = json.load(open(f"{folder}/plan.json"))
NO_CHANGE = 1e-7


def solid_of(shape) -> cq.Solid:
    solids = shape.Solids()
    if len(solids) != 1:
        raise ValueError(f"{len(solids)} solids")
    if not solids[0].isValid():
        raise ValueError("not a valid solid")
    return solids[0]


def as_stored(solid: cq.Solid, name: str = "copy") -> cq.Solid:
    """Through a BREP file, as every part goes before it is checked."""
    path = f"/tmp/{name}.brep"
    solid.exportBrep(path)
    return solid_of(cq.Workplane(obj=cq.Shape.importBrep(path)).combine().val())


def run(change: str | None = None, by: float = 0) -> cq.Solid:
    """Run the reference script, adding to one of its named values."""
    tree = ast.parse(SOURCE)
    changed = change is None
    for node in tree.body:
        if changed or not isinstance(node, ast.Assign):
            continue
        if getattr(node.targets[0], "id", None) == change:
            node.value = ast.BinOp(node.value, ast.Add(), ast.Constant(by))
            changed = True
    if not changed:
        raise ValueError(f"no value named {change}")
    space = {"__name__": "__main__"}
    exec(compile(ast.fix_missing_locations(tree), "reference.py", "exec"), space)
    return solid_of(space["result"].combine().val())


def measures(solid: cq.Solid) -> list[float]:
    """Numbers that change whenever the shape does, each as a length in mm."""
    solid = geometry.placed(solid)
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid.wrapped, props, 1e-9)
    inertia, mass = props.MatrixOfInertia(), props.Mass()
    centre = props.CentreOfMass()
    surface = GProp_GProps()
    BRepGProp.SurfaceProperties_s(solid.wrapped, surface, 1e-9)
    box = solid.BoundingBox()
    spread = [math.sqrt(abs(inertia.Value(i, j)) / mass) for i, j in ((1, 1), (2, 2), (3, 3))]
    return [
        mass / surface.Mass(),
        math.sqrt(surface.Mass()),
        *(centre.X(), centre.Y(), centre.Z()),
        *spread,
        *(box.xlen, box.ylen, box.zlen),
    ]


def face_middles(solid: cq.Solid) -> list[V]:
    """Turning a ring of holes moves these but none of the measures."""
    return [face.Center() for face in geometry.placed(solid).Faces()]


def furthest(a: list[V], b: list[V]) -> float:
    return max(min((p - q).Length for q in b) for p in a)


def big_flat_face(solid: cq.Solid) -> tuple[V, V]:
    """A point well inside the largest flat face that has room, and its normal."""
    for face in sorted(solid.Faces(), key=lambda f: -f.Area()):
        if face.geomType() != "PLANE":
            continue
        vertices, triangles = face.tessellate(0.5, 0.5)
        edges = cq.Compound.makeCompound(face.Edges())
        middles = [(vertices[i] + vertices[j] + vertices[k]) / 3 for i, j, k in triangles]
        room, _, best = max(
            (cq.Vertex.makeVertex(*m.toTuple()).distance(edges), i, m)
            for i, m in enumerate(middles)
        )
        if room > 0.8:
            return best, face.normalAt(best)
    raise ValueError("no flat face with room")


def rod(at: V, along: V, radius: float, length: float) -> cq.Solid:
    return cq.Solid.makeCylinder(radius, length, at, along)


def on_face(make, join: bool):
    def damage(solid: cq.Solid) -> cq.Solid:
        at, out = big_flat_face(solid)
        tool = make(at, out)
        return solid_of(solid.fuse(tool) if join else solid.cut(tool))

    return damage


def slab(at: V, out: V, width: float, height: float) -> cq.Solid:
    """A square prism standing on the face, or sunk into it when height is negative."""
    plane = cq.Plane(origin=at.toTuple(), normal=out.toTuple())
    return cq.Workplane(plane).rect(width, width).extrude(height).val()


def dome(at: V, out: V, height: float) -> cq.Solid:
    """A shallow curved bulge, 1.2 mm across."""
    radius = (0.36 + height**2) / (2 * height)
    return cq.Solid.makeSphere(radius, at - out * (radius - height), out).intersect(
        rod(at - out * 0.3, out, 2, 2)
    )


def inside_point(solid: cq.Solid) -> V:
    box, surface = solid.BoundingBox(), cq.Compound.makeCompound(solid.Faces())
    best = (0, None)
    for i in range(1, 8):
        for j in range(1, 8):
            for k in range(1, 8):
                p = V(
                    box.xmin + box.xlen * i / 8,
                    box.ymin + box.ylen * j / 8,
                    box.zmin + box.zlen * k / 8,
                )
                if solid.isInside(p):
                    depth = cq.Vertex.makeVertex(*p.toTuple()).distance(surface)
                    if depth > best[0]:
                        best = (depth, p)
    if best[0] < 0.6:
        raise ValueError("no room inside")
    return best[1]


def cavity(solid: cq.Solid) -> cq.Solid:
    ball = cq.Solid.makeSphere(0.5, inside_point(solid), V(0, 0, 1))
    return solid_of(solid.cut(ball))


def without_faces(choose):
    """Remove faces and let their neighbours close the gap, as if never modelled."""

    def damage(solid: cq.Solid) -> cq.Solid:
        for group in choose(solid):
            tool = BRepAlgoAPI_Defeaturing()
            tool.SetShape(solid.wrapped)
            for face in group:
                tool.AddFaceToRemove(face.wrapped)
            tool.Build()
            if not tool.IsDone():
                continue
            try:
                result = solid_of(cq.Shape.cast(tool.Shape()))
            except ValueError:
                continue
            if abs(result.Volume() - solid.Volume()) > 1e-4:
                return result
        raise ValueError("nothing could be removed")

    return damage


def round_walls(inward: bool):
    def choose(solid: cq.Solid) -> list[tuple]:
        found = [s for s in geometry.surfaces(solid) if s.kind != "plane" and s.kind != "other"]
        if inward:
            found = [s for s in found if s.kind == "cylinder" and s.inward]
        else:
            found = [s for s in found if not (s.kind == "cylinder" and s.inward)]
        return [s.faces for s in sorted(found, key=lambda s: s.area)][:6]

    return choose


def plugged(solid: cq.Solid) -> cq.Solid:
    """A through hole made blind by a 1 mm disc across its middle."""
    for hole in geometry.holes(solid):
        if hole.open_ends == 2 and max(s.end for s in hole.steps) > 2:
            radius = min(s.diameter for s in hole.steps) / 2
            return solid_of(solid.fuse(rod(hole.point - hole.axis * 0.5, hole.axis, radius, 1)))
    raise ValueError("no through hole")


def extra_hole(solid: cq.Solid) -> cq.Solid:
    at, out = big_flat_face(solid)
    return solid_of(solid.cut(rod(at + out, out * -1, 0.5, 2 + 1)))


def split(solid: cq.Solid) -> cq.Solid:
    box = solid.BoundingBox()
    x = box.xmin + 0.37 * box.xlen
    size = (x - box.xmin + 1, box.ylen + 2, box.zlen + 2)
    left = cq.Solid.makeBox(*size, V(box.xmin - 1, box.ymin - 1, box.zmin - 1))
    return solid_of(solid.intersect(left).fuse(solid.cut(left)))


def splines(solid: cq.Solid) -> cq.Solid:
    return solid_of(cq.Shape.cast(BRepBuilderAPI_NurbsConvert(solid.wrapped, True).Shape()))


def turned(solid: cq.Solid) -> cq.Solid:
    return geometry.placed(solid, geometry.ROTATIONS[7])


SAME = {
    "identical": lambda s: s,
    "moved": lambda s: s.translate(V(-31.7, 12.3, 400.1)),
    "turned": turned,
    "faces split": split,
    "faces merged": lambda s: solid_of(s.clean()),
    "stored as splines": splines,
}
DAMAGE = {
    "extra hole, 1 mm": extra_hole,
    "extra block, 0.05 mm high": on_face(lambda at, out: slab(at, out, 1, 0.05), True),
    "extra pit, 0.05 mm deep": on_face(lambda at, out: slab(at, out, 1, -0.05), False),
    "extra bulge, 0.05 mm high": on_face(lambda at, out: dome(at, out, 0.05), True),
    "hidden cavity, 1 mm": cavity,
    "through hole blocked": plugged,
    "hole or concave round missing": without_faces(round_walls(True)),
    "convex round, cone or chamfer missing": without_faces(round_walls(False)),
    "scaled by 1.002": lambda s: solid_of(s.scale(1.002)),
}


def main() -> None:
    reference = as_stored(run(), "reference")
    baseline, middles = measures(reference), face_middles(reference)
    log = open(f"{out_dir}/tries.jsonl", "w")

    def attempt(kind: str, name: str, make) -> None:
        line = {"kind": kind, "name": name}
        started = time.monotonic()
        try:
            copy = as_stored(make())
            numbers = [abs(a - b) for a, b in zip(baseline, measures(copy), strict=True)]
            line["moved_mm"] = max(*numbers, furthest(middles, face_middles(copy)))
        except Exception as error:
            line |= {"status": "not made", "detail": str(error)[:200]}
        else:
            try:
                found = geometry.compare(reference, copy)
            except Exception as error:
                line |= {"status": "no verdict", "detail": str(error)[:200]}
            else:
                line |= {
                    "status": "checked",
                    "shape_correct": found.shape_correct,
                    "orientation_correct": found.orientation_correct,
                    "failed": [r.name for r in found.requirements if not r.passed],
                    "problems": [p for r in found.requirements for p in r.problems][:4],
                }
        line["seconds"] = round(time.monotonic() - started, 2)
        log.write(json.dumps(line) + "\n")
        log.flush()

    for name, make in SAME.items():
        attempt("same", name, lambda make=make: make(reference))
    for name, make in DAMAGE.items():
        attempt("damage", name, lambda make=make: make(reference))
    for change in PLAN:
        name, by = change["name"], change["by"]
        attempt(change["kind"], f"{name} {by:+g}", lambda name=name, by=by: run(name, by))
    log.write(json.dumps({"kind": "end"}) + "\n")


main()
