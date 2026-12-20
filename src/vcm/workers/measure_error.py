"""Sandboxed: how far a generated part is from its reference, in mm. Never runs model code.

Usage: measure_error.py FOLDER OUT_DIR
FOLDER holds both parts and rotation.json, the orientation the checker compared in.
Writes error.json. This describes a part and never decides whether it is correct.
"""

import json
import random
import sys

folder, out_dir = sys.argv[1:]
open(f"{out_dir}/.started", "w").close()
sys.path.insert(0, "/work")  # geometry.py and pair_files.py are mounted there

import cadquery as cq  # noqa: E402
from geometry import distance_to, placed  # noqa: E402
from OCP.BRep import BRep_Tool  # noqa: E402
from OCP.gp import gp_Pnt  # noqa: E402
from OCP.ShapeAnalysis import ShapeAnalysis_Surface  # noqa: E402
from pair_files import load  # noqa: E402

POINTS = 400  # on each part
MESH, MESH_ANGLE = 0.005, 0.1


def sample(solid: cq.Solid) -> list[cq.Vector]:
    """Points spread evenly by area over the surface."""
    corners, areas, owners = [], [], []
    for face in solid.Faces():
        surface = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face.wrapped))
        vertices, triangles = face.tessellate(MESH, MESH_ANGLE)
        for triangle in triangles:
            a, b, c = (vertices[i] for i in triangle)
            corners.append((a, b, c))
            areas.append((b - a).cross(c - a).Length)
            owners.append(surface)
    rng, points = random.Random(1), []
    for i in rng.choices(range(len(corners)), areas, k=POINTS):
        (a, b, c), surface = corners[i], owners[i]
        u, v = rng.random(), rng.random()
        if u + v > 1:
            u, v = 1 - u, 1 - v
        # A triangle cuts across a curve, so move the point onto the surface itself.
        flat = gp_Pnt(*(a + (b - a) * u + (c - a) * v).toTuple())
        exact = surface.Value(surface.ValueOfUV(flat, 1e-6))
        points.append(cq.Vector(exact.X(), exact.Y(), exact.Z()))
    return points


def distances(solid: cq.Solid, other: cq.Solid) -> list[float]:
    faces = other.Faces()
    boundary = cq.Compound.makeCompound(faces).wrapped
    return [distance_to(point, faces, boundary) for point in sample(solid)]


with open(f"{folder}/rotation.json") as f:
    x, z = json.load(f)
reference, generated = (
    placed(load(folder, "reference")),
    placed(load(folder, "generated"), (tuple(x), tuple(z))),
)
found = sorted(distances(reference, generated) + distances(generated, reference))
volume = reference.Volume()
error = {
    "volume_error_percent": 100 * abs(generated.Volume() - volume) / volume,
    "surface_mean_mm": sum(found) / len(found),
    "surface_p95_mm": found[int(0.95 * len(found))],
    "surface_max_mm": found[-1],
}
with open(f"{out_dir}/error.json", "w") as f:
    json.dump(error, f)
