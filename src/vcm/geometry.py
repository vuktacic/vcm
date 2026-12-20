"""Read the surfaces and holes of a solid in a way that ignores how its faces are split.

Runs inside the sandbox, so it only imports CadQuery and the standard library.
"""

import math
from collections import Counter
from dataclasses import dataclass

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_REVERSED

Vector = cq.Vector
SAME_MM = 1e-3  # faces this close lie on one surface
SAME_ANGLE = math.radians(0.01)
EDGE_SAMPLES = 180
SECTORS = 36
PROBE_MM = 0.05


@dataclass(frozen=True)
class Surface:
    """All the faces that lie on one plane, cylinder, cone, sphere or torus."""

    kind: str
    at: Vector  # a point on the plane or axis level with the faces; otherwise the centre
    direction: Vector | None  # outward normal or axis
    sizes: tuple[float, ...]  # radii in mm, then a cone's half angle in radians
    inward: bool  # curved surfaces only: True when the material is outside the curve
    area: float = 0
    edge_length: float = 0
    faces: tuple = ()


@dataclass(frozen=True)
class Step:
    diameter: float
    start: float  # distance along the hole's axis
    end: float


@dataclass(frozen=True)
class Hole:
    steps: tuple[Step, ...]
    axis: Vector
    point: Vector  # the middle of the hole, on its axis
    open_ends: int


def angle_between(a: Vector, b: Vector) -> float:
    return math.atan2(a.cross(b).Length, a.dot(b))


def distance_to_axis(point: Vector, on_axis: Vector, axis: Vector) -> float:
    return (point - on_axis).cross(axis).Length


def _project(point: Vector, on_axis: Vector, axis: Vector) -> Vector:
    return on_axis + axis * (point - on_axis).dot(axis)


def _vector(p) -> Vector:
    return Vector(p.X(), p.Y(), p.Z())


def _unsigned(axis: Vector) -> Vector:
    """One fixed choice between an axis and its opposite."""
    leading = next(c for c in axis.toTuple() if abs(c) > 1e-6)
    return axis if leading > 0 else axis * -1


def _outward_sample(face: cq.Face, adaptor: BRepAdaptor_Surface) -> tuple[Vector, Vector]:
    """A point on the face's surface and the direction out of the material there."""
    u = (adaptor.FirstUParameter() + adaptor.LastUParameter()) / 2
    v = (adaptor.FirstVParameter() + adaptor.LastVParameter()) / 2
    point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    adaptor.D1(u, v, point, du, dv)
    normal = _vector(du.Crossed(dv))
    if face.wrapped.Orientation() == TopAbs_REVERSED:
        normal = normal * -1
    return _vector(point), normal


def _read(face: cq.Face) -> Surface:
    kind = face.geomType()
    centre = face.Center()
    if kind not in ("PLANE", "CYLINDER", "CONE", "SPHERE", "TORUS"):
        return Surface("other", centre, None, (), False)
    adaptor = BRepAdaptor_Surface(face.wrapped)
    point, normal = _outward_sample(face, adaptor)
    if kind == "PLANE":
        return Surface("plane", centre, normal.normalized(), (), False)
    if kind == "SPHERE":
        sphere = adaptor.Sphere()
        middle = _vector(sphere.Location())
        inward = normal.dot(point - middle) < 0
        return Surface("sphere", middle, None, (sphere.Radius(),), inward)

    shape = {"CYLINDER": adaptor.Cylinder, "CONE": adaptor.Cone, "TORUS": adaptor.Torus}[kind]()
    origin, axis = _vector(shape.Axis().Location()), _vector(shape.Axis().Direction())
    radial = point - _project(point, origin, axis)
    if kind == "CYLINDER":
        at = _project(centre, origin, axis)
        inward = normal.dot(radial) < 0
        return Surface("cylinder", at, _unsigned(axis), (shape.Radius(),), inward)
    if kind == "CONE":
        apex = _vector(shape.Apex())
        opening = _project(point, origin, axis) - apex
        sizes = (abs(shape.SemiAngle()),)
        return Surface("cone", apex, opening.normalized(), sizes, normal.dot(radial) < 0)
    middle = _vector(shape.Location())
    tube_centre = middle + radial.normalized() * shape.MajorRadius()
    sizes = (shape.MajorRadius(), shape.MinorRadius())
    inward = normal.dot(point - tube_centre) < 0
    return Surface("torus", middle, _unsigned(axis), sizes, inward)


def same_surface(a: Surface, b: Surface, mm: float, angle: float) -> bool:
    """True when both lie on one surface, within mm and angle, facing the same way."""
    if a.kind != b.kind or a.inward != b.inward:
        return False
    if a.kind == "other":
        return True  # compared by total area only
    if a.direction and angle_between(a.direction, b.direction) > angle:
        return False
    if a.kind == "cone":
        if abs(a.sizes[0] - b.sizes[0]) > angle:
            return False
        # An apex moves further than the surface does, the narrower the cone.
        return (a.at - b.at).Length <= mm / max(math.sin(a.sizes[0]), 0.01)
    if any(abs(x - y) > mm for x, y in zip(a.sizes, b.sizes, strict=True)):
        return False
    gap = a.at - b.at
    if a.kind == "plane":
        return max(abs(gap.dot(a.direction)), abs(gap.dot(b.direction))) <= mm
    if a.kind == "cylinder":
        return (
            max(
                distance_to_axis(b.at, a.at, a.direction),
                distance_to_axis(a.at, b.at, b.direction),
            )
            <= mm
        )
    return gap.Length <= mm


def _combine(members: list[tuple[cq.Face, Surface]]) -> Surface:
    first = members[0][1]
    faces = tuple(face for face, _ in members)
    area = sum(face.Area() for face in faces)
    # An edge shared by two faces of the group is only where the surface was split.
    edges = [edge for face in faces for edge in face.Edges()]
    uses = Counter(edges)
    edge_length = sum(edge.Length() for edge, count in uses.items() if count == 1)
    at = first.at
    if first.kind in ("plane", "cylinder", "other"):
        at = sum((s.at * f.Area() for f, s in members), Vector()) * (1 / area)
    return Surface(
        first.kind, at, first.direction, first.sizes, first.inward, area, edge_length, faces
    )


def surfaces(solid: cq.Solid) -> list[Surface]:
    groups: list[list[tuple[cq.Face, Surface]]] = []
    for face in solid.Faces():
        read = _read(face)
        for group in groups:
            if same_surface(group[0][1], read, SAME_MM, SAME_ANGLE):
                group.append((face, read))
                break
        else:
            groups.append([(face, read)])
    return [_combine(group) for group in groups]


def _edge_points(face: cq.Face) -> list[Vector]:
    points = []
    for edge in face.Edges():
        curve = BRepAdaptor_Curve(edge.wrapped)
        first, last = curve.FirstParameter(), curve.LastParameter()
        points += [
            _vector(curve.Value(first + (last - first) * i / EDGE_SAMPLES))
            for i in range(EDGE_SAMPLES + 1)
        ]
    return points


def _all_round_steps(surface: Surface) -> list[Step]:
    """Where an inward cylinder has wall, or [] if the wall doesn't go all the way round."""
    axis = surface.direction
    across = Vector(0, 0, 1) if abs(axis.z) < 0.9 else Vector(1, 0, 0)
    x = axis.cross(across).normalized()
    y = axis.cross(x)
    sectors, spans = set(), []
    for face in surface.faces:
        points = _edge_points(face)
        for p in points:
            turn = math.atan2((p - surface.at).dot(y), (p - surface.at).dot(x)) / math.tau
            sectors.add(int((turn % 1) * SECTORS) % SECTORS)
        along = [p.dot(axis) for p in points]
        spans.append((min(along), max(along)))
    if len(sectors) < SECTORS:
        return []
    merged: list[list[float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + SAME_MM:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [Step(2 * surface.sizes[0], start, end) for start, end in merged]


def is_hole_wall(surface: Surface) -> bool:
    return surface.kind == "cylinder" and surface.inward and bool(_all_round_steps(surface))


def holes(solid: cq.Solid) -> list[Hole]:
    """Every round hole. Coaxial walls, such as a counterbore's, belong to one hole."""
    groups: list[tuple[Surface, list[Step]]] = []
    for surface in surfaces(solid):
        if surface.kind != "cylinder" or not surface.inward:
            continue
        steps = _all_round_steps(surface)
        if not steps:
            continue
        for wall, found in groups:
            if (
                angle_between(wall.direction, surface.direction) <= SAME_ANGLE
                and distance_to_axis(surface.at, wall.at, wall.direction) <= SAME_MM
            ):
                found += steps
                break
        else:
            groups.append((surface, steps))

    result = []
    for wall, steps in groups:
        axis = wall.direction
        start, end = min(s.start for s in steps), max(s.end for s in steps)
        level = wall.at.dot(axis)
        ends = [wall.at + axis * (t - level) for t in (start - PROBE_MM, end + PROBE_MM)]
        result.append(
            Hole(
                steps=tuple(sorted(steps, key=lambda s: (s.start, s.diameter))),
                axis=axis,
                point=wall.at + axis * ((start + end) / 2 - level),
                open_ends=sum(not solid.isInside(p) for p in ends),
            )
        )
    return result
