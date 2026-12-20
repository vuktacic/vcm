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
TOLERANCE_MM = 0.01
NEAR_MISS_MM = 0.1
TOLERANCE_ANGLE = math.radians(0.1)
OVERLAP_NOISE = 1e-3  # OpenCascade's volumes are off by up to about 0.01%
AREA_NOISE = 1e-4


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


def holes(solid: cq.Solid) -> list[Hole]:
    """Every round hole. Coaxial walls, such as a counterbore's, belong to one hole."""
    return _split_holes(solid)[0]


def _split_holes(solid: cq.Solid) -> tuple[list[Hole], list[Surface]]:
    """The holes, and every surface that isn't a hole's wall."""
    groups: list[tuple[Surface, list[Step]]] = []
    others = []
    for surface in surfaces(solid):
        is_round = surface.kind == "cylinder" and surface.inward
        steps = _all_round_steps(surface) if is_round else []
        if not steps:
            others.append(surface)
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
    return result, others


# The 24 right-angle rotations, as the images of X and Z. The first leaves the part as drawn.
_AXES = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1)]
_PAIRS = [
    (x, z) for x in _AXES for z in _AXES if sum(a * b for a, b in zip(x, z, strict=True)) == 0
]
ROTATIONS = sorted(_PAIRS, key=lambda pair: pair != ((1, 0, 0), (0, 0, 1)))


@dataclass(frozen=True)
class Requirement:
    name: str
    passed: bool
    problems: list[str]


@dataclass(frozen=True)
class Comparison:
    shape_correct: bool
    orientation_correct: bool
    mirrored: bool
    rotation: tuple  # images of X and Z that bring the generated part closest to the reference
    iou: float
    requirements: list[Requirement]
    near_miss_shape_correct: bool
    holes_matched: int
    holes_missed: int
    holes_extra: int
    size_error_mm: list[float]


class CheckFailed(Exception):
    """The geometry kernel gave an answer that can't be right."""


def placed(solid: cq.Solid, rotation: tuple = ROTATIONS[0]) -> cq.Solid:
    """Rotate the solid, then put its minimum corner at the origin."""
    x, z = rotation
    turned = solid.moved(cq.Location(cq.Plane((0, 0, 0), xDir=x, normal=z)))
    box = turned.BoundingBox()
    return turned.translate(Vector(-box.xmin, -box.ymin, -box.zmin))


def mirrored(solid: cq.Solid) -> cq.Solid:
    return solid.mirror("YZ").Solids()[0]


def _size(solid: cq.Solid) -> list[float]:
    box = solid.BoundingBox()
    return [box.xlen, box.ylen, box.zlen]


def _overlap(reference: cq.Solid, generated: cq.Solid) -> float:
    common = reference.intersect(generated).Volume()
    overlap = common / (reference.Volume() + generated.Volume() - common)
    if not -OVERLAP_NOISE <= overlap <= 1 + OVERLAP_NOISE:
        raise CheckFailed(f"impossible overlap of {overlap:.4f}")
    return min(max(overlap, 0), 1)


def _leftovers(reference: cq.Solid, generated: cq.Solid) -> list[tuple[str, float, Vector]]:
    """Each piece of missing or extra material, with its thickness and centre."""
    pieces = []
    for word, whole, other in (
        ("missing", reference, generated),
        ("extra", generated, reference),
    ):
        rest = whole.cut(other)
        kept = whole.intersect(other).Volume()
        if abs(whole.Volume() - kept - rest.Volume()) > OVERLAP_NOISE * whole.Volume():
            raise CheckFailed(f"the {word} material doesn't add up")
        pieces += [(word, 2 * s.Volume() / s.Area(), s.Center()) for s in rest.Solids()]
    return pieces


def _number(value: float) -> str:
    return f"{round(value, 3) + 0.0:g}"


def _place(point: Vector) -> str:
    return f"({', '.join(_number(c) for c in point.toTuple())})"


def _describe_hole(hole: Hole) -> str:
    start, end = min(s.start for s in hole.steps), max(s.end for s in hole.steps)
    diameters = "/".join(f"Ø{_number(s.diameter)}" for s in hole.steps)
    kind = {0: "closed", 1: "blind", 2: "through"}[hole.open_ends]
    return f"{diameters} {kind}, depth {_number(end - start)}, at {_place(hole.point)}"


def _describe_surface(surface: Surface) -> str:
    sizes = ""
    if surface.kind == "cone":
        sizes = f" {_number(math.degrees(surface.sizes[0]))}°"
    elif surface.sizes:
        sizes = " " + "/".join(f"R{_number(r)}" for r in surface.sizes)
    return f"{surface.kind}{sizes} at {_place(surface.at)}, area {_number(surface.area)} mm²"


def _same_hole(a: Hole, b: Hole, mm: float) -> bool:
    return (
        a.open_ends == b.open_ends
        and len(a.steps) == len(b.steps)
        and angle_between(a.axis, b.axis) <= TOLERANCE_ANGLE
        and max(
            distance_to_axis(b.point, a.point, a.axis), distance_to_axis(a.point, b.point, b.axis)
        )
        <= mm
        and all(
            max(abs(p.diameter - q.diameter), abs(p.start - q.start), abs(p.end - q.end)) <= mm
            for p, q in zip(a.steps, b.steps, strict=True)
        )
    )


def _same_area(a: Surface, b: Surface, mm: float) -> bool:
    allowance = mm * max(a.edge_length, b.edge_length) + AREA_NOISE * a.area
    return abs(a.area - b.area) <= allowance


def _pair(expected: list, found: list, gap, matches) -> tuple[list, list, list]:
    """Match one to one, closest first. Returns the pairs and what is left of each list."""
    options = sorted(
        (gap(a, b), i, j)
        for i, a in enumerate(expected)
        for j, b in enumerate(found)
        if matches(a, b)
    )
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in options:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((expected[i], found[j]))
    return (
        pairs,
        [a for i, a in enumerate(expected) if i not in used_a],
        [b for j, b in enumerate(found) if j not in used_b],
    )


def _hole_gap(a: Hole, b: Hole) -> float:
    return (a.point - b.point).Length


def _could_be_same_hole(a: Hole, b: Hole) -> bool:
    """Close enough that b is a wrong version of a, not a separate hole."""
    reach = max(5, *(s.diameter for s in a.steps))
    return angle_between(a.axis, b.axis) <= TOLERANCE_ANGLE and _hole_gap(a, b) <= reach


def _check_holes(expected: list[Hole], found: list[Hole], mm: float):
    pairs, missed, extra = _pair(expected, found, _hole_gap, lambda a, b: _same_hole(a, b, mm))
    wrong, missing, invented = _pair(missed, extra, _hole_gap, _could_be_same_hole)
    problems = [f"expected {_describe_hole(a)}; measured {_describe_hole(b)}" for a, b in wrong] + [
        f"missing {_describe_hole(a)}" for a in missing
    ]
    return (
        [
            Requirement("holes", not missed, problems),
            Requirement(
                "no_extra_holes", not invented, [f"extra {_describe_hole(b)}" for b in invented]
            ),
        ],
        (len(pairs), len(missed), len(extra)),
    )


def _check_surfaces(expected: list[Surface], found: list[Surface], mm: float) -> Requirement:
    def matches(a: Surface, b: Surface) -> bool:
        return same_surface(a, b, mm, TOLERANCE_ANGLE)

    pairs, missing, extra = _pair(expected, found, lambda a, b: abs(a.area - b.area), matches)
    problems = [
        f"expected {_describe_surface(a)}; measured {_describe_surface(b)}"
        for a, b in pairs
        if not _same_area(a, b, mm)
    ]
    for word, group in (("missing", missing), ("extra", extra)):
        # A strip narrower than the tolerance isn't a feature.
        problems += [f"{word} {_describe_surface(s)}" for s in group if s.area > mm * s.edge_length]
    return Requirement("surfaces", not problems, problems)


def _evaluate(reference: cq.Solid, generated: cq.Solid, tolerances: tuple[float, ...]):
    """For each tolerance: the requirements and the numbers of matched, missed and extra holes."""
    size_a, size_b = _size(reference), _size(generated)
    holes_a, others_a = _split_holes(reference)
    holes_b, others_b = _split_holes(generated)
    pieces = _leftovers(reference, generated)
    results = []
    for mm in tolerances:
        size_problems = [
            f"{axis} is {_number(b)} mm, expected {_number(a)}"
            for axis, a, b in zip("XYZ", size_a, size_b, strict=True)
            if abs(a - b) > mm
        ]
        hole_requirements, counts = _check_holes(holes_a, holes_b, mm)
        left_over = [
            f"{word} material {_number(thickness)} mm thick near {_place(centre)}"
            for word, thickness, centre in pieces
            if thickness > mm
        ]
        requirements = [
            Requirement("size", not size_problems, size_problems),
            *hole_requirements,
            _check_surfaces(others_a, others_b, mm),
            Requirement("nothing_left_over", not left_over, left_over),
        ]
        results.append((requirements, counts))
    return results


def _passes(requirements: list[Requirement]) -> bool:
    return all(r.passed for r in requirements)


def _best_orientation(reference: cq.Solid, generated: cq.Solid):
    """The rotation that passes, else the one with the most overlap. Prefers as drawn."""
    as_drawn = placed(generated)
    evaluated = _evaluate(reference, as_drawn, (TOLERANCE_MM, NEAR_MISS_MM))
    best = (ROTATIONS[0], as_drawn, evaluated)
    best_overlap = _overlap(reference, as_drawn)
    if _passes(evaluated[0][0]):
        return *best, best_overlap
    size = _size(reference)
    for rotation in ROTATIONS[1:]:
        turned = placed(generated, rotation)
        overlap = _overlap(reference, turned)
        fits = all(abs(a - b) <= TOLERANCE_MM for a, b in zip(size, _size(turned), strict=True))
        if fits and overlap > 1 - 0.05:
            evaluated = _evaluate(reference, turned, (TOLERANCE_MM, NEAR_MISS_MM))
            if _passes(evaluated[0][0]):
                return rotation, turned, evaluated, overlap
        if overlap > best_overlap + OVERLAP_NOISE:
            best, best_overlap = (rotation, turned, None), overlap
    rotation, turned, evaluated = best
    evaluated = evaluated or _evaluate(reference, turned, (TOLERANCE_MM, NEAR_MISS_MM))
    return rotation, turned, evaluated, best_overlap


def compare(reference: cq.Solid, generated: cq.Solid) -> Comparison:
    """Check every requirement of generated against reference. Never scales either part."""
    reference = placed(reference)
    rotation, turned, evaluated, overlap = _best_orientation(reference, generated)
    (requirements, counts), (near_miss, _) = evaluated
    correct = _passes(requirements)
    is_mirrored = not correct and _passes(
        _best_orientation(reference, mirrored(generated))[2][0][0]
    )
    return Comparison(
        shape_correct=correct,
        orientation_correct=correct and rotation == ROTATIONS[0],
        mirrored=is_mirrored,
        rotation=rotation,
        iou=overlap,
        requirements=requirements,
        near_miss_shape_correct=_passes(near_miss),
        holes_matched=counts[0],
        holes_missed=counts[1],
        holes_extra=counts[2],
        size_error_mm=[abs(a - b) for a, b in zip(_size(reference), _size(turned), strict=True)],
    )
