"""Read the surfaces and holes of a solid in a way that ignores how its faces are split.

Runs inside the sandbox, so it only imports CadQuery and the standard library.
"""

import math
from collections import Counter
from dataclasses import dataclass, replace
from functools import reduce

import cadquery as cq
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepIntCurveSurface import BRepIntCurveSurface_Inter
from OCP.GeomLib import GeomLib_IsPlanarSurface
from OCP.gp import gp_Cone, gp_Cylinder, gp_Dir, gp_Lin, gp_Pnt, gp_Pnt2d, gp_Sphere, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.ShapeAnalysis import ShapeAnalysis_CanonicalRecognition, ShapeAnalysis_Surface
from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_REVERSED

Vector = cq.Vector
KINDS = ("PLANE", "CYLINDER", "CONE", "SPHERE", "TORUS")
SAME_MM = 1e-3  # faces this close lie on one surface
SAME_ANGLE = math.radians(0.01)
EDGE_SAMPLES = 180
EDGE_STRIDE = 10  # every tenth of those, for comparing two surfaces
SECTORS = 36
PROBE_MM = 0.05
TOLERANCE_MM = 0.01
NEAR_MISS_MM = 0.1
TOLERANCE_ANGLE = math.radians(0.1)
# Tolerances to try, in turn, when OpenCascade's results contradict each other.
BOOLEAN_TOLERANCES = (None, 1e-4, 1e-3, 5e-3)
OVERLAP_NOISE = 1e-3  # OpenCascade's volumes are off by up to about 0.01%
AREA_NOISE = 1e-4
PROJECTION_MM = 1e-4
# Directions unlikely to run along a part's own faces, for telling inside from outside.
SKEW_LINES = (
    (0.83, 0.31, 0.47),
    (-0.39, 0.71, 0.59),
    (0.27, -0.53, 0.81),
    (-0.61, -0.43, -0.67),
    (0.49, 0.77, -0.41),
)
INTEGRATION = 1e-6  # relative error allowed in areas and volumes
MESH_MM, MESH_ANGLE = 0.1, 0.3  # spacing of the points used to measure distances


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


def area(face: cq.Face) -> float:
    """OpenCascade's quick answer, which CadQuery uses, can be 0.3% off for a spline."""
    found = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face.wrapped, found, INTEGRATION)
    return found.Mass()


def volume(shape: cq.Shape) -> float:
    found = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, found, INTEGRATION)
    return found.Mass()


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


def _recognise(face: cq.Face) -> tuple[str, object]:
    """What a face stored as a spline really is. Fillets, lofts and some transforms make these."""
    if GeomLib_IsPlanarSurface(BRep_Tool.Surface_s(face.wrapped), SAME_MM).IsPlanar():
        return "PLANE", None
    recognition = ShapeAnalysis_CanonicalRecognition(face.wrapped)
    for kind, matches, shape in (
        ("CYLINDER", recognition.IsCylinder, gp_Cylinder()),
        ("SPHERE", recognition.IsSphere, gp_Sphere()),
        ("CONE", recognition.IsCone, gp_Cone()),
    ):
        if matches(SAME_MM, shape):
            return kind, shape
        recognition.ClearStatus()
    return "OTHER", None


def _read(face: cq.Face) -> Surface:
    kind, shape = face.geomType(), None
    centre = face.Center()
    adaptor = BRepAdaptor_Surface(face.wrapped)
    if kind not in KINDS:
        kind, shape = _recognise(face)
        if kind == "OTHER":
            return Surface("other", centre, None, (), False)
    point, normal = _outward_sample(face, adaptor)
    if kind == "PLANE":
        return Surface("plane", centre, normal.normalized(), (), False)
    if kind == "SPHERE":
        sphere = shape or adaptor.Sphere()
        middle = _vector(sphere.Location())
        inward = normal.dot(point - middle) < 0
        return Surface("sphere", middle, None, (sphere.Radius(),), inward)

    if not shape:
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
    areas = [area(face) for face in faces]
    total = sum(areas)
    # An edge shared by two faces of the group is only where the surface was split.
    edges = [edge for face in faces for edge in face.Edges()]
    uses = Counter(edges)
    edge_length = sum(edge.Length() for edge, count in uses.items() if count == 1)
    at = first.at
    if first.kind in ("plane", "cylinder", "other"):
        weighted = zip(members, areas, strict=True)
        at = sum((s.at * size for (_, s), size in weighted), Vector()) * (1 / total)
    return Surface(
        first.kind, at, first.direction, first.sizes, first.inward, total, edge_length, faces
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
                open_ends=sum(not _is_inside(solid, p) for p in ends),
            )
        )
    return result, others


def _is_inside(solid: cq.Solid, point: Vector) -> bool:
    """Whether a point is in or on the material.

    OpenCascade can say that a whole empty region is "on a surface". When nothing is near the
    point, count how often lines from it cross the boundary instead: an odd number is inside.
    """
    where = gp_Pnt(*point.toTuple())
    state = BRepClass3d_SolidClassifier(solid.wrapped, where, PROJECTION_MM).State()
    if state != TopAbs_ON:
        return state == TopAbs_IN
    boundary = cq.Compound.makeCompound(solid.Faces())
    if cq.Vertex.makeVertex(*point.toTuple()).distance(boundary) <= TOLERANCE_MM:
        return True
    odd = 0
    for direction in SKEW_LINES:
        crossings = BRepIntCurveSurface_Inter()
        crossings.Init(boundary.wrapped, gp_Lin(where, gp_Dir(*direction)), PROJECTION_MM)
        along = []
        while crossings.More():
            if crossings.W() > 0:
                along.append(crossings.W())
            crossings.Next()
        along.sort()
        # A line through the edge between two faces meets both at one place.
        odd += sum(b - a > SAME_MM for a, b in zip([-1, *along], along, strict=False)) % 2
    return odd > len(SKEW_LINES) / 2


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
    iou: float | None  # None when OpenCascade couldn't work it out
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


def _boolean(reference: cq.Solid, generated: cq.Solid) -> tuple[float, cq.Shape, cq.Shape]:
    """The common volume, the missing material and the extra material.

    OpenCascade can report no overlap, without an error, for solids a few micrometres
    apart. Its answers are only accepted when the overlap, both cuts and the union agree.
    """
    a, b = volume(reference), volume(generated)
    noise = OVERLAP_NOISE * max(a, b)
    for tolerance in BOOLEAN_TOLERANCES:
        try:
            common = volume(reference.intersect(generated, tol=tolerance))
            missing = reference.cut(generated, tol=tolerance)
            extra = generated.cut(reference, tol=tolerance)
            union = volume(reference.fuse(generated, tol=tolerance))
        except (ValueError, RuntimeError):  # RuntimeError includes OpenCascade's own errors
            continue
        errors = (
            a - common - volume(missing),
            b - common - volume(extra),
            a + b - common - union,
        )
        if max(map(abs, errors)) <= noise:
            return common, missing, extra
    raise CheckFailed("the overlap, leftover material and union don't agree")


def _points(face: cq.Face) -> list[Vector]:
    """Points that lie on the face: its mesh, and inside each triangle if it is flat."""
    vertices, triangles = face.tessellate(MESH_MM, MESH_ANGLE)
    if face.geomType() != "PLANE":
        return vertices
    # Beside a hollow curve, a triangle's middle can be just off the face.
    middles = [(vertices[i] + vertices[j] + vertices[k]) / 3 for i, j, k in triangles]
    return vertices + [
        middle
        for middle in middles
        if BRepClass_FaceClassifier(face.wrapped, gp_Pnt(*middle.toTuple()), PROJECTION_MM).State()
        in (TopAbs_IN, TopAbs_ON)
    ]


def distance_to(point: Vector, faces: list[cq.Face], boundary) -> float:
    """Distance from a point to a boundary, at most overstated.

    OpenCascade's own search sometimes misses the nearest place on a curved face, so a point
    that looks too far away is also dropped straight onto each face.
    """
    search = BRepExtrema_DistShapeShape(cq.Vertex.makeVertex(*point.toTuple()).wrapped, boundary)
    nearest = search.Value() if search.IsDone() else math.inf
    if nearest <= TOLERANCE_MM:
        return nearest
    for face in faces:
        surface = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face.wrapped))
        adaptor = surface.Surface()
        uv = surface.ValueOfUV(gp_Pnt(*point.toTuple()), PROJECTION_MM)
        gap = surface.Value(uv).Distance(gp_Pnt(*point.toTuple()))
        # An angle can come back a full turn outside the face's own range.
        turns = [
            gp_Pnt2d(uv.X() + i * math.tau * u_turns, uv.Y() + j * math.tau * v_turns)
            for u_turns, v_turns in [(adaptor.IsUPeriodic(), adaptor.IsVPeriodic())]
            for i in ((-1, 0, 1) if u_turns else (0,))
            for j in ((-1, 0, 1) if v_turns else (0,))
        ]
        if gap < nearest and any(
            BRepClass_FaceClassifier(face.wrapped, turn, PROJECTION_MM).State()
            in (TopAbs_IN, TopAbs_ON)
            for turn in turns
        ):
            nearest = gap
    return nearest


def _by_distance(reference: cq.Solid, generated: cq.Solid) -> list[tuple[str, float, Vector]]:
    """Where either boundary is off the other, for solids the booleans can't handle.

    Returns one entry per face that strays, as (word, distance, place).
    """
    pieces = []
    for word, solid, other in (("missing", reference, generated), ("extra", generated, reference)):
        faces = other.Faces()
        boundary = cq.Compound.makeCompound(faces).wrapped
        for face in solid.Faces():
            gaps = [
                (distance_to(point, faces, boundary), i) for i, point in enumerate(_points(face))
            ]
            worst, i = max(gaps)
            if worst > TOLERANCE_MM:
                pieces.append((word, worst, _points(face)[i]))
    return pieces


def _rough_overlap(reference: cq.Solid, generated: cq.Solid) -> float:
    """Unverified, so only good for choosing which orientation to describe."""
    try:
        common = volume(reference.intersect(generated))
    except (ValueError, RuntimeError):
        return 0
    return common / (volume(reference) + volume(generated) - common)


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


def _join(a: Surface, b: Surface) -> Surface:
    return replace(a, area=a.area + b.area, edge_length=a.edge_length + b.edge_length)


def _coincide(expected: list[Surface], found: list[Surface], mm: float) -> bool:
    """Whether two groups of surfaces are in the same place, whatever kind each was read as.

    Only asked when a spline is involved, since not every spline's true kind can be recognised.
    """
    ours = [face for surface in expected for face in surface.faces]
    theirs = [face for surface in found for face in surface.faces]
    if not ours or not theirs or all(f.geomType() in KINDS for f in ours + theirs):
        return False
    if not _same_area(reduce(_join, expected), reduce(_join, found), mm):
        return False
    for faces, others in ((ours, theirs), (theirs, ours)):
        boundary = cq.Compound.makeCompound(others).wrapped
        if any(distance_to(p, others, boundary) > mm for face in faces for p in _points(face)):
            return False
    return True


def _furthest_edge(a: Surface, b: Surface) -> float:
    """How far a's edges stray from b's surface, extended past its own edges.

    Two flat faces can differ by a tiny angle and still be far apart at the end of a long part.
    """
    surfaces = [ShapeAnalysis_Surface(BRep_Tool.Surface_s(face.wrapped)) for face in b.faces]
    furthest = 0.0
    for face in a.faces:
        for point in _edge_points(face)[::EDGE_STRIDE]:
            where = gp_Pnt(*point.toTuple())
            gap = min(s.Value(s.ValueOfUV(where, PROJECTION_MM)).Distance(where) for s in surfaces)
            furthest = max(furthest, gap)
    return furthest


def _check_surfaces(expected: list[Surface], found: list[Surface], mm: float) -> Requirement:
    def matches(a: Surface, b: Surface) -> bool:
        return same_surface(a, b, mm, TOLERANCE_ANGLE)

    pairs, missing, extra = _pair(expected, found, lambda a, b: abs(a.area - b.area), matches)
    # One part may have in two pieces, a hair apart, what the other has in one.
    for left, side in ((missing, 0), (extra, 1)):
        for surface in left[:]:
            for i, pair in enumerate(pairs):
                if matches(surface, pair[1 - side]):
                    joined = _join(pair[side], surface)
                    pairs[i] = (joined, pair[1]) if side == 0 else (pair[0], joined)
                    left.remove(surface)
                    break
    wrong = [
        (a, b)
        for a, b in pairs
        if not _same_area(a, b, mm)
        or (a.kind != "other" and max(_furthest_edge(a, b), _furthest_edge(b, a)) > mm)
    ]
    if _coincide([a for a, _ in wrong] + missing, [b for _, b in wrong] + extra, mm):
        return Requirement("surfaces", True, [])
    problems = [
        f"expected {_describe_surface(a)}; measured {_describe_surface(b)}" for a, b in wrong
    ]
    for word, group in (("missing", missing), ("extra", extra)):
        # A strip narrower than the tolerance isn't a feature.
        problems += [f"{word} {_describe_surface(s)}" for s in group if s.area > mm * s.edge_length]
    return Requirement("surfaces", not problems, problems)


@dataclass(frozen=True)
class _Features:
    solid: cq.Solid
    size: list[float]
    holes: list[Hole]
    others: list[Surface]


def _features(solid: cq.Solid) -> _Features:
    return _Features(solid, _size(solid), *_split_holes(solid))


def _check_features(a: _Features, b: _Features, mm: float):
    """Every requirement that needs no booleans, and the matched, missed and extra holes."""
    size_problems = [
        f"{axis} is {_number(y)} mm, expected {_number(x)}"
        for axis, x, y in zip("XYZ", a.size, b.size, strict=True)
        if abs(x - y) > mm
    ]
    hole_requirements, counts = _check_holes(a.holes, b.holes, mm)
    requirements = [
        Requirement("size", not size_problems, size_problems),
        *hole_requirements,
        _check_surfaces(a.others, b.others, mm),
    ]
    return requirements, counts


@dataclass(frozen=True)
class _Evaluation:
    requirements: list[Requirement]
    near_miss: list[Requirement]
    hole_counts: tuple[int, int, int]
    iou: float | None


def _evaluate(a: _Features, b: _Features) -> _Evaluation:
    requirements, counts = _check_features(a, b, TOLERANCE_MM)
    near_miss, _ = _check_features(a, b, NEAR_MISS_MM)
    try:
        common, missing, extra = _boolean(a.solid, b.solid)
    except CheckFailed as error:
        if _passes(requirements):
            pieces, overlap = _by_distance(a.solid, b.solid), None
        else:
            # Already wrong, so the verdict doesn't depend on what couldn't be measured.
            unknown = Requirement("nothing_left_over", False, [f"not measured: {error}"])
            return _Evaluation([*requirements, unknown], [*near_miss, unknown], counts, None)
    else:
        pieces = [
            (word, 2 * volume(piece) / sum(map(area, piece.Faces())), piece.Center())
            for word, rest in (("missing", missing), ("extra", extra))
            for piece in rest.Solids()
        ]
        overlap = common / (volume(a.solid) + volume(b.solid) - common)
        overlap = min(max(overlap, 0), 1)
        strays = any(thickness > TOLERANCE_MM for _, thickness, _ in pieces)
        if strays and _passes(requirements) and not _by_distance(a.solid, b.solid):
            # OpenCascade can be consistently wrong, but the boundaries coincide.
            pieces, overlap = [], None

    def left_over(mm: float) -> Requirement:
        problems = [
            f"{word} material {_number(thickness)} mm thick near {_place(centre)}"
            for word, thickness, centre in pieces
            if thickness > mm
        ]
        return Requirement("nothing_left_over", not problems, problems)

    return _Evaluation(
        [*requirements, left_over(TOLERANCE_MM)],
        [*near_miss, left_over(NEAR_MISS_MM)],
        counts,
        overlap,
    )


def _passes(requirements: list[Requirement]) -> bool:
    return all(r.passed for r in requirements)


def _find_passing(a: _Features, solid: cq.Solid, rotations: list) -> tuple | None:
    """The first rotation in which every requirement passes."""
    failure = None
    for rotation in rotations:
        turned = placed(solid, rotation)
        if any(abs(x - y) > TOLERANCE_MM for x, y in zip(a.size, _size(turned), strict=True)):
            continue
        b = _features(turned)
        if not _passes(_check_features(a, b, TOLERANCE_MM)[0]):
            continue
        try:
            evaluation = _evaluate(a, b)
        except CheckFailed as error:
            failure = error
            continue
        if _passes(evaluation.requirements):
            return rotation, b, evaluation
    if failure:
        raise failure
    return None


def _most_alike(a: _Features, generated: cq.Solid, as_drawn: tuple) -> tuple:
    """The orientation to describe for a wrong part: as drawn unless another overlaps more."""
    if as_drawn[2].iou is None:
        return as_drawn  # nothing to compare the others with
    overlap = as_drawn[2].iou
    best = None
    for rotation in ROTATIONS[1:]:
        turned = placed(generated, rotation)
        rough = _rough_overlap(a.solid, turned)
        if rough > overlap + OVERLAP_NOISE:
            best, overlap = (rotation, turned), rough
    if best:
        b = _features(best[1])
        evaluation = _evaluate(a, b)
        if (evaluation.iou or 0) > as_drawn[2].iou:
            return best[0], b, evaluation
    return as_drawn


def _holes_fit(a: _Features, b: _Features) -> bool:
    """Whether the size and every hole agree, whatever else differs."""
    requirements, (matched, _, _) = _check_features(a, b, TOLERANCE_MM)
    return matched > 0 and all(r.passed for r in requirements if r.name != "surfaces")


def _better_fit(a: _Features, generated: cq.Solid, chosen: tuple) -> tuple:
    """Matching holes say more about the orientation than overlap, which can be mismeasured."""
    if _holes_fit(a, chosen[1]):
        return chosen
    for rotation in ROTATIONS:
        b = _features(placed(generated, rotation))
        if _holes_fit(a, b):
            return rotation, b, _evaluate(a, b)
    return chosen


def _is_mirrored(a: _Features, generated: cq.Solid) -> bool:
    """Only a diagnosis, so a kernel error means "can't tell" and not "no verdict"."""
    try:
        return _find_passing(a, mirrored(generated), ROTATIONS) is not None
    except (CheckFailed, ValueError, RuntimeError):
        return False


def compare(reference: cq.Solid, generated: cq.Solid) -> Comparison:
    """Check every requirement of generated against reference. Never scales either part."""
    a, b = _features(placed(reference)), _features(placed(generated))
    chosen = ROTATIONS[0], b, _evaluate(a, b)
    if not _passes(chosen[2].requirements):
        chosen = _find_passing(a, generated, ROTATIONS[1:]) or _better_fit(
            a, generated, _most_alike(a, generated, chosen)
        )
    rotation, b, evaluation = chosen
    correct = _passes(evaluation.requirements)
    return Comparison(
        shape_correct=correct,
        orientation_correct=correct and rotation == ROTATIONS[0],
        mirrored=not correct and _is_mirrored(a, generated),
        rotation=rotation,
        iou=evaluation.iou,
        requirements=evaluation.requirements,
        near_miss_shape_correct=_passes(evaluation.near_miss),
        holes_matched=evaluation.hole_counts[0],
        holes_missed=evaluation.hole_counts[1],
        holes_extra=evaluation.hole_counts[2],
        size_error_mm=[abs(x - y) for x, y in zip(a.size, b.size, strict=True)],
    )
