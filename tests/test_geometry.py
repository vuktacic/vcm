"""Reading and comparing solids. These build small parts directly, without the sandbox."""

import math

import cadquery as cq
import pytest
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

from vcm import geometry
from vcm.geometry import ROTATIONS, compare, holes, mirrored, placed, surfaces


def plate(x=40, y=30, z=10):
    return cq.Workplane("XY").box(x, y, z, centered=False)


def drill(part, x, y, d, depth=None, top=10):
    start = top - (depth or top)
    return part.cut(cq.Workplane("XY", origin=(x, y, start)).circle(d / 2).extrude(top - start))


def split(part, at=13.3):
    """The same shape, with its faces divided at x = at."""
    solid = part.val()
    box = solid.BoundingBox()
    size = (at - box.xmin, box.ylen + 2, box.zlen + 2)
    left = cq.Workplane("XY").box(*size, centered=False)
    left = left.translate((box.xmin, box.ymin - 1, box.zmin - 1))
    halves = solid.intersect(left.val()), solid.cut(left.val())
    glued = halves[0].fuse(halves[1], glue=False).Solids()
    assert len(glued) == 1 and len(glued[0].Faces()) > len(solid.Faces())
    return glued[0]


def as_splines(solid):
    """The same shape with every face stored as a spline, as some fillets and lofts are."""
    converted = BRepBuilderAPI_NurbsConvert(solid.wrapped, True).Shape()
    result = cq.Shape.cast(converted).Solids()[0]
    assert {f.geomType() for f in result.Faces()} == {"BSPLINE"}
    return result


def rounded():
    """Flat, cylindrical, conical and spherical faces, with nothing symmetric."""
    part = drill(plate(), 8, 8, 5).edges("|Z and >X and >Y").fillet(6)
    cone = cq.Solid.makeCone(4, 2, 4, cq.Vector(28, 10, 10), cq.Vector(0, 0, -1))
    ball = cq.Workplane("XY", origin=(14, 20, 10)).sphere(3)
    return part.cut(cq.Workplane(obj=cone)).cut(ball).val()


def test_faces_stored_as_splines_count_as_what_they_are():
    result = compare(rounded(), as_splines(rounded()))
    assert result.orientation_correct, failed(result)
    assert result.holes_matched == 1


def test_a_long_bar_stored_as_splines_passes():
    """OpenCascade's quick area and volume are up to 0.3% off for spline faces."""
    bar = cq.Workplane("YZ").circle(17.5).extrude(1950).val()
    result = compare(bar, as_splines(bar))
    assert result.orientation_correct, failed(result)
    thicker = cq.Workplane("YZ").circle(17.55).extrude(1950).val()
    assert not compare(bar, as_splines(thicker)).shape_correct


def stepped(upper_radius, upper_at=10):
    """Two stacked discs on one axis. With equal radii they share one round wall."""
    lower = cq.Workplane("XY").circle(20).extrude(10)
    upper = cq.Workplane("XY", origin=(0, 0, upper_at)).circle(upper_radius).extrude(15)
    return lower.union(upper).cut(cq.Workplane("XY").box(99, 3, 4)).val().Solids()[0]


def test_a_wall_made_in_two_pieces_may_differ_within_tolerance():
    for pair in ((stepped(20), stepped(20.004)), (stepped(20.004), stepped(20))):
        assert failed(compare(*pair)) == set()
    assert not compare(stepped(20), stepped(20.03)).shape_correct


def test_an_oval_hole_stored_as_a_spline_is_not_round():
    oval = cq.Workplane("XY", origin=(8, 8, 0)).ellipse(2.5, 2.48).extrude(10)
    result = compare(drill(plate(), 8, 8, 5).val(), as_splines(plate().cut(oval).val()))
    assert not result.shape_correct


def test_split_faces_count_once():
    whole, divided = surfaces(plate().val()), surfaces(split(plate()))
    assert len(whole) == len(divided) == 6
    for measure in ("area", "edge_length"):
        expected = sorted(getattr(s, measure) for s in whole)
        assert sorted(getattr(s, measure) for s in divided) == pytest.approx(expected)


def test_through_and_blind_holes():
    (through,) = holes(drill(plate(), 10, 10, 5).val())
    assert through.open_ends == 2
    assert [(s.diameter, s.start, s.end) for s in through.steps] == [pytest.approx((5, 0, 10))]
    (blind,) = holes(drill(plate(), 10, 10, 5, depth=4).val())
    assert blind.open_ends == 1
    assert [(s.diameter, s.start, s.end) for s in blind.steps] == [pytest.approx((5, 6, 10))]


def test_split_hole_is_one_hole():
    (hole,) = holes(split(drill(plate(), 13.3, 10, 5)))
    assert len(hole.steps) == 1


def test_counterbore_is_one_hole():
    part = drill(drill(plate(), 10, 10, 3.4), 10, 10, 6.5, depth=3.4)
    (hole,) = holes(part.val())
    assert hole.open_ends == 2
    assert [s.diameter for s in hole.steps] == pytest.approx([3.4, 6.5])


def test_hole_crossed_by_a_bore_is_one_hole():
    bore = cq.Workplane("YZ", origin=(0, 10, 5)).circle(2).extrude(40)
    part = drill(plate(), 10, 10, 3).cut(bore)
    found = holes(part.val())
    assert sorted(h.steps[0].diameter for h in found) == pytest.approx([3, 4])


def test_slot_and_rounds_are_not_holes():
    part = plate().edges("|Z and >X and >Y").fillet(4)
    part = part.cut(cq.Workplane("XY").center(12, 15).slot2D(14, 6).extrude(10))
    pocket = cq.Workplane("XY", origin=(28, 15, 5)).rect(12, 12).extrude(5).edges("|Z").fillet(4)
    part = part.cut(pocket)
    assert holes(part.val()) == []
    round_sides = [s.inward for s in surfaces(part.val()) if s.kind == "cylinder"]
    assert sorted(round_sides) == [False] + [True] * 6


def bracket(
    hole=(15, 10),
    diameter=5,
    blind_depth=4,
    with_cbore=True,
    extra_hole=False,
    round_edge=True,
    thickness=10,
    block=False,
):
    """A plate with no symmetry: an upright, three kinds of hole, slot, pocket, round, chamfer."""
    part = cq.Workplane("XY").box(60, 40, thickness, centered=False)
    part = part.union(cq.Workplane("XY").box(6, 30, 25, centered=False))
    if round_edge:
        part = part.edges("|Z and >X and >Y").fillet(4)
    part = part.edges("|Z and >X and <Y").chamfer(3)
    part = drill(part, *hole, diameter, top=thickness)
    if blind_depth:
        part = drill(part, 28, 8, 6, depth=blind_depth, top=thickness)
    if with_cbore:
        part = drill(part, 48, 10, 3.4, top=thickness)
        part = drill(part, 48, 10, 6.5, depth=3.4, top=thickness)
    if extra_hole:
        part = drill(part, 54, 20, 3, top=thickness)
    part = part.cut(cq.Workplane("XY").center(20, 30).slot2D(12, 5).extrude(thickness))
    pocket = cq.Workplane("XY", origin=(42, 28, thickness - 5)).rect(14, 10).extrude(5)
    part = part.cut(pocket)
    if block:
        low = cq.Workplane("XY", origin=(42, 28, thickness - 5)).rect(2, 2).extrude(2)
        part = part.union(low)
    return part.val().Solids()[0]


def failed(comparison):
    return {r.name for r in comparison.requirements if not r.passed}


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s,
        lambda s: split(cq.Workplane(s)),
        lambda s: s.translate(cq.Vector(-31, 12, 400)),
    ],
    ids=["identical", "split faces", "moved origin"],
)
def test_same_part_passes(change):
    result = compare(bracket(), change(bracket()))
    assert failed(result) == set()
    assert result.shape_correct and result.orientation_correct and not result.mirrored
    assert result.near_miss_shape_correct
    assert result.iou == pytest.approx(1, abs=1e-4)
    assert (result.holes_matched, result.holes_missed, result.holes_extra) == (3, 0, 0)


@pytest.mark.parametrize(
    ("damaged", "requirement", "words"),
    [
        (lambda: bracket(hole=(15.1, 10)), "holes", "Ø5"),
        (lambda: bracket(hole=(16, 10)), "holes", "(16, 10, 5)"),
        (lambda: bracket(diameter=6), "holes", "measured Ø6"),
        (lambda: bracket(blind_depth=10), "holes", "through"),
        (lambda: bracket(blind_depth=5), "holes", "depth 5"),
        (lambda: bracket(with_cbore=False), "holes", "missing"),
        (lambda: bracket(extra_hole=True), "no_extra_holes", "Ø3"),
        (lambda: bracket(round_edge=False), "surfaces", "R4"),
        (lambda: bracket(thickness=10.1), "surfaces", "plane"),
        (lambda: bracket().scale(1 / 25.4), "size", "2.362"),
        (lambda: bracket(block=True), "nothing_left_over", "extra material"),
    ],
)
def test_damage_fails_for_the_right_reason(damaged, requirement, words):
    result = compare(bracket(), damaged())
    assert not result.shape_correct and not result.orientation_correct
    assert requirement in failed(result)
    problems = next(r.problems for r in result.requirements if r.name == requirement)
    assert words in " ".join(problems)


def test_plate_too_thick_fails_size():
    result = compare(plate(z=10).val(), plate(z=10.1).val())
    assert "size" in failed(result)
    assert result.size_error_mm == pytest.approx([0, 0, 0.1])


def test_there_are_24_rotations():
    assert len(set(ROTATIONS)) == 24


@pytest.mark.parametrize("rotation", ROTATIONS[1:])
def test_rotated_part_has_right_shape_wrong_orientation(rotation):
    part = bracket()
    result = compare(part, placed(part, rotation))
    assert failed(result) == set()
    assert result.shape_correct and not result.orientation_correct


def test_mirrored_part_fails_and_is_named():
    result = compare(bracket(), mirrored(bracket()))
    assert result.mirrored and not result.shape_correct


def test_symmetric_part_is_reported_as_drawn():
    part = drill(plate(30, 30, 10), 15, 15, 8).val()
    assert compare(part, part).orientation_correct


def test_near_miss():
    result = compare(bracket(), bracket(hole=(15.05, 10)))
    assert not result.shape_correct and result.near_miss_shape_correct


def lug(plane, centre, width, height, radius, digits):
    """A tapered lug on a 12 mm plate. digits rounds the computed tangent point, as a model may."""
    half = width / 2
    if half < radius:
        x, z = half, height - math.sqrt(radius**2 - half**2)
    else:
        turn = math.atan2(-height, half) + math.acos(radius / math.hypot(half, height))
        x, z = radius * math.cos(turn), height + radius * math.sin(turn)
    if digits:
        x, z = round(x, digits), round(z, digits)
    return (
        plane.moveTo(centre - half, 12)
        .lineTo(centre + half, 12)
        .lineTo(centre + x, 12 + z)
        .threePointArc((centre, 12 + height + radius), (centre - x, 12 + z))
        .close()
    )


def lugged_plate(digits=None):
    """Modelled on DraftForge training part plate-400029."""
    outline = [(10, 0), (160, 0), (170, 10), (170, 65), (160, 75), (10, 75), (0, 65), (0, 10)]
    part = cq.Workplane("XY").polyline(outline).close().extrude(12)
    part = part.union(lug(cq.Workplane("YZ"), 38, 10, 18, 8, digits).extrude(12))
    hub = cq.Workplane("YZ", origin=(12, 0, 0)).center(38, 30).circle(6).extrude(12)
    part = part.union(hub)
    part = part.cut(cq.Workplane("YZ").center(38, 30).circle(2).extrude(24))
    # This order matters: chamfering the hub last is what upsets OpenCascade.
    rim = [e for e in part.edges("%CIRCLE").vals() if e.radius() == 6 and e.Center().x > 23]
    part = part.newObject(rim).chamfer(1)
    back = cq.Workplane("XZ", origin=(0, 75, 0))
    part = part.union(lug(back, 85, 20, 16, 10, digits).extrude(15))
    part = part.cut(cq.Workplane("XZ", origin=(0, 75, 0)).center(85, 28).circle(4).extrude(15))
    for x, y, d in ((36, 55, 16), (133, 22, 14), (143, 42, 6)):
        part = part.cut(cq.Workplane("XY").center(x, y).circle(d / 2).extrude(12))
    return part.val().Solids()[0]


@pytest.mark.parametrize("digits", [3, 4])
def test_rounded_tangent_points_pass(digits):
    """OpenCascade can silently report no overlap for solids a few micrometres apart."""
    result = compare(lugged_plate(), lugged_plate(digits))
    assert failed(result) == set()
    assert result.orientation_correct
    assert result.iou == pytest.approx(1, abs=1e-3)


def test_flat_faces_stored_as_splines_pass():
    lofted = cq.Workplane("XY").rect(40, 8).workplane(offset=30).rect(20, 8).loft().val()
    profile = [(-20, 0), (20, 0), (10, 30), (-10, 30)]
    plain = cq.Workplane("XZ", origin=(0, 4, 0)).polyline(profile).close().extrude(8).val()
    assert failed(compare(plain, lofted)) == set()


def fail_kernel(monkeypatch, when):
    """Make OpenCascade's booleans fail for the generated solids that match `when`."""
    real = geometry._boolean

    def _boolean(reference, generated):
        if when(generated):
            raise geometry.CheckFailed("kernel error")
        return real(reference, generated)

    monkeypatch.setattr(geometry, "_boolean", _boolean)


def test_kernel_error_does_not_hide_a_wrong_hole(monkeypatch):
    fail_kernel(monkeypatch, lambda solid: True)
    result = compare(bracket(), bracket(diameter=6))
    assert not result.shape_correct and "holes" in failed(result)
    assert result.iou is None
    assert result.rotation == ROTATIONS[0] and result.holes_matched == 2


def test_kernel_error_falls_back_to_distances(monkeypatch):
    fail_kernel(monkeypatch, lambda solid: True)
    result = compare(bracket(), split(cq.Workplane(obj=bracket())))
    assert result.orientation_correct and result.iou is None
    turned = compare(bracket(), placed(bracket(), ROTATIONS[5]))
    assert turned.shape_correct and not turned.orientation_correct


def test_kernel_that_sees_no_overlap_is_overruled(monkeypatch):
    """It can say that two copies of one part share nothing, with every operation agreeing."""
    monkeypatch.setattr(geometry, "_boolean", lambda a, b: (0, a, b))
    result = compare(bracket(), bracket())
    assert result.orientation_correct and result.iou is None
    assert not compare(bracket(), bracket(diameter=6)).shape_correct


@pytest.mark.parametrize("height", [0.05, -0.05])
def test_distances_find_small_material(height):
    whole = plate().val()
    tool = cq.Workplane("XY", origin=(20, 15, 10)).circle(1).extrude(height)
    other = (plate().union(tool) if height > 0 else plate().cut(tool)).val()
    for pair in ((whole, other), (other, whole)):
        pieces = geometry._by_distance(*pair)
        assert pieces and max(thickness for _, thickness, _ in pieces) == pytest.approx(0.05)


def test_distances_find_a_filled_cavity():
    cavity = cq.Workplane("XY").box(2, 2, 2).translate((20, 15, 5))
    assert geometry._by_distance(plate().cut(cavity).val(), plate().val())


@pytest.mark.parametrize("kernel", ["error", "no overlap"])
def test_explanation_uses_the_orientation_whose_holes_match(monkeypatch, kernel):
    part = drill(drill(plate(), 8, 8, 5), 30, 12, 8)
    nearly = part.cut(cq.Workplane("XY").box(1, 1, 10, centered=False))
    turned = placed(nearly.val(), ROTATIONS[7])
    if kernel == "error":
        fail_kernel(monkeypatch, lambda solid: True)
    else:
        monkeypatch.setattr(geometry, "_boolean", lambda a, b: (0, a, b))
        monkeypatch.setattr(geometry, "_rough_overlap", lambda a, b: 0)
    result = compare(part.val(), turned)
    assert not result.shape_correct
    assert (result.holes_matched, result.holes_missed, result.holes_extra) == (2, 0, 0)
    assert set(failed(result)) == {"surfaces", "nothing_left_over"}


def test_booleans_that_disagree_are_rejected(monkeypatch):
    nothing = cq.Workplane().box(1, 1, 1).val().translate((999, 0, 0))
    monkeypatch.setattr(cq.Solid, "intersect", lambda self, *_, **__: nothing.cut(nothing))
    with pytest.raises(geometry.CheckFailed, match="don't agree"):
        geometry._boolean(plate().val(), plate().val())


def crank():
    """A round bar with a bend, where the kernel's distance search is wrong in places."""
    turn = math.radians(30)
    middle = (21 * math.sin(turn / 2), 21 - 21 * math.cos(turn / 2))
    end = (21 * math.sin(turn), 21 - 21 * math.cos(turn))
    path = (
        cq.Workplane("XZ")
        .moveTo(-70, 0)
        .lineTo(0, 0)
        .threePointArc(middle, end)
        .lineTo(end[0] + 80 * math.cos(turn), end[1] + 80 * math.sin(turn))
        .wire()
    )
    return cq.Workplane("YZ", origin=(-70, 0, 0)).circle(10).sweep(path).val()


def test_distances_on_a_bent_bar():
    """A bar with a bend is the same as a copy of itself, but not as a thicker one."""
    assert not geometry._by_distance(placed(crank()), placed(crank()))
    thicker = placed(crank().fuse(cq.Solid.makeSphere(10.1, cq.Vector(-30, 0, 0))))
    assert geometry._by_distance(placed(crank()), thicker)


def test_distance_points_lie_on_a_thin_curved_face():
    """The middle of a mesh triangle can miss a narrow ring altogether."""
    ring = cq.Workplane("XY").circle(60.2).circle(60).extrude(5)
    half = ring.intersect(cq.Workplane("XY").box(99, 199, 9).translate((49.5, 0, 0)))
    for face in half.val().Faces():
        if face.geomType() == "PLANE":
            for point in geometry._points(face):
                assert face.distance(cq.Vertex.makeVertex(*point.toTuple())) < 1e-6


def test_a_rounded_rim_stored_as_splines_passes():
    """OpenCascade can't tell that a spline is a torus, so compare where the surfaces are."""

    def disc(radius, rounding):
        return cq.Workplane("XY").circle(radius).extrude(10).edges(">Z").fillet(rounding).val()

    result = compare(disc(20, 2.5), as_splines(disc(20, 2.5)))
    assert result.shape_correct, result.requirements
    assert not compare(disc(20, 2.5), as_splines(disc(20, 2.55))).shape_correct
    assert not compare(disc(20, 2.5), as_splines(disc(20, 2.3))).shape_correct


PILLOW_BLOCK = """
base_len = 196
base_w = 44
base_t = 16
center_h = 47
body_w = 31
body_r = 40
foot_w = 104
hole_d = 17
slot_len = 26
hole_dx = 137
seat_d = 62
grease_major = 6
grease_pitch = 1
result = cq.Workplane("XY").box(base_len, base_w, base_t, centered=(True, True, False))
foot_x = foot_w / 2
foot_dist = math.hypot(foot_x, center_h - base_t)
touch_a = math.atan2(base_t - center_h, foot_x) + math.acos(body_r / foot_dist)
touch_x, touch_z = body_r * math.cos(touch_a), center_h + body_r * math.sin(touch_a)
result = result.union(
    cq.Workplane("XZ")
    .moveTo(-foot_x, base_t)
    .lineTo(-touch_x, touch_z)
    .threePointArc((0, center_h + body_r), (touch_x, touch_z))
    .lineTo(foot_x, base_t)
    .close()
    .extrude(body_w / 2, both=True)
)
result = result.cut(
    cq.Workplane("XY")
    .pushPoints([(-hole_dx / 2, 0), (hole_dx / 2, 0)])
    .slot2D(slot_len, hole_d)
    .extrude(base_t)
)
result = result.cut(
    cq.Workplane("XY")
    .sphere(seat_d / 2)
    .translate((0, 0, center_h))
)
grease_d = grease_major - grease_pitch
result = result.cut(
    cq.Workplane("XY", origin=(0, 0, center_h))
    .circle(grease_d / 2)
    .extrude(body_r + 1)
)
"""


def test_a_hole_into_a_split_ball_seat_is_open(tmp_path):
    """OpenCascade can say the whole empty seat is "on a surface" once its ball is in two."""

    def stored(solid):
        solid.exportBrep(str(tmp_path / "part.brep"))
        return cq.Workplane(obj=cq.Shape.importBrep(str(tmp_path / "part.brep"))).combine().val()

    made = {"cq": cq, "math": math}
    exec(PILLOW_BLOCK, made)
    body = stored(made["result"].combine().val().Solids()[0]).Solids()[0]
    box = body.BoundingBox()
    corner = cq.Vector(box.xmin - 1, box.ymin - 1, box.zmin - 1)
    half = cq.Solid.makeBox(0.37 * box.xlen + 1, box.ylen + 2, box.zlen + 2, corner)
    split = stored(body.intersect(half).fuse(body.cut(half)).Solids()[0]).Solids()[0]
    assert [h.open_ends for h in holes(split)] == [2]
    result = compare(body, split)
    assert result.shape_correct, result.requirements


@pytest.mark.parametrize("drop", [0.02, 0.1, 0.25])
def test_a_long_face_tilted_by_a_tiny_angle_is_wrong(drop):
    """0.1° is the angle allowed, but on a 200 mm face it moves the far end 0.35 mm."""

    def wedge(fall):
        points = [(0, 0), (200, 0), (200, 10 - fall), (0, 10)]
        return cq.Workplane("XZ").polyline(points).close().extrude(-20).val()

    result = compare(wedge(0), wedge(drop))
    assert not result.shape_correct
    assert compare(wedge(0), wedge(0.004)).shape_correct
