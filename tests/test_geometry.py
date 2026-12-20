"""Reading and comparing solids. These build small parts directly, without the sandbox."""

import cadquery as cq
import pytest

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
