"""Reading and comparing solids. These build small parts directly, without the sandbox."""

import cadquery as cq
import pytest

from vcm.geometry import holes, surfaces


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
