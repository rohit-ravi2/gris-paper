"""Analytic swept-volume checks. No MuJoCo and no object names."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.swept_volume import (
    evaluate_path,
    search_approaches,
)


def _sph(name, center, radius):
    return (name, tuple(center), radius)


def _wall_pair():
    # A slot along x. The opening between the walls is 24 mm.
    return (
        dict(kind="aabb", name="wall_pos", lo=(0.0, 0.012, -0.02), hi=(0.01, 0.04, 0.02)),
        dict(kind="aabb", name="wall_neg", lo=(0.0, -0.04, -0.02), hi=(0.01, -0.012, 0.02)),
    )


def test_a_fingertip_can_clear_a_slot_the_palm_hits():
    walls = _wall_pair()
    start_tip = [_sph("tip", (-0.04, 0.0, 0.0), 0.004)]
    end_tip = [_sph("tip", (0.04, 0.0, 0.0), 0.004)]
    tip_only = evaluate_path([start_tip, end_tip], walls, intended=())
    assert tip_only["clear"] is True
    start = start_tip + [_sph("palm", (-0.04, 0.0, 0.0), 0.016)]
    end = end_tip + [_sph("palm", (0.04, 0.0, 0.0), 0.016)]
    both = evaluate_path([start, end], walls, intended=())
    assert both["clear"] is False
    assert both["link"] == "palm"


def test_narrow_opening_blocks_both_links():
    walls = (
        dict(kind="aabb", name="a", lo=(-0.01, 0.004, -0.02), hi=(0.01, 0.02, 0.02)),
        dict(kind="aabb", name="b", lo=(-0.01, -0.02, -0.02), hi=(0.01, -0.004, 0.02)),
    )
    path = [
        [_sph("tip", (-0.05, 0.0, 0.0), 0.008)],
        [_sph("tip", (0.05, 0.0, 0.0), 0.008)],
    ]
    got = evaluate_path(path, walls, intended=())
    assert got["clear"] is False


def test_thin_edge_is_caught_only_at_a_spacing_below_its_thickness():
    slab = (dict(kind="aabb", name="edge", lo=(-0.0001, -0.02, -0.02), hi=(0.0001, 0.02, 0.02)),)
    path = [
        [_sph("tip", (-0.02, 0.0, 0.0), 0.001)],
        [_sph("tip", (0.02, 0.0, 0.0), 0.001)],
    ]
    fine = evaluate_path(path, slab, intended=(), spacing=0.00005)
    assert fine["clear"] is False
    assert fine["first_hit"] == "edge"
    # Endpoints are 20 mm away. A step longer than the segment samples only the ends.
    coarse = evaluate_path(path, slab, intended=(), spacing=0.05)
    assert coarse["clear"] is True


def test_horizontal_insertion_can_hit_after_a_clear_descent():
    post = (dict(kind="aabb", name="post", lo=(-0.005, -0.02, -0.01), hi=(0.005, 0.02, 0.02)),)
    high = [_sph("palm", (0.0, -0.04, 0.08), 0.01), _sph("tip", (0.0, -0.04, 0.05), 0.005)]
    level = [_sph("palm", (0.0, -0.04, 0.02), 0.01), _sph("tip", (0.0, -0.04, 0.0), 0.005)]
    grasp = [_sph("palm", (0.0, 0.0, 0.02), 0.01), _sph("tip", (0.0, 0.0, 0.0), 0.005)]
    descent = evaluate_path([high, level], post, intended=("tip",))
    assert descent["clear"] is True
    insertion = evaluate_path([high, level, grasp], post, intended=("tip",))
    assert insertion["clear"] is False
    assert insertion["segment"] == 1


def test_a_rotated_box_blocks_a_path_an_axis_aligned_box_of_the_same_half_misses():
    # Travel along x at y=0. A thin box along y stays off that line.
    # Rotated 90 degrees about z, the same half-extents lie across the line.
    path = [
        [_sph("tip", (-0.04, 0.0, 0.0), 0.005)],
        [_sph("tip", (0.04, 0.0, 0.0), 0.005)],
    ]
    aligned = (dict(kind="obb", name="bar", center=(0.0, 0.03, 0.0), half=(0.002, 0.02, 0.01),
                    R=(1, 0, 0, 0, 1, 0, 0, 0, 1)),)
    assert evaluate_path(path, aligned, intended=())["clear"] is True
    turned = (dict(kind="obb", name="bar", center=(0.0, 0.0, 0.0), half=(0.002, 0.02, 0.01),
                   R=(0, -1, 0, 1, 0, 0, 0, 0, 1)),)
    hit = evaluate_path(path, turned, intended=())
    assert hit["clear"] is False
    assert hit["first_hit"] == "bar"


def test_the_nearer_of_two_obstacles_is_the_reported_hit():
    obstacles = (
        dict(kind="sphere", name="far", center=(0.0, 0.0, 0.0), radius=0.01),
        dict(kind="sphere", name="near", center=(0.02, 0.0, 0.0), radius=0.01),
    )
    path = [
        [_sph("tip", (0.02, 0.0, 0.05), 0.005)],
        [_sph("tip", (0.02, 0.0, 0.0), 0.005)],
    ]
    # Destination is the contact with "near". Use a non-intended link so the hit is travel.
    got = evaluate_path(path, obstacles, intended=())
    assert got["clear"] is False
    assert got["first_hit"] == "near"


def test_intended_terminal_contact_is_allowed_and_the_palm_is_not():
    ball = (dict(kind="sphere", name="object", center=(0.0, 0.0, 0.0), radius=0.01),)
    # End 0.5 mm into the object. Travel outside the 4 mm band stays past 3 mm.
    start = [_sph("tip", (-0.08, 0.0, 0.0), 0.01), _sph("palm", (-0.08, 0.04, 0.0), 0.005)]
    end = [_sph("tip", (-0.0195, 0.0, 0.0), 0.01), _sph("palm", (-0.0195, 0.04, 0.0), 0.005)]
    ok = evaluate_path([start, end], ball, intended=("tip",), spacing=0.001)
    assert ok["clear"] is True
    palm_in = [_sph("tip", (-0.08, 0.0, 0.0), 0.01), _sph("palm", (-0.08, 0.0, 0.0), 0.01)]
    palm_end = [_sph("tip", (-0.0195, 0.0, 0.0), 0.01), _sph("palm", (-0.0195, 0.0, 0.0), 0.01)]
    bad = evaluate_path([palm_in, palm_end], ball, intended=("tip",), spacing=0.001)
    assert bad["clear"] is False
    assert bad["link"] == "palm"


def test_search_statuses_stay_distinct():
    ball = (dict(kind="sphere", name="object", center=(0.0, 0.0, 0.0), radius=0.01),)
    dest = [_sph("tip", (-0.03, 0.0, 0.0), 0.005), _sph("palm", (-0.03, 0.04, 0.0), 0.005)]
    start = [_sph("tip", (-0.08, 0.0, 0.0), 0.005), _sph("palm", (-0.08, 0.04, 0.0), 0.005)]
    hooked = search_approaches(dest, [[start, dest]], ball, ("tip",), budget=4, contact_class="hook")
    assert hooked["status"] == "UNSUPPORTED_CONTACT_CLASS"
    assert hooked["evaluated"] == 0
    blocked_dest = [_sph("palm", (0.0, 0.0, 0.0), 0.02)]
    blocked = search_approaches(blocked_dest, [], ball, (), budget=4)
    assert blocked["status"] == "INFEASIBLE"
    assert blocked["evaluated"] == 0
    clear = search_approaches(dest, [[start, dest]], ball, ("tip",), budget=4)
    assert clear["status"] == "VALID_APPROACH"
    through = [_sph("tip", (0.0, 0.0, 0.0), 0.005), _sph("palm", (-0.03, 0.04, 0.0), 0.005)]
    missed = search_approaches(dest, [[through, dest]], ball, ("tip",), budget=1)
    assert missed["status"] == "NO_PATH_FOUND_WITHIN_BUDGET"
    assert missed["evaluated"] == 1
    empty = search_approaches(dest, [[through, dest]], ball, ("tip",), budget=0)
    assert empty["status"] == "NO_PATH_FOUND_WITHIN_BUDGET"
    assert empty["evaluated"] == 0
    try:
        search_approaches(dest, [[start, start]], ball, ("tip",), budget=2)
        raise AssertionError("a candidate must end on the destination")
    except ValueError:
        pass


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception as exc:
            failed += 1
            print("FAIL", fn.__name__, type(exc).__name__, exc)
    print(f"{len(tests) - failed} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run()
