"""Approach geometry. No MuJoCo. Run: python3 tests/test_approach_geometry.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.approach_geometry import (
    aabb_gap_along_centers, approach_points, body_half_extents, choose_retreat, classify_contact,
    horizontal_directions, interpret_approach, pinch_or_hook, retreat_until_clear, signed_gap_aabb,
    signed_gap_aabb_world, swept_sphere_gap, swept_spheres_gap, vertical_clearance,
)


def test_descent_contact_is_not_a_seek_contact():
    # Plate-like: the pad is still 18 mm high when some link hits, before t_desc.
    assert classify_contact(0.018, "right_hand_palm", 2.95, 3.2) == "premature_unintended"
    assert classify_contact(0.007, "right_hand_index_1_link", 3.10, 3.2) == "premature_intended_surface"


def test_seek_contact_near_the_plan_is_acquisition():
    # Sphere-like: after the descent, the intended pad is one step above the plan.
    assert classify_contact(0.004, "right_hand_index_1_link", 3.54, 3.2) == "intended_acquisition"
    assert classify_contact(0.006, "right_hand_index_1_link", 3.54, 3.2) == "seek_above_plan"
    assert classify_contact(0.001, "right_hand_palm", 3.54, 3.2) == "unintended_seek_contact"


def test_a_clear_vertical_segment_does_not_retreat():
    row = retreat_until_clear(lambda r: 0.010)
    assert row["supported"] is True
    assert row["retreat_m"] == 0.0
    assert row["contact_height_changed"] is False
    path = approach_points((0.30, -0.24, 0.65), (1.0, 0.0, 0.2), 0.0)
    assert path["kind"] == "vertical"
    assert path["points"][-1] == (0.30, -0.24, 0.65)
    assert len(path["points"]) == 2


def test_retreat_stops_at_the_first_clear_step_and_keeps_the_height():
    # Gap is clearance only after 12 mm of retreat.
    row = retreat_until_clear(lambda r: r - 0.010)
    assert row["supported"] is True
    assert abs(row["retreat_m"] - 0.016) < 1e-9
    path = approach_points((0.30, -0.24, 0.665), (0.0, 2.0, 5.0), row["retreat_m"])
    assert path["kind"] == "side"
    assert path["contact_height_changed"] is False
    assert path["points"][-1] == (0.30, -0.24, 0.665)
    assert abs(path["points"][1][2] - path["points"][-1][2]) < 1e-12
    assert abs(path["points"][0][2] - path["points"][-1][2] - 0.12) < 1e-12
    # The last segment has no vertical component.
    assert abs(path["points"][1][2] - path["points"][2][2]) < 1e-12


def test_no_retreat_inside_the_cap_is_unsupported():
    row = retreat_until_clear(lambda r: -0.01)
    assert row["supported"] is False
    assert row["retreat_m"] is None
    assert row["contact_height_changed"] is False


def test_the_same_rule_names_a_hook_without_an_object_name():
    # A 7 mm feature with 25 mm behind it admits a 12 mm finger and a 20 mm gap.
    assert pinch_or_hook(0.007, 0.025, 0.012, 0.020) == "pinch_admissible"
    # The same feature is a missing hook when the finger is thicker than the gap behind it.
    assert pinch_or_hook(0.007, 0.025, 0.030, 0.020) == "missing_hook"
    assert pinch_or_hook(0.030, 0.025, 0.010, 0.020) == "aperture_blocked"


def test_a_flat_direction_and_a_negative_retreat_are_rejected():
    try:
        approach_points((0, 0, 1), (0, 0, 1), 0.01)
        raise AssertionError("a vertical direction must fail")
    except ValueError:
        pass
    try:
        approach_points((0, 0, 1), (1, 0, 0), -0.01)
        raise AssertionError("a negative retreat must fail")
    except ValueError:
        pass


def test_box_gap_is_outside_positive_and_inside_negative():
    assert abs(signed_gap_aabb((0, 0, 0), (1, 1, 1), (2, 0, 0)) - 1.0) < 1e-12
    assert signed_gap_aabb((0, 0, 0), (1, 1, 1), (0, 0, 0)) < 0
    assert abs(signed_gap_aabb((0, 0, 0), (1, 1, 1), (1, 0, 0))) < 1e-12


def test_a_rigid_rotation_preserves_the_box_gap():
    # 90 degrees about z maps local +x to world +y.
    rotation = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    gap = signed_gap_aabb_world((0, 0, 0), (1, 1, 1), (0, 2, 0), rotation, (0, 0, 0))
    assert abs(gap - 1.0) < 1e-12
    assert abs(gap - signed_gap_aabb((0, 0, 0), (1, 1, 1), (2, 0, 0))) < 1e-12


def test_a_swept_sphere_reports_clearance_and_penetration():
    beside = swept_sphere_gap((0, 0, 0), (0.5, 0.5, 0.5), (2, 0, 1), (2, 0, 0), 0.1, n=5)
    assert abs(beside - 1.4) < 1e-9
    through = swept_sphere_gap((0, 0, 0), (0.5, 0.5, 0.5), (0, 0, 2), (0, 0, 0), 0.0, n=5)
    assert through < 0
    try:
        swept_spheres_gap([], (0, 0, 1), (0, 0, 0), 0.0)
        raise AssertionError("an empty obstacle list must fail")
    except ValueError:
        pass


def test_coarse_samples_can_miss_a_thin_wall_that_dense_samples_hit():
    # The wall is 2 mm thick and sits between the endpoints.
    wall = ((0, 0, 0.5), (1, 1, 0.001))
    coarse = swept_sphere_gap(*wall, (0, 0, 1), (0, 0, 0), 0.0, n=2)
    dense = swept_sphere_gap(*wall, (0, 0, 1), (0, 0, 0), 0.0, n=21)
    assert coarse > 0
    assert dense < 0


def test_a_narrow_opening_rejects_a_sphere_that_does_not_fit():
    # 10 mm gap between two walls. A 16 mm sphere penetrates. A 4 mm sphere clears.
    boxes = [((0, -0.01, 0), (0.02, 0.005, 0.02)), ((0, 0.01, 0), (0.02, 0.005, 0.02))]
    thick = swept_spheres_gap(boxes, (-0.05, 0, 0), (0.05, 0, 0), 0.008, n=9)
    thin = swept_spheres_gap(boxes, (-0.05, 0, 0), (0.05, 0, 0), 0.002, n=9)
    assert thick < 0
    assert thin > 0


def test_an_l_blocks_the_straight_path_and_a_retreat_clears():
    boxes = [((0, 0, 0.06), (0.01, 0.04, 0.06)), ((0.04, 0, 0.06), (0.03, 0.04, 0.02))]
    straight = swept_spheres_gap(boxes, (0, 0, 0.15), (0, 0, 0.02), 0.0, n=17)
    side = swept_spheres_gap(boxes, (0.08, 0, 0.15), (0.08, 0, 0.02), 0.0, n=17)
    assert straight < 0
    assert side > 0


def test_acquisition_zone_penetration_is_not_a_descent_collision():
    clear = vertical_clearance([(0.018, 0.010), (0.002, -0.004)])
    assert abs(clear - 0.010) < 1e-12
    blocked = vertical_clearance([(0.018, -0.002), (0.001, -0.01)])
    assert blocked < 0
    assert vertical_clearance([(0.003, -0.01), (0.0, -0.02)]) is None


def test_choose_retreat_keeps_a_clear_vertical_and_rejects_an_unreachable_side():
    calls = []

    def clear(direction, retreat):
        calls.append((direction, retreat))
        return 0.010

    row = choose_retreat(clear, [(1.0, 0.0, 0.0)])
    assert row["kind"] == "vertical" and row["retreat_m"] == 0.0
    assert calls == [(None, 0.0)]

    def unreachable(direction, retreat):
        if direction is None or retreat == 0.0:
            return -0.01
        return None

    row = choose_retreat(unreachable, [(1.0, 0.0, 0.0)])
    assert row["kind"] == "unsupported"
    assert row["contact_height_changed"] is False
    assert row["retreat_m"] is None


def test_choose_retreat_uses_the_first_direction_that_clears():
    def clearance_at(direction, retreat):
        if direction is None or retreat == 0.0:
            return -0.02
        if direction[0] < 0:
            return -0.02
        return retreat - 0.010

    row = choose_retreat(clearance_at, [(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
    assert row["kind"] == "side"
    assert row["direction"][0] > 0
    assert abs(row["retreat_m"] - 0.016) < 1e-9
    assert row["contact_height_changed"] is False


def test_horizontal_directions_drop_a_vertical_axis_and_keep_both_signs():
    dirs = horizontal_directions(((0, 0, -1), (2, 0, 0), (2, 0, 5), (0, 3, 0)))
    assert dirs[0][0] > 0 and dirs[1][0] < 0
    assert dirs[2][1] > 0 and dirs[3][1] < 0
    assert all(abs(d[2]) < 1e-12 for d in dirs)
    assert len(horizontal_directions(((0, 0, -1),))) == 0


def test_declared_feature_gap_matches_the_box_rule_without_an_object_name():
    half = body_half_extents("cylinder", (0.035, 0.04, 0))
    gap = aabb_gap_along_centers((0, 0, 0), half, (-0.0635, 0, 0), (0.0035, 0.007, 0.025))
    assert abs(gap - 0.025) < 1e-12
    assert pinch_or_hook(0.007, gap, 0.0177, 0.027) == "pinch_admissible"
    assert pinch_or_hook(0.007, gap, 0.030, 0.027) == "missing_hook"
    assert body_half_extents("capsule", (0.01, 0.03, 0), "y")[1] == 0.04


def _row(obj, dt, retreat, supported, clearance, ok, hook=None, t=None, height_changed=False):
    contact = None if t is None else {"t": t}
    return dict(obj=obj, dt=dt, retreat_m=retreat, supported=supported, clearance_m=clearance,
                contact_height_changed=height_changed, hook=hook, ok=ok, first_contact=contact)


def _matrix(**blocked_overrides):
    rows = []
    for obj in ("sphere15", "cube4", "block"):
        for dt in (0.001, 0.0005):
            rows.append(_row(obj, dt, 0.0, True, 0.008, True, t=3.5))
    for obj in ("cyl2x8", "plate_slot", "mug"):
        spec = blocked_overrides.get(obj, dict(retreat=0.016, supported=True, clearance=0.004, ok=False, t=3.4))
        for dt, extra in ((0.001, spec), (0.0005, spec.get("other", spec))):
            rows.append(_row(obj, dt, extra["retreat"], extra["supported"], extra["clearance"], extra["ok"],
                             hook=extra.get("hook"), t=extra.get("t")))
    return rows


def test_interpreter_reads_each_named_outcome_and_does_not_treat_a_path_as_a_grasp():
    cleared = interpret_approach(_matrix(), {("sphere15", 0.001): {"ok": True}})
    assert cleared["survived"] == ["side_path_clears"]
    assert all(not row["ok"] for row in _matrix() if row["obj"] == "cyl2x8")
    already = _matrix(**{obj: dict(retreat=0.0, supported=True, clearance=0.004, ok=False, t=3.4)
                         for obj in ("cyl2x8", "plate_slot", "mug")})
    assert interpret_approach(already, {})["survived"] == ["descent_already_clear"]
    unsupported = _matrix(cyl2x8=dict(retreat=None, supported=False, clearance=-0.01, ok=False, t=2.9))
    got = interpret_approach(unsupported, {})
    assert "side_path_unsupported" in got["survived"]
    assert "side_path_clears" not in got["survived"]
    hooked = _matrix(**{obj: dict(retreat=0.016, supported=True, clearance=0.004, ok=False, t=3.4, hook="missing_hook")
                        if obj == "mug" else dict(retreat=0.016, supported=True, clearance=0.004, ok=False, t=3.4)
                        for obj in ("cyl2x8", "plate_slot", "mug")})
    assert "missing_hook" in interpret_approach(hooked, {})["survived"]
    rows = _matrix()
    for row in rows:
        if row["obj"] == "cube4" and row["dt"] == 0.001:
            row["ok"] = False
    got = interpret_approach(rows, {("cube4", 0.001): {"ok": True}})
    assert "sphere_regression" in got["survived"]
    split = _matrix(plate_slot=dict(retreat=0.016, supported=True, clearance=0.004, ok=True, t=3.4,
                                    other=dict(retreat=0.016, supported=True, clearance=0.004, ok=False, t=3.4)))
    assert "timestep_disagreement" in interpret_approach(split, {})["survived"]
    early = _matrix(cyl2x8=dict(retreat=0.020, supported=True, clearance=0.004, ok=False, t=2.9))
    got = interpret_approach(early, {})
    assert "side_path_clears" not in got["survived"]
    assert "side_path_unsupported" not in got["survived"]
    assert any("still touched" in n for n in got["notes"])
    short = interpret_approach([_row("sphere15", 0.001, 0.0, True, 0.01, True)], {})
    assert short["survived"] == []
    assert short["notes"]
    changed = _matrix()
    changed[0]["contact_height_changed"] = True
    assert interpret_approach(changed, {})["survived"] == []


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
