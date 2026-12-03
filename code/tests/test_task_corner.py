"""Corner (L-counter) world: geometry, transits, generator, plan-level runs (no physics)."""
import numpy as np
import pytest
from engine import task_corner as TC, task_wide as TW


@pytest.fixture
def v2(monkeypatch):
    monkeypatch.setenv("WIDE_PLAN", "2")


def test_frames_round_trip():
    pose = TC.LAYOUTS["L1"]["B"]; p = np.array([0.31, -0.2])
    assert np.allclose(TC.to_frame(pose, TC.to_world(pose, p)), p)


def test_l1_table_rects():
    cA, hA, yA = TC.table_rect("L1", "A"); cB, hB, yB = TC.table_rect("L1", "B")
    xa = sorted(p[0] for p in TC._corners(cA, hA, yA)); ya = sorted(p[1] for p in TC._corners(cA, hA, yA))
    xb = sorted(p[0] for p in TC._corners(cB, hB, yB)); yb = sorted(p[1] for p in TC._corners(cB, hB, yB))
    assert np.allclose([xa[0], xa[-1], ya[0], ya[-1]], [0.25, 0.65, -0.75, 0.45], atol=1e-9)
    assert np.allclose([xb[0], xb[-1], yb[0], yb[-1]], [-0.95, 0.25, 0.50, 0.90], atol=1e-9)
    assert not TC.rects_overlap(TC.table_rect("L1", "A"), TC.table_rect("L1", "B"))


def test_homes_clear_and_a_table_stance_is_not():
    for t in ("A", "B"): assert TC.pose_clear("L1", TC.LAYOUTS["L1"][t])
    assert not TC.pose_clear("L1", np.array([0.45, 0.0, 0.0]))        # standing on table A


def test_extra_table_in_robot_frame():
    # table B seen from table A's home: its centre (-0.35, 0.70) world, turned +90 deg
    fn = TC.extra_tables_fn("L1", "A"); (b,) = fn(np.zeros(2))
    assert np.allclose(b["pos"], [-0.35, 0.70], atol=1e-4) and np.isclose(b["yaw"], np.pi/2, atol=1e-4)
    (b2,) = fn(np.array([0.0, 0.2]))
    assert np.allclose(b2["pos"], [-0.35, 0.50], atol=1e-4)


def test_transit_legs_inside_the_piloted_envelope():
    for start in ([0.0, 0.1, 0.0], [0.0, -0.3, 0.0], [0.02, 0.18, 0.0]):
        assert TC.pose_clear("L1", np.array(start))           # an A-side stance (0, 0.25) would already overlap table B
        legs, clear = TC.transit_plan("L1", np.array(start), np.array(TC.LAYOUTS["L1"]["B"]))
        assert clear and legs
        assert all(np.hypot(l[0], l[1]) <= TC.TRANSIT_SEG + 1e-6 and abs(l[2]) <= TC.TRANSIT_TURN + 1e-6 for l in legs)


def test_no_shared_spot_in_l1():
    assert TC.shared_spot("L1") == []


def test_generator_deterministic_and_on_tables():
    for k in range(6):
        a, b = TC.gen_task_corner(k, 88), TC.gen_task_corner(k, 88)
        assert a == b and [p["table"] for p in a["parts"]] == ["A", "B"]
        for p in a["parts"]:
            assert all(TW.on_table(o) for o in p["spec"]["scene"]["objects"])
            assert TC.subtask_clear("L1", p["table"], p["spec"])


def test_corner_plans(v2):
    for k in range(6):
        r = TC.run_corner(TC.gen_task_corner(k, 88), plan_only=True, verbose=False)
        assert r["ok"], (k, r["footprint_violations"])
        assert len(r["transits"]) == 1 and r["transits"][0]["clear"]
