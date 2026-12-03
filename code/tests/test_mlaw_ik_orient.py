"""IK orientation extension (step 5 item 5): optional second axis (jaw closing axis = wrist rotation) and pitched approach.
The default path (no orientation kwargs) must be exactly the original single-axis solve."""
import numpy as np
import pytest
from movement_law.spec import load_body
from movement_law.skills.library import _probe_manip, _cube_scene, _reach_ok
from movement_law.construct import ik as IK


def _mp(name):
    b = load_body(name); mp, m, d = _probe_manip(b, _cube_scene(b, [])); return mp, d


def test_default_solve_unchanged():
    mp, d = _mp("toy_arm"); qc = mp.chain_q(d); t = (*(mp.base_xy(d) + np.array([0.33, 0.05])), 0.08)
    q0 = np.array(mp.qref)
    for j, v in zip(mp.joints, qc): q0[mp.m.jnt_qposadr[j]] = v
    ref = IK.solve(mp.m, q0, mp.joints, mp.point, np.asarray(t, float), axis=mp.axis, axis_target=(0, 0, -1), iters=400)
    got = mp.solve(qc, np.asarray(t, float))
    assert np.array_equal(ref[0], got[0]) and ref[1] == got[1] and ref[2] == got[2]


def test_toy_arm_grip_axis_and_no_roll():
    mp, d = _mp("toy_arm"); qc = mp.chain_q(d); b = mp.base_xy(d); L = mp.reach_length(d)
    g = mp.grip_axis; assert g is not None and abs(np.dot(g, mp.axis)) < 1e-9
    pt = (*(b + 0.5 * L * np.array([1.0, 0.0])), 0.1)
    assert _reach_ok(mp, qc, pt, grip_dir=(1.0, 0.0, 0.0))          # jaws already close radially: reachable
    assert not _reach_ok(mp, qc, pt, grip_dir=(0.0, 1.0, 0.0))      # 4-DoF arm without wrist roll cannot turn the jaw 90 deg
    assert _reach_ok(mp, qc, pt, approach=(1.0, 0.0, 0.0))          # wrist pitch: fingers pointing along the throw


@pytest.mark.parametrize("name", ["franka_emika_panda"])
def test_roll_arm_turns_jaw(name):
    mp, d = _mp(name); qc = mp.chain_q(d); b = mp.base_xy(d); L = mp.reach_length(d)
    if mp.grip_axis is None: pytest.skip("no two-finger jaw")
    pt = (*(b + 0.5 * L * np.array([1.0, 0.0])), 0.15)
    ok = [yaw for yaw in (0, 45, 90) if _reach_ok(mp, qc, pt, grip_dir=(np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0))]
    assert len(ok) == 3, ok
