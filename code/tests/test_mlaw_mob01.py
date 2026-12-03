"""MOB-01 pieces: derived work surface, gravcomp-aware feed-forward, compliance-aware press depth, collision-aware arm plans."""
import os, numpy as np, pytest
import mujoco as mj
from movement_law.spec import load_body
from movement_law.scene import Scene
from movement_law.skills.library import _probe_manip, work_surface, _grasp_z, _SelfCheck
from movement_law.construct.servo import static_bias
from movement_law.runner import run_episode

MEN = os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "models", "menagerie"))


def test_floor_reaching_arm_keeps_the_floor():
    b = load_body("toy_arm"); mp, m, d = _probe_manip(b, lambda: Scene(b))
    assert work_surface(mp, d, _grasp_z(mp, 0.02)) == 0.0


def test_static_bias_is_qfrc_bias_without_gravcomp():
    b = load_body("toy_arm"); m = b.model(); d = mj.MjData(m); mj.mj_forward(m, d)
    assert m.ngravcomp == 0 and np.array_equal(static_bias(m, d), d.qfrc_bias)


def test_press_depth_is_declared_on_a_stiff_arm():
    from movement_law import skills as S
    ep = S.get("press").episode(load_body("toy_arm"), {}); assert ep.info["depth"] == 0.01


def test_self_check_sees_no_collision_at_start():
    b = load_body("toy_arm"); mp, m, d = _probe_manip(b, lambda: Scene(b)); chk = _SelfCheck(mp, d)
    assert not chk.hits(mp.chain_q(d))


@pytest.mark.skipif(not MEN, reason="Menagerie models not fetched")
def test_google_robot_gets_a_raised_surface_and_presses():
    b = load_body("google_robot"); mp, m, d = _probe_manip(b, lambda: Scene(b))
    assert work_surface(mp, d, _grasp_z(mp, 0.02)) > 0.0
    r = run_episode(b, "press"); assert r["ok"], r["reasons"]
    assert r["episode_info"]["depth"] > 0.01          # soft servos: the derived press depth is deeper than declared
