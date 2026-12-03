"""Every body-derived skill reaches its goal on a capable toy body (one nominal episode each: a software test, not a certificate),
and the goal checks are not vacuous (a do-nothing controller fails them)."""
import numpy as np, pytest

CELLS = [("toy_arm", s) for s in ("reach", "pick_place", "lift_hold", "stack", "push_object", "press", "strike", "turn_lever")] + \
        [("toy_quad", "stand_push"), ("toy_quadrotor", "hover"), ("toy_quadrotor", "fly_to"), ("toy_quadrotor", "land"), ("toy_diffdrive", "drive_to")] + \
        [("toy_arm", s) for s in ("topple", "slide_rail", "wipe", "trace_path")] + [("toy_quad", "crouch"), ("toy_quad", "body_tilt"),
         ("toy_quadrotor", "yaw_turn"), ("toy_quadrotor", "waypoints"), ("toy_diffdrive", "turn_in_place"), ("toy_diffdrive", "drive_path"), ("toy_diffdrive", "push_with_base")] + \
        [("toy_planar", "glide_to"), ("toy_planar", "glide_turn"), ("toy_quad", "com_shift"), ("toy_planar", "glide_path"), ("toy_quad", "stand_tall"),
         ("toy_quad3", "body_roll"), ("toy_quad3", "body_yaw"), ("toy_quadrotor", "orbit"), ("toy_quadrotor", "vertical_climb")]


@pytest.mark.parametrize("body,skill", CELLS)
def test_skill_reaches_goal(body, skill):
    from movement_law.runner import run_episode
    r = run_episode(body, skill, dt=1e-3, seed=0)
    assert r["ok"], (r["metrics"], r["reasons"])


@pytest.mark.parametrize("body,skill", [("toy_arm", "pick_place"), ("toy_arm", "press"), ("toy_quadrotor", "hover"), ("toy_diffdrive", "drive_to"), ("toy_arm", "turn_lever"),
                                        ("toy_arm", "topple"), ("toy_arm", "slide_rail"), ("toy_arm", "wipe"), ("toy_arm", "trace_path"), ("toy_quad", "crouch"),
                                        ("toy_quad", "body_tilt"), ("toy_quadrotor", "yaw_turn"), ("toy_quadrotor", "waypoints"), ("toy_diffdrive", "turn_in_place"),
                                        ("toy_diffdrive", "drive_path"), ("toy_diffdrive", "push_with_base"), ("toy_planar", "glide_to"),
                                        ("toy_planar", "glide_turn"), ("toy_quad", "com_shift"), ("toy_planar", "glide_path"), ("toy_quad", "stand_tall"),
                                        ("toy_quad3", "body_roll"), ("toy_quad3", "body_yaw"), ("toy_quadrotor", "orbit"), ("toy_quadrotor", "vertical_climb")])
def test_goal_is_not_vacuous(body, skill):
    from movement_law.runner import run_episode
    def hold(m, d, ep):
        u = np.array(d.ctrl)
        def c(m, d): d.ctrl[:] = u
        return c
    r = run_episode(body, skill, dt=1e-3, seed=0, controller_factory=hold)
    assert not r["ok"]


def test_every_skill_has_a_card_and_capable_toy():
    from movement_law import skills as S
    from movement_law.spec import load_body
    from movement_law.bodies import TOYS
    toys = [load_body(n) for n in TOYS]
    for s in S.list_skills():
        c = s.card()
        assert c["effect"] and c["use"] and c["requires"] is not None
        if s.backend == "movement_law":
            assert any(s.can_run(b)[0] for b in toys), s.name


def test_skill_refuses_incapable_body():
    from movement_law import skills as S
    from movement_law.spec import load_body
    with pytest.raises(ValueError, match="missing"):
        S.get("pick_place").episode(load_body("toy_quadrotor"))


def test_episodes_are_deterministic():
    from movement_law.runner import run_episode
    a = run_episode("toy_arm", "push_object", seed=3, perturbation="offset"); b = run_episode("toy_arm", "push_object", seed=3, perturbation="offset")
    assert a["metrics"] == b["metrics"]
    assert np.array_equal(a["_trace"].arrays()["qpos"], b["_trace"].arrays()["qpos"])


def test_gripper_direction_is_measured_not_assumed():
    """with open/close removed from the spec, the measured direction must match what the spec declared."""
    import copy, mujoco as mj
    from movement_law.spec import load_body, register_spec, unregister_spec
    from movement_law.spec.derive import Body
    from movement_law.skills.manip import Manip
    b = load_body("toy_arm"); raw = copy.deepcopy(b.raw); raw["name"] = "toy_arm_nogrip"
    for k in ("open", "close"): raw["end_effectors"]["gripper"].pop(k)
    raw["model"]["mjcf"] = b.mjcf
    nb = Body(raw, spec_file=b.spec_file); m = nb.fresh_model(); d = mj.MjData(m); mj.mj_forward(m, d)
    mp = Manip(nb, m, d)
    rows = {r.name: r.index for r in nb.actuators(m)}
    assert mp.open_cmd[rows["finger_l"]] == 0.012 and mp.close_cmd[rows["finger_l"]] == -0.028


def test_floating_legged_bodies_get_no_arm_skills():
    from movement_law import skills as S
    from movement_law.spec import load_body
    av = S.available(load_body("toy_quad"))
    assert not av["reach"][0] and "stable_base" in av["reach"][1]


def test_aerial_bandwidth_from_authority():
    import mujoco as mj
    from movement_law.spec import load_body
    from movement_law.construct.aerial import AerialController
    b = load_body("toy_quadrotor"); m = b.fresh_model(); d = mj.MjData(m); mj.mj_forward(m, d)
    c = AerialController(b, m, d, (0, 0, 1))
    assert c.bandwidth["authority_limited"] is False and c.bandwidth["pos_hz_xy"] > 0
