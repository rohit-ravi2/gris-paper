"""WBC / balance_law on spec bodies (2026-11-23, framework-dev): a v1 spec body with no legacy ratings file resolves through
bodyspec.get (v0 index first, then the v1 projection), gets model-derived ratings, and the WBC builds and holds a short quiet stand.
Legacy bodies (G1 etc.) never reach these paths; tests/g1_identity_regression.py guards them."""
import io, contextlib, math
import pytest
import mujoco
import bodyspec
import robot_bound as R


def test_v0_index_wins_for_legacy():
    b = bodyspec.get("G1")
    assert not hasattr(b, "_ext") and b.registry_entry()["spec"] is not None


def test_v1_body_resolves_and_derives_ratings():
    b = bodyspec.get("anybotics_anymal_c")
    assert b._ext.id == "anybotics_anymal_c" and b.registry_entry()["spec"] is None
    m = mujoco.MjModel.from_xml_path(b.registry_entry()["mjcf"])
    rat = R.derived_ratings(m, b)
    assert rat["derived"] and len(rat["joints"]) == 12
    for j in rat["joints"].values():
        assert j["tau_max_peak"]["value"] > 0 and j["tau_max_peak"]["src"] in ("model", "spec")
        assert j["omega_max"]["src"] in ("spec", "none") and (j["omega_max"]["src"] == "spec") == math.isfinite(j["omega_max"]["value"])


def test_gear_applied_to_joint_torque():
    b = bodyspec.get("agility_cassie")
    m = mujoco.MjModel.from_xml_path(b.registry_entry()["mjcf"])
    rat = R.derived_ratings(m, b)["joints"]
    a = [i for i in range(m.nu) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[i][0])) == "left-hip-roll"][0]
    assert rat["left-hip-roll"]["tau_max_peak"]["value"] == pytest.approx(abs(m.actuator_ctrlrange[a][1] * m.actuator_gainprm[a][0] * m.actuator_gear[a][0]))


def test_spec_body_axes_are_physical():
    b = bodyspec.get("anybotics_anymal_c")
    rb = R.RobotBody(b.registry_entry()["mjcf"], None, capacity="peak", body=b)
    assert sum(len(v) for v in rb.groups.values()) == 8          # HFE + KFE on four legs are sagittal in the base frame


@pytest.mark.parametrize("robot", ["unitree_go2", "anybotics_anymal_c"])
def test_wbc_quiet_stand(robot):
    import wbc.run as W
    with contextlib.redirect_stdout(io.StringIO()):
        r = W.rollout(robot, T=2.0, push=None)
    assert r["ok"], r["reason"]
