"""J1 WBC-QP unit tests: unilateral normals, friction cone, vendor torque, fresh Jacobians, base dynamics."""
import numpy as np
import mujoco
import pytest

from wbc.run import make
from wbc.model import backemf_all


@pytest.fixture(scope="module")
def g1():
    S, facts, R, ctl = make("G1")  # native dt: fast
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]
    d.qvel[:] = S["v_settled"]
    log = []
    for s in range(150):
        d.xfrc_applied[:] = 0
        if 40 <= s < 70:
            d.xfrc_applied[facts["torso"], :3] = [60.0, 0, 0]  # a push, so the cone and torques are exercised
        q_before = d.qpos.copy()
        ctl.tick(d)
        L = dict(ctl.last)
        J_fresh = []
        dd = mujoco.MjData(m)
        dd.qpos[:] = q_before
        dd.qvel[:] = d.qvel
        mujoco.mj_forward(m, dd)
        for (b, pl) in ctl.points:
            jp = np.zeros((3, m.nv))
            mujoco.mj_jac(m, dd, jp, None, dd.xpos[b] + dd.xmat[b].reshape(3, 3) @ pl, b)
            J_fresh.append(jp)
        L["J_fresh"] = np.vstack(J_fresh)
        log.append(L)
        backemf_all(m, d, R)
        mujoco.mj_step(m, d)
    return S, R, ctl, log


def test_no_qp_failure(g1):
    assert g1[2].stats["fail"] == 0


def test_no_negative_normals(g1):
    _, _, ctl, log = g1
    assert min(L["min_fz"] for L in log) >= -1e-6


def test_friction_cone_residual_nonpositive(g1):
    _, _, ctl, log = g1
    # true cone ‖f_t‖ ≤ μ f_z; the QP enforces an inscribed pyramid with a 20% margin
    assert max(L["cone_res"] for L in log) <= 1e-6


def test_torque_within_vendor_rating(g1):
    _, R, ctl, log = g1
    assert max(np.max(np.abs(L["tau"]) / R["tau"]) for L in log) <= 1.0 + 1e-9


def test_floating_base_dynamics_satisfied(g1):
    _, _, ctl, log = g1
    # after the exact cone projection of f the floating-base rows hold to ~1e-3 N (body weight ~330 N)
    assert max(L["base_res"] for L in log) < 1e-2


def test_jacobians_are_fresh(g1):
    """The QP's contact Jacobians equal those of the state the torque is applied to (not the pre-step state)."""
    _, _, ctl, log = g1
    for L in log[1:]:
        assert np.allclose(L["Jc"], L["J_fresh"], atol=1e-12)


def test_ratings_cover_every_actuator(g1):
    S, R, _, _ = g1
    assert len(R["aid"]) == S["m"].nu and np.all(R["tau"] > 0) and np.all(R["om"] > 0)
