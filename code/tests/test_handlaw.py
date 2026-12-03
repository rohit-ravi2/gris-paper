"""Wrench closure on a known antipodal grasp, and the LEAP mobility basis."""

import numpy as np

from handlaw.wrench import solve_wrench


def _contact(p, n, mu, nv=1):
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return {"n": n, "t1": t1, "t2": t2, "r": np.asarray(p, dtype=float),
            "jac": np.zeros((3, nv)), "mu": mu}


def test_antipodal_holds_weight():
    # Fingers on the left and right, pushing inward. Weight is friction.
    r = 0.02
    mass = 0.1
    cts = [
        _contact([-r, 0.0, 0.0], [1.0, 0.0, 0.0], mu=0.8),
        _contact([r, 0.0, 0.0], [-1.0, 0.0, 0.0], mu=0.8),
    ]
    w = np.array([0.0, 0.0, mass * 9.81, 0.0, 0.0, 0.0])
    sol = solve_wrench(cts, w, np.array([1e6]))
    assert sol.success
    assert sol.force_slack < 1e-3
    assert sol.torque_slack < 1e-3
    assert sol.n_support == 2
    assert sol.margin > 0.2


def test_horizontal_normals_cannot_hold_without_friction():
    r = 0.02
    cts = [
        _contact([-r, 0.0, 0.0], [1.0, 0.0, 0.0], mu=0.0),
        _contact([r, 0.0, 0.0], [-1.0, 0.0, 0.0], mu=0.0),
    ]
    w = np.array([0.0, 0.0, 0.1 * 9.81, 0.0, 0.0, 0.0])
    sol = solve_wrench(cts, w, np.array([1e6]))
    # Cone has no tangential force, so the weight becomes slack.
    assert sol.force_slack > 0.5


def test_lockstep_holds_the_closer_digit():
    from handlaw.execute import lockstep_targets
    import numpy as np
    q_open = np.zeros(16)
    q_cmd = np.ones(16)
    q_meas = np.full(16, 0.25)
    # Middle is further (0.03). Thumb is closer (0.01) and must hold.
    gaps = {"mf": 0.03, "th": 0.01}
    q = lockstep_targets(q_open, q_cmd, q_meas, gaps, ["mf", "th"])
    assert np.allclose(q[4:8], 1.0)
    assert np.allclose(q[12:16], 0.25)
    # Index was not planned, so it stays open.
    assert np.allclose(q[0:4], 0.0)
    # A tie: both are at the max gap, so both chase.
    q2 = lockstep_targets(q_open, q_cmd, q_meas, {"mf": 0.02, "th": 0.02}, ["mf", "th"])
    assert np.allclose(q2[4:8], 1.0)
    assert np.allclose(q2[12:16], 1.0)
    # Penetration holds the digit even when it is the only one behind.
    q3 = lockstep_targets(q_open, q_cmd, q_meas, {"mf": 0.02, "th": -0.004}, ["mf", "th"])
    assert np.allclose(q3[12:16], 0.25)
    assert np.allclose(q3[4:8], 1.0)


def test_transport_closes_the_further_tip_without_dropping_the_closer_one():
    from handlaw.execute import DESCEND_SPEED, transport_velocity
    # Row 0 grows with z, row 1 grows with x. The second tip is further.
    J = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    u = transport_velocity(J, np.array([0.014, 0.024]))
    assert u[0] < 0.0
    assert abs(float(u[2])) < 1e-8
    assert float(np.linalg.norm(u)) <= 2.0 * DESCEND_SPEED + 1e-9
    # Gaps already matched: close both, in the plane of their gradients.
    u2 = transport_velocity(
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([0.005, 0.006]),
    )
    assert u2[0] < 0.0 and u2[1] < 0.0


def test_approach_walks_toward_the_certified_pose_when_gaps_match():
    from handlaw.execute import approach_step
    # Both tips get closer when the arm moves down.
    J = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    gaps = np.array([0.010, 0.0105])
    arm_des = np.array([0.0, 0.0, 0.10])
    arm_star = np.array([0.0, 0.0, 0.04])
    new, speed = approach_step(arm_des, arm_star, J, gaps, dt=0.001)
    assert new[2] < arm_des[2]
    assert abs(float(new[0])) < 1e-9
    assert speed > 0.0


def test_torque_command_keeps_the_planned_offset_after_the_joint_arrives():
    from handlaw.execute import _planned_preload, _torque_command
    q_open = np.zeros(16)
    q_touch = np.zeros(16)
    q_cmd = np.zeros(16)
    q_touch[4] = 1.0
    q_cmd[4] = 1.01
    q_meas = q_open.copy()
    q_meas[4] = 1.02
    pre = _planned_preload(q_touch, q_cmd, ["mf"])
    lo = np.full(16, -2.0)
    hi = np.full(16, 2.0)
    q = _torque_command(q_open, q_meas, pre, ["mf"], (lo, hi))
    assert abs(float(pre[4]) - 0.01) < 1e-12
    assert abs(float(q[4]) - 1.03) < 1e-12
    assert abs(float(q[12])) < 1e-12


def test_synergy_basis_is_orthonormal():
    from handlaw.synergy import derive
    syn = derive()
    U = syn["U"]
    eye = U.T @ U
    assert U.shape[0] == 16
    assert U.shape[1] == syn["k"]
    assert np.allclose(eye, np.eye(syn["k"]), atol=1e-8)
    # Positive coordinate is the closing direction on the flexion joints.
    from handlaw.constants import FINGER_JOINTS, FLEXION_JOINTS
    flex = [FINGER_JOINTS.index(n) for n in FLEXION_JOINTS]
    assert float(np.mean(U[flex, 0])) > 0.0
