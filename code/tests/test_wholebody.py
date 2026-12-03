"""Fast unit tests for engine.wholebody (kinematics only, no rollouts). Run: PYTHONPATH=src .venv/bin/python tests/test_wholebody.py
The G1H model is built once (throw.setup settles it at 4 ms, ~2 s); each solve takes about 1-3 s."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, mujoco
from engine import wholebody as WB

_C = {}
def _model():
    """The plant the rollouts use (wholebody._plant at 1 ms, settled at that dt). Until 2026-11-20 this was throw.setup("G1H") as
    settled at its 4 ms default; on the Mac (MuJoCo 3.2.7) that settle leans the pelvis 18 deg forward with the base 17 cm ahead, the
    balance constraints are infeasible from the start, every QP of a solve fails and the arm never reaches the target
    (test_self_collision failed for that reason, not for the controller)."""
    if "m" not in _C:
        S = WB._plant(0.001); m = S["m"]; d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; mujoco.mj_forward(m, d)
        _C.update(S=S, m=m, d=d, kin=WB.Kin(m, S["q_settled"]))
    return _C["m"], _C["d"], _C["kin"]


def test_start_posture_is_upright_and_qps_succeed():
    """Guard for the failure above: the settled start stands (pelvis tilt < 3 deg, base within 2 cm of the origin in x) and a plain
    reach solves without a single failed QP."""
    m, d, kin = _model(); up = d.xmat[1].reshape(3, 3)[:, 2]
    assert up[2] > np.cos(np.radians(3.0)) and abs(d.qpos[0]) < 0.02, (up, d.qpos[:3])
    r = WB.solve(m, d, [dict(side="right", pos=[0.30, -0.20, 0.90], normal=[0, 0, -1], finger=[1, 0, 0])], kin=kin, mode="upper")
    assert r["qp_fail"] == 0, r["qp_fail"]


def _arm_body_min_dist(m, d, kin, side):
    """Smallest signed distance between an arm/hand geom of `side` and any trunk/leg/other-arm geom (kinematic check)."""
    d2 = mujoco.MjData(m); d2.qpos[:] = d.qpos; mujoco.mj_forward(m, d2); ft = np.zeros(6); best = 1.0
    for (ga, gb, req) in kin.pairs:
        if ga in kin.arm_geoms[side] or gb in kin.arm_geoms[side]:
            best = min(best, float(mujoco.mj_geomDistance(m, d2, ga, gb, 0.2, ft)))
    return best


def test_qp_solver_known_solution():
    H = np.diag([2.0, 2.0]); g = np.array([-2.0, -5.0])            # min (x-1)^2 + (y-2.5)^2
    x, ok = WB.qp_solve(H, g, None, None, np.array([[-1.0, -1.0]]), np.array([-2.0]), np.array([-5.0, -5.0]), np.array([5.0, 5.0]))
    assert ok and np.allclose(x, [0.25, 1.75], atol=1e-6), x           # projection onto x + y <= 2
    x, ok = WB.qp_solve(H, g, np.array([[1.0, -1.0]]), np.array([0.0]), None, None, np.array([-5.0, -5.0]), np.array([1.0, 5.0]))
    assert ok and np.allclose(x, [1.0, 1.0], atol=1e-6), x             # x = y and the bound x <= 1


def test_hand_frame_maps_palm_normal_and_fingers():
    for s in WB.SIDES:
        R = WB.hand_R(s, [0, 0, -1], [1, 0, 0])
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12
        assert np.allclose(R @ WB.PALM_N[s], [0, 0, -1]) and np.allclose(R @ [1, 0, 0], [1, 0, 0])


def test_ik_converges_on_synthetic_reachable_targets():
    """Targets made by forward kinematics of perturbed arm postures on the standing body are reached to < 1 mm / 0.5 deg."""
    m, d, kin = _model(); rng = np.random.default_rng(7)
    for k in range(3):
        side = WB.SIDES[k % 2]; dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
        for qa, dof in zip(kin.arm_q[side], kin.arm_dof[side]):
            dk.qpos[qa] = np.clip(dk.qpos[qa] + rng.uniform(-0.5, 0.5), kin.lo[dof] + 0.1, kin.hi[dof] - 0.1)
        dk.qpos[kin.arm_q[side][0]] = np.clip(dk.qpos[kin.arm_q[side][0]] - 0.6, kin.lo[kin.arm_dof[side][0]] + 0.1, 0.0)   # lift the arm forward, off the hip
        mujoco.mj_forward(m, dk)
        p, R = WB.hand_pose(kin, dk, side, WB.PALM_C[side])
        sol = WB.solve(m, d, [dict(side=side, pos=p, R=R)], kin=kin)
        assert sol["residual_pos"][0] < 1e-3 and sol["residual_rot"][0] < np.radians(0.5), (k, sol["residual_pos"], sol["residual_rot"], sol["binding"])


def test_reports_infeasible_target_with_binding_constraints():
    m, d, kin = _model()
    sol = WB.solve(m, d, [dict(side="right", pos=[1.3, -0.2, 0.9], normal=[0, 0, -1], finger=[1, 0, 0])], kin=kin)
    assert not sol["feasible"] and sol["residual_pos"][0] > 0.3, sol["residual_pos"]
    assert len(sol["binding"]) > 0 and "balance" in sol["binding"], sol["binding"]


def test_self_collision_term_keeps_arm_off_the_body():
    """A cross-body target near the belly: without the clearance term the arm passes through the trunk (negative distance);
    with it every arm-body pair keeps its clearance (kinematic check on the solved posture)."""
    m, d, kin = _model(); tg = [dict(side="right", pos=[0.12, 0.10, 0.78], normal=[0, 1, 0], finger=[1, 0, 0])]
    off = WB.solve(m, d, tg, kin=kin, mode="upper", opts=dict(collision=False))
    on = WB.solve(m, d, tg, kin=kin, mode="upper")
    d_off = mujoco.MjData(m); d_off.qpos[:] = off["q"]; d_on = mujoco.MjData(m); d_on.qpos[:] = on["q"]
    dist_off = _arm_body_min_dist(m, d_off, kin, "right"); dist_on = _arm_body_min_dist(m, d_on, kin, "right")
    assert dist_off < 0.0, f"the no-clearance solution should penetrate the body ({dist_off})"
    assert dist_on > 0.0, f"clearance term violated ({dist_on})"
    assert on["min_self_clear_excess"] > -0.001, on["min_self_clear_excess"]


def test_deterministic():
    m, d, kin = _model(); tg = [dict(side="left", pos=[0.30, 0.25, 0.10], normal=[0, 0, -1], finger=[1, 0, 0])]
    a = WB.solve(m, d, tg, kin=kin); b = WB.solve(m, d, tg, kin=kin)
    assert np.array_equal(a["q"], b["q"]) and a["binding"] == b["binding"] and a["feasible"] == b["feasible"]


def test_target_distribution_is_seeded_and_disjoint():
    a = WB.draw_targets(WB.DEV_SEED, 2); b = WB.draw_targets(WB.DEV_SEED, 2); c = WB.draw_targets(WB.SEALED_SEED, 2)
    assert [t["hands"] for t in a] == [t["hands"] for t in b]
    pa = {tuple(np.round(h["pos"], 6)) for t in a for h in t["hands"]}; pc = {tuple(np.round(h["pos"], 6)) for t in c for h in t["hands"]}
    assert not (pa & pc)
    assert {t["cls"] for t in a} == {"table", "low", "floor", "far", "bimanual"}


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try: fn(); print("PASS", name, flush=True)
        except Exception as ex: fails += 1; print("FAIL", name, type(ex).__name__, ex, flush=True)
    print("failures:", fails); sys.exit(1 if fails else 0)
