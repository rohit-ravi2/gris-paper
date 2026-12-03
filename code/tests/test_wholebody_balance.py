"""Fast unit tests for engine.wholebody_balance (S1b). Run: PYTHONPATH=src .venv/bin/python tests/test_wholebody_balance.py
Kinematic checks on the G1H plant (built once), one short dynamic crouch hold (~10 s), determinism. About 1 min in total."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, mujoco
from engine import wholebody as WB, wholebody_balance as W2

_C = {}
def _plant():
    if "S" not in _C:
        S = WB._plant(0.001); m = S["m"]; d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; mujoco.mj_forward(m, d)
        kin = WB.Kin(m, S["q_settled"])
        fing = [a for a in range(m.nu) if "hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) or "")]
        arm = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for s in WB.SIDES for n in WB.ARM[s]}
        body = [a for a in range(m.nu) if a not in fing and a not in arm]
        mass = float(sum(m.body_mass[b] for b in kin.robot_bodies))
        _C.update(S=S, m=m, d=d, kin=kin, body=body, mass=mass)
    return _C


def _crouch():
    """A crouched posture from the solver (right palm down at z 0.30: pelvis lowered, knees bent)."""
    C = _plant()
    if "q_crouch" not in C:
        tg = [dict(side="right", pos=[0.25, -0.30, 0.30], normal=[0, 0, -1], finger=[1, 0, 0])]
        sol = W2.solve(C["m"], C["d"], tg, kin=C["kin"], env=W2.V1_ENVELOPE)
        assert sol["feasible"], sol["binding"]
        C["q_crouch"] = sol["q"].copy(); C["crouch_target"] = tg
    return C["q_crouch"]


def test_envelope_context_restores_constants():
    old = (WB.COM_MARGIN, WB.COM_Y_MAX, WB.TRUNK_ROLL_MAX)
    with W2.envelope(W2.V2_ENVELOPE):
        assert (WB.COM_MARGIN, WB.COM_Y_MAX, WB.TRUNK_ROLL_MAX) == (0.03, 0.08, 0.45)
    assert (WB.COM_MARGIN, WB.COM_Y_MAX, WB.TRUNK_ROLL_MAX) == old


def test_correction_realises_com_shift_with_feet_fixed_in_a_crouch():
    """Kinematic: at a crouched posture the balance QP's solution (base + legs + waist), applied to the posture, moves the CoM
    by the requested 1 cm (within 15 %, second order) while both feet move < 0.3 mm. Sagittal shifts keep the torso tilt (< 10
    mrad); a lateral shift in a crouch also rolls the torso (lateral hip strategy: the tilt row is soft against the CoM row; measured
    0.073 rad per cm here), bounded at 0.1 rad per cm."""
    C = _plant(); m, kin = C["m"], C["kin"]; q = _crouch(); wb = W2.WholeBodyBalance(m, kin, C["body"], C["mass"])
    d0 = mujoco.MjData(m); d0.qpos[:] = q; mujoco.mj_forward(m, d0)
    for dc in ([0.01, 0.0], [0.0, 0.01], [-0.01, 0.0]):
        wb.correction(q, np.array(dc), np.zeros(2), np.zeros(len(C["body"])))
        d1 = mujoco.MjData(m); d1.qpos[:] = q; mujoco.mj_integratePos(m, d1.qpos, wb.last["x_full"], 1.0); mujoco.mj_forward(m, d1)
        shift = (d1.subtree_com[kin.pelvis] - d0.subtree_com[kin.pelvis])[:2]
        assert np.linalg.norm(shift - dc) < 0.15*0.01, (dc, shift)
        for s in kin.foot_sites: assert np.linalg.norm(d1.site_xpos[s] - d0.site_xpos[s]) < 3e-4, (dc, d1.site_xpos[s] - d0.site_xpos[s])
        dtilt = WB._tilt(d1, kin.torso) - WB._tilt(d0, kin.torso)
        assert abs(dtilt[0]) < 1e-2 and abs(dtilt[1]) < (0.1 if dc[1] else 1e-2), (dc, dtilt)


def test_balance_holds_a_static_crouch_dynamic():
    """Dynamic: the v2 controller takes the robot from the stance into the crouch and holds it (shortened settle/hold):
    no fall, feet still, CoP within 1 cm of the planned static CoP over the hold, hand on target."""
    C = _plant(); _crouch(); old = (WB.T_SETTLE, WB.T_HOLD); WB.T_SETTLE, WB.T_HOLD = 0.5, 0.5
    try:
        r = W2.run_target(dict(id="crouch", cls="test", hands=C["crouch_target"]), 0.001, env=W2.V1_ENVELOPE)
    finally:
        WB.T_SETTLE, WB.T_HOLD = old
    assert r["ok"] and r["g_fall"] and r["g_foot"] and r["foot_travel_mm"] < 10.0, r
    assert max(r["cop_dev_hold_mm"]) < 10.0, r["cop_dev_hold_mm"]
    assert r["hold_pos_mm"] < 5.0 and r["pelvis_z_plan"] < 0.70, (r["hold_pos_mm"], r["pelvis_z_plan"])


def test_cop_reference_includes_hand_force_correctly_signed():
    """A hand pushing the world forward (+x) at height h makes the world push the robot back: the static CoP moves BACKWARD by
    F h / (M g - f_z) (wholebody.cop_and_jac, the convention the v2 reference uses), and the feed-forward torques change."""
    C = _plant(); m, d, kin, mass = C["m"], C["d"], C["kin"], C["mass"]
    p, _ = WB.hand_pose(kin, d, "right", WB.PALM_C["right"]); F = np.array([20.0, 0.0, 0.0])
    c0, _, com = WB.cop_and_jac(kin, d, [], mass); c1, _, _ = WB.cop_and_jac(kin, d, [("right", p, F)], mass)
    expect = -F[0]*p[2]/(mass*WB.G)
    assert c1[0] - c0[0] < 0 and abs((c1[0] - c0[0]) - expect) < 1e-6, (c1 - c0, expect)
    wb = W2.WholeBodyBalance(m, kin, C["body"], mass)
    ff0, _ = wb.feedforward(d.qpos, []); ff1, _ = wb.feedforward(d.qpos, [("right", p, F)])
    assert np.max(np.abs(ff1 - ff0)) > 1e-6


def test_wrench_plan_leans_into_the_force():
    """Two-phase plan for 20 N per palm on a wall at 0.40 m: the loading phase moves the CoM FORWARD (toward the wall); at the
    loaded posture the static CoP WITH the force is inside the foot polygon by the envelope margin, and the same posture WITHOUT
    the force has its CoP ahead by exactly sum F h / (M g) (the solver leans only as far as the margin needs, not the full shift)."""
    C = _plant(); m, d, kin, mass = C["m"], C["d"], C["kin"], C["mass"]
    hands = WB.wall_targets(force=20.0); sol = W2.solve(m, d, hands, kin=kin)
    assert [(s["f0"], s["f1"]) for s in sol["segments"]] == [(0.0, 0.0), (0.0, 1.0)]
    dA = mujoco.MjData(m); dA.qpos[:] = sol["segments"][0]["path"][-1]; mujoco.mj_forward(m, dA)
    dB = mujoco.MjData(m); dB.qpos[:] = sol["segments"][1]["path"][-1]; mujoco.mj_forward(m, dB)
    assert dB.subtree_com[kin.pelvis][0] - dA.subtree_com[kin.pelvis][0] > 0.01
    wr = [(h["side"], WB.hand_pose(kin, dB, h["side"], WB.PALM_C[h["side"]])[0], np.array(h["wrench"])) for h in hands]
    c_f, _, _ = WB.cop_and_jac(kin, dB, wr, mass); c_0, _, _ = WB.cop_and_jac(kin, dB, [], mass)
    A, b, _ = WB.support_polygon(kin, dB); assert np.min(b - A @ c_f) >= W2.V2_ENVELOPE["COM_MARGIN"] - 0.003, np.min(b - A @ c_f)
    expect = sum(f[0]*p[2] for _, p, f in wr)/(mass*WB.G)
    assert abs((c_0[0] - c_f[0]) - expect) < 1e-6, (c_0[0] - c_f[0], expect)


def test_deterministic():
    C = _plant(); m, kin = C["m"], C["kin"]; q = _crouch()
    a = W2.WholeBodyBalance(m, kin, C["body"], C["mass"]).correction(q, np.array([0.004, -0.003]), np.array([0.01, 0.0]), np.zeros(len(C["body"])))
    b = W2.WholeBodyBalance(m, kin, C["body"], C["mass"]).correction(q, np.array([0.004, -0.003]), np.array([0.01, 0.0]), np.zeros(len(C["body"])))
    assert np.array_equal(a, b)
    s1 = W2.solve(m, C["d"], C["crouch_target"], kin=kin); s2 = W2.solve(m, C["d"], C["crouch_target"], kin=kin)
    assert np.array_equal(s1["q"], s2["q"]) and s1["binding"] == s2["binding"]


def test_sealed_draw_is_new_and_weighted():
    tg = WB.draw_targets(W2.SEALED_SEED, W2.N_SEALED); cls = [W2.subclass(t) for t in tg]
    assert W2.SEALED_SEED not in (WB.DEV_SEED, WB.SEALED_SEED)
    assert cls.count("floor") >= 15 and cls.count("floor_pair") >= 10
    assert {"table", "low", "far", "carry"} <= set(cls)


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try: fn(); print("PASS", name, flush=True)
        except Exception as ex: fails += 1; print("FAIL", name, type(ex).__name__, ex, flush=True)
    print("failures:", fails); sys.exit(1 if fails else 0)
