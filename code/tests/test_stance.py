"""Fast unit tests for engine.stance (S1c). Run: PYTHONPATH=src .venv/bin/python tests/test_stance.py
Kinematic checks on the planning plant (built once): stance IK, step keyframes, the candidate grid, the selection rule (with a
stubbed reach solve, so no 15 s solves), static load sharing, the sealed draw. About 1 min in total (most of it the plant build)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, mujoco
from engine import stance as ST, wholebody as WB, wholebody_balance as WBB


def _P():
    P = ST._planner_model(); d = mujoco.MjData(P["m"]); d.qpos[:] = P["q0"]; mujoco.mj_forward(P["m"], d); return P, d


def test_identity_stance_reproduces_settled_posture():
    """Re-posing the settled stance with unchanged foot poses returns the settled posture (no hidden bias in the stance IK)."""
    P, d = _P(); ft = {f: P["feet"].site_pose(d, f) for f in ST.FEET}
    q, r = ST.new_stance_posture(P["m"], P["kin"], P["feet"], P["q0"], ft)
    assert r["worst"] < 1e-5 and np.max(np.abs(q - P["q0"])) < 1e-4, (r, np.max(np.abs(q - P["q0"])))


def test_placement_geometry():
    P, d = _P(); frame = ST.stance_frame(P["feet"], d)
    p0, R0 = P["feet"].site_pose(d, "right"); p, R = ST.placement(P["feet"], d, "right", 0.10, 0.04, 0.3, frame)
    assert abs((p - p0)[0] - 0.10) < 1e-4 and abs((p - p0)[1] + 0.04) < 1e-4          # right foot: outward = -y
    assert abs(ST.yaw_of(R) - ST.yaw_of(R0) + 0.3) < 1e-4                               # toe-out of the right foot = negative yaw
    p, R = ST.placement(P["feet"], d, "left", 0.0, 0.04, 0.3, frame)
    assert (p - P["feet"].site_pose(d, "left")[0])[1] > 0.039 and ST.yaw_of(R) > 0.29


def test_step_keyframes_single_support_statics():
    """A feasible toe-out step: every keyframe keeps the stance foot fixed, the CoM over the stance sole with the declared margin,
    the arms clear of the body, and the swing foot on its reference (airborne tolerance)."""
    P, d = _P(); m, kin, feet = P["m"], P["kin"], P["feet"]; frame = ST.stance_frame(feet, d)
    tgt = ST.placement(feet, d, "right", 0.0, 0.0, 0.6, frame)
    frames, rep = ST.step_keyframes(m, kin, feet, P["q0"], "right", tgt)
    assert rep["ik_worst"] < ST.IK_TOL and rep["ss_cop_min"] >= ST.SS_COP_MIN and rep["arm_clear_min"] >= ST.ARM_CLEAR, rep
    ps0 = feet.site_pose(d, "left")[0]
    for fr in frames:
        dd = mujoco.MjData(m); dd.qpos[:] = fr["q"]; mujoco.mj_forward(m, dd)
        assert np.linalg.norm(dd.site_xpos[feet.site["left"]] - ps0) < 1e-3
    assert [fr["phase"] for fr in frames][:2] == ["start", "shift"] and frames[-1]["phase"] == "lower"
    last = frames[-1]["swing_ref"]; assert abs(last[0][2] - (tgt[0][2] - ST.TOUCH_DEPTH)) < 1e-9


def test_lateral_quasi_static_step_is_refused():
    """The kinematic finding behind the toe-out grid: a pure 8 cm outward step with the sole parallel cannot be planned
    quasi-statically (swing-leg lateral tilt beyond the ankle-roll range)."""
    P, d = _P(); m, kin, feet = P["m"], P["kin"], P["feet"]; frame = ST.stance_frame(feet, d)
    tgt = ST.placement(feet, d, "right", 0.0, 0.08, 0.0, frame)
    _, rep = ST.step_keyframes(m, kin, feet, P["q0"], "right", tgt)
    tm, bind = ST.transition_margin([rep], 1)
    assert tm < 0 and "ik" in bind, (tm, bind)


def test_static_load_share():
    """Single support: all the weight on the stance foot; the torques of a share-0.5 split equal the minimum-norm split's at the
    symmetric settled stance."""
    P, d = _P(); m, kin, feet = P["m"], P["kin"], P["feet"]
    tau1, _ = ST.static_torques_shared(m, kin, feet, P["q0"], 1.0)
    dd = mujoco.MjData(m); dd.qpos[:] = P["q0"]; mujoco.mj_forward(m, dd)
    tau_mn, _ = WB.static_torques(kin, dd, [])
    tau5, _ = ST.static_torques_shared(m, kin, feet, P["q0"], 0.5)
    assert np.max(np.abs(tau5 - tau_mn)) < 0.5, np.max(np.abs(tau5 - tau_mn))
    r_knee = kin.jdof("right_knee_joint"); l_knee = kin.jdof("left_knee_joint")
    assert abs(tau1[r_knee]) < 3.0 and abs(tau1[l_knee]) > 15.0               # the unloaded leg holds only its shank and foot
    s = ST.share_from_com(feet, dd, feet.centre(dd, "left")); assert abs(s - 1.0) < 1e-9


def test_candidate_grid_is_generic_and_ordered():
    P, d = _P(); feet = P["feet"]
    right = [dict(side="right", pos=[0.2, -0.3, 0.1], R=np.eye(3).tolist())]
    pair = [dict(side="right", pos=[0.2, -0.3, 0.1], R=np.eye(3).tolist()), dict(side="left", pos=[0.2, 0.3, 0.1], R=np.eye(3).tolist())]
    c1 = ST.candidates(feet, d, right); c2 = ST.candidates(feet, d, pair)
    assert c1[0] == [] and c2[0] == []
    assert {s[0] for c in c1 for s in c if c and len(c) == 1 and s[2] > 0} == {"right"}      # outward steps only by the near foot
    assert any(len(c) == 2 for c in c2) and not any(len(c) == 2 for c in c1)
    cost = [(len(c), sum(np.hypot(a, b) + 0.1*t for _, a, b, t in c)) for c in c1]
    assert cost == sorted(cost)


def test_selection_rule_with_stub_solver():
    """plan_stance: first candidate (transition-cost order) feasible with score >= M_REQ; none feasible -> refused."""
    calls = []
    orig = ST.eval_candidate
    def fake(m, kin, feet, q0, cand, targets, frame, reach=True):
        calls.append(cand); ok = len(cand) == 1 and cand[0][3] == 0.6
        return dict(cand=cand, n_steps=len(cand), transition_margin=0.7, transition_binding=[], feasible=ok, reach_feasible=ok,
                    reach_margin=0.0, reach_margin_key="roll", res_pos_mm=0.1 if ok else 50.0, res_rot_deg=0.0, binding=[], score=0.0 if ok else -1.0,
                    eval_s=0.0, attempt=1, steps=[], q_stance=None, transition_reports=[], cons_ok=True, torque_ok=True)
    try:
        ST.eval_candidate = fake
        tg = [dict(side="right", pos=[0.2, -0.3, 0.1], R=np.eye(3).tolist())]
        p = ST.plan_stance(None, tg)
        assert p["choice"]["cand"][0][3] == 0.6 and p["rule"].startswith("first")
        n_before = sum(1 for c in calls if not (len(c) == 1 and c[0][3] == 0.6))
        assert len(calls) == n_before + 1                               # stopped at the first feasible one
        ST.eval_candidate = lambda *a, **k: dict(fake(*a, **k), feasible=False, res_pos_mm=50.0)
        p = ST.plan_stance(None, tg); assert p["choice"] is None and "refused" in p["rule"]
        # nothing feasible, but candidates S1's refusal rule would execute (residual < 2 cm, constraints met): the smallest residual
        def near(m, kin, feet, q0, cand, targets, frame, reach=True):
            ev = dict(fake(m, kin, feet, q0, cand, targets, frame), feasible=False)
            ev["res_pos_mm"] = {0.3: 3.9, 0.6: 8.0}.get(cand[0][3], 30.0) if cand else 29.0
            return ev
        ST.eval_candidate = near
        p = ST.plan_stance(None, tg); assert p["choice"]["cand"][0][3] == 0.3 and "refusal rule executes" in p["rule"], p["rule"]
    finally:
        ST.eval_candidate = orig


def test_sealed_draw_is_new_and_sized():
    assert ST.SEALED_SEED not in (101, 202, 303)
    tg = ST.sealed_targets(); cls = [ST.subclass(t) for t in tg]
    assert cls.count("floor") >= 20 and cls.count("floor_pair") >= 10 and cls.count("table") + cls.count("low") >= 10
    dv = ST.dev_targets(); assert [t["id"] for t in dv if ST.subclass(t) == "floor"] == [f"s101_floor_{i}" for i in range(6)]


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try: fn(); print("PASS", name, flush=True)
        except Exception as ex: fails += 1; print("FAIL", name, type(ex).__name__, ex, flush=True)
    print("failures:", fails); sys.exit(1 if fails else 0)
