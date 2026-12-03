"""Fast unit tests for S1e (engine.kneel_reach). Run: PYTHONPATH=src .venv/bin/python tests/test_kneel_reach.py"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, mujoco
from engine import wholebody as WB, stance as ST, reach_motion as RM, kneel_reach as K

_P = {}
def planner():
    if not _P:
        P = ST._planner_model(); m = P["m"]; kin = P["kin"]; _P.update(P, C=K.Contacts(m, kin))
    return _P


def test_static_cop_is_com():
    P = planner(); m, kin, q0 = P["m"], P["kin"], P["q0"]; d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d)
    f, tau = K.contact_wrench(m, mujoco.MjData(m), q0, np.zeros(m.nv), np.zeros(m.nv), kin)
    assert abs(f[2] - float(m.body_subtreemass[kin.pelvis])*abs(m.opt.gravity[2])) < 1e-6
    assert np.allclose(K.cop_of_wrench(f, tau), d.subtree_com[kin.pelvis][:2], atol=1e-9)


def _seg():
    P = planner(); q0 = np.array(P["q0"]); q1 = q0.copy()
    q1[P["kin"].jq("right_shoulder_pitch_joint")] -= 1.0; q1[P["kin"].jq("waist_pitch_joint")] += 0.3
    return dict(path=[q0, 0.5*(q0 + q1), q1], s=[0.0, 0.4, 1.0])


def test_dynamic_cop_scales_as_inverse_T_squared():
    """dyn_margin_at (the closed form) equals a direct inverse-dynamics evaluation of the timed reference."""
    P = planner(); m, kin = P["m"], P["kin"]; seg = _seg(); d = mujoco.MjData(m); d.qpos[:] = seg["path"][0]; mujoco.mj_forward(m, d)
    A, b, _ = WB.support_polygon(kin, d)
    T0, smin, (taus, W) = K.dyn_duration(m, kin, seg, (A, b), n=200)
    for T in (0.8, 2.0):
        tl = K.Timeline([seg], [T]); dd = mujoco.MjData(m); worst = np.inf
        for tau in taus[1:-1]:
            q, v, a = K.q_derivs(m, tl.at, tau*T, h=1e-4*T); f, t_ = K.contact_wrench(m, dd, q, v, a, kin); c = K.cop_of_wrench(f, t_)
            worst = min(worst, float(np.min(b - A @ c)))
        assert abs(worst - K.dyn_margin_at(W[1:-1], (A, b), T)) < 2e-4, (T, worst)


def test_time_segment_meets_the_rule_and_keeps_the_path():
    P = planner(); m, kin = P["m"], P["kin"]; seg = _seg(); d = mujoco.MjData(m); d.qpos[:] = seg["path"][0]; mujoco.mj_forward(m, d)
    poly = WB.support_polygon(kin, d)[:2]
    tm = K.time_segment(m, kin, seg, poly)
    assert tm["T"] is not None and tm["T"] >= tm["T_speed"] - 1e-9 and tm["T"] <= tm["T_uniform"] + 1e-9
    assert tm["dyn_margin"] >= K.DYN_MARGIN - 1e-6
    if tm["sigma"] is not None:   # monotone, ends fixed: the same geometric path
        u = np.linspace(0, 1, 201); s = tm["sigma"](u); assert abs(s[0]) < 1e-9 and abs(s[-1] - 1) < 1e-9 and np.all(np.diff(s) >= -1e-12)
    mw = K.mirror_warp(lambda u: u**2); assert abs(mw(0.3) - (1 - 0.7**2)) < 1e-12


def test_segref_matches_s1_reference_under_s1_timing():
    """With S1's own timing the executor's reference is S1b's (reach_motion.seg_reference)."""
    P = planner(); m, kin, C = P["m"], P["kin"], P["C"]; seg = _seg(); sol = dict(segments=[seg])
    q_of_t, t_end = RM.seg_reference(m, kin, sol); T = WB.plan_times(m, kin, dict(path=np.array(seg["path"])))
    ref = K.SegRef(m, C, K.STAND, [seg], [T], t0=WB.T_PRE)
    for t in (0.2, 0.9, 2.1, t_end - 0.1, t_end + 1):
        assert np.allclose(ref(t)[0], q_of_t(t), atol=1e-12)


def test_contacts_and_polygon():
    P = planner(); m, kin, C, q0 = P["m"], P["kin"], P["C"], P["q0"]; d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d)
    A1, b1, _ = C.polygon(d, K.STAND); A2, b2, _ = WB.support_polygon(kin, d)
    c = d.subtree_com[kin.pelvis][:2]; assert abs(float(np.min(b1 - A1 @ c)) - float(np.min(b2 - A2 @ c))) < 1e-9
    w, loc = C.knee_lowest(d, "right"); assert loc[2] >= -K.KNEE_ZONE - 1e-12
    assert np.allclose(K.anchor_xy(C, d, K.STAND), 0.5*(d.site_xpos[kin.foot_sites[0]][:2] + d.site_xpos[kin.foot_sites[1]][:2]))
    forces, tau, util, ok = K.contact_forces(m, kin, C, d, K.STAND)
    assert ok and abs(sum(f[3][2] for f in forces) - float(m.body_subtreemass[kin.pelvis])*abs(m.opt.gravity[2])) < 1e-3


_K = {}
def kneel():
    if not _K:
        P = planner(); m, kin, C, feet, q0 = P["m"], P["kin"], P["C"], P["feet"], P["q0"]
        d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d); frame = ST.stance_frame(feet, d)
        ev = ST.eval_candidate(m, kin, feet, q0, [("left", 0.30, 0.0, 0.0)], [dict(side="right", pos=[0.2, -0.3, 0.1], R=np.eye(3).tolist())], frame, reach=False)
        q_s = np.array(ev["q_stance"]); _K.update(q_s=q_s, k1=K.kneel_plan(m, kin, C, q_s, "right", "left", 1), k2=K.kneel_plan(m, kin, C, q_s, "right", "left", 2))
    return _K


def test_one_knee_kneel_plans_and_two_knee_does_not():
    k = kneel(); k1, k2 = k["k1"], k["k2"]
    assert k1["ok"] and k1["kneel_com_margin_mm"] >= 1000*WB.COM_MARGIN and abs(k1["report"][0]["z_touch"]) <= 1e-3
    assert not k2["ok"] and ("cop" in k2["binding"] or "forces" in k2["binding"])
    spec = k1["spec_kneel"]; kn = [it for it in spec if it[0] == "knee"][0]
    assert kn[2][2] >= -K.KNEE_ZONE            # the planned contact is on the knee zone of the shank


def test_rise_retraces_and_ends_flat():
    P = planner(); m, kin, C = P["m"], P["kin"], P["C"]; k = kneel(); k1 = k["k1"]
    rg = K.rise_groups(m, kin, C, k1["q_kneel"], k1["spec_kneel"], k1["groups"], ST.arms_abducted(kin, k["q_s"]), "right", "left", 1)
    mg, bind, rep = K.frames_check(m, kin, C, rg); assert mg >= 0, (bind, rep)
    d = mujoco.MjData(m); d.qpos[:] = rg[-1][1][-1]; mujoco.mj_forward(m, d); ds = mujoco.MjData(m); ds.qpos[:] = k["q_s"]; mujoco.mj_forward(m, ds)
    sid = C.feet.site["right"]
    assert np.linalg.norm(d.site_xpos[sid] - ds.site_xpos[sid]) < 1e-3 and WB.rot_angle(d.site_xmat[sid].reshape(3, 3), ds.site_xmat[sid].reshape(3, 3)) < 2e-3


def test_patched_solver_holds_a_trivial_target_on_a_kneel():
    """Regression: S1's floor clearance (30 mm) is violated by the kneeling thigh in the kneel itself; without capping the requirement
    at half the kneel-posture distance the patched solver diverged (0.4-1.1 m) on a target it already met."""
    P = planner(); m, kin0, C = P["m"], P["kin"], P["C"]; k1 = kneel()["k1"]; dk = mujoco.MjData(m); dk.qpos[:] = k1["q_kneel"]; mujoco.mj_forward(m, dk)
    with K.support_ctx(C, k1["spec_kneel"], dk):
        kin = RM.reach_kin(m, k1["q_kneel"], RM.R_HOLD); p, R = WB.hand_pose(kin, dk, "right", WB.PALM_C["right"])
        sol = WB.solve(m, dk, [dict(side="right", pos=p.tolist(), R=R.tolist())], kin=kin)
    assert sol["feasible"] and max(sol["residual_pos"]) < 1e-4
    assert WB._qp_iter is not K._qp_iter_c and RM.envelope_ok is not K._envelope_ok_c       # restored on exit


def test_amended_fall_rule():
    """Knee-floor contact is a fall unless that knee's planned kneel is active; any other non-foot, non-hand floor contact is a fall."""
    S = WB._plant(0.001); d = RM._start_state(S, 0); R = K.Runner(S, d); kg = R.C.knee_geom["right"]; hip = R.C.feet.leg_geoms["right"][0]
    ref = K.SegRef(R.m, R.C, K.STAND, [dict(path=[d.qpos.copy()], s=[0.0])], [0.0])
    R.k = 1; R.contacts_now = lambda: ({kg: 50.0}, {f: [50.0 if f == "right" else 0.0, np.zeros(3)] for f in K.FEET}, [])
    R.kneel_ok = {"right"}; R._monitor(ref, 0.0, K.STAND, "x"); assert R.mon["fall"] is None
    R.kneel_ok = set(); R._monitor(ref, 0.0, K.STAND, "x"); assert R.mon["fall"] is not None and "knee" in R.mon["fall"][1]
    R.mon["fall"] = None; R.kneel_ok = {"right"}; R.contacts_now = lambda: ({hip: 50.0}, {f: [0.0, np.zeros(3)] for f in K.FEET}, [])
    R._monitor(ref, 0.0, K.STAND, "x"); assert R.mon["fall"] is not None


if __name__ == "__main__":
    t0 = time.time(); n = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]:
        t = time.time(); fn(); n += 1; print(f"ok  {name}  ({time.time() - t:.1f} s)", flush=True)
    print(f"{n}/{n} passed in {time.time() - t0:.1f} s")
