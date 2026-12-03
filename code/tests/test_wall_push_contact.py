"""Fast unit tests for engine.wall_push_contact (no long simulations). Run: PYTHONPATH=src .venv/bin/python tests/test_wall_push_contact.py
Shares one 1 ms plant build; candidate enumeration runs on a handful of postures; the rollout test simulates 0.15 s."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, mujoco
from engine import wall_push as WP, wall_push_contact as C

_S = {}
def _plant():
    if "S" not in _S: _S["S"] = WP._plant_cached(0.001)
    WP.park_wall(_S["S"]["m"]); return _S["S"]


def _flat_post(m, q0):
    fh = WP.flat_hand(m, q0) if WP.flat_hand.__module__ == "engine.wall_push" else None
    J = C.finger_joint_ids(m, "r"); return {k: float(fh[int(m.jnt_qposadr[j])]) for k, j in J.items()}


def _small_posts(m):
    g = C.posture_grid(m, 3); return [g[i] for i in (0, 40, 121, 200, 242)]


def _choice(S):
    """The on-disk choice when present (the real one), else the rule's top candidate over a small posture set."""
    if os.path.exists(C.choice_path()): return C.load_choice()
    m = S["m"]; q0 = WP._settled(S); cs = C.enumerate_candidates(m, q0, posts=_small_posts(m)); return C._choice_from(cs[0], m, q0)


def test_candidate_scoring_deterministic():
    S = _plant(); m = S["m"]; q0 = WP._settled(S); posts = _small_posts(m)
    a = C.enumerate_candidates(m, q0, posts=posts); b = C.enumerate_candidates(m, q0, posts=list(posts))
    assert len(a) == len(b) > 0
    for x, y in zip(a, b):
        assert (x["ip"], x["ic"]) == (y["ip"], y["ic"]) and x["area_real"] == y["area_real"] and np.array_equal(x["n"], y["n"]) and x["geoms"] == y["geoms"]
    keys = [(-round(x["area_real"], 9), -round(x["area_vert"], 9)) for x in a]; assert keys == sorted(keys), "sorted by the rule's key"
    assert all(x["n_geoms"] >= 3 and x["area_real"] > 0 for x in a), "only realisable polygons (>= 3 touching geoms)"


def test_chosen_surface_excludes_protruding_thumb_tip():
    S = _plant(); m = S["m"]; q0 = WP._settled(S); H = WP.handles(m); d = mujoco.MjData(m)
    # (1) the wall_push flat hand pressed with its palm normal: only the thumb (2.9 cm proud) touches -> a point, rejected by the rule
    post = _flat_post(m, q0); d.qpos[:] = C.apply_posture(m, q0, "r", post); mujoco.mj_kinematics(m, d)
    P, G_ = C.hand_points(m, d, H, "r"); c = C.band_at(P, G_, np.array([0, 1.0, 0]))
    bodies = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) for g in c["geoms"]}
    assert all("thumb" in b for b in bodies) and c["n_geoms"] < 3 and c["area_real"] == 0.0, (bodies, c["n_geoms"])
    assert c["h"] - 0.017 > 0.02, "thumb proud of the palm face (wall_push PALM_C: face at y = 0.017 m)"
    # (2) the chosen surface: no hand vertex beyond its plane (thumb tip included), and >= 3 geoms touch
    ch = _choice(S); d.qpos[:] = C.apply_posture(m, q0, "r", ch["post"]["r"]); mujoco.mj_kinematics(m, d)
    P, G_ = C.hand_points(m, d, H, "r"); n = np.asarray(ch["n"]["r"]); h = P @ n; top = h.max()
    assert abs(top - np.asarray(ch["C"]["r"]) @ n) < C.BAND + 1e-9, "force point on the contact plane"
    th = [g for g in H["hand_g"]["r"] if "thumb_2" in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))]
    assert h[np.isin(G_, th)].max() <= top + 1e-9, "thumb tip not proud of the chosen plane"
    assert len(set(G_[h >= top - C.BAND].tolist())) >= 3


def test_mirror_left_hand():
    S = _plant(); m = S["m"]; q0 = WP._settled(S); ch = _choice(S); H = WP.handles(m); d = mujoco.MjData(m)
    assert ch["mirror_err"] < C.MIRROR_TOL and ch["left_n_geoms"] >= 3
    q = C.apply_posture(m, C.apply_posture(m, q0, "r", ch["post"]["r"]), "l", ch["post"]["l"]); d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    Pl, Gl = C.hand_points(m, d, H, "l"); nl = np.asarray(ch["n"]["l"]); hl = Pl @ nl
    assert abs(hl.max() - np.asarray(ch["C"]["l"]) @ nl) < C.BAND + 1e-9 and len(set(Gl[hl >= hl.max() - C.BAND].tolist())) >= 3


def test_force_direction_pushes_into_wall():
    S = _plant(); m = S["m"]; ch = _choice(S); from engine import leverage as LV
    ref = C.reference_member(); q0 = WP._settled(S)
    with C.bound(ch):
        qe = WP.body_pose(m, q0, ref["lean_end"], ref["waist_end"], ref["crouch"]); x_face, tg = WP.wall_targets(m, qe, ref["reach"], ref["dz"])
        qa, e1, e2 = WP.arm_ik(m, qe, tg); assert e1 < WP.IK_TOL and e2 < 2*WP.IK_TOL, (e1, e2)
        H = WP.handles(m); d = mujoco.MjData(m); d.qpos[:] = qa; mujoco.mj_forward(m, d); tm = LV.tau_max(m); jp = np.zeros((3, m.nv)); F = 40.0
        for s in "rl":
            nw = d.xmat[H["wb"][s]].reshape(3, 3) @ WP.PALM_N[s]; assert nw[0] > 0.99, f"{s} contact normal faces the wall (+x): {nw}"
        tau, k = WP.law_torques(m, d, F, H, tm, jp, WP.PALM_C); tot = np.zeros(3)
        for s in "rl":
            p = d.xpos[H["wb"][s]] + d.xmat[H["wb"][s]].reshape(3, 3) @ WP.PALM_C[s]; mujoco.mj_jac(m, d, jp, None, p, H["wb"][s])
            J = jp[:, [int(m.jnt_dofadr[j]) for j in H["arm"][s]]]; f, *_ = np.linalg.lstsq(J.T, tau[H["aid"][s]], rcond=None)
            assert f[0] > 0, f"{s} pushes into the wall, got {f}"; tot += f
        assert abs(tot[0] - k*F) < 0.05*F
        fr, fl = C.law_allocation(m, d, H, tm, F, WP.PALM_C); assert fr[0] > 0 and fl[0] > 0


def test_contact_diagnostics_and_outputs_flat_numeric():
    diag = [dict(t=0.0, contacts=[]), dict(t=0.01, contacts=[("right_hand_thu", 3.0, [0.4, -0.2, 0.9])]),
            dict(t=0.02, contacts=[("right_wrist_ya", 5.0, [0.4, -0.2, 0.9]), ("right_hand_mid", 5.0, [0.4, -0.25, 0.95]), ("right_hand_thu", 5.0, [0.4, -0.18, 0.97]),
                                   ("left_wrist_yaw", 5.0, [0.4, 0.2, 0.9])])]
    cd = C.contact_diagnostics(diag, 0.015)
    assert cd["first_touch_link"] == "r_thumb" and abs(cd["first_touch_t"] - 0.01) < 1e-12
    assert cd["hold_n_contacts_r"] == 3 and cd["hold_poly_area_cm2_r"] > 0 and cd["hold_n_contacts_l"] == 1 and cd["hold_poly_area_cm2_l"] == 0
    S = _plant(); ch = _choice(S); m = S["m"]
    with C.bound(ch):
        pe = WP.path_eval(S, (0.0, 0.0, 0.15, -0.2), 5.0, 0.0)
    assert pe["ok"], pe.get("fail")
    rows = pe["rows"]
    P_ = dict(F=20.0, dt=0.001, combo=[0.0, 0.0, 0.15, -0.2], waist_start=0.0, phi_end=pe["phi_end"], phi0=pe["phi0"], x_face=pe["x_face"],
              feasible=True, s_peak=pe["s_peak"], Fk=np.array([rw["lp"]["F"] for rw in rows]), qk=np.array([rw["q"] for rw in rows]))
    old = (WP.PALM_C, WP.PALM_N, WP.flat_hand, WP.RES)
    try: r = C.run(20.0, 0.001, law=True, choice=ch, P_=P_, t_pre=0.05, T_ramp=0.05, T_hold=0.05)
    finally: WP.PALM_C, WP.PALM_N, WP.flat_hand, WP.RES = old
    strings = {"reason", "fail_gates", "sat_joint", "contact_surface", "first_touch_link", "law_variant"}
    for k, v in r.items():
        if k in strings: assert v is None or isinstance(v, str), (k, v)
        else: assert isinstance(v, (int, float)) and not isinstance(v, bool), (k, type(v))
    for k in ("ok", "F_mean", "palm_contact_frac", "palm_slip_m", "foot_travel_max", "pelvis_drift", "util_max", "sat_frac", "contact_surface",
              "surface_area_real_cm2", "first_touch_link", "hold_poly_area_cm2_r", "contact_centre_travel_m"):
        assert k in r, k
    assert r["surface_area_real_cm2"] > 0


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try: fn(); print("PASS", name, flush=True)
        except Exception as ex: fails += 1; print("FAIL", name, type(ex).__name__, ex, flush=True)
    print("failures:", fails); sys.exit(1 if fails else 0)
