"""Fast unit tests for engine.wall_push (no long simulations). Run: PYTHONPATH=src .venv/bin/python tests/test_wall_push.py
The plant build (settle at 1 ms, ~10-15 s) is shared by the tests that need it; the rollout test simulates 0.15 s."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, mujoco
from engine import wall_push as WP

_S = {}
def _plant():
    if "S" not in _S: _S["S"] = WP._plant_cached(0.001)
    WP.park_wall(_S["S"]["m"]); return _S["S"]


def _wall_face_x(m):
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall"); return float(m.geom_pos[g][0] - m.geom_size[g][0])


def test_wall_built_in_memory_with_model_contact_constants():
    S = _plant(); m = S["m"]; g = S["wall"]; fl = S["floor"]
    assert m.geom_bodyid[g] == 0, "the wall is a static world geom"
    assert np.allclose(m.geom_friction[g], m.geom_friction[fl]) and np.allclose(m.geom_solref[g], m.geom_solref[fl]) and np.allclose(m.geom_solimp[g], m.geom_solimp[fl])
    assert m.geom_contype[g] == m.geom_contype[fl] and m.geom_conaffinity[g] == m.geom_conaffinity[fl]
    assert abs(S["M"] - 34.394) < 0.01, "stock G1H mass (the wall adds none)"


def test_wall_placed_where_pose_implies():
    S = _plant(); m = S["m"]; cb = (0.0, 0.0, 0.15, -0.2)
    ep = WP.end_pose(S, cb, 5.0); assert ep is not None and ep["ok"]
    d = mujoco.MjData(m); qb = WP.body_pose(m, WP._settled(S), 5.0, 0.0, 0.0); d.qpos[:] = qb; mujoco.mj_forward(m, d)
    H = WP.handles(m); shx = 0.5*(d.xpos[H["sh"]["r"]][0] + d.xpos[H["sh"]["l"]][0])
    assert abs(ep["x_face"] - (shx + 0.15)) < 1e-9, "wall face = shoulder line + reach"
    WP.set_wall(m, ep["x_face"]); assert abs(_wall_face_x(m) - ep["x_face"]) < 1e-12
    d.qpos[:] = ep["q"]; mujoco.mj_forward(m, d)
    for s in "rl":
        p = WP.palm_point(d, H["wb"], s); n = d.xmat[H["wb"][s]].reshape(3, 3) @ WP.PALM_N[s]
        assert abs(p[0] - ep["x_face"]) < WP.IK_TOL, "palm centre on the wall plane"
        assert n[0] > 0.99, "palm normal points into the wall (+x)"
    WP.park_wall(m)


def test_rollout_wall_touches_first_hand_vertex():
    """The rollout's wall face = the flat hand's most protruding collision vertex at the end pose (touching, not penetrating)."""
    S = _plant(); m = S["m"]; H = WP.handles(m)
    ep = WP.end_pose(S, (0.0, 0.0, 0.15, -0.2), 5.0); q = np.array(ep["q"])
    for adr, v in WP.flat_hand(m, WP._settled(S)).items(): q[adr] = v
    x_wall, body = WP.wall_contact_face(m, q)
    assert x_wall >= ep["x_face"] - 1e-9, "the wall is never moved inside the palm face"
    d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_kinematics(m, d); xmax = -np.inf
    for s in "rl":
        for g in H["hand_g"][s]:
            mid = m.geom_dataid[g]
            if mid < 0: continue
            a = m.mesh_vertadr[mid]; V = m.mesh_vert[a:a + m.mesh_vertnum[mid]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]; xmax = max(xmax, V[:, 0].max())
    assert abs(xmax - x_wall) < 1e-12 and body is not None


def test_force_law_pushes_into_wall():
    S = _plant(); m = S["m"]; H = WP.handles(m); from engine import leverage as LV
    ep = WP.end_pose(S, (0.0, 0.0, 0.15, -0.2), 5.0); d = mujoco.MjData(m); d.qpos[:] = ep["q"]; mujoco.mj_forward(m, d)
    tm = LV.tau_max(m); jp = np.zeros((3, m.nv)); F = 30.0
    tau, k = WP.law_torques(m, d, F, H, tm, jp)
    tot = np.zeros(3)
    for s in "rl":
        p = WP.palm_point(d, H["wb"], s); mujoco.mj_jac(m, d, jp, None, p, H["wb"][s])
        J = jp[:, [int(m.jnt_dofadr[j]) for j in H["arm"][s]]]; t_s = tau[H["aid"][s]]
        f, *_ = np.linalg.lstsq(J.T, t_s, rcond=None)          # tau = J^T f: the palm force this torque produces ON the wall
        assert f[0] > 0, f"{s} palm pushes into the wall (+x), got {f}"
        tot += f
    assert abs(tot[0] - k*F) < 0.05*F, (tot, k)
    tau0, _ = WP.law_torques(m, d, 0.0, H, tm, jp); assert not tau0.any(), "no force law at F_ref = 0"


def test_capacity_lp_deterministic_and_force_from_moment_balance():
    S = _plant(); m = S["m"]; ep = WP.end_pose(S, (0.0, 0.0, 0.15, -0.2), 7.5)
    a = WP.capacity(m, ep["q"], S["robot_bodies"], S["foot_geoms"]); b = WP.capacity(m, ep["q"], S["robot_bodies"], S["foot_geoms"])
    assert a["status"] == "OK" and a == b, "LP deterministic"
    assert abs(a["F"] - a["F_closed"]) < 0.02*abs(a["F_closed"]) + 0.5, "LP force = M g (x_c - x_p)/h (CoP at the support middle)"
    assert a["F"] > 0


def test_prediction_file_within_ratings_and_reproducible():
    path = os.path.join(WP.RES, "prediction.json")
    if not os.path.exists(path): print("  (skip: no prediction.json yet)"); return
    p = json.load(open(path))["prediction"]
    assert p["status"] == "OK" and p["F_max"] > 0
    assert p["at_F_max"]["s"] <= 1.0 + 1e-9 and p["at_F_max"]["s_peak_ramp"] <= 1.0 + 1e-9
    assert all(v <= 1.0 + 1e-6 for v in p["at_F_max"]["util_top"].values())
    S = _plant(); po = p["pose"]; cb = (po["waist_pitch_end"], po["crouch"], po["reach"], po["dz"])
    pe = WP.path_eval(S, cb, po["lean_end_deg"], po["waist_pitch_start"])
    assert pe["ok"] and abs(pe["F_end"] - p["F_max"]) < 1e-6*max(1.0, p["F_max"]), (pe["F_end"], p["F_max"])


def test_run_outputs_flat_numeric():
    S = _plant(); P_ = None
    pe = WP.path_eval(S, (0.0, 0.0, 0.15, -0.2), 5.0, 0.0); assert pe["ok"]
    rows = pe["rows"]
    P_ = dict(F=20.0, dt=0.001, combo=[0.0, 0.0, 0.15, -0.2], waist_start=0.0, phi_end=pe["phi_end"], phi0=pe["phi0"], x_face=pe["x_face"],
              feasible=True, s_peak=pe["s_peak"], Fk=np.array([rw["lp"]["F"] for rw in rows]), qk=np.array([rw["q"] for rw in rows]))
    r = WP.run(20.0, 0.001, law=True, P_=P_, t_pre=0.05, T_ramp=0.05, T_hold=0.05)
    strings = {"reason", "fail_gates", "sat_joint"}
    for k, v in r.items():
        if k in strings: assert v is None or isinstance(v, str), (k, v)
        else: assert isinstance(v, (int, float)) and not isinstance(v, bool), (k, type(v))
    for k in ("ok", "F_mean", "F_err_frac", "palm_contact_frac", "palm_slip_m", "foot_travel_max", "pelvis_drift", "util_max", "sat_frac", "t_held"):
        assert k in r, k
    assert _wall_face_x(S["m"]) > 4.0, "wall parked again after the rollout"


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try: fn(); print("PASS", name)
        except Exception as ex: fails += 1; print("FAIL", name, type(ex).__name__, ex)
    print("failures:", fails); sys.exit(1 if fails else 0)
