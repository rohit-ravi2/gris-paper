"""Graded-stage episode code for the bodies-lane preregs (P-B1, P-B4 Q), frozen by tests/bodies/prereg/PB_AMENDMENT_20261123.md.

P-B1 uses smoke.episode(seed=, pert=) unchanged otherwise. P-B4 Q (PORT-1 cell Q on Go2) is q_episode below: the PORT-1 Q pass rule
(wbc/run.py thresholds TH, copied verbatim, + 'no foot lifted off for more than 50 ms') around the spec-derived Hold (adapters.control),
push on the base body for 0.1 s at t = 0.5 s, horizon 2.5 s (the G1 push prereg's horizon_s / t_push_s, balance_law/run.py)."""
import time
import numpy as np
from . import spec as S, mjcf as X, control as C

TH = dict(contact_n=5.0, quiet_s=0.4, v_max=0.20, w_max=0.6, up_end=0.90, h_frac=0.75, h_fall=0.55)   # == wbc.run.TH
FOOT_LIFT_MAX = 0.050
HORIZON, T_PUSH, PUSH_DUR = 2.5, 0.5, 0.1
Q_DIRS = (0, 90, 180, 270, 45)


def q_episode(body_id, dt, dir_deg, bw, seed=0):
    import mujoco
    b = S.get(body_id); m = mujoco.MjModel.from_xml_path(b.mjcf); m.opt.timestep = dt; d = mujoco.MjData(m)
    root = X.nid(m, "BODY", b.root_body); att = X.nid(m, "BODY", b.attitude_body); st = set(X.subtree(m, root)) | {root}
    k = int(b.keyframe[1:]) if str(b.keyframe).startswith("#") else X.nid(m, "KEY", b.keyframe)
    mujoco.mj_resetDataKeyframe(m, d, k)
    for j in range(m.njnt):                                     # seed convention (P-B1): 1e-9*(1+seed) on hinge/slide qpos
        if int(m.jnt_bodyid[j]) in st and int(m.jnt_type[j]) in (2, 3): d.qpos[m.jnt_qposadr[j]] += 1e-9*(1 + seed)
    mujoco.mj_forward(m, d)
    feet = [(int(m.geom_bodyid[X.nid(m, "GEOM", g)]), X.nid(m, "GEOM", g)) for g in b.foot_geoms]
    foot_g = [X.nid(m, "GEOM", g) for g in b.foot_geoms]; assert len(foot_g) == 4 and min(foot_g) >= 0
    H = C.Hold(m, d, b.root_body, feet=feet)
    lim = np.array([X.force_limit(m, a)[0] or np.nan for a in range(m.nu)])
    Mr = float(sum(m.body_mass[bb] for bb in st)); h0 = float(d.subtree_com[root][2])
    yaw = np.arctan2(d.xmat[root].reshape(3, 3)[1, 0], d.xmat[root].reshape(3, 3)[0, 0]); a = np.deg2rad(dir_deg) + yaw
    F = bw*Mr*9.81*np.array([np.cos(a), np.sin(a), 0.0])
    n = int(round(HORIZON/dt)); lift = np.zeros(4); lift_max = np.zeros(4); reason = None; window = []
    over = np.zeros(m.nu); over_max = np.zeros(m.nu); util_max = np.zeros(m.nu); fv = np.zeros(6); t0 = time.time()
    for s in range(n):
        t = s*dt
        d.ctrl[:] = H(m, d)
        d.xfrc_applied[root, :3] = F if T_PUSH <= t < T_PUSH + PUSH_DUR else 0.0
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)): reason = "NUMERICS"; break
        touching = set(); bad = 0.0
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2); r1, r2 = int(m.geom_bodyid[g1]) in st, int(m.geom_bodyid[g2]) in st
            if r1 == r2: continue
            g = g1 if r1 else g2
            if g in foot_g: touching.add(g); continue
            mujoco.mj_contactForce(m, d, i, fv); bad = max(bad, abs(fv[0]))
        for i, g in enumerate(foot_g):
            lift[i] = 0.0 if g in touching else lift[i] + dt; lift_max[i] = max(lift_max[i], lift[i])
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.abs(d.actuator_force)/lim
        util_max = np.fmax(util_max, u); over = np.where(u > 1.0, over + dt, 0.0); over_max = np.fmax(over_max, over)
        z = float(d.subtree_com[root][2]); up = float(d.xmat[att].reshape(3, 3)[2, 2])
        if reason is None and bad > TH["contact_n"]: reason = "FORBIDDEN_CONTACT"
        if reason is None and z < TH["h_fall"]*h0: reason = "COLLAPSED"
        if reason is None and up < 0.5: reason = "TIPPED"
        if reason is None and lift_max.max() > FOOT_LIFT_MAX: reason = "FOOT_LIFT"
        if reason is not None: break
        if t >= HORIZON - TH["quiet_s"]:
            mujoco.mj_subtreeVel(m, d); vel = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, att, vel, 0)
            window.append((float(np.linalg.norm(d.subtree_linvel[root])), float(np.linalg.norm(vel[:3])), up, z))
    if reason is None:
        v_m, w_m, up_m, z_m = (float(np.mean([w[i] for w in window])) for i in range(4))
        if v_m >= TH["v_max"] or w_m >= TH["w_max"] or up_m < TH["up_end"] or z_m < TH["h_frac"]*h0: reason = "NOT_QUIET"
    else:
        v_m = w_m = up_m = z_m = None
    return dict(body=body_id, dt=dt, dir_deg=dir_deg, bw=bw, seed=seed, push_N=float(np.linalg.norm(F)), mass=Mr, h0=h0,
                ok=reason is None, reason=reason, t_end=round(s*dt, 4), foot_lift_max_s=lift_max.round(4).tolist(),
                quiet=dict(v=v_m, w=w_m, up=up_m, z=z_m), wall_s=round(time.time() - t0, 2),
                torque_descriptive=dict(util_max=float(np.nanmax(util_max)), over_rated_max_s=float(over_max.max()),
                                        note="actuator_force / MJCF force limit; TG-1 (D1) not adopted -> descriptive only"))
