"""Rollouts on the WBC: quiet stand and pushes, graded by the battery's balance pass rule.

Pass rule (battery v1 / balance_law.sim.Trial thresholds): no non-foot contact with the world above 5 N,
COM height never below 0.55 h0, torso up-vector never below 0.5; over the last 0.4 s mean |v_COM| < 0.20 m/s,
mean |ω_torso| < 0.6 rad/s, mean up ≥ 0.90, mean COM height ≥ 0.75 h0.
Control runs at 1 kHz (zero-order hold) regardless of the physics dt.
"""
import time

import numpy as np
import mujoco

from wbc.model import build, contact_points, mu_floor, backemf_all
from wbc.qp import WBC

CTRL_DT = 1e-3
TH = dict(contact_n=5.0, quiet_s=0.4, v_max=0.20, w_max=0.6, up_end=0.90, h_frac=0.75, h_fall=0.55)


def _up(d, body):
    return float(d.xmat[body].reshape(3, 3)[2, 2])


def _bad_contact(m, d, facts, forbid_f):
    """balance_law.sim.Trial._contacts, verbatim rules: feet may touch the floor, strip or stair; hands may hold the
    rail (and any rail contact is allowed); any other robot-world contact above forbid_f fails the trial."""
    world_ok = {facts["floor"]}
    for key in ("bar", "stair"):
        if facts.get(key, -1) >= 0:
            world_ok.add(facts[key])
    rail = facts.get("rail", -1)
    feet = set(facts["foot_geoms"])
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if (b1 > 0) == (b2 > 0):
            continue
        rg, wg = (g1, g2) if b2 == 0 else (g2, g1)
        if wg == rail:
            continue
        if wg in world_ok and rg in feet:
            continue
        fv = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, fv)
        if abs(fv[0]) > forbid_f:
            return True
    return False


def make(robot, dt=None, cond=None, **wbc_kw):
    S, facts, R = build(robot, dt, cond)
    q0 = S["q_settled"]
    try:
        pts, feet = contact_points(S, q0)
        mu = mu_floor(S, q0)
    except RuntimeError:
        # a situation settle placed at rest without foot contacts (slope): support points are foot-frame geometry,
        # so take them from the robot's flat-ground stance; μ from the situation (prepare applies it to the geoms)
        Sf, _ff, _Rf = build(robot, dt)
        pts, feet = contact_points(Sf, Sf["q_settled"])
        mu = float((cond or {}).get("friction") or mu_floor(Sf, Sf["q_settled"]))
    ctl = WBC(S, R, pts, feet, mu, **wbc_kw)
    return S, facts, R, ctl


def rollout(robot, dt=None, T=30.0, push=None, t_push=0.5, record_every=0.05, plant=None, cond=None, stepper=None,
            record_q=False, **wbc_kw):
    """push = (force N, duration s, direction xyz) on the torso body. cond = balance situation (friction, slope_deg,
    payload, narrow_x, stair_h, rail, delay_s). stepper = fn(ctl, S, facts) -> object with update(d, t) (J2).
    Returns a graded record."""
    S, facts, R, ctl = plant or make(robot, dt, cond, **wbc_kw)
    stp = stepper(ctl, S, facts) if stepper else None
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]
    d.qvel[:] = S["v_settled"]
    mujoco.mj_forward(m, d)
    torso = facts["torso"]
    h0 = float(d.subtree_com[0][2])
    dt_s = float(m.opt.timestep)
    every = max(1, int(round(CTRL_DT / dt_s)))
    n = int(round(T / dt_s))
    fvec = np.zeros(3)
    if push is not None:
        force, dur, direction = push
        direction = np.asarray(direction, float)
        fvec = float(force) * direction / max(np.linalg.norm(direction), 1e-12)
    reason, window, trace, qtr = None, [], [], []
    worst = dict(min_fz=np.inf, cone_res=-np.inf, tau_util=0.0, base_res=0.0)
    t_wall = time.perf_counter()
    for s in range(n):
        t = s * dt_s
        if s % every == 0:
            if stp is not None:
                mujoco.mj_forward(m, d)
                stp.update(d, t)
            ctl.tick(d, t)  # mj_forward inside: fresh kinematics before this step
            L = ctl.last
            if "min_fz" in L:
                worst["min_fz"] = min(worst["min_fz"], L["min_fz"])
                worst["cone_res"] = max(worst["cone_res"], L["cone_res"])
                worst["tau_util"] = max(worst["tau_util"], L["tau_util"])
                worst["base_res"] = max(worst["base_res"], L["base_res"])
        backemf_all(m, d, R)
        d.xfrc_applied[:] = 0
        if push is not None and t_push <= t < t_push + float(push[1]):
            d.xfrc_applied[torso, :3] = fvec
        mujoco.mj_step(m, d)
        z = float(d.subtree_com[0][2])
        up = _up(d, torso)
        if reason is None and _bad_contact(m, d, facts, TH["contact_n"]):
            reason = "FORBIDDEN_CONTACT"
        if reason is None and z < TH["h_fall"] * h0:
            reason = "COLLAPSED"
        if reason is None and up < 0.5:
            reason = "TIPPED"
        if reason is not None:
            break
        if t >= T - TH["quiet_s"]:
            J = np.zeros((3, m.nv))
            mujoco.mj_jacSubtreeCom(m, d, J, 0)
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, torso, vel, 0)
            window.append((float(np.linalg.norm(J @ d.qvel)), float(np.linalg.norm(vel[:3])), up, z))
        if record_q and s % max(1, int(round((1 / 30) / dt_s))) == 0:
            qtr.append(d.qpos.copy())
        if s % max(1, int(round(record_every / dt_s))) == 0:
            trace.append((round(t, 4), round(z, 5), round(up, 5), [round(x, 5) for x in d.subtree_com[0][:2]]))
    if reason is None:
        v_m, w_m, up_m, z_m = (float(np.mean([w[i] for w in window])) for i in range(4))
        if v_m >= TH["v_max"] or w_m >= TH["w_max"] or up_m < TH["up_end"] or z_m < TH["h_frac"] * h0:
            reason = "NOT_QUIET"
    st = ctl.stats
    return dict(robot=robot, dt=dt_s, native_dt=R["native_dt"], T=T, push=push, ok=reason is None, reason=reason,
                t_end=round(s * dt_s, 4), ticks=st["ticks"], qp_fail=st["fail"], qp_fail_status=st.get("fail_status", {}), qp_fail_blocks=st.get("fail_blocks", [])[:20],
                solve_ms_mean=1e3 * st["solve_s"] / max(st["ticks"], 1), solve_ms_max=1e3 * st["max_solve_s"],
                worst=worst, mu=ctl.mu, margin=ctl.margin, n_points=ctl.np_, model_edits=R["edits"],
                wall_s=round(time.perf_counter() - t_wall, 1), trace=trace,
                n_steps=None if stp is None else stp.n_steps, decision=None if stp is None else stp.decision,
                kinds=None if stp is None else {str(k): v for k, v in stp.kinds.items()},
                events=None if stp is None else stp.events, cond=cond,
                q=np.asarray(qtr) if record_q else None, dt_q=max(1, int(round((1 / 30) / dt_s))) * dt_s)
