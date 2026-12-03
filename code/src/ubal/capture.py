"""U1 (docs/UNIVERSAL_BALANCE.md): recoverability from the support the controller actually has.

First operationalization, exact for the linear inverted pendulum (constant COM height h, ω = sqrt(g/h)):
  0-step   recoverable iff the DCM ξ = c + ċ/ω, propagated over the sensing delay with the CoP held at the
           support's nearest point, lies inside the ACTUAL support polygon (hull of the settled foot-world
           contacts, the same points the WBC uses), shrunk by the polygon's friction-limited CoP reach.
  1-step   for either swing foot: stance CoP at the stance-foot point nearest ξ, swing time T_s from the body's
           own leg torque–speed limits (balance_law.law._step_time), foothold from the body's own sampled foot
           reach; recoverable iff ξ(T_s) is inside hull(stance foot ∪ placed foot).
U4 (added): tilted gravity shifts the effective DCM by g_xy/ω²; friction bounds the CoP's demanded acceleration
ω²|c − p| ≤ μ|g_z|. No parameter is fitted to outcomes. Angular momentum, regions and grab are U2, U3, U5.
"""
import numpy as np

from balance_law import geom as G
from balance_law.law import _step_time
from ubal.plan import brake_ok

GRAV = 9.81


def _foot_polys(facts, S, q):
    from wbc.model import contact_points
    import mujoco
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    pts, feet = contact_points(S, q)
    world = {b: np.array([(d.xpos[bb] + d.xmat[bb].reshape(3, 3) @ p)[:2] for (bb, p) in pts if bb == b]) for b in feet}
    return world


def _poly(pts):
    h = G.hull(pts)
    if h is None:  # collinear (capsule feet): thicken by 5 mm
        c = pts.mean(axis=0)
        h = G.hull(np.vstack([pts, pts + 0.005, pts - 0.005, c + [0.005, -0.005], c + [-0.005, 0.005]]))
    return h


def predict(S, facts, push, situation=None):
    situation = situation or {}
    q = S["q_settled"]
    com = np.asarray(facts["com"], float)
    h = float(com[2])
    gvec = np.asarray(S["m"].opt.gravity, float)          # slope situations tilt gravity (U4)
    gz = abs(gvec[2])
    w = np.sqrt(gz / h)
    shift = gvec[:2] / w**2                                 # equilibrium CoP offset under tilted gravity
    if situation.get("_galign", True):
        # the executor settles into the gravity-aligned equilibrium (COM xy − g_xy/ω²) during the 0.5 s before the
        # push; the prediction starts from that posture (zero change on flat ground)
        com = com.copy()
        com[:2] = com[:2] - shift
    from wbc.model import mu_floor
    try:
        mu = float(situation.get("friction") or mu_floor(S, S["q_settled"]))
    except Exception:
        mu = 1.0
    v = np.zeros(2)
    force, dur, direction = push
    direction = np.asarray(direction, float)
    nrm = np.linalg.norm(direction)
    if situation.get("_nopush"):
        force = 0
    if force and dur and nrm > 0:
        v = (float(force) * float(dur) * direction / nrm / facts["mass"])[:2]
    xi = com[:2] + v / w + shift                            # effective DCM (U4: gravity tilt)
    c_eff = com[:2] + shift

    if situation.get("_nofric"):
        mu = 1e3

    def friction_ok(c_xy, p_xy):
        # U4: the CoP p demands horizontal accel ω²|c − p| (gravity tilt already in c_eff); μ|g_z| bounds it
        return w**2 * float(np.linalg.norm(c_xy - p_xy)) <= mu * gz
    try:
        feet = _foot_polys(facts, S, q)
    except RuntimeError:
        return dict(recoverable=None, mode="NO_SUPPORT_POINTS")
    # U2: actuation-consistent CoP. Under each foot the CoP may sit only where the ankle can hold it:
    # |p_x − ankle_x| ≤ τ_pitch / F_z, |p_y − ankle_y| ≤ τ_roll / F_z (no roll joint: not ankle-limited),
    # F_z = m|g_z| / n_feet. Each foot polygon is clipped to that box.
    Fz = facts["mass"] * gz / max(len(feet), 1)
    for f in facts["feet"]:
        b = int(f["body"])
        if b not in feet:
            continue
        ax, ay = np.asarray(f["ankle_xy"], float)
        rx = float(f["tau_pitch"]) / Fz if f.get("tau_pitch") else 10.0
        ry = float(f["tau_roll"]) / Fz if f.get("has_roll") and f.get("tau_roll") else 10.0
        P = feet[b]
        box = G.rect(ax - rx, ax + rx, ay - ry, ay + ry)
        clipped = G.intersect(_poly(P), box)
        if clipped is not None:
            feet[b] = clipped["pts"]
        out_u2 = True
    if situation.get("_rail") and facts.get("rail_pos") is not None:
        # counterfactual grab: the rail's xy becomes a support point (hand contact) for the 0-step test
        feet = dict(feet)
        feet[-1] = np.asarray(facts["rail_pos"], float)[None, :2]
    support = _poly(np.vstack(list(feet.values())))
    from ubal.plan import CF as _CF
    if _CF["dilate"] is not None:
        support = G.dilate(support, *_CF["dilate"])
    feet.pop(-1, None)
    delay = float(situation.get("delay_s") or 0.0)
    out = dict(omega=float(w))
    out["mu"] = mu
    core = situation.get("_core", "v4")
    if core == "v4":
        # U4 corrected: exact friction-capped braking for 0-step; the delay propagates the full COM state
        c, vv = com[:2].copy(), v.copy()
        if delay > 0:
            for _ in range(int(round(delay / 1e-3))):
                pp = G.closest(support, c + vv / w)
                acc = w**2 * (c - pp) + gvec[:2]
                vv = vv + acc * 1e-3
                c = c + vv * 1e-3
        xi = c + vv / w + shift
        out["xi"] = xi.tolist()
        if brake_ok(support, c, vv, w, gz, mu, gvec[:2]):
            out.update(recoverable=True, mode="0-step")
            return out
        c_eff = c + shift
    else:
        if delay > 0:
            p = G.closest(support, xi)
            xi = p + (xi - p) * np.exp(w * delay)
        out["xi"] = xi.tolist()
        if G.inside(support, xi):
            if friction_ok(c_eff, xi):
                out.update(recoverable=True, mode="0-step")
                return out
            out["friction_limited"] = True
    # 1-step / 2-step: the shared planner (ubal.plan), the same one the executor runs
    import mujoco
    from ubal.plan import plan, plan_n
    from ubal.reach import reach_set
    m = S["m"]
    dd = mujoco.MjData(m)
    dd.qpos[:] = q
    mujoco.mj_forward(m, dd)
    R = dd.xmat[1].reshape(3, 3)
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    lat = np.array([-np.sin(yaw), np.cos(yaw)])
    anchors = {b: feet[b].mean(axis=0) for b in feet}
    reach = {b: float(situation.get("_reach", 1.0)) * reach_set(S, b, q) for b in feet}
    if core == "v4":
        best = plan_n(feet, xi, w, facts, anchors, reach, lat, fric=lambda p: friction_ok(c_eff, p),
                      n_max=int(situation.get("_n_max", 4)))
    else:
        best = plan(feet, xi, w, facts, anchors, reach, lat, fric=lambda p: friction_ok(c_eff, p),
                    two_step=situation.get("_two_step", True))
    if best is not None and best.get("n", 0) >= 1:
        out.update(recoverable=True, mode=f"{best['n']}-step", swing=best["swing"], target=list(best["target"]),
                   Ts=best["T"], margin=best["margin"])
    else:
        out.update(recoverable=False, mode="none")
    return out
