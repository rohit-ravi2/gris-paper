"""Generic skills, twenty-first set (step 5; legged stance skills, engineering only: no gait, no P-B2 overlap). New path.
  kick_object  impulse:foot  foot  on three feet, wind the front-most foot back and swing it fast through a ball so it rolls
                                   on, after contact ends, to rest beyond the foot's own contact reach
Everything from the body, as in foot_push (library19): the pushing surface is the foot geoms' front in the ball-height band
(_front); the ball's radius is set so the foot's front-most point strikes it at centre height (_front_height + strike_clear; a
strike above the centre brakes the roll). A bare-model rehearsal of the schedule (no ball) measures how far that surface advances
before the kick (the ball sits beyond it), where it is fastest (the ball's face goes there) and how far it gets. Target zone:
r_min = that contact reach past the ball's face + `beyond` (0.15 m), r_max = r_min + zone_len, inside +-half_angle_deg. A slow
push that lets the ball roll off at a few cm/s stops short of it (tested): the foot has to be fast at impact."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .library import perturb, make_init


def _mj():
    import mujoco
    return mujoco


def _front_height(m, d, geoms, fwd):
    """Height of the foot's front-most surface point above its lowest point (spheres / capsules exact, others by box corners)."""
    mj = _mj(); f3 = np.array([fwd[0], fwd[1], 0.0]); pts = []
    S8 = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    for g in geoms:
        c = np.array(d.geom_xpos[g]); R = d.geom_xmat[g].reshape(3, 3); t = int(m.geom_type[g]); sz = m.geom_size[g]
        if t in (int(mj.mjtGeom.mjGEOM_SPHERE), int(mj.mjtGeom.mjGEOM_CAPSULE)):
            r = float(sz[0]); hl = float(sz[1]) if t == int(mj.mjtGeom.mjGEOM_CAPSULE) else 0.0
            for s_ in np.linspace(-1, 1, 21 if hl else 1):
                q = c + R[:, 2] * hl * s_; pts.append((float(q @ f3) + r, float(q[2]), float(q[2]) - r))
        else:
            P = c + (m.geom_aabb[g][:3] + S8 * m.geom_aabb[g][3:]) @ R.T
            for x in P: pts.append((float(x @ f3), float(x[2]), float(x[2])))
    zlow = min(p_[2] for p_ in pts); fr = max(pts, key=lambda p_: p_[0])
    return fr[1] - zlow


def build_kick(body, p, dt, seed, pert):
    from movement_law.construct.stance import posture_q
    from .library7 import _settle, _plan_lift, _schedule_ctl
    from .library19 import _front
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0, d0 = _settle(body, p); q_set = np.array(d0.qpos); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    R = d0.xmat[root].reshape(3, 3); fwd = R[:2, 0] / np.linalg.norm(R[:2, 0]); c0 = np.array(d0.subtree_com[root][:2])
    feet = body.support_feet(m0)
    foot, fg = max(feet, key=lambda bg: float(np.dot(d0.xpos[bg[0]][:2] - c0, fwd)) + 1e-6 * float(np.dot(d0.xpos[bg[0]][:2] - c0, [-fwd[1], fwd[0]])))
    gl = [int(g) for g in np.atleast_1d(fg)] or [g for g in range(m0.ngeom) if int(m0.geom_bodyid[g]) == foot]
    hf = _front_height(m0, d0, gl, fwd)                                 # strike at the ball's centre: radius >= foot-front height + clearance
    bh = max(p["box_half"], hf + p["strike_clear"]); f0 = _front(m0, d0, gl, fwd, 2 * bh)
    q_s, q_l, h, margin = _plan_lift(body, m0, q_set, foot, p, root)
    zp = bh - hf; others = [b for b, _ in feet if b != foot]
    if zp > h: raise RuntimeError(f"the foot cannot sweep at the ball's centre height ({zp:.3f} m > lift {h:.3f} m)")
    def pq(dx, z, steps=4):
        q, e = posture_q(body, m0, q_s, foot_offsets={foot: (*(fwd * dx), z)}, steps=steps)
        if e > 5e-3: raise RuntimeError(f"the foot cannot reach {dx:+.3f} m / {z:.3f} m with the others fixed (IK err {e:.4f})")
        return q
    q_w = pq(-p["wind"], zp); q_k = pq(p["reach"], zp, 6); q_r = pq(0.0, zp); q_u = pq(0.0, h)
    t = p["t_move"]; S1 = []
    for T, q, sup in ((p["shift_s"], q_s, None), (p["lift_s"], q_l, others), (0.6, q_w, others), (p["kick_s"], q_k, others), (0.6, q_r, others),
                      (0.4, q_u, others), (p["lift_s"], q_l, others), (p["lift_s"], q_s, None), (p["shift_s"], q_set, None)):
        S1.append((t, T, q, sup, None)); t += T + p["dwell_s"]
    t_total = t; ts, te = S1[3][0], S1[3][0] + S1[3][1]
    dd = mj.MjData(m0); dd.qpos[:] = q_set; mj.mj_forward(m0, dd); c = _schedule_ctl(body, p, S1, root)(m0, dd); pre = best = -np.inf; vmax = 0.0; a_prev = None; a_vmax = -np.inf
    while dd.time < te + 0.3:                                        # bare rehearsal: the pushing surface's advance and speed
        c(m0, dd); mj.mj_step(m0, dd); a = _front(m0, dd, gl, fwd, 2 * bh) - f0
        if dd.time < ts: pre = max(pre, a)
        else:
            best = max(best, a)
            if a_prev is not None and np.isfinite(a) and np.isfinite(a_prev) and (a - a_prev) / m0.opt.timestep > vmax:
                vmax = (a - a_prev) / m0.opt.timestep; a_vmax = a                      # where the pushing surface is fastest
        a_prev = a
    clear = max(0.0, pre); face = max(clear + p["gap"], a_vmax)         # the ball's face sits where the foot is fastest (never inside the lift swing)
    reach = best - face
    if reach <= 0: raise RuntimeError(f"the kick never reaches the ball (advance {best:.3f} m, face at {face:.3f} m)")
    r_min = reach + p["beyond"]
    box0 = np.array(d0.xpos[foot][:2]) + fwd * (f0 - float(np.array(d0.xpos[foot][:2]) @ fwd) + face + bh) + p["_dxy"]
    yw = float(np.arctan2(fwd[1], fwd[0])); qbox = np.array([box0[0], box0[1], bh, np.cos(yw / 2), 0, 0, np.sin(yw / 2)])
    def scene():                                                     # a ball (radius bh): after contact ends it rolls on, rolling resistance stops it
        return Scene(body).add_ball("box", (box0[0], box0[1], bh), bh, mass=p["mass"] * p["_mass_scale"], friction=(p["mu"], 0.005, p["roll_mu"]), condim=6)
    qbox = np.array([box0[0], box0[1], bh, 1.0, 0, 0, 0])
    S = [(t0, T, np.r_[q, qbox], sup, c_) for t0, T, q, sup, c_ in S1]
    goal = G.AllOf(G.Kicked(obj="box", origin=tuple(box0), u=tuple(fwd), r_min=r_min, r_max=r_min + p["zone_len"], half_angle_deg=p["half_angle_deg"]), G.NoForbiddenContact())
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(_schedule_ctl(body, p, S, root)), goal, t_total + p["settle_s"],
                   objects=("box",), info=dict(foot=m0.body(foot).name, contact_reach_m=reach, face_m=face, r_min=r_min, lift_clear_m=clear, foot_speed_max=vmax,
                                               push_h=zp, lift_h=h, ball_r=bh, foot_front_h=hf, com_margin=margin))


register(Skill("kick_object", "impulse:foot", "foot", frozenset({"legged", "legs:4", "statically_stable_stance"}), build_kick,
               "on three feet, wind the front-most foot back and swing it fast through a ball so it rolls to rest beyond the foot's own contact reach, then step back down",
               "kicking an object out of the way, clearing debris, passing a ball",
               defaults=dict(foot=0, margin=0.01, lift_frac=0.12, lift_min=0.01, box_half=0.02, strike_clear=0.006, mass=0.03, mu=0.8, roll_mu=0.001, gap=0.01, wind=0.03, reach=0.07,
                             kick_s=0.1, beyond=0.15, zone_len=0.4, half_angle_deg=30.0, t_move=0.3, shift_s=1.2, lift_s=0.6, dwell_s=0.2, settle_s=1.5,
                             compliance=0.15, offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(mass=(0.02, 0.04), beyond=(0.12, 0.18), roll_mu=(0.001, 0.0015))))
