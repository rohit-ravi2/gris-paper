"""Generic skills, nineteenth set (step 5; legged stance skills, engineering only: no gait, no P-B2 overlap). New path.
  foot_push  relocate:object:foot  foot_push  shift onto three feet, lift a front foot, sweep it forward to push a box, set it down
All placement from the body: the pushing foot is the front-most support foot, the push direction is the base heading, the box
sits just ahead of the foot's own extent, every posture is feet-fixed IK on the settled stance (library7 machinery)."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .library import perturb, make_init


def _mj():
    import mujoco
    return mujoco


def _front(m, d, geoms, fwd, zmax):
    """Front-most horizontal reach (along fwd, world) of the foot geoms' surface at heights 0..zmax (the band a box of height zmax
    is pushed in). Spheres and capsules exactly (21 samples along a capsule axis), other geoms by their bounding-box corners.
    -inf when no part of the foot is in the band. This is the pushing surface, which on a long shank-foot is not the contact point."""
    mj = _mj(); f3 = np.array([fwd[0], fwd[1], 0.0]); best = -np.inf
    S8 = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    for g in geoms:
        c = np.array(d.geom_xpos[g]); R = d.geom_xmat[g].reshape(3, 3); t = int(m.geom_type[g]); sz = m.geom_size[g]
        if t in (int(mj.mjtGeom.mjGEOM_SPHERE), int(mj.mjtGeom.mjGEOM_CAPSULE)):
            r = float(sz[0]); hl = float(sz[1]) if t == int(mj.mjtGeom.mjGEOM_CAPSULE) else 0.0
            for s_ in np.linspace(-1, 1, 21 if hl else 1):
                q = c + R[:, 2] * hl * s_
                if q[2] - r > zmax: continue
                dzc = max(0.0, float(q[2]) - zmax)                          # centre above the band: the band cuts a smaller circle
                best = max(best, float(q @ f3) + float(np.sqrt(max(0.0, r * r - dzc * dzc))))
        else:
            P = c + (m.geom_aabb[g][:3] + S8 * m.geom_aabb[g][3:]) @ R.T; P = P[P[:, 2] <= zmax]
            if len(P): best = max(best, float(np.max(P @ f3)))
    return best


def build_foot_push(body, p, dt, seed, pert):
    from movement_law.construct.stance import posture_q
    from .library7 import _settle, _plan_lift, _schedule_ctl
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0, d0 = _settle(body, p); q_set = np.array(d0.qpos); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    R = d0.xmat[root].reshape(3, 3); fwd = R[:2, 0] / np.linalg.norm(R[:2, 0]); c0 = np.array(d0.subtree_com[root][:2])
    feet = body.support_feet(m0)
    foot, fg = max(feet, key=lambda bg: float(np.dot(d0.xpos[bg[0]][:2] - c0, fwd)) + 1e-6 * float(np.dot(d0.xpos[bg[0]][:2] - c0, [-fwd[1], fwd[0]])))
    gl = [int(g) for g in np.atleast_1d(fg)] or [g for g in range(m0.ngeom) if int(m0.geom_bodyid[g]) == foot]
    fxy = np.array(d0.xpos[foot][:2]); bh = p["box_half"]
    ext = _front(m0, d0, gl, fwd, 2 * bh) - float(fxy @ fwd)               # the foot's pushing surface (box-height band) ahead of its origin
    q_s, q_l, h, margin = _plan_lift(body, m0, q_set, foot, p, root)
    zp = min(h, p["push_h_frac"] * 2 * bh)                                  # sweep height: below the box top
    back = -(p["gap"] * 0.5)
    q_b, e1 = posture_q(body, m0, q_s, foot_offsets={foot: (*(fwd * back), zp)}, steps=4)
    others = [b for b, _ in feet if b != foot]
    def schedule(sweep, retreat=0.0):
        q_f, e2 = posture_q(body, m0, q_s, foot_offsets={foot: (*(fwd * sweep), zp)}, steps=6)
        q_r, e4 = posture_q(body, m0, q_s, foot_offsets={foot: (*(fwd * (sweep - retreat)), zp)}, steps=4)   # back off at push height
        q_u, e3 = posture_q(body, m0, q_s, foot_offsets={foot: (*(fwd * (sweep - retreat)), h)}, steps=4)    # before rising (a rising shank swings forward)
        if max(e1, e2, e3, e4) > 5e-3: raise RuntimeError(f"the foot cannot sweep {sweep:.3f} m forward with the others fixed (IK err {max(e1, e2, e3, e4):.4f})")
        t = p["t_move"]; S = []
        for T, q, sup in ((p["shift_s"], q_s, None), (p["lift_s"], q_l, others), (0.6, q_b, others), (p["sweep_s"], q_f, others), (0.4, q_r, others),
                          (0.5, q_u, others), (p["lift_s"], q_l, others), (p["lift_s"], q_s, None), (p["shift_s"], q_set, None)):
            S.append((t, T, q, sup, None)); t += T + p["dwell_s"]
        return S, t
    # body-derived placement and lead, from rehearsals of the schedule on the bare model (no box): `pre` = how far the foot's
    # pushing surface advances before the sweep (a long shank swings forward while lifting; the box sits that much further out),
    # `best` = its furthest advance by the end of the sweep. The sweep command is corrected toward the needed advance (n_rehearse steps).
    f0 = _front(m0, d0, gl, fwd, 2 * bh); mr = m0
    def rehearse(sweep):
        S0, _ = schedule(sweep); dd = mj.MjData(mr); dd.qpos[:] = q_set; mj.mj_forward(mr, dd); c = _schedule_ctl(body, p, S0, root)(mr, dd)
        ts, te = S0[3][0], S0[3][0] + S0[3][1] + 0.3; pre = best = -np.inf
        while dd.time < te:
            c(mr, dd); mj.mj_step(mr, dd); a = _front(mr, dd, gl, fwd, 2 * bh) - f0
            best = max(best, a)
            if dd.time < ts: pre = max(pre, a)
        return pre, best
    sweep = p["gap"] + p["distance"]; clear = None
    for _ in range(p["n_rehearse"]):
        pre, best = rehearse(sweep)
        if clear is None: clear = max(0.0, pre)
        want = clear + p["gap"] + p["distance"]; sweep = sweep + float(np.clip(want - best, -p["lead_max"], p["lead_max"]))
    lead = sweep - (p["gap"] + p["distance"])
    S1, t_total = schedule(sweep, retreat=clear + p["gap"])
    box0 = fxy + fwd * (ext + clear + p["gap"] + bh) + p["_dxy"]; tgt = fxy + fwd * (ext + clear + p["gap"] + bh + p["distance"])
    def scene():
        return Scene(body).add_box("box", (box0[0], box0[1], bh), bh, mass=p["mass"] * p["_mass_scale"], friction=(p["mu"], 0.02, 0.001),
                                   quat=(np.cos(np.arctan2(fwd[1], fwd[0]) / 2), 0, 0, np.sin(np.arctan2(fwd[1], fwd[0]) / 2)))
    yw = float(np.arctan2(fwd[1], fwd[0])); qbox = np.array([box0[0], box0[1], bh, np.cos(yw / 2), 0, 0, np.sin(yw / 2)])
    pad = lambda q: np.r_[q, qbox]                                         # postures solved on the bare model; the box joint follows the robot's
    S = [(t0, T, pad(q), sup, c_) for t0, T, q, sup, c_ in S1]; t = t_total
    goal = G.AllOf(G.ObjectAt(obj="box", target=(tgt[0], tgt[1], bh), tol=p["tol"], released=True), G.NoForbiddenContact())
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(_schedule_ctl(body, p, S, root)), goal, t + p["settle_s"],
                   objects=("box",), info=dict(foot=m0.body(foot).name, sweep_m=sweep, lead_m=lead, lift_clear_m=clear, rehearsed_advance_m=best, push_h=zp, lift_h=h, com_margin=margin, target=tgt.tolist()))


register(Skill("foot_push", "relocate:object:foot", "foot_push", frozenset({"legged", "legs:4", "statically_stable_stance"}), build_foot_push,
               "shift the COM onto three feet, lift the front-most foot, sweep it forward below the top of a box just ahead of it to push the box a distance, then step back down",
               "nudging an object out of the way, pressing a pedal or door with a paw, clearing a path without walking",
               defaults=dict(foot=0, margin=0.01, lift_frac=0.12, lift_min=0.01, box_half=0.025, mass=0.08, mu=0.4, gap=0.015, distance=0.04, lead_max=0.04, n_rehearse=3,
                             push_h_frac=0.4, tol=0.015, t_move=0.3, shift_s=1.2, lift_s=0.6, sweep_s=1.2, dwell_s=0.2, settle_s=0.8,
                             compliance=0.15, offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(distance=(0.03, 0.05), mass=(0.05, 0.12))))
