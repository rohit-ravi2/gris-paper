"""Generic skills, fourteenth set (step 5): impulse batch.
  throw_object  impulse:release  grasp  pick a cube and release it mid-swing so it comes to rest beyond the arm's own reach
Same batch layout (builder + register with ranges + tests/test_mlaw_library14.py).
Dev finding (Nov 26): open-loop release; verified on dev seed 0 but 13/18 across dev instances 0-5 x {nominal, offset, mass}
on toy_arm (misses land 1-2 cm short of r_min): below the MATRIX-2 toy bar (0.80). Cause found: the leading jaw met the free
cube when the hand decelerated (jaws close along the throw). Now (a) the approach axis is pitched forward for wind-up and swing
(pitch_deg 90: the jaw mouth faces the throw) and (b) a feedback release (FeedbackRelease
Runner): during the swing the hand's own measured position and velocity (proprioception, finite-differenced) give a ballistic
landing prediction, and the gripper opens the first step that prediction clears r_min + aim_margin along u (fallback: swing end)."""
import numpy as np
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner, _cube_scene, _grasp_z, _reach_ok


class ReleaseRunner(PlanRunner):
    """PlanRunner whose gripper opens at a set time (inside a continuous swing segment) with a short ramp, instead of at a
    segment boundary where a min-jerk segment is at rest."""
    def __init__(self, mp, plan, t_release, ramp_s=0.03):
        super().__init__(mp, plan); self.tr = t_release; self.ramp = ramp_s

    def __call__(self, m, d):
        q, qd, g, _ = self.plan.at(d.time - self.t0)
        self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd))
        if self.mp.fingers:
            st = "open" if d.time >= self.tr else (g or "open")
            self.mp.grip(d, st, ramp_s=self.ramp if d.time >= self.tr else 0.3)


class FeedbackReleaseRunner(PlanRunner):
    """PlanRunner that opens the gripper when the measured hand state predicts a landing beyond r_aim along u. Only the robot's
    own effector point is read (no object state). Ballistic flight from the hand to height z_land; sliding after landing ignored
    (conservative). Before t_on the plan's own gripper command is used; after t_off it releases regardless."""
    def __init__(self, mp, plan, origin, u, r_aim, z_land, t_on, t_off, ramp_s=0.03, g=9.81):
        super().__init__(mp, plan); self.o = np.asarray(origin, float); self.u = np.asarray(u, float); self.r_aim = r_aim
        self.zl = z_land; self.t_on = t_on; self.t_off = t_off; self.ramp = ramp_s; self.g = g; self.prev = None; self.t_rel = None
        mp.servo.vel_ff = True                                                 # a fast swing needs the plan's velocity fed forward

    def predict(self, x, v):
        dz = x[2] - self.zl; t = (v[2] + np.sqrt(max(v[2] ** 2 + 2 * self.g * max(dz, 0.0), 0.0))) / self.g
        return float(np.dot(x[:2] + v[:2] * t - self.o, self.u))

    def __call__(self, m, d):
        q, qd, g, _ = self.plan.at(d.time - self.t0)
        self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd))
        x = np.array(self.mp.point_pos(d), float); t = float(d.time)
        if self.t_rel is None and t >= self.t_on and self.prev is not None and t > self.prev[1]:
            v = (x - self.prev[0]) / (t - self.prev[1])
            if self.predict(x, v) >= self.r_aim or t >= self.t_off: self.t_rel = t
        self.prev = (x, t)
        if self.mp.fingers:
            rel = self.t_rel is not None
            self.mp.grip(d, "open" if rel else (g or "open"), ramp_s=self.ramp if rel else 0.3)


class _WhipPlan:
    """A Plan whose swing segment [t0, t0 + T] is re-timed per joint: proximal joints follow the plain min-jerk profile, the distal
    (wrist) joints hold back for lag*T and then catch up over the rest (the wrist leads the hand, then snaps forward). Outside the
    window it is the base plan unchanged."""
    def __init__(self, base, t0, T, qa, qc, distal, lag):
        self.b = base; self.t0 = t0; self.T = T; self.qa = np.asarray(qa, float); self.qc = np.asarray(qc, float); self.dist = np.asarray(distal, bool); self.lag = lag

    @property
    def duration(self): return self.b.duration

    def at(self, t):
        from movement_law.construct.traj import minjerk, minjerk_d
        if not (self.t0 <= t < self.t0 + self.T): return self.b.at(t)
        q, qd, g, lab = self.b.at(t); s = (t - self.t0) / self.T; Tw = self.T * (1 - self.lag); sw = max(0.0, (t - self.t0 - self.lag * self.T) / Tw)
        dq = self.qc - self.qa; ss = np.where(self.dist, minjerk(min(sw, 1.0)), minjerk(s)); sd = np.where(self.dist, minjerk_d(min(sw, 1.0), Tw) if sw > 0 else 0.0, minjerk_d(s, self.T))
        return self.qa + dq * ss, dq * sd, g, lab


class _ArcPlan:
    """A Plan whose swing window [t0, t0 + T] follows IK solutions solved ALONG the swing (qs at path parameters ss, so the wrist
    stays in the throw plane) on one min-jerk sweep s(t); outside the window it is the base plan unchanged."""
    def __init__(self, base, t0, T, ss, qs):
        self.b = base; self.t0 = t0; self.T = T; self.ss = np.asarray(ss, float); self.qs = np.asarray(qs, float)

    @property
    def duration(self): return self.b.duration

    def at(self, t):
        from movement_law.construct.traj import minjerk, minjerk_d
        if not (self.t0 <= t < self.t0 + self.T): return self.b.at(t)
        _, _, g, lab = self.b.at(t); x = (t - self.t0) / self.T; s = minjerk(x); sd = minjerk_d(x, self.T)
        k = int(np.clip(np.searchsorted(self.ss, s) - 1, 0, len(self.ss) - 2)); w = (s - self.ss[k]) / (self.ss[k + 1] - self.ss[k])
        q = self.qs[k] + w * (self.qs[k + 1] - self.qs[k]); dqds = (self.qs[k + 1] - self.qs[k]) / (self.ss[k + 1] - self.ss[k])
        return q, dqds * sd, g, lab


def _arc_swing(mp, q0, A, za, C, zc, u, pw, po, along, p, n=14):
    """IK along the overhand arc: position A -> C with an overhead bulge, pitch pw -> po on a lagged profile (wrist leads, then
    snaps). Returns (ss, qs, worst) solved each from the previous solution."""
    from movement_law.construct.traj import minjerk
    ss = np.linspace(0.0, 1.0, n + 1); q = np.asarray(q0, float); qs = []; worst = 0.0; lag = p["wrist_lag"]
    for s_ in ss:
        pos = A + (C - A) * s_; z = za + (zc - za) * s_ + p["oh_arc_h"] * 4 * s_ * (1 - s_)
        deg = pw + (po - pw) * minjerk(min(1.0, max(0.0, (s_ - lag) / (1 - lag))))
        kw = dict(approach=_pitched(u, deg)); kw.update(dict(grip_dir=_jaw_n(u, deg)) if along else {})
        qn, ep, ea = mp.solve_robust(q, np.array([*pos, z]), **kw); worst = max(worst, ep if ea <= 2e-2 else max(ep, 1.0))
        if qs and float(np.max(np.abs(np.asarray(qn) - qs[-1]))) > p["oh_max_step"]: worst = max(worst, 1.0)   # a wrist flip is not a swing
        q = qn; qs.append(np.array(q))
    return ss, qs, worst


def _planar_swing(mp, q0, A, za, C, zc, u, pw, po, p, n=14):
    """The same arc as _arc_swing, moving ONLY the chain hinges whose axes are normal to the throw plane (shoulder/elbow/wrist
    pitch), the rest frozen at the wind-up pose: a body whose full IK flips its wrist mid-snap can still swing in plane, so the
    hand cannot roll sideways. Solves (distance along u, height, finger pitch) by Newton on those joints. Returns (ss, qs, worst);
    worst = 1 when fewer than three in-plane joints exist or a target is out of reach/limits."""
    import mujoco
    from movement_law.construct.traj import minjerk
    m = mp.m; dd = mujoco.MjData(m); dd.qpos[:] = mp.qref; u3 = np.array([u[0], u[1], 0.0]); lat = np.cross([0.0, 0.0, 1.0], u3)
    q = np.asarray(q0, float).copy(); ss = np.linspace(0.0, 1.0, n + 1)

    def fk(qc):
        for j, v in zip(mp.joints, qc): dd.qpos[m.jnt_qposadr[j]] = v
        mujoco.mj_kinematics(m, dd); pt = mp.point_pos(dd); f = dd.xmat[mp.eb].reshape(3, 3) @ np.asarray(mp.axis, float)
        return np.array([float(pt @ u3), float(pt[2]), float(np.arctan2(f @ u3, -f[2]))])
    fk(q); al = [abs(float(dd.xaxis[j] @ lat)) if m.jnt_type[j] == 3 else 0.0 for j in mp.joints]
    P = [i for i in np.argsort(al)[::-1][:3] if al[i] > 0.98]
    if len(P) < 3: return ss, [q], 1.0
    rng = np.array([m.jnt_range[mp.joints[i]] if m.jnt_limited[mp.joints[i]] else (-np.inf, np.inf) for i in P])
    qs = []; worst = 0.0; lag = p["wrist_lag"]; a0, c0 = float(np.asarray(A) @ u3[:2]), float(np.asarray(C) @ u3[:2])
    for s_ in ss:
        deg = pw + (po - pw) * minjerk(min(1.0, max(0.0, (s_ - lag) / (1 - lag))))
        tgt = np.array([a0 + (c0 - a0) * s_, za + (zc - za) * s_ + p["oh_arc_h"] * 4 * s_ * (1 - s_), np.radians(deg)])
        for _ in range(40):
            x = fk(q); e = tgt - x; e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
            if np.linalg.norm(e[:2]) < 5e-4 and abs(e[2]) < 5e-3: break
            Jm = np.zeros((3, 3))
            for k, i in enumerate(P):
                qq = q.copy(); qq[i] += 1e-5; dx = fk(qq) - x; dx[2] = (dx[2] + np.pi) % (2 * np.pi) - np.pi; Jm[:, k] = dx / 1e-5
            dq = np.linalg.solve(Jm.T @ Jm + 1e-6 * np.eye(3), Jm.T @ (e * np.array([1.0, 1.0, 0.3])))
            q_new = q.copy(); q_new[P] = np.clip(q[P] + np.clip(dq, -0.3, 0.3), rng[:, 0], rng[:, 1]); q = q_new
        x = fk(q); e = tgt - x; e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
        worst = max(worst, float(np.linalg.norm(e[:2])) if abs(e[2]) <= 2e-2 else 1.0)
        if qs and float(np.max(np.abs(q - qs[-1]))) > p["oh_max_step"]: worst = 1.0
        qs.append(q.copy())
    return ss, qs, worst


def _qd_lim(mp, p):
    """Per-chain-joint speed limits: the real robot's published limit (realism.specs) where one exists, else oh_qd_max (toy bodies)."""
    import mujoco
    from movement_law.realism.specs import joint_speed_limits
    names = [mujoco.mj_id2name(mp.m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in mp.joints]
    return p["oh_spec_frac"] * np.array([v if v is not None else p["oh_qd_max"] for v in joint_speed_limits(mp.body.name, names)], float)   # plan below the rating: physics overshoots a little


def _whip_T(qw, qo, dist, p, lim):
    """Swing time so that no joint's min-jerk peak speed (1.875 dq / T; the lagged distal joint covers its dq in (1 - lag) T)
    exceeds its limit `lim` (the real robot's rated joint speed), and not shorter than oh_swing_s."""
    dq = np.abs(np.asarray(qo, float) - np.asarray(qw, float)); k = np.where(dist, 1.0 / (1.0 - p["wrist_lag"]), 1.0)
    return max(p["oh_swing_s"], 1.875 * float(np.max(dq * k / lim)))


def _planar_whip(mp, d, cands, u, z_sh, zg, L, p, r_aim, h):
    """Joint-space overhand whip for a body whose Cartesian arc flips its wrist: from a chain pose (among `cands`) whose hinges
    include >= 3 with axes normal to the throw plane, grid-search those joints for a wind-up (hand high over/behind the shoulder,
    fingers up) and a follow-through (hand out in front, fingers forward-down) such that the straight joint sweep between them
    keeps the fingers rotating forward (no wrap through straight-down-behind), stays above the grasp height and is free of self
    collision. Only in-plane joints move, so the hand cannot roll sideways. Among those, the pair whose swing (timed so no joint
    exceeds oh_qd_max) offers the farthest predicted ballistic landing from a release the gate allows (fingers forward of vertical
    by release_fwd_deg, within oh_whip_release_deg of the hand velocity) wins; it must beat r_aim by 10%. Returns
    (q_wind, q_out, distal_mask) or None."""
    import itertools, mujoco
    from .library import _SelfCheck
    from movement_law.construct.traj import minjerk, minjerk_d
    m = mp.m; dd = mujoco.MjData(m); dd.qpos[:] = mp.qref; u3 = np.array([u[0], u[1], 0.0]); lat = np.cross([0.0, 0.0, 1.0], u3)
    b = mp.base_xy(d); bx = float(np.asarray(b) @ np.asarray(u))
    def fk(qc):
        for j, v in zip(mp.joints, qc): dd.qpos[m.jnt_qposadr[j]] = v
        mujoco.mj_kinematics(m, dd); pt = mp.point_pos(dd); f = dd.xmat[mp.eb].reshape(3, 3) @ np.asarray(mp.axis, float)
        return float(pt @ u3) - bx, float(pt[2]), float(np.degrees(np.arctan2(f @ u3, -f[2]))) % 360.0
    chk = _SelfCheck(mp, d); g = p["oh_grid"]; mg = p["oh_lim_margin"]; qlim = _qd_lim(mp, p); rmax = [0.0]
    def rolled(q0):
        """q0 with the finger-axis (roll) hinge turned so the jaw axis lies in the throw plane (pads fore/aft: the held object
        cannot pivot about the pad normal during the whip); q0 itself when that is impossible or not asked for."""
        out = []
        if p["oh_jaw_along"] and mp.grip_axis is not None:
            fk(q0); f = dd.xmat[mp.eb].reshape(3, 3) @ np.asarray(mp.axis, float)
            for r, j in enumerate(mp.joints):
                if m.jnt_type[j] != 3 or abs(float(dd.xaxis[j] @ f)) < 0.98: continue
                for th in (np.pi / 2, -np.pi / 2):
                    q = np.array(q0, float); q[r] += th
                    if m.jnt_limited[j] and not (m.jnt_range[j][0] <= q[r] <= m.jnt_range[j][1]): continue
                    fk(q); g = dd.xmat[mp.eb].reshape(3, 3) @ np.asarray(mp.grip_axis, float)
                    if abs(float(g @ lat)) < 0.1: out.append(q); break
                if out: break
        return out + [np.array(q0, float)]
    for q0 in [qv for qc_ in cands for qv in rolled(qc_)]:
        fk(q0); al = [abs(float(dd.xaxis[j] @ lat)) if m.jnt_type[j] == 3 else 0.0 for j in mp.joints]
        P = sorted(i for i in np.argsort(al)[::-1][:3] if al[i] > 0.98)
        if len(P) < 3 or not all(m.jnt_limited[mp.joints[i]] for i in P): continue
        rg = [m.jnt_range[mp.joints[i]] for i in P]; W, O = [], []; dist0 = np.zeros(len(mp.joints), bool); dist0[P[-1]] = True
        for v in itertools.product(*[np.linspace(lo + mg, hi - mg, g) for lo, hi in rg]):
            q = np.array(q0, float); q[P] = v; x, z, pt = fk(q)
            if -0.35 * L <= x <= 0.15 * L and z >= z_sh + 0.25 * L and 150.0 <= pt <= 210.0: W.append(q)
            if x >= 0.6 * L and z_sh - 0.15 * L <= z <= z_sh + 0.3 * L and 50.0 <= pt <= 100.0: O.append(q)
        best = None; sf = np.sin(np.radians(p["release_fwd_deg"])); cm = np.cos(np.radians(p["oh_whip_release_deg"]))
        for qw in W[::max(1, len(W) // 60)]:
            for qo in O[::max(1, len(O) // 60)]:
                pts = [fk(qw + s_ * (qo - qw)) for s_ in np.linspace(0.0, 1.0, 13)]
                if min(t[1] for t in pts) < zg + 0.05 or np.max(np.abs(np.diff([t[2] for t in pts]))) > 40.0: continue
                if np.any(np.diff([t[2] for t in pts]) > 2.0): continue                 # the fingers only rotate forward
                qs_ = qw.copy(); qs_[P[-1]] = qo[P[-1]]
                if fk(qs_)[2] - pts[0][2] > -p["oh_snap_deg"]: continue                    # the wrist itself snaps the fingers forward
                T = _whip_T(qw, qo, dist0, p, qlim); rbest = 0.0
                for xt in np.linspace(p["oh_xt"][0], p["oh_xt"][1], 11):
                    s_ = minjerk(xt); sd = minjerk_d(xt, T); a, b2 = fk(qw + (s_ - 0.01) * (qo - qw)), fk(qw + (s_ + 0.01) * (qo - qw))
                    vx, vz = (b2[0] - a[0]) / 0.02 * sd, (b2[1] - a[1]) / 0.02 * sd; x, z, pt = fk(qw + s_ * (qo - qw)); fu, fz = np.sin(np.radians(pt)), -np.cos(np.radians(pt))
                    if fu < sf or vx <= 0 or (fu * vx + fz * vz) / np.hypot(vx, vz) < cm or np.degrees(np.arctan2(vz, vx)) < p["oh_min_launch_deg"]: continue
                    tf = (vz + np.sqrt(vz * vz + 2 * 9.81 * max(z - h, 0.0))) / 9.81
                    if x + vx * tf > rbest: rbest, xbest = x + vx * tf, xt
                rmax[0] = max(rmax[0], rbest)
                if rbest < p["oh_aim_factor"] * r_aim or (best is not None and rbest <= best[0]): continue
                if chk.segment_hits(qw, qo): continue
                best = (rbest, qw, qo, xbest, T)
        if best is not None:
            dist = np.zeros(len(mp.joints), bool); dist[P[-1]] = True; return best[1], best[2], dist, best[3], best[0]
    return rmax[0]


class OverhandReleaseRunner(FeedbackReleaseRunner):
    """FeedbackReleaseRunner that also waits until the fingers point within max_deg of the hand's velocity, so the object leaves
    off the fingertips along its flight direction (no drag over a jaw, no backspin)."""
    def __init__(self, *a, max_deg=45.0, fwd_deg=None, min_launch_deg=None, **k):
        super().__init__(*a, **k); self.cmax = np.cos(np.radians(max_deg)); self.sfwd = None if fwd_deg is None else np.sin(np.radians(fwd_deg))
        self.lmin = min_launch_deg

    def predict(self, x, v):
        d = self._d; R = d.xmat[self.mp.eb].reshape(3, 3); f = R @ np.asarray(self.mp.axis, float); f = f / np.linalg.norm(f); n = np.linalg.norm(v)
        if n < 1e-6 or float(f @ v) / n < self.cmax: return -np.inf
        if self.sfwd is not None and float(f[:2] @ self.u) < self.sfwd: return -np.inf     # the wrist has snapped: fingers forward of vertical
        if self.lmin is not None and np.degrees(np.arctan2(v[2], float(np.linalg.norm(v[:2])))) < self.lmin: return -np.inf   # not a downward dart
        return super().predict(x, v)

    def __call__(self, m, d):
        self._d = d; return super().__call__(m, d)


def _pitched(u, deg):
    """Approach direction pitched forward from straight down by deg toward the throw direction u (90 = fingers along u: the jaw
    mouth faces the throw, so the released object leaves through it instead of meeting the leading jaw)."""
    a = np.radians(deg); return (float(np.sin(a) * u[0]), float(np.sin(a) * u[1]), float(-np.cos(a)))


def build_throw(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]; mass = p["mass"] * p["_mass_scale"]
    mp0, m0, d0 = _probe_manip(body, _cube_scene(body, []))
    L = mp0.reach_length(d0); b = mp0.base_xy(d0); qc = mp0.chain_q(d0); zg0 = _grasp_z(mp0, h); pick = None
    for dz in p.get("swing_raise", (0.0, 0.1, 0.2, 0.3, 0.4)):                 # the declared swing height first; raised only when the
        for an in (0.0, 0.3, -0.3):                                            # body cannot hold the pitched pose there (Franka: shoulder
            u = np.array([np.cos(an), np.sin(an)])                             # high, horizontal reach only from ~0.6 m)
            for rf in (0.45, 0.5, 0.4):
                spot = b + rf * L * u; A = b + p["wind_frac"] * L * u; B = b + p["out_frac"] * L * u; ap = _pitched(u, p["pitch_deg"])
                if all(_reach_ok(mp0, qc, pt) for pt in [(*spot, zg0), (*spot, zg0 + 0.1)]) and \
                   all(_reach_ok(mp0, qc, pt, approach=ap) for pt in [(*A, p["z_wind"] + dz), (*B, p["z_out"] + dz)]): pick = (spot, A, B, u, dz); break
            if pick: break
        if pick: break
    if pick is None: raise RuntimeError("no reachable pick + swing line")
    spot, A, B, u, dz = pick; obj = spot + p["_dxy"]; p = dict(p, z_wind=p["z_wind"] + dz, z_out=p["z_out"] + dz)
    rf_floor = max([rf for rf in np.arange(0.3, 1.01, 0.02) if _reach_ok(mp0, qc, (*(b + rf * L * u), zg0))] or [0.0])
    r_min = rf_floor * L + p["margin"]                                          # farther than any top-down floor placement
    scene = _cube_scene(body, [("cube", (obj[0], obj[1], h), h, mass)])
    mp1, m1, d1 = _probe_manip(body, scene); zg = _grasp_z(mp1, h)
    wps = [(1.2, (*spot, zg + 0.1), "open", "pre-grasp"), (0.8, (*spot, zg), "open", "descend"), (0.6, None, "close", "close"),
           (0.8, (*spot, zg + 0.1), "close", "lift"), (1.0, (*A, p["z_wind"]), "close", "wind up", dict(approach=ap)), (0.3, None, "close", "steady"),
           (p["swing_s"], (*B, p["z_out"]), "close", "swing", dict(approach=ap)), (1.0, None, "open", "follow through")]
    r_aim = r_min + p["aim_margin"]; style = "straight"; whip = None
    if style == "straight" and p.get("overhand", True) and p.get("oh_whip", True):
        base, worst = _ik_plan(mp1, d1, wps[:4]); q_lift = base.segs[-1][1]
        cands = [q_lift] + [_ik_plan(mp1, d1, oh[0][:5])[0].segs[-1][1] for oh in _overhand(mp1, d1, spot, zg, b, u, L, p)][:6]
        z_sh = float(d1.xpos[int(mp1.m.jnt_bodyid[mp1.joints[0]])][2]); wh = _planar_whip(mp1, d1, cands, u, z_sh, zg, L, p, r_aim, h)
        if not isinstance(wh, tuple) and not p["oh_fallback"]:
            raise RuntimeError(f"no overhand throw beyond reach within the body's rated joint speeds: best predicted landing {wh:.2f} m < r_aim {r_aim:.2f} m")
        if isinstance(wh, tuple) and worst <= 2e-3:
            qw, qo, dist, x_rel, r_pred = wh; T = _whip_T(qw, qo, dist, p, _qd_lim(mp1, p))
            tw = max(1.5, 1.875 * float(np.max(np.abs(qw - q_lift) / (0.5 * _qd_lim(mp1, p)))))   # an unhurried wind-up (the grip is not tested here)
            base.add(tw, qw, "close", "wind up (in-plane joints, fingers up)").add(0.3, qw, "close", "steady")
            t_swing = base.duration; base.add(T, qo, "close", "overhand whip (wrist snaps forward last)").add(1.0, qo, "open", "follow through")
            plan = _WhipPlan(base, t_swing, T, qw, qo, dist, p["wrist_lag"]); style = "overhand_whip"; along = False; whip = dict(q_wind=np.round(qw, 3).tolist(), q_out=np.round(qo, 3).tolist(), t_swing=round(t_swing, 3), q_lift=np.round(q_lift, 3).tolist())
            from movement_law.construct.traj import minjerk as _mjk
            t_rel = t_swing + x_rel * T                                              # feed-forward: the planned best release point of the swing
            mk = lambda m, d: FeedbackReleaseRunner(Manip(body, m, d), plan, b, u, r_aim, h, t_rel - p["oh_rel_win"], t_rel)
            whip.update(t_release_plan=round(t_rel, 3), predicted_range=round(r_pred, 3), joint_speed_limits=np.round(_qd_lim(mp1, p), 3).tolist())
    for oh in (_overhand(mp1, d1, spot, zg, b, u, L, p) if p.get("overhand", True) and style == "straight" and p["oh_fallback"] else ()):
        if style == "overhand": break
        wo, i_sw, A, C, along, _pw = oh; plan, worst = _ik_plan(mp1, d1, wo)
        if worst <= 2e-3:
            style = "overhand"; t_swing = sum(w[0] for w in wo[:i_sw]); T = wo[i_sw][0]
            qa = plan.segs[i_sw - 1][1]; za, zc = wo[4][1][2], wo[6][1][2]; pw = oh[5]
            for along_try in ((along, False) if along else (False,)):
                ss, qs, w2 = _arc_swing(mp1, qa, np.asarray(A, float), za, np.asarray(C, float), zc, u, pw, p["oh_pitch_out"], along_try, p, n=p["oh_arc_n"])
                if w2 <= 3e-3: along = along_try; break
            if w2 > 3e-3: ss, qs, w2 = _planar_swing(mp1, qa, np.asarray(A, float), za, np.asarray(C, float), zc, u, pw, p["oh_pitch_out"], p, n=p["oh_arc_n"]); style = "overhand" if w2 <= 3e-3 else "straight"
            if w2 > 3e-3: continue
            else:
                worst = max(worst, w2); plan.segs[i_sw] = (plan.segs[i_sw][0], qs[-1], plan.segs[i_sw][2], plan.segs[i_sw][3])
                plan = _ArcPlan(plan, t_swing, T, ss, qs)
            rd = 180.0 if along else p["release_deg"]            # pads fore/aft: the object leaves the rear pad forward (gated on the snap instead)
            fd = p["release_fwd_deg"] if along else None
            mk = lambda m, d: OverhandReleaseRunner(Manip(body, m, d), plan, b, u, r_aim, h, t_swing + 0.3 * T, t_swing + T, max_deg=rd, fwd_deg=fd)
    if style == "straight" and p.get("overhand", True) and not p["oh_fallback"]:
        raise RuntimeError("no overhand throw for this body (whip plan unavailable)")
    if style == "straight":
        plan, worst = _ik_plan(mp1, d1, wps); t_swing = sum(w[0] for w in wps[:6])
        mk = lambda m, d: FeedbackReleaseRunner(Manip(body, m, d), plan, b, u, r_aim, h, t_swing, t_swing + p["swing_s"])
    goal = G.LandedBeyond(obj="cube", origin=tuple(b), u=tuple(u), r_min=r_min, half_angle_deg=p["half_angle_deg"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(mk), goal,
                   plan.duration + p["settle_s"], objects=("cube",), info=dict(spot=spot.tolist(), r_aim=r_aim, r_min=r_min, ik_err=worst, swing_raise=dz, style=style + ("+jaw_fore_aft" if style == "overhand" and along else ""), swing_s=float(T) if style != "straight" else p["swing_s"], whip=whip))


def _overhand(mp, d, spot, zg, b, u, L, p):
    """Overhand swing waypoints, or None when the body cannot hold them: wind up high over the shoulder with the fingers up and
    back (pitch p_wind), one fast swing forward to a follow-through point in front of the shoulder with the fingers forward and
    down (pitch p_out); the release is mid-swing, in front of the shoulder. Heights are relative to the first chain joint."""
    z_sh = float(d.xpos[int(mp.m.jnt_bodyid[mp.joints[0]])][2]); qc = mp.chain_q(d)
    for along in ((True, False) if p["oh_jaw_along"] and mp.grip_axis is not None else (False,)):
        yield from _overhand_try(mp, d, spot, zg, b, u, L, p, z_sh, qc, along)


def _jaw_n(u, deg):
    """Jaw (grip) axis in the throw plane, perpendicular to the fingers at pitch deg: along u for a top-down grasp, vertical with the
    fingers forward. The pads then face back/front through the swing, so the swing's acceleration presses the object into the
    rear pad (a palm behind a ball) instead of pulling it out of a pinch."""
    a = np.radians(deg); return (float(np.cos(a) * u[0]), float(np.cos(a) * u[1]), float(np.sin(a)))


def _overhand_try(mp, d, spot, zg, b, u, L, p, z_sh, qc, along):
    for dzw in p["oh_dz"]:
        for fa in p["oh_wind_frac"]:
            for pw in p["oh_pitch_wind"]:
                A = b + fa * L * u; C = b + p["oh_out_frac"] * L * u; za = z_sh + dzw; zc = z_sh + dzw - p["oh_drop"]
                aw, ao = _pitched(u, pw), _pitched(u, p["oh_pitch_out"])
                kw = (lambda deg: dict(grip_dir=_jaw_n(u, deg))) if along else (lambda deg: {})
                if _reach_ok(mp, qc, (*A, za), approach=aw, **kw(pw)) and _reach_ok(mp, qc, (*C, zc), approach=ao, **kw(p["oh_pitch_out"])) and \
                   (not along or _reach_ok(mp, qc, (*spot, zg), **kw(0.0))):
                    pk = kw(0.0)
                    wps = [(1.2, (*spot, zg + 0.1), "open", "pre-grasp", pk), (0.8, (*spot, zg), "open", "descend", pk), (0.6, None, "close", "close"),
                           (0.8, (*spot, zg + 0.1), "close", "lift", pk), (1.2, (*A, za), "close", "wind up (fingers up and back)", dict(approach=aw, **kw(pw))), (0.3, None, "close", "steady"),
                           (p["oh_swing_s"], (*C, zc), "close", "overhand swing (wrist snaps forward)", dict(approach=ao, **kw(p["oh_pitch_out"]))), (1.0, None, "open", "follow through")]
                    yield [w if w[4:] != ({},) else w[:4] for w in wps], 6, A, C, along, pw


register(Skill("throw_object", "impulse:release", "grasp", frozenset({"arm", "grasp", "stable_base"}), build_throw,
               "pick a cube, swing it and let go mid-swing so it comes to rest farther than any top-down floor placement the arm can make, in the throw direction",
               "tossing items into a bin or onto a far surface out of reach",
               defaults=dict(half=0.018, mass=0.04, wind_frac=0.3, out_frac=0.7, z_wind=0.3, z_out=0.3, swing_s=0.3, pitch_deg=90.0, aim_margin=0.03,
                             margin=0.05, half_angle_deg=30.0, settle_s=2.0, overhand=True, oh_jaw_along=True, oh_dz=(0.3, 0.2, 0.1, 0.0), oh_wind_frac=(0.1, 0.2, 0.3), oh_pitch_wind=(190.0, 170.0, 150.0), oh_pitch_out=70.0, oh_out_frac=0.8, oh_drop=0.05, oh_swing_s=0.35, wrist_lag=0.35, release_deg=45.0, release_fwd_deg=40.0, oh_arc_h=0.08, oh_arc_n=28, oh_max_step=0.6, oh_whip=True, oh_grid=22, oh_lim_margin=0.1, oh_qd_max=8.0, oh_whip_release_deg=90.0, oh_aim_factor=1.0, oh_rel_win=0.08, oh_xt=(0.3, 0.8), oh_fallback=False, oh_spec_frac=0.9, oh_min_launch_deg=-20.0, oh_snap_deg=30.0, offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(mass=(0.02, 0.06), half=(0.015, 0.02))))
