"""Generic skills, thirty-sixth set (toward 150 behaviours: STRICT-keep candidates only). New path. MIT licence.

  spin_up  impart:angular_rate  tangential_strike  spin a free bar on a world axle up to a sustained rate by pushing it
           tangentially through a short sector, lifting clear over it between pushes, then let it spin. New end-state type: a
           sustained angular RATE (turn_lever / open_door / turn_knob end on an angle; strike ends on where a free object goes)."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .library import make_init


class _SpinScene(Scene):
    """Scene whose hinged bar (add_lever, vertical axle) is a spinner: a colliding tip mass at its end, the bar yawed to its start
    angle, and no inherited robot joint defaults (armature, frictionloss) on the axle. Spec edit only; MuJoCo compiles inertia."""
    def __init__(self, body, name, L, rt, mt, yaw0):
        super().__init__(body); self._sp = (name, L, rt, mt, yaw0)

    def spec(self):
        import mujoco as mj
        s = super().spec(); name, L, rt, mt, yaw0 = self._sp; b = s.find_body(name)
        if b is None: return s
        b.quat = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
        b.add_geom(name=f"{name}_tip", type=mj.mjtGeom.mjGEOM_SPHERE, size=[rt, 0, 0], pos=[L, 0, 0], mass=mt, rgba=[0.9, 0.5, 0.1, 1])
        for j in b.joints: j.armature = 0.0; j.frictionloss = 0.0
        return s


def _wrap(a): return float((a + np.pi) % (2 * np.pi) - np.pi)


class _Spin:
    """Approach plan, then a push cycle on the bar angle: WAIT (high, behind the sector start) -> LOWER once the bar has passed the
    sector start and is slower than rate_stop -> PUSH (effector at the bar's angle - its contact offset + press, angular speed
    <= v_push / r_p) to the sector end -> LIFT clear over the bar -> RETURN high -> WAIT."""
    def __init__(self, mp, plan, t_app, A, ql, qh, ja, da, th0, ths, the, dc, P, dt):
        self.mp = mp; self.plan = plan; self.t_app = t_app; self.A = A; self.ql = ql; self.qh = qh; self.ja = ja; self.da = da; self.th0 = th0
        self.ths = ths; self.the = the; self.dc = dc; self.P = P; self.dt = dt; self.st = "wait"; self.a = A[0]; self.h = 1.0; self.rp = P["r_p"]

    def q_at(self, a, h):
        a = float(np.clip(a, self.A[0], self.A[-1]))
        lo = np.array([np.interp(a, self.A, self.ql[:, k]) for k in range(self.ql.shape[1])]); hi = np.array([np.interp(a, self.A, self.qh[:, k]) for k in range(self.qh.shape[1])])
        return (1 - h) * lo + h * hi

    def __call__(self, m, d):
        t = float(d.time)
        if t < self.t_app:
            q, qd, g, _ = self.plan.at(t); self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd))
            if self.mp.fingers: self.mp.grip(d, "close")
            return
        P = self.P; thb = self.th0 + float(d.qpos[self.ja]); w = float(d.qvel[self.da]); psi = _wrap(thb - self.ths) % (2 * np.pi)
        bar_a = self.ths + psi; a_wait = self.A[0]; dz = P["v_z"] * self.dt / P["dz"]; da = P["v_push"] / self.rp * self.dt; dr = P["v_ret"] / self.rp * self.dt
        if self.st == "wait":
            self.a = max(a_wait, self.a - dr)
            phi = _wrap(thb - self.dc - a_wait) % (2 * np.pi)   # bar just cleared the waiting effector -> lower behind it at once
            if phi < P["catch"] + (self.ths - a_wait) and w < P["rate_stop"] and self.a <= a_wait + 1e-6: self.st = "lower"
        elif self.st == "lower":
            self.h = max(0.0, self.h - dz)
            self.a = max(self.a, min(self.a + da, bar_a - self.dc - P["follow_gap"]))   # close on the bar while descending behind it
            if self.h <= 0.0: self.st = "push"
        elif self.st == "push":
            self.a = self.a + da                 # sweep the sector at a set angular speed: the bar leaves at about v_push / r_p
            if self.a >= self.the - self.dc or psi > (self.the - self.ths) + P["catch"]: self.st = "lift"
        elif self.st == "lift":
            self.h = min(1.0, self.h + dz)
            if self.h >= 1.0: self.st = "wait"
        self.mp.servo.command(m, d, self.mp.to_servo(self.q_at(self.a, self.h)), np.zeros(len(self.mp.servo_joint)))
        if self.mp.fingers: self.mp.grip(d, "close")


def build_spin_up(body, p, dt, seed, pert):
    from .library import _probe_manip, _ik_plan, push_spot, perturb
    from .manip import Manip
    from .library33 import _lead_at
    import mujoco as mj
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); p = dict(p, rate_stop=p["stop_ratio"] * p["rate"]); L = p["length"]; rbar = 0.012; rp = p["r_p"]; sec = p["sector"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zb = max(p["bar_z"], 0.004 + rbar + 0.03)                            # bar centre height
    z_lo = zb + max(mp0.tip - p["finger_in"], 0.0); z_hi = zb + rbar + mp0.tip + p["lift_clear"]
    def arc_pts(xy, u, z0):
        thn = float(np.arctan2(-u[1], -u[0])); out = []
        for th in np.linspace(thn - sec / 2 - 0.6, thn + sec / 2 + 0.1, 5):
            c = xy + rp * np.array([np.cos(th), np.sin(th)]); out += [(c[0], c[1], z0 + z_lo), (c[0], c[1], z0 + z_hi)]
        return out
    z0, spot = push_spot(mp0, d0, z_lo, path=arc_pts, radii=(0.5, 0.45, 0.55, 0.4, 0.6), angles=(0.0,))
    if spot is None: raise RuntimeError("no reachable spot")
    b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); thn = float(np.arctan2(-u[1], -u[0]))
    ths, the = thn - sec / 2, thn + sec / 2; th0 = ths + p["start_in"]; zb += z0; z_lo += z0; z_hi += z0
    scene = lambda: _SpinScene(body, "spin", L, p["tip_r"], p["tip_mass"], th0).add_lever("spin", (spot[0], spot[1], zb), length=L, axis=(0, 0, 1), damping=p["damping"])
    model = lambda: scene().compile(dt)
    mp1, m1, d1 = _probe_manip(body, scene)
    has_jaw = mp1.grip_axis is not None
    def kw_at(th): return dict(grip_dir=(float(np.cos(th)), float(np.sin(th)), 0.0)) if has_jaw else {}   # jaw radial: across the push
    def pt(th, z): return np.array([spot[0] + rp * np.cos(th), spot[1] + rp * np.sin(th), z])
    # tangential lead in a clear pose well behind the sector start (the bar starts inside the sector)
    thp = ths - 0.6; q, e, _ = mp1.solve(mp1.chain_q(d1), pt(thp, z_lo), **kw_at(thp))
    if not np.isfinite(e) or e > 2e-3: has_jaw = False; q, e, _ = mp1.solve(mp1.chain_q(d1), pt(thp, z_lo))
    tng = np.array([-np.sin(thp), np.cos(thp)]); lead = _lead_at(mp1, d1, q, tng, zb + rbar); dc = (lead + rbar) / rp
    A = np.arange(ths - dc - p["wait_back"], the + 0.1, 0.04); ql, qh = [], []; worst = 0.0
    for th in A:
        q, e, _ = mp1.solve(q, pt(th, z_lo), **kw_at(th)); worst = max(worst, float(e)); ql.append(np.array(q))
    q = ql[0]
    for th in A:
        q, e, _ = mp1.solve(q, pt(th, z_hi), **kw_at(th)); worst = max(worst, float(e)); qh.append(np.array(q))
    if worst > 2e-3: raise RuntimeError(f"IK misses the push arc by {worst:.3f} m")
    kw0 = kw_at(A[0])
    wps = [(1.5, tuple(pt(A[0], z_hi + 0.05)), "close", "above the sector"), (1.0, tuple(pt(A[0], z_hi)), "close", "wait height"), (0.5, None, "close", "dwell")]
    plan, w2 = _ik_plan(mp1, d1, [w[:4] + (kw0,) if (kw0 and w[1] is not None) else w for w in wps])
    if w2 > 2e-3: raise RuntimeError(f"IK misses the approach by {w2:.3f} m")
    goal = G.SpinRate(obj="spin", joint="spin_hinge", rate=p["rate"], window_s=p["window_s"], touch_frac=p["touch_frac"])
    t_app = plan.duration; p = dict(p, dz=z_hi - z_lo)
    def ctrl(m, d):
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "spin_hinge")
        return _Spin(Manip(body, m, d), plan, t_app, A, np.array(ql), np.array(qh), m.jnt_qposadr[j], m.jnt_dofadr[j], th0, ths, the, dc, p, m.opt.timestep)
    return Episode(model, make_init(body, rng, p["_noise"]), Lazy(ctrl), goal, t_app + p["spin_s"], objects=("spin",),
                   info=dict(spot=spot.tolist(), jaw_radial=has_jaw, surface_z=z0, z_bar=zb, z_lo=z_lo, z_hi=z_hi, lead=lead, dc=dc, ik_err=worst))


register(Skill("spin_up", "impart:angular_rate", "tangential_strike", frozenset({"arm", "stable_base"}), build_spin_up,
               "spin a free bar on an axle up to a sustained rate with brief tangential pushes, lifting clear over it between pushes",
               "spinning up wheels, turntables, rotors or fans and leaving them running",
               defaults=dict(length=0.14, tip_r=0.015, tip_mass=0.05, damping=1e-4, bar_z=0.08, finger_in=0.015, lift_clear=0.02, r_p=0.1,
                             sector=1.0, start_in=0.25, wait_back=0.35, catch=1.0, press_ang=0.05, v_z=0.3, v_push=0.5, v_ret=0.4,
                             rate=2.0, stop_ratio=1.5, follow_gap=0.15, window_s=2.0, touch_frac=0.3, spin_s=10.0, offset_m=0.0, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "init_noise"), ranges=dict(rate=(1.8, 2.4), length=(0.12, 0.16))))
