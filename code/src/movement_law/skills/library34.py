"""Generic skills, thirty-fourth set (toward 150 behaviours: STRICT-keep candidates only). New path. MIT licence.

  pump_swing  excite:oscillation  intermittent_push  set a hanging pendulum (a bob on a light wire from a world hinge) swinging by
              pushing the bob only while it moves away from the robot, then let it swing. New end-state type: the object's oscillation amplitude
              (energy), not a pose or a joint angle. Nearest rows: strike/tap_sequence (impulse on a resting object; the end state is
              where it goes), turn_lever/open_door (hinged mechanism left at an angle), balance_object (keep an object still)."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .library import make_init


class _Pump:
    """Approach plan, then feedback pumping: with the bob at signed offset x_b (along u) and speed v_b, push (effector face at
    x_b + press, rate limited to v_push) while the bob moves away (v_b >= 0) until it is x_end past the bottom; otherwise wait just
    behind its next robot-side turning point, where it is slow enough to be caught. Pumping pauses while the recent amplitude is above amp_stop. The command is rate limited."""
    def __init__(self, mp, plan, t_app, grid_s, grid_q, jadr, dadr, a0, Lc, off, P, dt):
        self.mp = mp; self.plan = plan; self.t_app = t_app; self.gs = grid_s; self.gq = grid_q; self.ja = jadr; self.da = dadr; self.a0 = a0
        self.Lc = Lc; self.off = off; self.P = P; self.dt = dt; self.s = grid_s[0]; self.amp = 0.0

    def q_at(self, s):
        s = float(np.clip(s, self.gs[0], self.gs[-1])); return np.array([np.interp(s, self.gs, self.gq[:, k]) for k in range(self.gq.shape[1])])

    def __call__(self, m, d):
        t = float(d.time)
        if t < self.t_app:
            q, qd, g, _ = self.plan.at(t); self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd))
            if self.mp.fingers: self.mp.grip(d, "close")
            return
        P = self.P; phi = float(d.qpos[self.ja]) - self.a0; w = float(d.qvel[self.da])
        x_b = -self.Lc * np.sin(phi); v_b = -self.Lc * w * np.cos(phi)
        self.amp = max(abs(phi), self.amp * np.exp(-self.dt / P["amp_tau"]))
        x_end = P["end_frac"] * self.Lc * np.sin(P["amp"])
        push = self.amp < P["amp_stop"] and v_b >= -P["v_eps"] and x_b <= x_end
        # wait just behind the bob's next turning point on the robot side (where it is slow), never nearer than gap to the rest
        # line and never beyond the grid (grid_s is in bob-surface coordinates; grid_s[0] = the farthest wait, sized for amp_stop)
        s_w = max(self.gs[0], -self.Lc * np.sin(min(self.amp, P["amp_stop"])) * P["wait_margin"] - P["gap"])
        s_t = (x_b + P["press"]) if push else s_w
        up = (P["v_push"] if push else P["v_max"]) * self.dt; dn = P["v_max"] * self.dt   # a slow push meters the energy per stroke
        self.s = float(np.clip(s_t, self.s - dn, self.s + up))
        self.mp.servo.command(m, d, self.mp.to_servo(self.q_at(self.s)), np.zeros(len(self.mp.servo_joint)))
        if self.mp.fingers: self.mp.grip(d, "close")


class _PendScene(Scene):
    """Scene with a bob pendulum: the scene's hinged bar (add_lever) re-built in the spec as a light visual wire and a colliding
    sphere bob at its end, hanging at qpos 0 in the vertical plane that contains u. Inertia and collision bounds are compiled by
    MuJoCo from these geoms (no hand-set constants). The joint gets no inherited robot defaults (armature, frictionloss)."""
    def __init__(self, body, name, Lb, rb, mb, yaw):
        super().__init__(body); self._pd = (name, Lb, rb, mb, yaw)

    def spec(self):
        import mujoco as mj
        s = super().spec(); name, Lb, rb, mb, yaw = self._pd; b = s.find_body(name)
        if b is None: return s
        qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]); qy = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]); q = np.zeros(4)
        mj.mju_mulQuat(q, qz, qy); b.quat = list(q)       # yaw to u, then pitch +pi/2 takes the wire's +x straight down
        for g in b.geoms:
            g.contype = 0; g.conaffinity = 0; g.mass = 1e-4
            if g.name == name: g.size = [0.003, 0, 0]
        b.add_geom(name=f"{name}_bob", type=mj.mjtGeom.mjGEOM_SPHERE, size=[rb, 0, 0], pos=[Lb, 0, 0], mass=mb, rgba=[0.9, 0.5, 0.1, 1])
        for j in b.joints: j.armature = 0.0; j.frictionloss = 0.0
        return s


def build_pump_swing(body, p, dt, seed, pert):
    from .library import _probe_manip, _ik_plan, push_spot, perturb
    from .manip import Manip
    from .library33 import _lead_at
    import mujoco as mj
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); p = dict(p, amp_stop=p["amp"] * p["stop_ratio"])
    rb = p["bob_r"]; Lb = p["length"]                                   # a bob on a light wire: only the bob can be touched
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zrel = max(p["contact_z"], 0.004 + mp0.tip + 0.01 + rb)            # the bob clears the ground under the effector's fingers
    s_wait = -(Lb * np.sin(p["amp_stop"]) * p["wait_margin"] + p["gap"]); s_hi = p["end_frac"] * Lb * np.sin(p["amp"]) + p["press"] + 0.02
    path = lambda xy, u, z0: [(*(xy + u * (s_wait - 0.05)), z0 + zrel + rb + mp0.tip + p["over_bob"]), (*(xy + u * (s_wait - 0.05)), z0 + zrel), (*(xy + u * s_hi), z0 + zrel)]
    z0, spot = push_spot(mp0, d0, zrel, path=path, radii=(0.5, 0.45, 0.55, 0.4, 0.6), angles=(0.0,))
    if spot is None: raise RuntimeError("no reachable spot")
    b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); yu = float(np.arctan2(u[1], u[0])); zc = z0 + zrel; zh = zc + Lb
    scene = lambda: _PendScene(body, "pend", Lb, rb, p["bob_mass"], yu).add_lever("pend", (spot[0], spot[1], zh), length=Lb, axis=(0, 1, 0), damping=p["damping"])
    model = lambda: scene().compile(dt)
    mp1, m1, d1 = _probe_manip(body, scene)
    # jaw axis across the push when the body has one (the hand's narrow side leads; Franka's hand is ~0.2 m along its jaw axis)
    n = np.array([-u[1], u[0], 0.0]); kw = dict(grip_dir=tuple(n)) if mp1.grip_axis is not None else {}
    def line(kw):
        # the effector lead first, in a clear pose behind the bob, then the point grid that puts the effector FACE on [s_wait, s_hi]
        # (bob-surface coordinates), solved continuously from the wait end
        q, e, _ = mp1.solve(mp1.chain_q(d1), np.array([*(spot + u * (s_wait - p["probe_back"])), zc]), **kw)
        if not np.isfinite(e) or e > 2e-3: return None
        lead = _lead_at(mp1, d1, q, u, zc + rb); gs = np.arange(s_wait, s_hi + 0.0051, 0.005); qs = []; worst = 0.0
        for s in gs:
            q, e, _ = mp1.solve(q, np.array([*(spot + u * (s - lead - rb)), zc]), **kw); worst = max(worst, float(e)); qs.append(np.array(q))
        return lead, gs, np.array(qs), worst
    res = line(kw) if kw else None
    if res is None or res[3] > 2e-3: res = line({}); kw = {}
    if res is None: raise RuntimeError("no clear pose behind the bob to measure the effector lead")
    lead, gs, gq, worst = res
    if worst > 2e-3: raise RuntimeError(f"IK misses the push line by {worst:.3f} m")
    wait_pt = spot + u * (gs[0] - lead - rb)
    wps = [(1.5, (*wait_pt, zc + rb + mp1.tip + p["over_bob"]), "close", "above the bob"), (1.5, (*wait_pt, zc), "close", "lower behind the bob"), (0.5, None, "close", "dwell")]
    plan, w2 = _ik_plan(mp1, d1, [w[:4] + (kw,) if (kw and w[1] is not None) else w for w in wps])
    if w2 > 2e-3: raise RuntimeError(f"IK misses the approach by {w2:.3f} m")
    goal = G.SwingPumped(obj="pend", joint="pend_hinge", amp=p["amp"], window_s=p["window_s"], touch_frac=p["touch_frac"])
    t_app = plan.duration
    def ctrl(m, d):
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "pend_hinge")
        return _Pump(Manip(body, m, d), plan, t_app, gs, gq, m.jnt_qposadr[j], m.jnt_dofadr[j], float(d.qpos[m.jnt_qposadr[j]]), Lb, 0.0, p, m.opt.timestep)
    return Episode(model, make_init(body, rng, p["_noise"]), Lazy(ctrl), goal, t_app + p["pump_s"], objects=("pend",),
                   info=dict(spot=spot.tolist(), jaw_across=bool(kw), surface_z=z0, zc=zc, lead=lead, ik_err=worst, s_wait=float(gs[0])))


register(Skill("pump_swing", "excite:oscillation", "intermittent_push", frozenset({"arm", "stable_base"}), build_pump_swing,
               "set a hanging pendulum swinging by pushing it only while it moves away, then leave it swinging (amplitude on both sides, mostly untouched)",
               "exciting a passive dynamic system to a target energy (swings, bells, hanging loads) with brief contacts",
               defaults=dict(length=0.3, bob_r=0.02, bob_mass=0.06, over_bob=0.03, contact_z=0.1, damping=0.0004, amp=0.25, stop_ratio=1.25, amp_tau=1.5, end_frac=1.2,
                             press=0.012, gap=0.006, wait_margin=1.0, probe_back=0.08, v_eps=0.02, v_max=0.8, v_push=0.7, window_s=2.0, touch_frac=0.4, pump_s=9.0,
                             offset_m=0.0, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "init_noise"), ranges=dict(amp=(0.2, 0.3), length=(0.26, 0.34))))
