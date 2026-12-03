"""Generic skills, thirty-fifth set (toward 150 behaviours: STRICT-keep candidates only). New path. MIT licence.

  damp_swing  absorb_momentum:oscillation  brake_push  a pendulum (a bob on a light wire from a world hinge) starts swinging; bring
              it to rest by braking the bob only while it moves toward the effector, then RELEASE it at rest. New end-state type: a
              constrained object's oscillation energy removed. Nearest rows: catch_object (absorbs a FREE object by grasping it),
              land/perch (absorb the robot's own momentum), balance_object (keeps a resting object still), pump_swing (the inverse)."""
import numpy as np
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .library import make_init


class _Damp:
    """Approach plan (outside the swing), then braking: while the bob moves toward the effector (v_b < 0) command the face to
    x_b + press but retreat no faster than v_brake (the bob runs into a slowly yielding effector: a damper); otherwise advance
    toward the rest line, never nearer the bob than gap (no push, no energy added). Once the swing has stayed below release_amp for
    release_s, back away slowly (v_release) and leave it hanging."""
    def __init__(self, mp, plan, t_app, gs, gq, ja, da, Lb, P, dt, bob=-1, robot=frozenset()):
        self.bob = bob; self.robot = robot; self.mp = mp; self.plan = plan; self.t_app = t_app; self.gs = gs; self.gq = gq; self.ja = ja; self.da = da; self.Lb = Lb; self.P = P
        self.dt = dt; self.s = gs[0]; self.amp = 1.0; self.quiet = 0.0; self.release = False; self.off = 0.0; self.was_touch = False

    def _touching(self, m, d):
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == self.bob and int(m.geom_bodyid[g2]) in self.robot) or (g2 == self.bob and int(m.geom_bodyid[g1]) in self.robot): return True
        return False

    def q_at(self, s):
        s = float(np.clip(s, self.gs[0], self.gs[-1])); return np.array([np.interp(s, self.gs, self.gq[:, k]) for k in range(self.gq.shape[1])])

    def __call__(self, m, d):
        t = float(d.time)
        if t < self.t_app:
            q, qd, g, _ = self.plan.at(t); self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd))
            if self.mp.fingers: self.mp.grip(d, "close")
            return
        P = self.P; phi = float(d.qpos[self.ja]); w = float(d.qvel[self.da])
        x_b = -self.Lb * np.sin(phi); v_b = -self.Lb * w * np.cos(phi)
        self.amp = max(abs(phi), self.amp * np.exp(-self.dt / P["amp_tau"]))
        self.quiet = self.quiet + self.dt if self.amp < P["release_amp"] else 0.0
        if self.quiet >= P["release_s"]: self.release = True
        if self.release:
            s_t = self.gs[0]; up, dn = 0.0, P["v_release"] * self.dt
        elif v_b < -P["v_eps"]:
            s_t = x_b + P["press"]; up, dn = 0.0, P["v_brake"] * self.dt          # braking only yields: it never pushes the bob back out
        elif self._touching(m, d):
            # touching outside a braking stroke means the effector is holding the bob off its rest (servo offset, lead error):
            # yield until it is free, so nothing is ever pushed or held
            s_t = self.s - 1.0; up, dn = 0.0, P["v_release"] * self.dt; self.was_touch = True
        else:
            if self.was_touch and abs(v_b) < P["v_slow"]:   # only a contact the YIELD ended (bob nearly still), not one it swung out of
                # contact was just lost at self.s: the real face sits there, so never advance past one gap behind it again
                # (a self-calibration of the commanded face against the observed contact; it only ever moves the line back)
                self.off = min(self.off, (self.s - P["gap"]) - (-P["gap"]))
            self.was_touch = False
            s_t = min(-P["gap"], x_b - P["gap"]) + self.off; up, dn = P["v_adv"] * self.dt, P["v_adv"] * self.dt
        self.s = float(np.clip(s_t, self.s - dn, self.s + up))
        self.mp.servo.command(m, d, self.mp.to_servo(self.q_at(self.s)), np.zeros(len(self.mp.servo_joint)))
        if self.mp.fingers: self.mp.grip(d, "close")


def build_damp_swing(body, p, dt, seed, pert):
    from .library import _probe_manip, _ik_plan, push_spot, perturb
    from .manip import Manip
    from .library33 import _lead_at
    from .library34 import _PendScene
    from movement_law.scene import Scene
    import mujoco as mj
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); rb = p["bob_r"]; Lb = p["length"]; A0 = p["amp0"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zrel = max(p["contact_z"], 0.004 + mp0.tip + 0.01 + rb)
    s_far = -(Lb * np.sin(A0) * 1.1 + p["gap"] + p["outside"]); s_hi = p["press"] + 0.02
    path = lambda xy, u, z0: [(*(xy + u * (s_far - 0.05)), z0 + zrel + rb + mp0.tip + p["over_bob"]), (*(xy + u * (s_far - 0.05)), z0 + zrel), (*(xy + u * s_hi), z0 + zrel)]
    z0, spot = push_spot(mp0, d0, zrel, path=path, radii=(0.5, 0.45, 0.55, 0.4, 0.6), angles=(0.0,))
    if spot is None: raise RuntimeError("no reachable spot")
    b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); yu = float(np.arctan2(u[1], u[0])); zc = z0 + zrel; zh = zc + Lb
    scene = lambda: _PendScene(body, "pend", Lb, rb, p["bob_mass"], yu).add_lever("pend", (spot[0], spot[1], zh), length=Lb, axis=(0, 1, 0), damping=p["damping"])
    model = lambda: scene().compile(dt)
    mp1, m1, d1 = _probe_manip(body, scene)
    n = np.array([-u[1], u[0], 0.0]); kw = dict(grip_dir=tuple(n)) if mp1.grip_axis is not None else {}
    def line(kw):
        q, e, _ = mp1.solve(mp1.chain_q(d1), np.array([*(spot + u * (s_far - p["probe_back"])), zc]), **kw)
        if not np.isfinite(e) or e > 2e-3: return None
        lead = _lead_at(mp1, d1, q, u, zc + rb); gs = np.arange(s_far, s_hi + 0.0051, 0.005); qs = []; worst = 0.0
        for s in gs:
            q, e, _ = mp1.solve(q, np.array([*(spot + u * (s - lead - rb)), zc]), **kw); worst = max(worst, float(e)); qs.append(np.array(q))
        return lead, gs, np.array(qs), worst
    res = line(kw) if kw else None
    if res is None or res[3] > 2e-3: res = line({}); kw = {}
    if res is None: raise RuntimeError("no clear pose behind the bob to measure the effector lead")
    lead, gs, gq, worst = res
    if worst > 2e-3: raise RuntimeError(f"IK misses the brake line by {worst:.3f} m")
    wait_pt = spot + u * (gs[0] - lead - rb)
    wps = [(1.5, (*wait_pt, zc + rb + mp1.tip + p["over_bob"]), "close", "above, outside the swing"), (1.5, (*wait_pt, zc), "close", "lower outside the swing"), (0.5, None, "close", "dwell")]
    plan, w2 = _ik_plan(mp1, d1, [w[:4] + (kw,) if (kw and w[1] is not None) else w for w in wps])
    if w2 > 2e-3: raise RuntimeError(f"IK misses the approach by {w2:.3f} m")
    w0 = float(np.sqrt(2 * 9.81 * (1 - np.cos(A0)) / Lb))               # released from the bottom with the speed of an A0 swing
    base_init = make_init(body, rng, p["_noise"])
    def init(m, d):
        base_init(m, d); j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "pend_hinge"); d.qvel[m.jnt_dofadr[j]] = w0; mj.mj_forward(m, d)
    goal = G.SwingDamped(obj="pend", joint="pend_hinge", amp0_min=p["amp0_min_frac"] * A0, start_s=p["start_s"], eps=p["eps"], hold_s=p["hold_s"])
    t_app = plan.duration
    def ctrl(m, d):
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "pend_hinge")
        from .library import _robot_bodies
        return _Damp(Manip(body, m, d), plan, t_app, gs, gq, m.jnt_qposadr[j], m.jnt_dofadr[j], Lb, p, m.opt.timestep,
                     bob=mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "pend_bob"), robot=frozenset(_robot_bodies(m, body)))
    return Episode(model, init, Lazy(ctrl), goal, t_app + p["damp_s"], objects=("pend",),
                   info=dict(spot=spot.tolist(), jaw_across=bool(kw), surface_z=z0, zc=zc, lead=lead, ik_err=worst, s_far=float(gs[0]), w0=w0))


register(Skill("damp_swing", "absorb_momentum:oscillation", "brake_push", frozenset({"arm", "stable_base"}), build_damp_swing,
               "bring a swinging pendulum to rest by braking its bob only while it swings toward the effector, then release it hanging still",
               "stopping swinging hanging loads, doors or pendula without grasping them",
               defaults=dict(length=0.3, bob_r=0.02, bob_mass=0.06, over_bob=0.03, contact_z=0.1, damping=0.0004, amp0=0.3, amp0_min_frac=0.8,
                             start_s=1.5, eps=0.02, hold_s=1.5, amp_tau=1.0, release_amp=0.012, release_s=1.0, press=0.006, gap=0.003,
                             outside=0.02, probe_back=0.08, v_eps=0.005, v_adv=0.3, v_brake=0.1, v_release=0.03, v_slow=0.01, damp_s=11.0,
                             offset_m=0.0, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "init_noise"), ranges=dict(amp0=(0.25, 0.35), length=(0.26, 0.34))))
