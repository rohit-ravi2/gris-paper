"""Generic skills, eighth set: dexterous hands (palm-rooted multi-finger effectors; fingertips from construct.hand).

  finger_reach   bring each fingertip to its own target (per-finger IK from the start pose)      relocate:effector:fingertip
  finger_press   press one fingertip on a fixed pad with a force set from the joint torque limits  sustained_force:fingertip
"""
import numpy as np
from movement_law.scene import Scene
from movement_law.construct.traj import minjerk
from movement_law.construct import ik as IK
from movement_law.construct.hand import Hand
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .library import perturb, make_init, _mj

HAND = frozenset({"dex_hand"})


def _start(body):
    mj = _mj(); m = Scene(body).compile(); d = mj.MjData(m); mj.mj_forward(m, d); return m, d


def _self_contact(m, d, robot):
    for i in range(d.ncon):
        c = d.contact[i]
        if int(c.geom1) in robot and int(c.geom2) in robot: return True
    return False


def _sample_targets(body, m, hand, fingers, rng, p):
    """a collision-free finger configuration (each joint at u in [u_lo, u_hi] of its range) whose tips are >= min_move from the start."""
    mj = _mj(); d0 = mj.MjData(m); mj.mj_forward(m, d0); start = {f: hand.tip(d0, f) for f in fingers}; robot = set(body.robot_geoms(m))
    for _ in range(60):
        d = mj.MjData(m); d.qpos[:] = d0.qpos
        for f in fingers:
            for j in hand.fingers[f]["joints"]:
                lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-1.0, 1.0); d.qpos[m.jnt_qposadr[j]] = lo + rng.uniform(p["u_lo"], p["u_hi"]) * (hi - lo)
        mj.mj_forward(m, d)
        if _self_contact(m, d, robot): continue
        tg = {f: hand.tip(d, f) for f in fingers}
        if all(np.linalg.norm(tg[f] - start[f]) >= p["min_move"] for f in fingers): return tg, start
    raise RuntimeError("no collision-free finger configuration moves every tip min_move")


class _HandServo:
    """position/torque servo on the hand's finger actuators: min-jerk from the start to q_goal over [t0, t0+T], plus an optional
    joint torque feedforward (statics of a fingertip force)."""
    def __init__(self, body, m, d, q_goal_by_adr, t0, T, tau_ff_by_dof=None):
        from movement_law.construct.servo import JointServo
        rows = [r for r in body.actuators(m) if r.transmission == "joint"]
        self.sv = JointServo(body, m, d, rows=rows); self.q0 = self.sv.q(d); self.qg = np.array([q_goal_by_adr.get(int(a), self.q0[i]) for i, a in enumerate(self.sv.qadr)])
        self.ff = np.array([(tau_ff_by_dof or {}).get(int(v), 0.0) for v in self.sv.dof]); self.t0, self.T = t0, T

    def __call__(self, m, d):
        s = minjerk(np.clip((d.time - self.t0) / self.T, 0, 1)); self.sv.command(m, d, self.q0 + (self.qg - self.q0) * s, tau_ff=self.ff * s)


def build_finger_reach(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m, d0 = _start(body); hand = Hand(body, m, d0); fingers = list(hand.fingers) if p["fingers"] == "all" else list(p["fingers"])
    targets, start = _sample_targets(body, m, hand, fingers, rng, p)
    q = np.array(d0.qpos); goal_q = {}; errs = {}
    for f in fingers:
        F = hand.fingers[f]; qj, err, _ = IK.solve(m, q, F["joints"], ("bodypoint", F["distal"], F["tip_local"]), targets[f], iters=400)
        rr = np.random.default_rng(1000 + seed)
        for _ in range(8):                                   # deterministic restarts from random poses in range (only on a miss)
            if err <= p["ik_tol"]: break
            qs = np.array(q)
            for j in F["joints"]:
                lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-1.0, 1.0); qs[m.jnt_qposadr[j]] = rr.uniform(lo, hi)
            qj2, e2, _ = IK.solve(m, qs, F["joints"], ("bodypoint", F["distal"], F["tip_local"]), targets[f], iters=400)
            if e2 < err: qj, err = qj2, e2
        if err > p["ik_tol"]: raise RuntimeError(f"finger {f}: IK cannot reach its target (error {err:.4f} m)")
        for j, v in zip(F["joints"], qj): goal_q[int(m.jnt_qposadr[j])] = float(v)
        errs[f] = float(err)
    tips = [dict(body=hand.fingers[f]["distal"], local=[float(x) for x in hand.fingers[f]["tip_local"]], target=[float(x) for x in targets[f]], name=f) for f in fingers]
    goal = G.FingertipsAt(tips=tips, tol=p["tol"], hold_s=p["hold_s"])
    ctl = lambda m_, d_: _HandServo(body, m_, d_, goal_q, p["t_move"], p["move_s"])
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, p["t_move"] + p["move_s"] + p["hold_s"] + p["settle_s"],
                   info=dict(fingers=fingers, ik_err_m=errs, tip_moves_m={f: float(np.linalg.norm(targets[f] - start[f])) for f in fingers},
                             tip_axis_src={f: hand.fingers[f]["axis_src"] for f in fingers}))


register(Skill("finger_reach", "relocate:effector:fingertip", "none", HAND, build_finger_reach,
               "bring each fingertip (derived from the distal link and its declared tip axis) to its own target: targets are the tips of a sampled collision-free finger pose, reached by per-finger IK from the start",
               "pre-shaping before a grasp, touch typing, pointing, placing fingertips on contact sites",
               defaults=dict(fingers="all", u_lo=0.25, u_hi=0.75, min_move=0.02, ik_tol=0.002, tol=0.005, hold_s=0.5, t_move=0.2, move_s=1.2, settle_s=0.8,
                             push_frac=0.0, noise_rad=0.0),
               perturbations=("nominal",), version="1", ranges=dict(u_lo=(0.15, 0.3), u_hi=(0.65, 0.85))))


def _rot_z_to(v):
    """quaternion (w, x, y, z) rotating +z onto unit vector v."""
    z = np.array([0.0, 0.0, 1.0]); v = v / np.linalg.norm(v); c = float(z @ v)
    if c < -0.999999: return (0.0, 1.0, 0.0, 0.0)
    ax = np.cross(z, v); s = np.sqrt((1 + c) * 2); return (s / 2, ax[0] / s, ax[1] / s, ax[2] / s)


def build_finger_press(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m, d0 = _start(body); hand = Hand(body, m, d0)
    f = p["finger"] if p["finger"] in hand.fingers else ("index" if "index" in hand.fingers else sorted(hand.fingers)[0])
    F = hand.fingers[f]; js = F["joints"]; adr = [int(m.jnt_qposadr[j]) for j in js]; q0 = np.array(d0.qpos)
    robot = set(body.robot_geoms(m))
    # contact pose: the finger joints at frac of the way to u_press of their ranges (one direction: toward the far range end from the start)
    best = None
    for u in np.linspace(p["u_press"], 0.15, 8):
        qc = np.array(q0)
        for j, a in zip(js, adr):
            lo, hi = m.jnt_range[j]; far = hi if abs(hi - q0[a]) >= abs(lo - q0[a]) else lo; qc[a] = q0[a] + u * (far - q0[a])
        dc = mj.MjData(m); dc.qpos[:] = qc; mj.mj_forward(m, dc)
        if _self_contact(m, dc, robot): continue
        pc = hand.tip(dc, f); qe = q0 + (qc - q0) * 0.98; de = mj.MjData(m); de.qpos[:] = qe; mj.mj_forward(m, de); v = pc - hand.tip(de, f)
        if np.linalg.norm(pc - hand.tip(d0, f)) >= p["min_move"] and np.linalg.norm(v) > 1e-6: best = (qc, dc, pc, v / np.linalg.norm(v)); break
    if best is None: raise RuntimeError(f"finger {f}: no collision-free contact pose min_move from the start")
    qc, dc, pc, n_in = best
    # force: the largest tip force along n_in the joint torque limits allow (J^T f n <= rated on every finger joint), times f_frac
    jac = np.zeros((3, m.nv)); mj.mj_jac(m, dc, jac, None, pc, F["distal"]); dofs = [int(m.jnt_dofadr[j]) for j in js]
    rows = {r.joint_id: r for r in body.actuators(m) if r.transmission == "joint"}
    g = np.array([jac[:, v] @ n_in for v in dofs]); lim = np.array([(rows[j].rated if j in rows and rows[j].rated else 0.3) for j in js])
    fmax = float(np.min(lim / np.maximum(np.abs(g), 1e-9))); f_t = p["f_frac"] * fmax
    tau = {v: float(gi * f_t) for v, gi in zip(dofs, g)}
    half = (p["pad_half"], p["pad_half"], p["pad_thick"]); centre = pc + n_in * p["pad_thick"]
    goal = G.SustainedForce(target="pad", f_min=p["band"][0] * f_t, f_max=p["band"][1] * f_t, hold_s=p["hold_s"])
    def model():
        return Scene(body).add_wall("pad", centre, half, quat=_rot_z_to(-n_in)).compile(dt)
    # the true first-contact pose on the path (the link's mesh may meet the pad before the tip point does): sweep with the pad in place
    mp = model(); dp = mj.MjData(mp); padg = {g for g in range(mp.ngeom) if mp.geom(g).name == "pad"}; s_hit = None
    for s_ in np.linspace(0.3, 1.1, 161):
        dp.qpos[:] = q0 + (qc - q0) * s_; mj.mj_forward(mp, dp)
        if any((int(dp.contact[i].geom1) in padg or int(dp.contact[i].geom2) in padg) and dp.contact[i].dist <= 0 for i in range(dp.ncon)): s_hit = float(s_); break
    if s_hit is None: raise RuntimeError("the finger path never meets the pad")
    if s_hit < 0.3 + 1e-9: raise RuntimeError("the pad intersects the finger near its start")
    qc = q0 + (qc - q0) * s_hit
    ctl = lambda m_, d_: _HandServo(body, m_, d_, {a: float(qc[a]) for a in adr}, p["t_move"], p["move_s"], tau)
    return Episode(model, make_init(body, rng, p["_noise"]), Lazy(ctl), goal, p["t_move"] + p["move_s"] + p["hold_s"] + p["settle_s"],
                   info=dict(finger=f, force_target_n=f_t, force_max_n=fmax, contact=pc.tolist(), normal=(-n_in).tolist()))


register(Skill("finger_press", "sustained_force:fingertip", "fingertip", HAND, build_finger_press,
               "press one fingertip on a fixed pad placed on its flexion path, holding a force of f_frac of the largest tip force the finger joints' torque limits allow (statics feedforward J^T f)",
               "pressing a key or button with one finger, holding a contact for a tactile reading",
               defaults=dict(finger="index", u_press=0.5, min_move=0.015, f_frac=0.5, band=(0.5, 1.6), pad_half=0.015, pad_thick=0.004, hold_s=1.0,
                             t_move=0.2, move_s=1.0, settle_s=0.5, push_frac=0.0, noise_rad=0.0),
               perturbations=("nominal",), version="1", ranges=dict(f_frac=(0.35, 0.6), u_press=(0.35, 0.6))))
