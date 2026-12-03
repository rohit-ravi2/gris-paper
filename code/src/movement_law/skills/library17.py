"""Generic skills, seventeenth set (step 5, new distinct behaviours; arm form). Same batch layout (builder + register with
generator ranges + tests/test_mlaw_library17.py).
  squeeze  contact:grasp:force     grasp  grip a compliant cube with a force inside a band, lift it and hold it there
  scoop    relocate:object:scoop  tool   grasp a dustpan-like tool by its handle post, push it under a ball, lift the ball on it
  regrasp  reorient:object:regrasp grasp pick a block across one pair of faces, set it down, re-grasp it across the other pair
Force control from the body's own actuators: a position-servo jaw pushes with kp * (ctrl - q) - kv * qd, so commanding
ctrl = q + F / kp (q measured every step) makes each jaw a force source of F. F is the band centre, ramped in. No contact or
object state is read by the controller; the goal measures the contact force."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register, ConstructionError
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner, add_pedestals, _grasp_z, work_surface


def _jaw_share(m, i):
    """Squeeze each jaw gets per unit force of actuator i, by virtual work over the closing mode of the finger joints it drives
    (joint or fixed-tendon transmission) together with the joints tied to them by active joint equalities (linear term):
    |moment . v| / sum|v|. 1 for one actuator per finger; 1/2 for one servo driving two mirrored or tendon-split fingers.
    Assumes prismatic fingers (unit lever)."""
    import mujoco
    g = float(m.actuator_gear[i][0]); j0 = int(m.actuator_trnid[i][0]); tt = int(m.actuator_trntype[i])
    if tt == int(mujoco.mjtTrn.mjTRN_JOINT): mom = {j0: g}
    elif tt == int(mujoco.mjtTrn.mjTRN_TENDON):
        a = int(m.tendon_adr[j0]); mom = {int(m.wrap_objid[a + k]): g * float(m.wrap_prm[a + k]) for k in range(int(m.tendon_num[j0]))
                                          if int(m.wrap_type[a + k]) == int(mujoco.mjtWrap.mjWRAP_JOINT)}
    else: return None
    if not mom: return None
    v = {next(iter(mom)): 1.0}; grew = True
    while grew:
        grew = False
        for e in range(m.neq):
            if int(m.eq_type[e]) != int(mujoco.mjtEq.mjEQ_JOINT) or not m.eq_active0[e]: continue
            j1, j2, c = int(m.eq_obj1id[e]), int(m.eq_obj2id[e]), float(m.eq_data[e][1])
            if j2 < 0 or c == 0.0: continue
            if j2 in v and j1 not in v: v[j1] = c * v[j2]; grew = True          # q1 = c q2 (+ const)
            elif j1 in v and j2 not in v: v[j2] = v[j1] / c; grew = True
    for j in mom:
        if j not in v: v[j] = 1.0                                              # uncoupled tendon joints: equal travel
    return abs(sum(mom[j] * v[j] for j in mom)) / sum(abs(x) for x in v.values())


class ForceGripRunner(PlanRunner):
    """PlanRunner whose 'close' grip is force-controlled: each closing actuator is commanded so its own force law yields s * F
    at every jaw toward the close direction, s ramping 0 -> 1 over ramp_s from the first 'close' step. Joint position servo:
    q + (s * F / share - kv qd) / kp, kv = 2 sqrt(kp M) critically damping the jaw (M = its dof inertia at qpos0), so a heavy jaw
    does not slam the object at first touch; the held force is unchanged (qd = 0). Otherwise (e.g. a tendon) the actuator's affine law force = g0 ctrl + b0 + b1 length is inverted
    at the measured length. share = _jaw_share (jaw force per unit actuator force)."""
    def __init__(self, mp, plan, force, ramp_s=0.6, damp=True):
        super().__init__(mp, plan); self.F = float(force); self.ramp = ramp_s; self.tc = None; self.damp = damp
        self.rows = []; m = mp.m
        for r in mp.fingers:
            sgn = 1.0 if mp.close_cmd[r.index] > mp.open_cmd[r.index] else -1.0; share = _jaw_share(m, r.index)
            if r.type == "position" and r.joint_id is not None and r.joint_id >= 0 and r.kp and share:
                kp = float(r.kp) * float(r.gear or 1.0); dof = int(m.jnt_dofadr[r.joint_id])
                kv = 2.0 * np.sqrt(kp * float(m.dof_M0[dof])) if self.damp else 0.0   # critical damping of the jaw servo
                self.rows.append(("joint", r.index, (int(m.jnt_qposadr[r.joint_id]), dof, kv), kp, sgn, r.ctrlrange, share))
                continue
            g0, b = float(m.actuator_gainprm[r.index][0]), m.actuator_biasprm[r.index]
            if not share or g0 == 0.0 or int(m.actuator_gaintype[r.index]) != 0 or any(float(x) != 0.0 for x in m.actuator_gainprm[r.index][1:3]):
                raise ConstructionError(f"force grip needs jaws with an invertible affine force law ({r.name}: {r.type})")
            self.rows.append(("affine", r.index, (g0, float(b[0]), float(b[1])), None, sgn, r.ctrlrange, share))

    def __call__(self, m, d):
        q, qd, g, _ = self.plan.at(d.time - self.t0)
        self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd))
        if g != "close": self.tc = None; self.mp.grip(d, g or "open"); return
        if self.tc is None: self.tc = float(d.time)
        s = min(1.0, (float(d.time) - self.tc) / self.ramp)
        for kind, i, a, kp, sgn, cr, share in self.rows:
            if kind == "joint":
                qa, dof, kv = a; F = self.F if share == 1.0 else self.F / share
                c = float(d.qpos[qa]) + (sgn * s * F - kv * float(d.qvel[dof])) / kp      # force + damping; no contact is read
            else:
                g0, b0, b1 = a; want = sgn * (1.0 if g0 > 0 else -1.0) * s * self.F / share
                c = (want - b0 - b1 * float(d.actuator_length[i])) / g0
            if cr: c = min(max(c, cr[0]), cr[1])
            d.ctrl[i] = c


def build_squeeze(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]; mass = p["mass"] * p["_mass_scale"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    z0 = work_surface(mp0, d0, _grasp_z(mp0, h)); spot = mp0.find_spot(d0, z0 + _grasp_z(mp0, h))
    if spot is None: raise RuntimeError("no top-down reachable spot for the object")
    obj = spot + p["_dxy"]; b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); yaw = float(np.arctan2(u[1], u[0]))
    def scene():
        sc = add_pedestals(Scene(body), z0, (spot,))
        return sc.add_box("cube", (obj[0], obj[1], z0 + h), h, mass=mass, friction=(1.2, 0.02, 0.001), solref=(p["softness"], 1.0),
                          quat=(np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)))
    mp1, m1, d1 = _probe_manip(body, scene); zg = z0 + _grasp_z(mp1, h); clear = p["clear"]
    wps = [(1.2, (*spot, zg + clear), "open", "pre-grasp"), (0.8, (*spot, zg), "open", "descend"), (0.8, None, "close", "squeeze"),
           (0.8, (*spot, zg + clear), "close", "lift"), (p["hold_s"] + 0.6, None, "close", "hold")]
    plan, worst = _ik_plan(mp1, d1, wps)
    F = 0.5 * (p["f_lo"] + p["f_hi"])
    goal = G.GripForceBand(obj="cube", f_lo=p["f_lo"], f_hi=p["f_hi"], lift=p["lift"], hold_s=p["hold_s"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: ForceGripRunner(Manip(body, m, d), plan, F)), goal,
                   plan.duration + 0.3, objects=("cube",), info=dict(spot=spot.tolist(), force_n=F, ik_err=worst, surface_z=z0))


register(Skill("squeeze", "contact:grasp:force", "grasp", frozenset({"arm", "grasp", "stable_base"}), build_squeeze,
               "grip a compliant cube with each jaw pushing a force inside a band (force control from the jaw servos' own gains), lift it and hold; a crushing grip fails",
               "handling fruit, cups, soft packages: enough grip to hold, not enough to crush",
               defaults=dict(half=0.018, mass=0.05, softness=0.02, f_lo=1.0, f_hi=2.0, lift=0.03, clear=0.08, hold_s=1.5,
                             offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(half=(0.015, 0.02), mass=(0.03, 0.08), f_lo=(0.8, 1.2))))


def _palm_room(mp, d, z_rel):
    """Height of the palm (effector body's own geoms) above the working point at a top-down pose (inf when none / no spot)."""
    from .library11 import posed
    from .library29 import _palm_above
    spot = mp.find_spot(d, z_rel)
    if spot is None: return np.inf
    q, ep, _ = mp.solve_robust(mp.chain_q(d), np.array([*spot, z_rel]))
    return _palm_above(mp, posed(mp, d, q, "close")) if ep < 5e-3 else np.inf


# ------------------------------------------------------------------ scoop a ball with a held tool
def build_scoop(body, p, dt, seed, pert):
    from .library11 import task_spot, _table
    from .library14 import _pitched
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); D, W, t, r = p["depth"], p["width"], 0.003, p["radius"]
    wh = max(p["wall_h"], 2 * r + 0.006)                                   # walls taller than the ball: it never reaches the hand
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zg_rel = t + wh + 0.006 + mp0.tip                                      # fingertips clear of the pan walls
    ph = zg_rel + min(0.012, _palm_room(mp0, d0, zg_rel) - p.get("palm_clear", 0.006))   # post top under the palm (bodies whose palm
    push = p["gap"] + 2 * r + p["stop_gap"] + p["press_in"]; up = p["lift"] + p["lift_extra"]  # hangs below the point: Franka -7 cm)
    def post(xy, u): return xy - u * (D / 2 + 0.008)
    def path(xy, u, z0):
        P = post(xy, u); E = P + u * push
        return [(*P, z0 + zg_rel + 0.1), (*P, z0 + zg_rel), (*E, z0 + zg_rel), (*E, z0 + zg_rel + up)]
    surface = lambda xy, u: (post(xy, u) - u * 0.03, xy + u * (D / 2 + push + 0.05), W / 2 + 0.05)
    res = task_spot(mp0, d0, path, surface, z_min=p["z_min"], radii=(0.4, 0.45, 0.35, 0.5))
    if res is None: raise RuntimeError("no reachable scoop spot")
    z0, spot, u = res; yaw = float(np.arctan2(u[1], u[0])); ball0 = spot + u * (D / 2 + p["gap"] + r); ball = ball0 + p["_dxy"]
    stop = ball0 + u * (r + p["stop_gap"] + 0.01); qy = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    def scene():
        sc = _table(Scene(body), "table", z0, post(spot, u) - u * 0.03, spot + u * (D / 2 + push + 0.05), W / 2 + 0.05) if z0 > 0 else Scene(body)
        sc.add_wall("stop", (stop[0], stop[1], z0 + 0.025), (0.01, W / 2 + 0.03, 0.025), quat=qy)        # a stop to scoop against
        sc.add_scoop("scoop", (spot[0], spot[1], z0), depth=D, width=W, wall_h=wh, t=t, post_h=ph, mass=p["tool_mass"], yaw=yaw)
        return sc.add_ball("ball", (ball[0], ball[1], z0 + r), r, mass=p["mass"] * p["_mass_scale"], friction=(0.8, 0.02, 0.0005))
    mp1, m1, d1 = _probe_manip(body, scene); zg = z0 + zg_rel; P = post(spot, u); E = P + u * push
    wps = [(1.2, (*P, zg + 0.1), "open", "pre-grasp"), (0.8, (*P, zg), "open", "descend"), (0.6, None, "close", "grasp handle"),
           (p["push_s"], (*E, zg + p["press"]), "close", "scoop"), (0.3, None, "close", "settle"),
           (p["lift_s"], (*(E - u * p["back_off"]), zg + up), "close", "lift + tilt", dict(approach=_pitched(u, p["tilt_deg"]))),     # fingertips forward = pan front up: the ball rolls to the back wall
           (p["hold_s"] + 0.5, None, "close", "hold")]
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.Scooped(obj="ball", tool="scoop", lift=p["lift"], hold_s=p["hold_s"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.3, objects=("ball", "scoop"), info=dict(spot=spot.tolist(), push_m=push, ik_err=worst, surface_z=z0))


register(Skill("scoop", "relocate:object:scoop", "tool", frozenset({"arm", "grasp", "stable_base"}), build_scoop,
               "grasp a dustpan-like tool by its handle post, push its blade along the surface under a ball and lift the ball riding on the tool (the robot never touches the ball)",
               "scooping loose items, serving with a spatula, picking up what a gripper cannot hold",
               defaults=dict(depth=0.07, width=0.07, wall_h=0.02, radius=0.015, mass=0.02, tool_mass=0.04, gap=0.03, stop_gap=0.002, press_in=0.003, back_off=0.015, tilt_deg=8.0, press=-0.002,
                             push_s=1.6, lift_s=1.2, lift=0.03, lift_extra=0.03, hold_s=1.0, z_min=0.0, offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(radius=(0.012, 0.018), mass=(0.01, 0.04), gap=(0.02, 0.04))))


# ------------------------------------------------------------------ regrasp: change the grasp relative to the object
def build_regrasp(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); hx, hy, hz = p["half_x"], p["half_y"], p["half_z"]; mass = p["mass"] * p["_mass_scale"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    if mp0.grip_axis is None: raise RuntimeError("regrasp needs a two-jaw effector")
    z0 = work_surface(mp0, d0, _grasp_z(mp0, hz)); spot = mp0.find_spot(d0, z0 + _grasp_z(mp0, hz))
    if spot is None: raise RuntimeError("no top-down reachable spot for the object")
    b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); yaw = float(np.arctan2(u[1], u[0])) + np.radians(p["yaw_deg"])
    ex = np.array([np.cos(yaw), np.sin(yaw), 0.0]); ey = np.array([-np.sin(yaw), np.cos(yaw), 0.0])     # the block's own x / y axes
    obj = spot + p["_dxy"]
    def scene():
        sc = add_pedestals(Scene(body), z0, (spot,))
        return sc.add_box("block", (obj[0], obj[1], z0 + hz), (hx, hy, hz), mass=mass, friction=(1.2, 0.02, 0.001), quat=(np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)))
    mp1, m1, d1 = _probe_manip(body, scene); zg = z0 + _grasp_z(mp1, hz); up = p["lift"] + p["lift_extra"]; c = p["clear"]
    A, B = dict(grip_dir=tuple(ex)), dict(grip_dir=tuple(ey))
    for gd in (ex, ey):
        if not _reach_ok_any(mp1, d1, (*spot, zg), gd): raise RuntimeError("jaw cannot be turned to both block axes here (no roll)")
    wps = [(1.2, (*spot, zg + c), "open", "pre-grasp 1", A), (0.8, (*spot, zg), "open", "descend 1", A), (0.6, None, "close", "grasp 1"),
           (0.8, (*spot, zg + up), "close", "lift 1", A), (p["first_hold_s"], None, "close", "hold 1"),
           (0.8, (*spot, zg + p["place_dz"]), "close", "set down", A), (0.5, None, "open", "release"),
           (0.6, (*spot, zg + c), "open", "retreat", A), (1.2, (*spot, zg + c), "open", "turn jaw", B),
           (0.8, (*spot, zg), "open", "descend 2", B), (0.6, None, "close", "grasp 2"),
           (0.8, (*spot, zg + up), "close", "lift 2", B), (p["hold_s"] + 0.6, None, "close", "hold 2")]
    plan, worst = _ik_plan(mp1, d1, wps)
    if worst > 5e-3: raise RuntimeError(f"regrasp plan unreachable (ik err {worst:.3f})")
    goal = G.Regrasped(obj="block", lift=p["lift"], hold_s=p["hold_s"], angle_deg=p["angle_deg"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.3, objects=("block",), info=dict(spot=spot.tolist(), ik_err=worst, surface_z=z0, block_yaw_deg=float(np.degrees(yaw))))


def _reach_ok_any(mp, d, pt, gd):
    q, ep, ea = mp.solve_robust(mp.chain_q(d), np.asarray(pt, float), grip_dir=tuple(gd)); return ep <= 2e-3 and ea <= 2e-2


register(Skill("regrasp", "reorient:object:regrasp", "grasp", frozenset({"arm", "grasp", "stable_base"}), build_regrasp,
               "pick a block across one pair of side faces, set it down, release, turn the jaw about the approach axis and grasp it across the other pair, then lift and hold",
               "changing a grasp to suit the next use: handing a tool handle-first, re-gripping before insertion or stacking",
               defaults=dict(half_x=0.02, half_y=0.017, half_z=0.02, mass=0.08, yaw_deg=20.0, lift=0.03, lift_extra=0.03, clear=0.1, place_dz=0.002,
                             first_hold_s=0.8, hold_s=1.0, angle_deg=60.0, offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(yaw_deg=(0.0, 40.0), mass=(0.05, 0.12), half_y=(0.015, 0.02))))
