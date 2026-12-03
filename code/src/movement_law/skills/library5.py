"""Generic skills, fifth set: arm cells on a stable base. track_target (moving point), hold_payload, unstack, stack_tower, sort,
tap_sequence, draw_line, press_button, reach_around. Spots, heights and paths come from the body's derived reach envelope and
top-down IK (never fitted); declared constants live in each skill's defaults (part of its version)."""
import numpy as np
from movement_law.scene import Scene
from movement_law.construct.traj import Plan
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, PlanRunner, _probe_manip, _probe_contact, _ik_plan, _cube_scene, _grasp_z, GRASP_DEFAULTS, work_surface, add_pedestals

ARM = frozenset({"arm", "stable_base"}); GRASP = frozenset({"arm", "grasp", "stable_base"}); EFF = frozenset({"effector", "stable_base"})
RINGS = dict(radii=(0.5, 0.55, 0.45, 0.6, 0.4), angles=(0.0, 0.5, -0.5, 0.9, -0.9, 0.25, -0.25, 1.2, -1.2))


def _spots(mp, d, z, n, min_sep=0.11, radii=RINGS["radii"], angles=RINGS["angles"]):
    """n distinct top-down reachable floor spots, >= min_sep apart (first found on the rings)."""
    L = mp.reach_length(d); b = mp.base_xy(d); out = []
    for rf in radii:
        for an in angles:
            xy = b + rf * L * np.array([np.cos(an), np.sin(an)])
            if any(np.linalg.norm(xy - o) < min_sep for o in out): continue
            if mp.find_spot(d, z, radii=(rf,), angles=(an,)) is not None: out.append(xy)
            if len(out) == n: return out
    raise RuntimeError(f"found {len(out)} of {n} reachable spots")


def _pp(src, zg, dst, zp, clear):
    """pick at src (grasp height zg), place at dst (height zp): waypoint list for _ik_plan."""
    return [(1.0, (src[0], src[1], zg + clear), "open", "pre-grasp"), (0.8, (src[0], src[1], zg), "open", "descend"), (0.6, None, "close", "close"),
            (0.8, (src[0], src[1], zg + clear), "close", "lift"), (1.2, (dst[0], dst[1], zp + clear), "close", "transfer"),
            (0.8, (dst[0], dst[1], zp), "close", "set down"), (0.5, None, "open", "release"), (0.6, (dst[0], dst[1], zp + clear), "open", "retreat")]


class SampledRunner:
    """Follow a joint path sampled at fixed times (linear interpolation, finite-difference velocity feedforward) after a Plan."""
    def __init__(self, mp, plan, t_path, qs):
        self.mp = mp; self.plan = plan; self.t = np.asarray(t_path); self.qs = np.asarray(qs); self.dt = float(self.t[1] - self.t[0])
        mp.servo.vel_ff = True      # the path's velocity feed-forward reaches position actuators too (without it they lag kv/kp behind)

    def __call__(self, m, d):
        t = float(d.time)
        if t < self.t[0]: q, qd, g, _ = self.plan.at(t)
        else:
            k = min(int((t - self.t[0]) / self.dt), len(self.t) - 2); s = min((t - self.t[k]) / self.dt, 1.0)
            q = self.qs[k] + (self.qs[k + 1] - self.qs[k]) * s; qd = (self.qs[k + 1] - self.qs[k]) / self.dt if t < self.t[-1] else 0 * q
        self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd))


# ------------------------------------------------------------------ track a moving target
def build_track_target(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    mp, m0, d0 = _probe_manip(body, lambda: Scene(body))
    L = mp.reach_length(d0); r = p["radius_frac"] * L; c0 = mp.point_pos(d0); w = 2 * np.pi / p["period_s"]
    q0 = mp.chain_q(d0); best = None
    for off in ((0.15, 0.0, -0.15), (0.1, 0.1, -0.1), (0.0, 0.15, -0.1), (0.15, 0.0, 0.0), (0.0, 0.0, -0.2)):
        c = c0 + L * np.array(off) + np.r_[p["_dxy"], 0.0]
        pts = lambda t: c + r * np.array([np.cos(w * t), np.sin(w * t), 0.0])
        tt = np.arange(0.0, p["track_s"] + 1e-9, 0.02); qs = []; qq, err, _ = mp.solve(q0, pts(0.0), down=False); ok = err < 1e-3; q_first = qq
        for t in tt:
            if not ok: break
            qq, err, _ = mp.solve(qq, pts(t), down=False); ok = err < 1e-3; qs.append(qq)
        if ok: best = (c, pts, tt, qs, q_first); break
    if best is None: raise RuntimeError("no reachable tracking circle near the start pose")
    c, pts, tt, qs, q_first = best; T0 = p["approach_s"] + 0.5
    plan = Plan(q0).add(p["approach_s"], q_first, None, "approach").add(0.5, q_first, None, "wait")
    times = (T0 + tt).tolist(); P = [pts(t).tolist() for t in tt]
    goal = G.AllOf(G.EffectorTracking(times=times, points=P, t_start=T0 + p["warm_s"], t_end=T0 + p["track_s"], tol_rms=p["tol_rms"], tol_max=p["tol_max"]),
                   G.NoForbiddenContact())
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: SampledRunner(Manip(body, m, d), plan, T0 + tt, qs)), goal,
                   T0 + p["track_s"] + 0.1, info=dict(center=c.tolist(), radius=r, speed=r * w))


register(Skill("track_target", "relocate:effector:tracking", "none", EFF, build_track_target,
               "keep the effector on a target moving around a horizontal circle (radius = radius_frac x reach) within RMS and peak error bounds",
               "following a conveyor item, keeping a tool on a moving workpiece", defaults=dict(radius_frac=0.08, period_s=4.0, track_s=6.0, approach_s=1.5, warm_s=0.5,
               tol_rms=0.01, tol_max=0.025, offset_m=0.01, noise_rad=0.01), perturbations=("nominal", "offset", "init_noise"), ranges=dict(radius_frac=(0.05, 0.1), period_s=(3.5, 6.0))))


# ------------------------------------------------------------------ grasp family on several objects
def build_hold_payload(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]; mass = p["mass"] * p["_mass_scale"]
    mp0, m0, d0 = _probe_manip(body, _cube_scene(body, []))
    z0 = work_surface(mp0, d0, _grasp_z(mp0, h), clear=p["hold_h"] + 0.02)
    spot = mp0.find_spot(d0, z0 + _grasp_z(mp0, h), clear=p["hold_h"] + 0.02)
    if spot is None: raise RuntimeError("no reachable spot to lift a payload to the hold height")
    obj = spot + p["_dxy"]; scene = _cube_scene(body, [("cube", (obj[0], obj[1], z0 + h), h, mass)], z0, (spot,)); mp1, m1, d1 = _probe_manip(body, scene)
    zg = z0 + _grasp_z(mp1, h); hold = np.array([spot[0], spot[1], z0 + h + p["hold_h"]])
    wps = [(1.0, (spot[0], spot[1], zg + 0.08), "open", "pre-grasp"), (0.8, (spot[0], spot[1], zg), "open", "descend"), (0.6, None, "close", "close"),
           (1.5, (spot[0], spot[1], zg + p["hold_h"]), "close", "raise"), (p["hold_s"] + 0.5, None, "close", "hold")]
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.AllOf(G.ObjectHeld(obj="cube", lift=p["hold_h"] - p["tol"], hold_s=p["hold_s"]),
                   G.ObjectAt(obj="cube", target=hold.tolist(), tol=p["tol"], z_tol=p["tol"], released=False))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal, plan.duration + 0.2,
                   objects=("cube",), info=dict(hold=hold.tolist(), ik_err=worst))


register(Skill("hold_payload", "support:effector", "grasp", GRASP, build_hold_payload,
               "grasp a payload, raise it hold_h above the table and hold it at that pose against gravity for hold_s", "holding parts for assembly or inspection",
               defaults=dict(half=0.02, mass=0.15, hold_h=0.15, hold_s=2.0, tol=0.02, offset_m=0.01, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(mass=(0.08, 0.2), hold_h=(0.1, 0.2))))


def build_unstack(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]
    mp0, m0, d0 = _probe_manip(body, _cube_scene(body, []))
    z0 = work_surface(mp0, d0, _grasp_z(mp0, 3 * h))
    src, dst = _spots(mp0, d0, z0 + _grasp_z(mp0, 3 * h), 2, min_sep=p["min_sep"])
    obj = src + p["_dxy"]
    scene = _cube_scene(body, [("base_cube", (obj[0], obj[1], z0 + h), h, 0.3), ("cube", (obj[0], obj[1], z0 + 3 * h), h, p["mass"] * p["_mass_scale"])], z0, (src, dst))
    mp1, m1, d1 = _probe_manip(body, scene)
    plan, worst = _ik_plan(mp1, d1, _pp(src, z0 + _grasp_z(mp1, 3 * h), dst, z0 + _grasp_z(mp1, h) + p["place_dz"], p["clear"]))
    goal = G.AllOf(G.ObjectAt(obj="cube", target=(dst[0], dst[1], z0 + h), tol=p["tol"]), G.Separated(a="cube", b="base_cube", gap=p["min_sep"] - p["tol"]),
                   G.ObjectAt(obj="base_cube", target=(obj[0], obj[1], z0 + h), tol=p["tol"]))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal, plan.duration + 0.8,
                   objects=("cube", "base_cube"), info=dict(src=src.tolist(), dst=dst.tolist(), ik_err=worst))


register(Skill("unstack", "separate", "grasp", GRASP, build_unstack,
               "take the top cube off a two-cube stack and set it on the table at a target, leaving the bottom cube in place", "de-palletising, clearing stacks",
               defaults=dict(GRASP_DEFAULTS, min_sep=0.14), perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(half=(0.015, 0.022), mass=(0.03, 0.1))))


def build_stack_tower(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]
    mp0, m0, d0 = _probe_manip(body, _cube_scene(body, []))
    z0 = work_surface(mp0, d0, _grasp_z(mp0, 5 * h))
    base, a, b = _spots(mp0, d0, z0 + _grasp_z(mp0, 5 * h), 3, min_sep=p["min_sep"])
    ms = p["mass"] * p["_mass_scale"]
    scene = _cube_scene(body, [("c1", (base[0], base[1], z0 + h), h, 0.3), ("c2", (a[0] + p["_dxy"][0], a[1] + p["_dxy"][1], z0 + h), h, ms), ("c3", (b[0], b[1], z0 + h), h, ms)],
                        z0, (base, a, b))
    mp1, m1, d1 = _probe_manip(body, scene); zg = z0 + _grasp_z(mp1, h)
    wps = _pp(a, zg, base, z0 + _grasp_z(mp1, 3 * h) + p["place_dz"], p["clear"]) + _pp(b, zg, base, z0 + _grasp_z(mp1, 5 * h) + p["place_dz"], p["clear"])
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.AllOf(G.Stacked(top="c2", bottom="c1", dz=2 * h, tol=p["tol"]), G.Stacked(top="c3", bottom="c2", dz=2 * h, tol=p["tol"]))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal, plan.duration + 0.8,
                   objects=("c1", "c2", "c3"), info=dict(base=base.tolist(), ik_err=worst))


register(Skill("stack_tower", "join:tower", "grasp", GRASP, build_stack_tower,
               "stack two cubes onto a third, one at a time, into a resting three-cube tower", "palletising, kitting, block building",
               defaults=dict(GRASP_DEFAULTS, tol=0.02, min_sep=0.12), perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(half=(0.015, 0.022), mass=(0.03, 0.1))))


def build_sort(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]
    mp0, m0, d0 = _probe_manip(body, _cube_scene(body, []))
    z0 = work_surface(mp0, d0, _grasp_z(mp0, h))
    a, b, ta, tb = _spots(mp0, d0, z0 + _grasp_z(mp0, h), 4, min_sep=p["min_sep"])
    ms = p["mass"] * p["_mass_scale"]
    scene = _cube_scene(body, [("red", (a[0] + p["_dxy"][0], a[1] + p["_dxy"][1], z0 + h), h, ms), ("blue", (b[0], b[1], z0 + h), h, ms)], z0, (a, b, ta, tb))
    mp1, m1, d1 = _probe_manip(body, scene); zg = z0 + _grasp_z(mp1, h); zp = zg + p["place_dz"]
    plan, worst = _ik_plan(mp1, d1, _pp(a, zg, ta, zp, p["clear"]) + _pp(b, zg, tb, zp, p["clear"]))
    goal = G.AllOf(G.ObjectAt(obj="red", target=(ta[0], ta[1], z0 + h), tol=p["tol"]), G.ObjectAt(obj="blue", target=(tb[0], tb[1], z0 + h), tol=p["tol"]))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal, plan.duration + 0.8,
                   objects=("red", "blue"), info=dict(targets=[ta.tolist(), tb.tolist()], ik_err=worst))


register(Skill("sort", "relocate:objects", "grasp", GRASP, build_sort,
               "move two objects, each to its own target", "sorting, bin picking into slots, tidying",
               defaults=dict(GRASP_DEFAULTS, min_sep=0.11), perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(half=(0.015, 0.025), mass=(0.03, 0.15))))


# ------------------------------------------------------------------ contact without a grasp
def build_tap_sequence(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); ph, hz = p["pad_half"], p["pad_hz"]
    mp0, m0, d0 = _probe_contact(body, lambda: Scene(body))
    z0 = work_surface(mp0, d0, 2 * hz + 0.004 + mp0.tip)
    pads = _spots(mp0, d0, z0 + 2 * hz + 0.004 + mp0.tip, p["n"], min_sep=p["min_sep"])
    names = [f"pad{i}" for i in range(p["n"])]; hzp = hz + z0 / 2                 # each pad stands on the floor; top at z0 + 2 hz
    def scene():
        sc = Scene(body)
        for n_, xy in zip(names, pads): sc.add_wall(n_, (xy[0] + p["_dxy"][0], xy[1] + p["_dxy"][1], hzp), (ph, ph, hzp))
        return sc
    mp1, m1, d1 = _probe_contact(body, scene); zt = z0 + 2 * hz + mp1.tip; wps = []
    for xy in pads:
        wps += [(0.9, (xy[0], xy[1], zt + p["lift"]), "close", "above"), (p["tap_s"], (xy[0], xy[1], zt - p["depth"]), "close", "tap"),
                (p["tap_s"], (xy[0], xy[1], zt + p["lift"]), "close", "up")]
    plan, worst = _ik_plan(mp1, d1, wps)
    def ctl(m, d):
        # a tap reverses at the bottom of a tap_s-long stroke: a position servo that lags by kv / kp (0.1 - 0.2 s on the menagerie
        # arms) turns around before it gets there, so the stroke is tracked with velocity feed-forward (JointServo.vel_ff)
        mp = Manip(body, m, d); mp.servo.vel_ff = True; return PlanRunner(mp, plan)
    goal = G.StruckInOrder(targets=names, f_min=p["f_min"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, plan.duration + 0.3,
                   info=dict(pads=[x.tolist() for x in pads], ik_err=worst))


register(Skill("tap_sequence", "impulse:sequence", "strike", ARM, build_tap_sequence,
               "tap n pads in the listed order, each with a contact force >= f_min", "keypads, sequenced switch panels, touch-screen taps",
               defaults=dict(n=3, pad_half=0.025, pad_hz=0.005, lift=0.05, depth=0.004, tap_s=0.4, f_min=1.0, min_sep=0.1, offset_m=0.004, noise_rad=0.01),
               perturbations=("nominal", "offset", "init_noise"), ranges=dict(n=[2, 3, 4])))


def build_draw_line(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); ph, hz = p["pad_half"], p["pad_hz"]
    mp0, m0, d0 = _probe_contact(body, lambda: Scene(body))
    kw = dict(radii=(0.5, 0.45, 0.55), angles=(0.0, 0.3, -0.3)); z0 = work_surface(mp0, d0, 2 * hz + 0.004 + mp0.tip, **kw)
    spot = mp0.find_spot(d0, z0 + 2 * hz + 0.004 + mp0.tip, **kw)
    if spot is None: raise RuntimeError("no reachable drawing spot")
    pad = spot + p["_dxy"]; b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); t = np.array([-u[1], u[0]])
    ang = p["angle"]; dirn = np.cos(ang) * t + np.sin(ang) * u; hzp = hz + z0 / 2
    scene = lambda: Scene(body).add_wall("board", (pad[0], pad[1], hzp), (ph, ph, hzp))
    mp1, m1, d1 = _probe_contact(body, scene)
    zt = z0 + 2 * hz + mp1.tip; a = spot - dirn * p["length"] / 2; c = spot + dirn * p["length"] / 2; dep = p["depth"]
    wps = [(1.2, (*a, zt + 0.05), "close", "above"), (0.6, (*a, zt + 0.003), "close", "approach"), (0.4, (*a, zt - dep), "close", "pen down")]
    n = 6
    for k in range(1, n + 1): wps.append((p["draw_s"] / n, (*(a + (c - a) * k / n), zt - dep), "close", "draw"))
    wps.append((0.6, (*c, zt + 0.05), "close", "pen up"))
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.AllOf(G.EffectorLine(target="board", a=a.tolist(), b=c.tolist(), half_width=p["half_width"], min_frac=p["min_frac"], f_min=p["f_min"]),
                   G.SlidingForce(target="board", f_min=p["f_min"], f_max=p["f_max"], min_travel=p["min_frac"] * p["length"]))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal, plan.duration + 0.3,
                   info=dict(a=a.tolist(), b=c.tolist(), ik_err=worst))


register(Skill("draw_line", "relocate:effector_path:surface", "sliding", ARM, build_draw_line,
               "draw a straight line on a board: stay within half_width of it while pressing in a force band over min_frac of its length", "marking, scribing, glue beads, drawing",
               defaults=dict(pad_half=0.08, pad_hz=0.02, length=0.1, angle=0.0, depth=0.005, draw_s=2.0, half_width=0.006, min_frac=0.8, f_min=0.5, f_max=200.0,
                             offset_m=0.004, noise_rad=0.01), perturbations=("nominal", "offset", "init_noise"), ranges=dict(angle=(-0.8, 0.8), length=(0.07, 0.11))))


def build_press_button(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); bh = p["button_half"]; trav = p["travel"]
    mp0, m0, d0 = _probe_contact(body, lambda: Scene(body))
    kw = dict(radii=(0.5, 0.45, 0.55), angles=(0.0, 0.3, -0.3)); top0 = 0.02 + trav + 2 * bh[2]
    z0 = work_surface(mp0, d0, top0 + 0.004 + mp0.tip, **kw)
    zc = z0 + 0.02 + trav + bh[2]; top = zc + bh[2]
    spot = mp0.find_spot(d0, top + 0.004 + mp0.tip, **kw)
    if spot is None: raise RuntimeError("no reachable button spot")
    xy = spot + p["_dxy"]
    scene = lambda: add_pedestals(Scene(body), z0, (spot,), half=0.04).add_slider("button", (xy[0], xy[1], zc), bh, axis=(0, 0, -1), damping=p["damping"], travel=trav,
                                                                                mass=0.02, stiffness=p["stiffness"], lo=-0.002)
    mp1, m1, d1 = _probe_contact(body, scene); zt = top + mp1.tip
    wps = [(1.2, (spot[0], spot[1], zt + 0.05), "close", "above"), (0.6, (spot[0], spot[1], zt + 0.002), "close", "approach"),
           (p["press_s"], (spot[0], spot[1], zt - p["push"]), "close", "press"), (0.3, None, "close", "dwell"), (0.6, (spot[0], spot[1], zt + 0.05), "close", "release")]
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.AllOf(G.ButtonPressed(joint="button_slide", depth=p["depth"], release_tol=p["release_tol"]), G.NoForbiddenContact())
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal, plan.duration + 0.6,
                   objects=("button",), info=dict(spot=spot.tolist(), ik_err=worst))


register(Skill("press_button", "actuate:button", "press", ARM, build_press_button,
               "press a spring-return button through >= depth of its travel, then let it come back up", "lift buttons, machine panels, e-stops, switches",
               defaults=dict(button_half=(0.015, 0.015, 0.01), travel=0.012, depth=0.006, push=0.009, stiffness=300.0, damping=0.5, press_s=0.5, release_tol=0.002,
                             offset_m=0.003, noise_rad=0.01), perturbations=("nominal", "offset", "init_noise"), ranges=dict(stiffness=(150.0, 400.0))))


def build_reach_around(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    L = mp0.reach_length(d0); H = p["wall_h_frac"] * L; zt = p["target_z"] + mp0.tip
    spot = mp0.find_spot(d0, zt, radii=(0.6, 0.55, 0.65, 0.5), angles=(0.0, 0.3, -0.3), clear=H + 0.06 - zt + mp0.tip)
    if spot is None: raise RuntimeError("no reachable target behind a wall")
    b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); tn = np.array([-u[1], u[0]]); wc = spot - u * p["wall_gap"]
    yaw = float(np.arctan2(u[1], u[0])); q = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    scene = lambda: Scene(body).add_wall("obstacle", (wc[0], wc[1], H / 2), (0.005, p["wall_w"], H / 2), quat=q)
    mp1, m1, d1 = _probe_manip(body, scene); target = np.array([spot[0], spot[1], zt]) + np.r_[p["_dxy"], 0.0]
    over = wc - u * 0.0
    wps = [(1.2, (over[0], over[1], H + p["clear"] + mp1.tip), "close", "over the wall"), (1.0, (spot[0], spot[1], H + p["clear"] + mp1.tip), "close", "beyond"),
           (1.0, tuple(target), "close", "down behind")]
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.AllOf(G.EffectorAt(target=target, tol=p["tol"], v_tol=0.05), G.NoForbiddenContact())
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal, plan.duration + 0.8,
                   info=dict(target=target.tolist(), wall_h=H, ik_err=worst))


register(Skill("reach_around", "relocate:effector:clearance", "none", EFF, build_reach_around,
               "bring the effector to a target just behind a wall (height = wall_h_frac x reach) without touching the wall", "reaching into bins and behind obstacles",
               defaults=dict(wall_h_frac=0.2, wall_w=0.15, wall_gap=0.05, target_z=0.04, clear=0.04, tol=0.01, offset_m=0.005, noise_rad=0.01),
               perturbations=("nominal", "offset", "init_noise"), ranges=dict(wall_h_frac=(0.12, 0.25), wall_gap=(0.04, 0.07))))
