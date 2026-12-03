"""Generic skills, twenty-ninth set (step 5, widened forms; arm). New path.
  unscrew_cap  separate:unscrew  grasp  unscrew a cap off a threaded neck and lift it away: the thread needs more turn than the
                                        body's wrist roll joint can make in one grasp, so the hand ratchets (grip, roll, release,
                                        lift clear, roll back, regrip) until the thread runs out, then lifts the cap off
The roll joint, its range and its sense are read from the model at the top-down grasp pose (the chain joint whose axis is
vertical and passes through the working point); the thread run-out is max(turns x 2 pi, roll range + margin), so one uninterrupted
turn can never free it. Strokes are multiples of pi/2, so the square cap's flats realign with the jaw at every regrip.
Bodies with no such roll joint, or one with no limits (a single grasp would do: that is turn_knob's behaviour), refuse."""
import numpy as np
from movement_law.scene import Scene
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, PlanRunner, add_pedestals, _grasp_z, work_surface, _mj
from .library11 import posed
from movement_law.construct.traj import Plan


def _roll_joint(mp, d2):
    """(chain index, world-axis z sign, lo, hi) of the last chain hinge whose axis is vertical and passes within 5 mm of the point."""
    m = mp.m; pt = mp.point_pos(d2); best = None
    for i, j in enumerate(mp.joints):
        if int(m.jnt_type[j]) != 3: continue
        a = np.asarray(d2.xaxis[j]); r = pt - d2.xanchor[j]; off = np.linalg.norm(r - np.dot(r, a) * a)
        if abs(a[2]) > 0.98 and off < 5e-3: best = (i, float(np.sign(a[2])), float(m.jnt_range[j][0]) if m.jnt_limited[j] else None, float(m.jnt_range[j][1]) if m.jnt_limited[j] else None)
    return best


def _palm_above(mp, d2):
    """Height of the effector body's own collidable geoms (palm / hand, not the fingers) above the working point at pose d2
    (inf when it has none). Measured on the model: the cap top must stay under it, or the palm presses the cap into its seat."""
    m = mp.m; pt = mp.point_pos(d2); lo = np.inf
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != mp.eb or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        R = d2.geom_xmat[g].reshape(3, 3); ab = m.geom_aabb[g]; c = d2.geom_xpos[g] + R @ ab[:3]; r = np.abs(R) @ ab[3:]
        lo = min(lo, float((c[2] - r[2]) - pt[2]))
    return lo


def _jaw_yaw(mp, d2):
    R = d2.site_xmat[mp.point[1]].reshape(3, 3) if mp.point[0] == "site" else d2.xmat[mp.point[1]].reshape(3, 3)
    g = R @ np.asarray(mp.grip_axis, float); return float(np.arctan2(g[1], g[0]))


def build_unscrew(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]; Hn = p["neck_h"]; mass = p["mass"] * p["_mass_scale"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    if mp0.grip_axis is None: raise RuntimeError("unscrew_cap needs a two-jaw effector")
    zc_rel = Hn + p["gap"] + h; z0 = work_surface(mp0, d0, _grasp_z(mp0, zc_rel)); spot = mp0.find_spot(d0, z0 + _grasp_z(mp0, zc_rel))
    if spot is None: raise RuntimeError("no top-down reachable spot for the bottle")
    zg = z0 + _grasp_z(mp0, zc_rel); top = z0 + zc_rel + h
    q_g, ep, _ = mp0.solve_robust(mp0.chain_q(d0), np.array([*spot, zg]))
    pa = _palm_above(mp0, posed(mp0, d0, q_g, "open"))
    if np.isfinite(pa) and zg + pa - p["palm_clear"] < top:                    # raise the grasp until the palm clears the cap top
        zg = top - pa + p["palm_clear"]
        if top - (zg - mp0.tip) < p["min_bite"]: raise RuntimeError(f"fingers too short: palm clearance leaves {top - (zg - mp0.tip):.4f} m bite on the cap")
        q_g, ep, _ = mp0.solve_robust(q_g, np.array([*spot, zg]))
    if ep > 3e-3: raise RuntimeError(f"cap grasp pose unreachable (ik err {ep:.4f})")
    rj = _roll_joint(mp0, posed(mp0, d0, q_g, "open"))
    if rj is None: raise RuntimeError("no wrist roll joint coaxial with the working point at the top-down pose")
    ir, sg, lo, hi = rj
    if lo is None: raise RuntimeError("the wrist roll is continuous: one grasp turns any thread (turn_knob's behaviour), no ratchet needed")
    rng_r = hi - lo; mg = p["roll_margin"]; stroke = np.floor((rng_r - 2 * mg) / (np.pi / 2)) * (np.pi / 2)
    if stroke < np.pi / 2: raise RuntimeError(f"wrist roll range {rng_r:.3f} rad leaves no quarter-turn stroke")
    theta_end = max(p["turns"] * 2 * np.pi, rng_r + p["runout_margin"]); total = theta_end + p["overturn"]
    r0 = lo + mg if sg > 0 else hi - mg                                       # stroke start: the end that leaves the whole stroke in the unscrew sense
    def at(q, roll): q = np.array(q, float); q[ir] = roll; return q
    qa = at(q_g, r0); d_a = posed(mp0, d0, qa, "open"); yaw = _jaw_yaw(mp0, d_a) + np.pi / 2   # cap flats face the jaw at the stroke start
    def scene():
        sc = add_pedestals(Scene(body), z0, (spot,), half=0.06)
        sc.add_cap("cap", (spot[0] + p["_dxy"][0], spot[1] + p["_dxy"][1], z0), h, neck_h=Hn, pitch=p["pitch"], yaw=yaw, mass=mass, gap=p["gap"], frictionloss=p["frictionloss"])
        return sc
    mp, m1, d1 = _probe_manip(body, scene)
    def solve_at(z, roll, q_from):
        q, e, _ = mp.solve_robust(at(q_from, roll), np.array([*spot, z])); return at(q, roll), e
    worst = 0.0; qs = {}
    for nm, z in (("pre", zg + p["clear"]), ("grip", zg), ("up", zg + p["lift_clear"]), ("off", zg + p["lift"] + p["lift_extra"])):
        qs[nm], e = solve_at(z, r0, qa); worst = max(worst, e)
    if worst > 5e-3: raise RuntimeError(f"unscrew waypoints unreachable (ik err {worst:.4f})")
    one = p.get("strokes", "ratchet") == "single"                               # tests: one uninterrupted turn as far as the wrist goes
    plan = Plan(mp.chain_q(d1), grip0="open"); plan.add(1.2, qs["pre"], "open", "pre-grasp"); plan.add(0.8, qs["grip"], "open", "descend onto the cap")
    done = 0.0; roll = r0; k = 0; rise = p["pitch"] / (2 * np.pi)
    while done < total - 1e-9:
        k += 1; dth = (rng_r - 2 * mg) if one else min(stroke, total - done); roll = r0 + sg * dth; z_up = done * rise
        plan.add(0.5, at(qs["grip"], r0), "close", f"grip {k}")
        plan.add(p["stroke_s"] * dth / (np.pi / 2), at(qs["grip"], roll), "close", f"turn {k} ({dth:.2f} rad)")
        done += dth
        if one or done >= total - 1e-9: break
        plan.add(0.4, at(qs["grip"], roll), "open", f"release {k}"); plan.add(0.4, at(qs["up"], roll), "open", f"clear {k}")
        plan.add(p["stroke_s"] * dth / (np.pi / 2) * 0.6, at(qs["up"], r0), "open", f"roll back {k}"); plan.add(0.4, at(qs["grip"], r0), "open", f"regrip {k}")
    plan.add(1.0, at(qs["off"], roll), "close", "lift the cap off"); plan.add(p["hold_s"] + 0.5, at(qs["off"], roll), "close", "hold")
    eid = [None]; mj = _mj()
    def ev(m, d):
        if eid[0] is None: eid[0] = (mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, "cap_thread"), int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "cap_hinge")]))
        if d.eq_active[eid[0][0]] and d.qpos[eid[0][1]] >= theta_end: d.eq_active[eid[0][0]] = 0      # the thread runs out
    goal = G.CapRemoved(obj="cap", theta_end=theta_end, lift=p["lift"], hold_s=p["hold_s"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.3, objects=("cap",), events=(ev,),
                   info=dict(spot=spot.tolist(), surface_z=z0, ik_err=worst, roll_joint=mp.m.joint(mp.joints[ir]).name, roll_range=rng_r, stroke=float(stroke),
                             theta_end=float(theta_end), strokes=k))


register(Skill("unscrew_cap", "separate:unscrew", "grasp", frozenset({"arm", "grasp", "stable_base"}), build_unscrew,
               "unscrew a cap whose thread needs more turn than the wrist can make in one grasp (ratchet: grip, roll, release, roll back, regrip) and lift it off the neck",
               "opening bottles and jars, removing threaded caps and fasteners by hand",
               defaults=dict(half=0.02, mass=0.03, neck_h=0.04, gap=0.001, pitch=0.003, frictionloss=0.02, turns=1.25, runout_margin=0.3, overturn=0.15,
                             roll_margin=0.08, stroke_s=0.9, palm_clear=0.006, min_bite=0.012, clear=0.06, lift_clear=0.025, lift=0.03, lift_extra=0.02, hold_s=1.0,
                             offset_m=0.002, noise_rad=0.01, mass_frac=0.3, strokes="ratchet"),
               perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(turns=(1.1, 1.6), mass=(0.02, 0.05))))
