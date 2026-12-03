"""Generic skills, twenty-sixth set (step 5, widened forms; arm). New path.
  tool_pull  relocate:object:tool  tool  grasp a rake (L-stick) by its handle post, sweep its crossbar behind an object that lies
                                         beyond the arm's top-down reach, and drag the object back into reach with the tool
The object's distance is derived from the body: it sits just past the radius where a top-down grasp of it stops solving, along a
spot's reach axis u; the pull ends where a grasp of it solves again (plus a margin). So the hand alone cannot do the task, and the
goal forbids any robot contact with the object. The rake lies alongside the object with its crossbar already past the object's
far face, `gap_s` clear of it; the hand grasps the handle and drags the tool back along -u. Optional sweep=True starts the
crossbar off to the side and has the hand lift the tool and sweep it behind the object first (passes on toy_arm; on the
Franka a lifted 0.44 m tool slips and droops in the pinch, so the default does not lift the tool)."""
import numpy as np
from movement_law.scene import Scene
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner, _reach_ok, _grasp_z, WIDE_SPOTS, SURFACE_STEP, SURFACE_MAX, _surface_clear
from .library11 import _table


def _palm_drop(mp, d, xyz):
    """How far the effector body's own geoms (palm / hand, not the fingers) reach below the working point at the top-down pose
    that puts it at xyz (m; 0 when none reach below). Measured on the model. The handle top must stay under it."""
    from .library11 import posed
    from .library import _mj
    q, ep, _ = mp.solve(mp.chain_q(d), np.asarray(xyz, float)); d2 = posed(mp, d, q, "open"); m = mp.m; pt = mp.point_pos(d2); lo = 0.0
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != mp.eb or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        R = d2.geom_xmat[g].reshape(3, 3); ab = m.geom_aabb[g]; c = d2.geom_xpos[g] + R @ ab[:3]; r = np.abs(R) @ ab[3:]
        lo = max(lo, float(pt[2] - (c[2] - r[2])))
    return lo


def _yq(u): y = float(np.arctan2(u[1], u[0])); return (np.cos(y / 2), 0.0, 0.0, np.sin(y / 2))


def _layout(mp, d, p, z0, u):
    """Rake / object layout along reach axis u at surface z0, or None. Coordinates: s along u from the arm base, v = left normal."""
    b = mp.base_xy(d); v = np.array([-u[1], u[0]]); qc = mp.chain_q(d); h = p["half"]; w = p["w"]; L = mp.reach_length(d)
    zc = z0 + _grasp_z(mp, h)
    ok = lambda s: _reach_ok(mp, qc, (*(b + u * s), zc))
    ss = np.arange(0.2, 1.3, 0.05) * L; f = [ok(s) for s in ss]           # coarse scan, then bisect the outer edge to 2 mm
    if not any(f): return None
    i = max(k for k, x in enumerate(f) if x)
    if i == len(ss) - 1 or any(f[i + 1:]): return None                       # reach must end once (no second reachable band)
    lo, hi = ss[i], ss[i + 1]
    while hi - lo > 0.002:
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    s_out = lo                                                               # last radius where the hand alone can still grasp it
    Rc = s_out + p["beyond"]                                                 # the object starts out of reach
    s_end = s_out - p["margin"]                                              # and must end where a grasp solves again
    vt = h + p["gap_v"] + w / 2                                              # shaft line after the sideways shift (clear of the object's side)
    Lb = vt + h + w / 2 + 0.01                                               # crossbar spans the object's width
    shift = Lb + p["gap_v"] if p["sweep"] else 0.0                          # sweep: the tip starts clear of the object, beside it
    s_bar = Rc + h + p["gap_s"] + w / 2                                      # crossbar just past the object's far face
    pull = (s_bar - w / 2 - (Rc + h)) + (Rc - s_end) + p["over"]
    zg = z0 + p["rake_h"] + 0.006 + mp.tip                                   # fingertips clear of the shaft
    for sp in np.arange(p["post_lo"], p["post_hi"] + 1e-9, 0.02) * L:        # handle post radius (reachable through the whole move)
        Ls = s_bar - sp
        if Ls < 0.1: continue
        P0 = b + u * sp + v * (vt + shift); P1 = P0 - v * shift; P2 = P1 - u * pull
        za = zg + mp.tip + 0.03                                                   # fingertips 3 cm above the handle (top <= the working point)
        pts = [(*P0, za), (*P0, zg), (*P1, zg), (*P2, zg), (*P2, za)] + ([(*P0, zg + p["lift_sweep"]), (*P1, zg + p["lift_sweep"])] if p["sweep"] else [])
        if all(_reach_ok(mp, qc, pt) for pt in pts):
            return dict(b=b, v=v, Rc=Rc, s_end=s_end, s_out=s_out, vt=vt, Lb=Lb, shift=shift, Ls=Ls, pull=pull, P0=P0, P1=P1, P2=P2, zg=zg, za=za)
    return None


def build_tool_pull(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]; rh = p["rake_h"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    if mp0.grip_axis is None: raise RuntimeError("tool_pull needs a two-jaw effector to hold the rake")
    res = None
    for k in range(int(round(SURFACE_MAX / SURFACE_STEP)) + 1):
        z0 = k * SURFACE_STEP
        for an in WIDE_SPOTS["angles"]:
            u = np.array([np.cos(an), np.sin(an)]); lay = _layout(mp0, d0, p, z0, u)
            if lay is None: continue
            a_ = lay["b"] + u * (lay["P2"] - lay["b"]) @ u - u * 0.05; b_ = lay["b"] + u * (lay["Rc"] + h + 0.1)
            if z0 > 0 and not _surface_clear(mp0, d0, a_, b_, lay["vt"] + lay["shift"] + 0.06, z0): continue   # no table on the floor
            res = (z0, u, lay, a_, b_); break
        if res: break
    if res is None: raise RuntimeError("no layout where the object is out of top-down reach and the rake path is reachable")
    z0, u, L_, a_, b_ = res; v = L_["v"]; q = _yq(u)
    ph = L_["zg"] - z0 - _palm_drop(mp0, d0, (*L_["P0"], L_["zg"])) - 0.006     # handle top 6 mm under the palm (body-derived)
    if ph < p["rake_h"] + 0.01: raise RuntimeError("the palm reaches too low to grasp a handle above the rake shaft")
    from .library20 import _slot_dir
    sd, ga = _slot_dir(mp0, d0, (*L_["P0"], L_["zg"]))                    # the handle runs along the slot between the jaws (body-derived)
    # hold the jaw axis fixed while the tool is held (top-down IK leaves the wrist's yaw free; a yawing hand turns the tool) when the
    # body can (a wrist roll); a body without one keeps its position-determined yaw
    # preferred jaw axis: along the shaft (u), so the shaft's droop and yaw are both resisted across the pads, not about the
    # contact normal; else the natural one at the handle, held fixed; else none (a body without a wrist roll keeps its own yaw)
    lay_pts = [L_["P0"], L_["P1"], L_["P2"]]; qc0 = mp0.chain_q(d0); hold = {}
    for G3 in ((float(u[0]), float(u[1]), 0.0), (float(ga[0]), float(ga[1]), 0.0)):
        if all(_reach_ok(mp0, qc0, (*P, z), grip_dir=G3) for P in lay_pts for z in ((L_["zg"], L_["zg"] + p["lift_sweep"]) if p["sweep"] else (L_["zg"],))):
            hold = dict(grip_dir=G3); sd = np.array([-G3[1], G3[0]]); break
    hyaw = float(np.arctan2(sd[1], sd[0]) - np.arctan2(u[1], u[0]))
    obj = L_["b"] + u * L_["Rc"] + p["_dxy"]; post0 = L_["P0"]
    def scene():
        sc = _table(Scene(body), "table", z0, a_, b_, L_["vt"] + L_["shift"] + 0.06)
        sc.add_rake("rake", (post0[0] - u[0] * 0.008, post0[1] - u[1] * 0.008, z0), shaft=L_["Ls"], bar=L_["Lb"], side=-1.0, w=p["w"], h=rh,
                    post_h=ph, mass=p["tool_mass"], yaw=float(np.arctan2(u[1], u[0])), handle_len=p["handle_len"], handle_yaw=hyaw)
        return sc.add_box("cube", (obj[0], obj[1], z0 + h), h, mass=p["mass"] * p["_mass_scale"], friction=(0.6, 0.01, 0.001), quat=q)
    mp1, m1, d1 = _probe_manip(body, scene); zg = L_["zg"]; P0, P1, P2 = L_["P0"], L_["P1"], L_["P2"]
    if p.get("route", "tool") == "hand":                                     # tests: reach for the object with the hand (cannot)
        c0 = obj; zc = z0 + _grasp_z(mp1, h)
        wps = [(1.2, (*c0, zc + 0.08), "open", "above"), (0.8, (*c0, zc), "open", "descend"), (0.6, None, "close", "grasp"),
               (2.0, (*(L_["b"] + u * L_["s_end"]), zc + 0.02), "close", "carry"), (0.5, None, "open", "release"), (p["hold_s"] + 0.6, None, "open", "hold")]
    else:
        H = hold
        wps = [(1.2, (*P0, L_["za"]), "open", "above handle", H), (0.8, (*P0, zg), "open", "descend", H), (0.6, None, "close", "grasp handle")]
        if p["sweep"]:
            wps += [(0.4, (*P0, zg + p["lift_sweep"]), "close", "lift tool", H), (p["shift_s"], (*P1, zg + p["lift_sweep"]), "close", "sweep crossbar behind", H),
                    (0.4, (*P1, zg), "close", "lower tool", H)]
        wps += [(0.3, None, "close", "dwell"), (p["pull_s"], (*P2, zg), "close", "drag back", H), (p["hold_s"] + 0.6, None, "close", "hold")]
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.ToolPulled(obj="cube", tool="rake", base=tuple(L_["b"]), u=tuple(u), s_max=L_["s_end"] + p["margin"] / 2, pull_min=L_["Rc"] - L_["s_out"],
                        hold_s=p["hold_s"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.3, objects=("cube", "rake"),
                   info=dict(surface_z=z0, ik_err=worst, jaw_axis=list(hold.get("grip_dir", ())), obj_s=L_["Rc"], reach_s=L_["s_out"], end_s_max=L_["s_end"] + p["margin"] / 2, pull_m=L_["pull"], shaft=L_["Ls"]))


register(Skill("tool_pull", "relocate:object:tool", "tool", frozenset({"arm", "grasp", "stable_base"}), build_tool_pull,
               "grasp a rake by its handle, sweep its crossbar behind an object placed beyond the arm's top-down reach, and drag the object back into reach (the robot never touches it)",
               "retrieving items out of reach with a stick, rake or hook tool; extending the workspace with a held tool",
               defaults=dict(half=0.02, mass=0.05, w=0.012, rake_h=0.02, tool_mass=0.06, beyond=0.03, margin=0.03, gap_v=0.015, gap_s=0.025, over=0.0,
                             handle_len=0.05, lift_sweep=0.03, sweep=False, post_lo=0.45, post_hi=0.8, shift_s=1.2, pull_s=2.4, hold_s=0.8, offset_m=0.004, noise_rad=0.01, mass_frac=0.3, route="tool"),
               perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(mass=(0.03, 0.08), beyond=(0.02, 0.05), half=(0.018, 0.022))))
