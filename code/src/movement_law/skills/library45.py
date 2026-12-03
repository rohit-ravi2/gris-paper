"""Generic skills, set 45 (g1-full, 2026-11-28): PALM-DOWN CAGE pick (cage_lift_hold, cage_pick_place). MIT licence.

Why (infeasibility -> alternative): on the G1 Dex3 the declared fingertip pinch is below the hold floor (rig: 0.63 N) and its
0.137 m open fingertips knock a small object off its stand on the way down (grasp_diag: cube pushed 15 cm, then hit by the
hip). Unitree rates the Dex3 for a 500 g, ~5 cm object held PALM DOWN (official test pose): an enveloping grasp, palm on top,
fingers and thumb curled around the sides. This skill is that primitive: the measured cage cavity (library40.cage_frame) aimed
palm-down over the object, the cavity offset by the object's half-height below the palm face, fingers at full strength (their
range ends, saturating at the hand's own limits), lift once the palm and a finger touch the object (C1 gate, else 1 s).
The stand is placed where its whole column clears the robot's legs and pelvis. Same goals as lift_hold / pick_place."""
import numpy as np
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register, ConstructionError
from .library import perturb, _probe_manip, _ik_plan, _cube_scene, PlanRunner, GRASP_DEFAULTS
from .library40 import cage_frame, CageManip, _solve_clear, _pregrasp_init, _robot_hits_slab, _self_hits, _hand_holds_tool, _apply_chain, _world_hits


class _Gated:
    """Run the plan; GUARDED advance: if the hand touches the object during the approach [t_adv0, t_adv1) it stops there and closes
    at once (a person stops at touch; cagesideN: the open hand met the cube ~2 cm early and pushed it off its stand). After the close
    waypoint hold (closed) until palm + finger touch the object (or 1 s), then continue."""
    def __init__(self, mp, plan, t_close, obj, wait_s=1.0, t_adv=None, close_s=0.7):
        self.mp = mp; self.plan = plan; self.t_close = t_close; self.obj = obj; self.wait = wait_s; self.shift = None
        self.t_adv = t_adv; self.close_s = close_s; self.touch = None; self.q_touch = None; self.ob = None; self.root = None

    def _touching(self, m, d):
        import mujoco as mj
        if self.ob is None: self.ob = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, self.obj); self.root = int(m.body_rootid[self.mp.eb])
        for i in range(d.ncon):
            c = d.contact[i]; b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for bo, go in ((b1, c.geom2), (b2, c.geom1)):
                if bo == self.ob and int(m.body_rootid[int(m.geom_bodyid[go])]) == self.root:
                    return m.geom(go).name or m.body(int(m.geom_bodyid[go])).name
        return None

    def __call__(self, m, d):
        t = float(d.time)
        if self.t_adv is not None and self.touch is None and self.t_adv[0] <= t < self.t_adv[1]:
            g_ = self._touching(m, d)
            if g_ is not None:
                self.touch = t; self.q_touch = self.plan.at(t)[0]; self.shift = (t + self.close_s) - self.t_close
                print(f"CAGE_TOUCH t={t:.3f} first={g_} (advance {100 * (t - self.t_adv[0]) / (self.t_adv[1] - self.t_adv[0]):.0f}% done)", flush=True)
        if self.touch is not None and t < self.touch + self.close_s:
            q = self.q_touch; self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(0 * q)); self.mp.grip(d, "max"); return
        if self.shift is None and t >= self.t_close:
            if _hand_holds_tool(m, d, self.mp, self.obj) or t >= self.t_close + self.wait: self.shift = t - self.t_close
            else:
                q, _, g, _ = self.plan.at(self.t_close - 1e-4); self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(0 * q)); self.mp.grip(d, "max"); return
        te = t - (self.shift or 0.0)
        q, qd, g, _ = self.plan.at(te); self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd)); self.mp.grip(d, g or "open")


def thumb_clear_open(m, d, mp, cav):
    """Open-hand thumb pre-shape that keeps the thumb out of the approach: over the thumb actuators' range ends (and their open
    value), the setting whose thumb geoms reach least far along the palm normal (measured kinematically at the probe pose;
    cagesideN: with the declared open shape the thumb tip met the object 7 cm before the cavity did). Derived, not declared."""
    import itertools, mujoco as mj
    rows = [(i, v) for i, v in mp.open_cmd.items() if "thumb" in (m.actuator(i).name or "")]
    if not rows: return None
    eb = mp.eb; R = d.xmat[eb].reshape(3, 3); n_w = R @ np.asarray(cav["n"], float); c_w = d.xpos[eb] + R @ np.asarray(cav["point"], float)
    tb = {b for b in range(m.nbody) if "thumb" in (m.body(b).name or "")}
    tg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in tb and (m.geom_contype[g] or m.geom_conaffinity[g])]
    dd = mj.MjData(m); dd.qpos[:] = d.qpos; mj.mj_forward(m, dd)
    base_pairs = {(dd.contact[ci].geom1, dd.contact[ci].geom2) for ci in range(dd.ncon)}    # contacts already present at the declared pose
    opts = []
    for i, v in rows:
        lo, hi = m.actuator_ctrlrange[i]; opts.append(sorted({float(lo), float(hi), float(v)}))
    best = None
    for combo in itertools.product(*opts):
        for (i, _), val in zip(rows, combo):
            j = int(m.actuator_trnid[i][0]); dd.qpos[m.jnt_qposadr[j]] = val
        mj.mj_forward(m, dd)
        tgs = set(tg); hit = False                                  # a pre-shape that drives the thumb into the hand / wrist is not one
        for ci in range(dd.ncon):
            c = dd.contact[ci]
            if (c.geom1 in tgs) != (c.geom2 in tgs) and c.dist < -1e-3:
                o = c.geom2 if c.geom1 in tgs else c.geom1
                if int(m.body_rootid[int(m.geom_bodyid[o])]) == int(m.body_rootid[eb]) and (c.geom1, c.geom2) not in base_pairs: hit = True; break
        if hit: continue
        ext = max(float((dd.geom_xpos[g] - c_w) @ n_w) + float(m.geom_rbound[g]) for g in tg)
        if best is None or ext < best[0]: best = (ext, {i: val for (i, _), val in zip(rows, combo)})
    return None if best is None else best[1]


def build_cage_pick(body, p, dt, seed, pert, lift_only=False, mode="down"):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]; mass = p["mass"] * p["_mass_scale"]
    mp0, m0, d0 = _probe_manip(body, _cube_scene(body, []))
    cf = cage_frame(m0, d0, mp0)
    if cf is None: raise ConstructionError("body limit: the effector has no fingers that curl over the palm (no cage grasp)")
    x_mid = (cf["x_lo"] + cf["x_hi"]) / 2 if cf["x_lo"] is not None else cf["x_hi"] - h
    cav = dict(point=(x_mid * cf["f"] + (cf["face"] + h + 0.002) * cf["n"]).tolist(), n=cf["n"], f=cf["f"])
    th_open = thumb_clear_open(m0, d0, CageManip(body, m0, d0, cav=cav), cav)
    mp = CageManip(body, m0, d0, cav=cav, thumb_open=th_open); ignore = {x[3] for x in _self_hits(m0, d0, min_pen=0.0)}
    b = mp.base_xy(d0); sh = d0.xpos[int(m0.jnt_bodyid[next((j for j in mp.joints if 'shoulder' in (m0.joint(j).name or '')), mp.joints[0])])][:2]; side = float(np.sign(sh[1] - b[1]) or -1.0)   # sh: the shoulder, also when the waist joins the chain (humanize.body_use)
    vec = None
    if not lift_only and p.get("start") is not None and p.get("target") is not None:
        vec = np.asarray(p["target"], float)[:2] - np.asarray(p["start"], float)[:2]
    elif not lift_only:
        vec = np.array([0.0, -side * p.get("distance", 0.15)])
    def rot(v, a): return np.array([np.cos(a) * v[0] - np.sin(a) * v[1], np.sin(a) * v[0] + np.cos(a) * v[1]])
    cands, why = [], []
    for z0 in p["stand_heights"]:
        for dx in p["stand_dx"]:
            for dy in p["stand_dy"]:
                s_xy = np.array([b[0] + dx, sh[1] + side * dy])
                for phi in ((0.0,) if vec is None else (0.0, np.pi / 2, -np.pi / 2, np.pi)):
                    t_xy = None if vec is None else s_xy + rot(vec, phi)
                    cols = [s_xy] + ([] if t_xy is None else [t_xy]); bad = False
                    for c in cols:
                        hits = _robot_hits_slab(mp, d0, c - p["stand_half"], c + p["stand_half"], z0, z0)
                        if hits: bad = True; why.append(f"z0 {z0} stand meets {sorted(set(hits))[:2]}"); break
                    if bad: continue
                    u = s_xy - sh; u = u / max(np.linalg.norm(u), 1e-9); tg = np.array([-u[1], u[0]])
                    a_in = np.array([0.0, -side])                  # from outside the body toward the midline (no arm fold into the torso)
                    if mode == "down": opts = [((0.0, 0.0, -1.0), g_) for g_ in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]
                    else: opts = ([((u[0], u[1], 0.0), (s_ * tg[0], s_ * tg[1], 0.0)) for s_ in (1, -1)] + [((a_in[0], a_in[1], 0.0), (s_ * u[0], s_ * u[1], 0.0)) for s_ in (1, -1)]
                                  + [((a_in[0], a_in[1], 0.0), (0.0, 0.0, s_)) for s_ in (1, -1)])
                    for ap, gd in opts:
                        k = dict(approach=tuple(float(x) for x in ap), grip_dir=tuple(float(x) for x in gd)); av = np.array(ap[:2], float)
                        pre_xyz = (np.array([*s_xy, z0 + h + p["clear"]]) if mode == "down" else np.array([*(s_xy - av * p["clear"]), z0 + h]))
                        q_pre, ep, ea, rep = _solve_clear(mp, d0, pre_xyz, k, ignore)
                        if q_pre is None: why.append(f"z0 {z0} pre {rep}"); continue
                        pts = [np.array([*s_xy, z0 + h]), np.array([*s_xy, z0 + h + p["lift"]])]
                        if t_xy is not None: pts += [np.array([*t_xy, z0 + h + p["lift"]]), np.array([*t_xy, z0 + h + p["place_dz"]])]
                        q = q_pre; ok = True
                        for x in pts:
                            q, e, a = mp.solve(q, x, **k)
                            if e > 3e-3 or a > 3e-2: ok = False; why.append(f"z0 {z0} ik {e:.3f}/{a:.3f}"); break
                        if ok: cands.append((z0, s_xy, t_xy, k, q_pre, av))
                    if len(cands) >= 16: break
                if len(cands) >= 16: break
            if len(cands) >= 16: break
        if len(cands) >= 16: break
    if not cands:
        import collections, re as _re
        hist = collections.Counter(_re.sub(r"[-0-9.]+", "#", w)[:50] for w in why)
        raise RuntimeError(f"no reachable palm-down cage layout: {dict(hist.most_common(5))}")
    hits_seen = []
    for z0, s_xy, t_xy, k, q_pre, av in cands:                 # first reachable layout whose open-hand start is collision-free
      s_xy = s_xy + p["_dxy"]
      cubes = [("cube", (s_xy[0], s_xy[1], z0 + h), h, mass)]
      spots = (s_xy,) if t_xy is None else (s_xy, t_xy)
      scene = _cube_scene(body, cubes, z0, spots, ped_half=float(p["stand_half"]))
      mp1, m1, d1 = _probe_manip(body, scene); mpc = CageManip(body, m1, d1, cav=cav, thumb_open=th_open)
      # the open hand must start clear of the object and its stand (the thumb hangs below the palm): raise the approach until it is
      clear = None
      def pre_at(cl): return np.array([*s_xy, z0 + h + cl]) if mode == "down" else np.array([*(s_xy - av * cl), z0 + h])
      for cl in sorted({p["clear"], 0.14, 0.18, 0.22}):
          q_c, _, _, rep_ = _solve_clear(mpc, d1, pre_at(cl), k, ignore, qseed=q_pre)
          if q_c is None: hits_seen.append(f"{cl}: ik {rep_}"); continue
          _apply_chain(mpc, d1, q_c, open_hand=True); wh = _world_hits(m1, d1, ("cube", "ped0", "ped1"))
          if not wh: clear, q_pre = cl, q_c; break
          hits_seen.append(f"{cl}: {sorted({(w[0], w[1]) for w in wh})[:3]}")
      if clear is not None: break
    if clear is None: raise RuntimeError(f"no collision-free open-hand start {'above' if mode == 'down' else 'beside'} the object (clearance up to 0.22 m; {len(cands)} layouts): {hits_seen[:8]}")
    p = dict(p, clear=clear)
    wps = [(1.4, tuple(pre_at(p["clear"])), "open", "over the object, palm down" if mode == "down" else "beside the object, palm facing it", k),
           (1.0, (*s_xy, z0 + h), "open", "descend: object into the cavity" if mode == "down" else "advance: object into the cavity", k),
           (0.7, None, "max", "cage at full strength"), (1.0, (*s_xy, z0 + h + p["lift"]), "max", "lift", k)]
    if lift_only:
        wps.append((p["hold_s"] + 0.6, None, "max", "hold"))
    else:
        wps += [(1.4, (*t_xy, z0 + h + p["lift"]), "max", "transfer", k), (0.9, (*t_xy, z0 + h + p["place_dz"]), "max", "set down", k),
                (0.6, None, "open", "release"), (0.7, (*t_xy, z0 + h + p["clear"]), "open", "retreat", k)]
    plan, worst = _ik_plan(mpc, d1, wps)
    if worst > 3e-3: raise RuntimeError(f"IK misses the plan by {worst:.3f} m")
    t_close = sum(w[0] for w in wps[:3])
    t_adv = (wps[0][0], wps[0][0] + wps[1][0]) if mode == "side" else None
    def ctl(m, d): return _Gated(CageManip(body, m, d, cav=cav, thumb_open=th_open), plan, t_close, "cube", t_adv=t_adv)
    goal = (G.ObjectHeld(obj="cube", lift=p["lift"] * 0.8, hold_s=p["hold_s"]) if lift_only
            else G.ObjectAt(obj="cube", target=(t_xy[0], t_xy[1], z0 + h), tol=p["tol"]))
    joint_q = [(m1.joint(j).name, float(q_pre[i])) for i, j in enumerate(mpc.joints)]
    open_act = [(m1.actuator(i).name, float(v)) for i, v in mpc.open_cmd.items()]
    return Episode(lambda: scene().compile(dt), _pregrasp_init(body, rng, p["_noise"], joint_q, open_act), Lazy(ctl), goal,
                   plan.duration + 1.0 + p["settle_s"], objects=("cube",),
                   info=dict(thumb_open={m1.actuator(i).name: round(v, 3) for i, v in (th_open or {}).items()}, spot=s_xy.tolist(), approach=k["approach"], grip_dir=k["grip_dir"], clear=clear, target=None if t_xy is None else t_xy.tolist(), surface_z=z0, ik_err=worst,
                             strategy=("cage_palm_down (official Dex3 test pose)" if mode == "down" else "cage_side (palm on the near face, fingers around the far face at mid-height)") + "; pinch infeasible the human way"))


_D = dict(GRASP_DEFAULTS, lift=0.05, hold_s=1.0, clear=0.10, place_dz=0.004, stand_half=0.012, stand_heights=(0.80, 0.85, 0.75, 0.90),
          stand_dx=(0.30, 0.27, 0.33, 0.24), stand_dy=(0.05, 0.0, 0.10), offset_m=0.004)
register(Skill("cage_lift_hold", "contact:grasp", "grasp", frozenset({"arm", "grasp", "stable_base"}),
               lambda b, p, dt, s, pe: build_cage_pick(b, p, dt, s, pe, lift_only=True),
               "lift a small object off a stand with a palm-down enveloping cage and hold it", "hands whose fingertip pinch cannot hold",
               defaults=dict(_D), perturbations=("nominal", "offset", "init_noise", "mass")))
register(Skill("cage_pick_place", "relocate:object", "grasp", frozenset({"arm", "grasp", "stable_base"}), build_cage_pick,
               "pick a small object with a palm-down enveloping cage and set it down at a target", "hands whose fingertip pinch cannot hold",
               defaults=dict(_D, tol=0.03), perturbations=("nominal", "offset", "init_noise", "mass")))

# side cage: palm-down curled the long Dex3 fingers into the stand under a 4 cm cube (cage_latest: thumb + index only, no palm,
# cube pushed off and dropped). Side approach keeps the fingers at the object's mid-height, above the stand.
register(Skill("cage_side_lift_hold", "contact:grasp", "grasp", frozenset({"arm", "grasp", "stable_base"}),
               lambda b, p, dt, s, pe: build_cage_pick(b, p, dt, s, pe, lift_only=True, mode="side"),
               "lift a small object off a stand with a side enveloping cage (palm on its near face) and hold it", "hands whose fingertip pinch cannot hold",
               defaults=dict(_D, clear=0.08, stand_half=0.03), perturbations=("nominal", "offset", "init_noise", "mass")))
register(Skill("cage_side_pick_place", "relocate:object", "grasp", frozenset({"arm", "grasp", "stable_base"}),
               lambda b, p, dt, s, pe: build_cage_pick(b, p, dt, s, pe, mode="side"),
               "pick a small object with a side enveloping cage and set it down at a target", "hands whose fingertip pinch cannot hold",
               defaults=dict(_D, clear=0.08, stand_half=0.03, tol=0.03), perturbations=("nominal", "offset", "init_noise", "mass")))

from .library9 import legged as _legged
from .base import REGISTRY as _R
for _s in ("cage_lift_hold", "cage_pick_place", "cage_side_lift_hold", "cage_side_pick_place"):
    if f"{_s}_legged" not in _R: register(_legged(_s))
