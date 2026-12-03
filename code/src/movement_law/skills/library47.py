"""Generic skills, set 47 (2026-11-29, BEHAVIOR campaign): a drawer opened / closed by a CAGE grasp on its handle bar. MIT licence.

Why: the parallel-jaw slide_rail skill moves a G1 drawer 0.000 m (LIBERO drawer tasks, BEHAVIOR / RoboCasa drawers: the jaws-across
orientation is not a Dex3 pose). A drawer handle is a horizontal bar, and the G1's palm-down cage holds horizontal bars (bag handle,
hammer, shovel). So: the right hand palm-down over the handle, descend until the bar sits in the cage, close at full strength over a
1 s ramp, pull (open) or push (close) along the rail, let go, hands up.

Scene: a drawer box on a prismatic rail (damping + dry friction on the rail, a travel limit), its handle a capsule bar on two end
brackets 5 cm out from the face and 2.5 cm above the box top (a pull handle the curled fingers can pass under: with the bar level
with the face the cage closed on the box edge and the opening fingers shot the drawer shut at 1 m/s, drawer_diag 2026-11-29); the carcass around the drawer is not modelled (stated). The layout (bar height, radius and
angle about the waist axis) is searched so the whole hand line is reachable with the cage orientation. No weld, no locked fingers,
real actuator limits; the base is free-standing on the CoP-balanced stance."""
import numpy as np
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register


def _mj():
    import mujoco
    return mujoco


class _DrawerScene(Scene):
    def __init__(self, body, D):
        super().__init__(body); self._D = D

    def spec(self):
        mj = _mj(); s = super().spec(); D = self._D
        n, w = np.asarray(D["n"], float), np.asarray(D["w"], float)      # n: rail direction (toward the robot = open), w: bar axis
        yaw = float(np.arctan2(n[1], n[0])); q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        b = s.worldbody.add_body(name="drawer", pos=list(D["body_pos"])); b.quat = q                     # local x = n (open), y = w
        j = b.add_joint(name="drawer_slide", type=mj.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[-0.005, D["travel"]], damping=D["damping"])
        j.frictionloss = D["frictionloss"]; j.limited = 1
        hx, hy, hz = D["half"]
        b.add_geom(name="drawer_box", type=mj.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], mass=D["mass"], rgba=[0.6, 0.45, 0.3, 1], friction=[0.6, 0.02, 0.001])
        so = D["standoff"]; r = D["bar_r"]; L = D["bar_half"]
        zb = D["bar_dz"]; zlo = min(zb, hz) - 0.004                         # end brackets: from the box (face / top) out to the bar ends
        for k, sy in enumerate((-1, 1)):
            b.add_geom(name=f"standoff{k}", type=mj.mjtGeom.mjGEOM_BOX, size=[so / 2 + 0.004, 0.004, (zb - zlo) / 2 + 0.004],
                       pos=[hx + so / 2 - 0.004, sy * (L - 0.006), (zb + zlo) / 2], mass=0.005, rgba=[0.5, 0.5, 0.55, 1])
        g = b.add_geom(name="drawer_handle", type=mj.mjtGeom.mjGEOM_CAPSULE, size=[r, L, 0], pos=[hx + so, 0, D["bar_dz"]],
                       quat=[np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0], mass=0.01, rgba=[0.75, 0.75, 0.8, 1], friction=[1.0, 0.02, 0.001])
        g.condim = 4
        for key in s.keys:                                                # the keyframe gains the rail's one dof
            key.qpos = list(key.qpos) + [0.0]
            if len(key.qvel): key.qvel = list(key.qvel) + [0.0]
        return s


def build_cage_drawer(body, p, dt, seed, pert, close=False):
    from movement_law import goals as G
    from .library import perturb, make_init, _key_id, _ik_plan
    from .library9 import settled
    from .library40 import _pregrasp_init
    from .library46 import two_handed, _cage, _grip_dir, _chain_ok, two_hand_factory, HANDS
    from movement_law.construct.traj import Plan
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    b2 = settled(two_handed(body), p["stance_compliance"]); mj = _mj()
    m0 = Scene(b2).compile(); d0 = mj.MjData(m0); mj.mj_resetDataKeyframe(m0, d0, _key_id(m0, b2)); mj.mj_forward(m0, d0)
    mp, cav, th = _cage(b2, m0, d0, "right_hand", p["bar_r"], out=p.get("cav_out", 0.0))
    c = np.array(d0.xpos[m0.body(b2.root_body).id][:2]); L = p["pull"]; q_start = p["start_open"] if close else 0.0
    hx = p["half"][0]; pick = None; why = []; n_self = 0; self_why = None
    from .library40 import _apply_chain, _self_hits
    d_chk = mj.MjData(m0); d_chk.qpos[:] = d0.qpos; mj.mj_forward(m0, d_chk)
    for zh in p["bar_z"]:
        for r in p["r_bar"]:
            for a in p["a_bar"]:
                u = np.array([np.cos(a), np.sin(a)]); n = -u; w = np.array([-u[1], u[0]])          # rail toward the robot
                bar0 = np.r_[c + u * r, zh]                                                        # the handle at the closed (or start) position
                bar_s = bar0 + np.r_[n * q_start, 0.0]; bar_e = bar_s + np.r_[n * (-L if close else L), 0.0]
                k = dict(approach=(0.0, 0.0, -1.0), grip_dir=_grip_dir(np.r_[w, 0.0])); cl = np.array([0, 0, p["clear"]])
                back = bar_e + np.r_[n * p["release_back"] * (-1 if close else 1), 0.0]       # release while drawing away from the drawer face
                pts = [bar_s + cl, bar_s, bar_e, back, back + cl]; q = None
                for gd in (k["grip_dir"], tuple(-np.asarray(k["grip_dir"]))):
                    kk = dict(k, grip_dir=gd); q = mp.chain_q(d0); Qs = []
                    for x in pts[:3]:                                   # above the handle, on it, end of the stroke (the withdrawal is solved later)
                        q, e_, a_ = mp.solve(q, np.asarray(x, float), **kk)
                        if e_ > 3e-3 or a_ > 3e-2: q = None; break
                        Qs.append(q)
                    if q is None: continue
                    # the arm must not pass through the robot's own body anywhere on the stroke (the unscreened layouts put the
                    # elbow and wrist links inside the torso: drawer_plan_collide, 2026-11-30)
                    for qa, qb in zip(Qs[:-1], Qs[1:]):
                        for s_ in (0.0, 0.5, 1.0):
                            _apply_chain(mp, d_chk, qa + (qb - qa) * s_); hit = _self_hits(m0, d_chk)
                            if hit: q = None; n_self += 1; self_why = f"{hit[0][0]} / {hit[0][1]} {1000 * hit[0][2]:.0f} mm"; break
                        if q is None: break
                    if q is not None: break
                if q is None: why.append(f"z {zh} r {r} a {a:+.2f}"); continue
                pick = (zh, r, a, n, w, bar0, pts, kk); break
            if pick: break
        if pick: break
    if pick is None: raise RuntimeError(f"no reachable drawer layout (cage orientation): tried {len(why)}, {n_self} rejected for self-collision ({self_why})")
    zh, r, a, n, w, bar0, pts, kk = pick
    pts = [x + np.r_[p["_dxy"], 0.0] for x in pts]
    face = bar0[:2] - n * p["standoff"]                                                  # drawer front face (the bar stands off it toward the robot)
    body_c = face - n * hx                                                               # drawer box centre at closed
    D = dict(n=tuple(n), w=tuple(w), body_pos=(*(body_c + p["_dxy"]), zh - p["bar_dz"]), travel=p["travel"], damping=p["damping"] * p["_mass_scale"],
             frictionloss=p["frictionloss"] * p["_mass_scale"], half=tuple(p["half"]), standoff=p["standoff"], bar_r=p["bar_r"], bar_half=p["bar_half"],
             bar_dz=p["bar_dz"], mass=p["mass"] * p["_mass_scale"])
    def scene(): return _DrawerScene(b2, D)
    m1 = scene().compile(dt); d1 = mj.MjData(m1); mj.mj_resetDataKeyframe(m1, d1, _key_id(m1, b2))
    jd = m1.joint("drawer_slide"); d1.qpos[m1.jnt_qposadr[jd.id]] = q_start; mj.mj_forward(m1, d1)
    plans = []; cavs = []; ths = []; joint_q = []; open_act = []; worst = 0.0
    for h in HANDS:
        mp_h, cav_h, th_h = _cage(b2, m1, d1, h, p["bar_r"], out=p.get("cav_out", 0.0)); cavs.append(cav_h); ths.append(th_h)
        if h == "right_hand":
            q_pre, _, _ = mp_h.solve(mp_h.chain_q(d1), pts[0], **kk)
            for i, j in enumerate(mp_h.joints): d1.qpos[m1.jnt_qposadr[j]] = q_pre[i]
            mj.mj_forward(m1, d1)
            wps = [(p["settle_s"], None, "open", "settle: the hand open above the handle"), (1.0, tuple(pts[1]), "open", "descend: the bar into the cage", kk),
                   (1.4, None, "max", "cage closes (1 s ramp)"), (p["pull_s"], tuple(pts[2]), "max", "push the drawer shut" if close else "pull the drawer open", kk),
                   (1.0, tuple(pts[3]), "open", "let go while drawing the hand back (opening fingers would push the drawer face)", kk),
                   (1.0, tuple(pts[4]), "open", "hand up and clear", kk), (p["hold_s"], None, "open", "hold")]
            if p["release"] == "axis":
                # release across the rail: the drawer cannot move vertically, so unseating the hand upward (the open side of the
                # grasp) and its friction do no work on the rail. Unload in place, withdraw with the fingers still, open in free air.
                # the highest withdrawal the cage orientation reaches from the end of the stroke (the full clearance is out of reach
                # at the far end of a close: "IK misses the drawer plan by 1.000 m", 2026-11-30)
                q_e = _chain_ok(mp_h, mp_h.chain_q(d1), pts[:3], kk); up = None
                for h_ in (p["clear"], 0.05, 0.03, 0.02, 0.01):
                    if q_e is not None and _chain_ok(mp_h, q_e, [pts[2] + np.array([0, 0, h_])], kk) is not None: up = h_; break
                if up is None: raise RuntimeError("no reachable withdrawal above the handle at the end of the stroke")
                wps = wps[:4] + [(p["ease_s"], None, "ease", "unload the squeeze in place (fingers hold their measured pose)"),
                                 (p["lift_s"], tuple(pts[2] + np.array([0, 0, up])), "ease", f"withdraw straight up {100 * up:.0f} cm, fingers still", kk),
                                 (1.0, None, "open", "open the hand in free air"), (p["hold_s"], None, "open", "hold")]
            pl, wv = _ik_plan(mp_h, d1, wps); worst = max(worst, wv)
            joint_q += [(m1.joint(j).name, float(q_pre[i])) for i, j in enumerate(mp_h.joints)]
        else:
            q0 = mp_h.chain_q(d1); pl = Plan(q0, grip0="open").add(30.0, q0, "open", "left hand holds still")
        open_act += [(m1.actuator(i).name, float(v)) for i, v in mp_h.open_cmd.items()]; plans.append(pl)
    if worst > 3e-3: raise RuntimeError(f"IK misses the drawer plan by {worst:.3f} m")
    dur = plans[0].duration
    base_init = _pregrasp_init(b2, rng, p["_noise"], joint_q, open_act)
    def init(m, d):
        base_init(m, d); d.qpos[m.jnt_qposadr[m.joint("drawer_slide").id]] = q_start; mj.mj_forward(m, d)
    # drawer frame +x = n (toward the robot), so opening increases the slide joint
    goal = G.AllOf(G.JointRotated(joint="drawer_slide", angle=(-p["close_tol"] if close else p["open_min"]), sense=(-1 if close else 1)), G.NoForbiddenContact(),
                   G.ArticulationControlled(joint="drawer_slide", obj="drawer", sense=(-1 if close else 1)))
    return Episode(lambda: scene().compile(dt), init, Lazy(two_hand_factory(b2, plans, cavs, ths, compliance=p["stance_compliance"])), goal, dur + 0.3,
                   objects=("drawer",), info=dict(bar_z=zh, r=r, a=a, release=p["release"], self_collision_rejects=n_self, ik_err=worst, grip="palm-down cage on the handle bar", carcass="not modelled"))


DRAWER_DEFAULTS = dict(stance_compliance=0.15, bar_z=(0.85, 0.80, 0.90, 0.75), r_bar=(0.30, 0.33, 0.27, 0.36, 0.39, 0.42, 0.45), a_bar=(-0.35, -0.2, -0.5, 0.0, -0.65, -0.8),
                       pull=0.12, open_min=0.09, start_open=0.13, close_tol=0.02, travel=0.25, damping=3.0, frictionloss=0.5,
                       half=(0.12, 0.14, 0.05), standoff=0.05, bar_r=0.009, bar_half=0.06, bar_dz=0.075, mass=0.6, clear=0.08,
                       settle_s=0.5, pull_s=2.0, hold_s=0.8, release_back=0.04, offset_m=0.01, noise_rad=0.01, mass_frac=0.3,
                       release="axis", ease_s=1.1, lift_s=1.0)

# close: stand back so the handle is 0.40 m out (layout map 2026-11-30, seed 0 nominal, guarded goal: 0.36 / 0.44 m the wrist yaw link
# presses the handle at 58 / 149 N; 0.40 m clean). Open has no clean distance (0.36-0.38 m the wrist pulls, >= 0.39 m the drawer does not move).
DRAWER_CLOSE_LAYOUT = dict(r_bar=(0.40, 0.39, 0.41))

for _close, _nm, _desc in ((False, "cage_drawer_open_legged", "cage the drawer's handle bar palm-down and pull the drawer open along its rail"),
                           (True, "cage_drawer_close_legged", "cage the drawer's handle bar palm-down and push the drawer shut along its rail")):
    register(Skill(_nm, "constrained_translation:drawer", "grasp", frozenset({"legged", "arm", "statically_stable_stance"}),
                   (lambda c: (lambda b, p, dt, s, pe: build_cage_drawer(b, p, dt, s, pe, close=c)))(_close), _desc,
                   "drawers, cabinet pull-outs, sliding trays (G1 cage grasp)", defaults=dict(DRAWER_DEFAULTS, **(DRAWER_CLOSE_LAYOUT if _close else {})),
                   perturbations=("nominal", "offset", "init_noise", "mass")))


def seat_retarget_factory(body, plans, cavs, th_opens, wps, i_seat, axis=(0.0, 0.0, 1.0), compliance=0.15, ramp_s=1.0, max_shift=0.05, i_ease=None, n_sub=7, max_jump=0.25, i_land=None, obj=None, f_land=2.0, i_float=None):
    """two_hand_factory whose first hand re-solves the rest of its plan once the grasp has seated. Along `axis` (a direction the
    object cannot move in: a hinge's axis, the normal of a rail) the object, not the plan, decides where the hand sits; a stiff
    position plan that disagrees presses on the constraint for the whole motion (the door traces: 40-50 N down on the handle,
    shoulder pitch at its limit). At the start of waypoint i_seat the hand's measured offset from its commanded point along the
    axis is added to every later waypoint, so the arm stops pushing on the constraint. Bounded by max_shift; logged."""
    from movement_law.construct.stance import Stance
    from movement_law.construct.traj import Plan
    from .library40 import CageManip
    from .library46 import with_hand, HANDS
    ax = np.asarray(axis, float); t_seat = sum(w_[0] for w_ in wps[:i_seat])
    x_seat = next(np.asarray(w_[1], float) for w_ in reversed(wps[:i_seat]) if w_[1] is not None)
    t_ease = sum(w_[0] for w_ in wps[:i_ease]) if i_ease is not None else None
    t_float = sum(w_[0] for w_ in wps[:i_float]) if i_float is not None else None
    x_ease = next(np.asarray(w_[1], float) for w_ in reversed(wps[:i_ease]) if w_[1] is not None) if i_ease is not None else None
    def factory(m, d):
        st = Stance(body, m, d, compliance=compliance, q_des=getattr(body, "_stance_qdes", None))
        if len(st.feet) == 2: st.enable_cop(k_xi=3.0, margin=0.02, kb=0.0)
        mps = [CageManip(with_hand(body, h), m, d, cav=c, thumb_open=t) for h, c, t in zip(HANDS, cavs, th_opens)]
        pl0 = Plan(plans[0].q0, grip0=plans[0].grip0); pl0.segs = list(plans[0].segs); pls = [pl0] + list(plans[1:]); state = dict(done=False)
        mj = _mj(); f6 = np.zeros(6); hand_g = obj_g = set()
        if i_land is not None:
            from movement_law.spec.derive import subtree
            hs = set(subtree(m, mps[0].eb)); ob = m.body(obj).id
            hand_g = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hs}; obj_g = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == ob}
            t_land0 = sum(w_[0] for w_ in wps[:i_land]); t_land1 = t_land0 + wps[i_land][0]
        def f(m_, d_):
            st(m_, d_)
            if i_land is not None and not state.get("landed") and t_land0 <= d_.time < t_land1:
                # guarded landing: the descent stops at first touch instead of driving on to the planned point (which sits ~3 cm
                # below where the bar lets the hand be: the closed door was pressed 0.052 rad into its back-stop, 2026-11-30)
                fsum = 0.0
                for i in range(d_.ncon):
                    c = d_.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
                    if (g1 in hand_g and g2 in obj_g) or (g2 in hand_g and g1 in obj_g):
                        mj.mj_contactForce(m_, d_, i, f6); fsum += abs(float(f6[0]))
                if fsum > f_land:
                    state["landed"] = True; qm = np.asarray(mps[0].chain_q(d_), float)
                    pl0.segs[i_land] = (pl0.segs[i_land][0], qm, pl0.segs[i_land][2], pl0.segs[i_land][3])
                    for i in range(i_land + 1, i_seat):
                        if wps[i][1] is None: pl0.segs[i] = (pl0.segs[i][0], qm, pl0.segs[i][2], pl0.segs[i][3])
                    print(f"LANDED t={d_.time:.2f} first touch {fsum:.1f} N, descent stopped", flush=True)
            if not state["done"] and d_.time >= t_seat:
                state["done"] = True; mp = mps[0]
                raw = float((mp.point_pos(d_) - x_seat) @ ax); dz = float(np.clip(raw, -max_shift, max_shift)); q = pl0.segs[i_seat - 1][1]; worst = 0.0
                if state.get("q_float") is not None:                      # the arc starts from where the floating arm ended
                    q = state["q_float"]; pl0.segs[i_seat - 1] = (pl0.segs[i_seat - 1][0], q, pl0.segs[i_seat - 1][2], pl0.segs[i_seat - 1][3])
                for i in range(i_seat, len(wps)):
                    dur, xyz, grip, lab = wps[i][:4]
                    if xyz is not None:
                        q, e, _ = mp.solve(q, np.asarray(xyz, float) + dz * ax, **(wps[i][4] if len(wps[i]) > 4 else {})); worst = max(worst, e)
                    pl0.segs[i] = (float(dur), np.asarray(q, float), grip, lab)
                print(f"SEAT_RETARGET t={d_.time:.2f} shift along the constraint axis {1000 * dz:+.1f} mm (measured {1000 * raw:+.1f}), ik_err {worst:.4f}", flush=True)
            if i_ease is not None and not state.get("eased") and d_.time >= t_ease:
                # before letting go the ARM is unloaded too: its target becomes its measured pose (no servo error pressing the
                # hand into the object), and the withdrawal is re-solved as the planned displacement from where the hand is
                state["eased"] = True; mp = mps[0]; q = np.asarray(mp.chain_q(d_), float); x_now = np.asarray(mp.point_pos(d_), float)
                e_q = float(np.max(np.abs(q - pl0.segs[i_ease - 1][1]))); worst = 0.0; step = 0.0; new = []; x_prev = x_now; clipped = None
                for i in range(i_ease, len(wps)):
                    dur, xyz, grip, lab = wps[i][:4]
                    if xyz is None: new.append((float(dur), np.asarray(q, float), grip, lab)); continue
                    # a straight Cartesian withdrawal in n_sub short steps: one joint-space segment over the whole lift swept the
                    # hand sideways into the handle bracket before it had risen 5 mm (door trace G, 2026-11-30)
                    x_to = x_now + (np.asarray(xyz, float) - x_ease); kw = wps[i][4] if len(wps[i]) > 4 else {}
                    for k in range(1, n_sub + 1):
                        qn, e, _ = mp.solve(q, x_prev + (x_to - x_prev) * k / n_sub, **kw); st_k = float(np.max(np.abs(qn - q)))
                        if st_k > max_jump or e > 3e-3:
                            # the arm branch ends here: clip the line and hold (never flip branch next to the object); as strike_line
                            clipped = float(np.linalg.norm(x_to - x_prev)) * (k - 1) / n_sub
                            new.append((float(dur) * (n_sub - k + 1) / n_sub, np.asarray(q, float), grip, f"{lab} (clipped, held)")); break
                        worst = max(worst, e); step = max(step, st_k); q = qn
                        new.append((float(dur) / n_sub, np.asarray(q, float), grip, f"{lab} {k}/{n_sub}"))
                    x_prev = x_to
                pl0.segs[i_ease - 1] = (pl0.segs[i_ease - 1][0], np.asarray(mp.chain_q(d_), float), pl0.segs[i_ease - 1][2], pl0.segs[i_ease - 1][3])
                pl0.segs = pl0.segs[:i_ease] + new
                print(f"ARM_EASE t={d_.time:.2f} arm servo error released {e_q:.3f} rad (max joint), withdrawal in {n_sub} steps, max joint step {step:.3f} rad, {'full' if clipped is None else f'clipped at {1000 * clipped:.0f} mm'}, ik_err {worst:.4f}", flush=True)
            for k_, (mp, pl) in enumerate(zip(mps, pls)):
                q, qd, g, _ = pl.at(d_.time)
                if k_ == 0 and t_float is not None and t_float <= d_.time < t_seat:
                    # while the fingers close the arm follows the object: its target is its own measured pose (the servo's gravity
                    # feed-forward holds the weight), so the wedge forms around the bar where it is instead of pushing it
                    q = np.asarray(mp.chain_q(d_), float); qd = 0 * q; state["q_float"] = q
                mp.servo.command(m_, d_, mp.to_servo(q), mp.to_servo(qd)); mp.grip(d_, g or "open", ramp_s=ramp_s)
        return f
    return factory


# ------------------------------------------------------------------ hinged door (cabinet / fridge / microwave) by its handle bar
class _DoorScene(Scene):
    def __init__(self, body, D):
        super().__init__(body); self._D = D

    def spec(self):
        mj = _mj(); s = super().spec(); D = self._D; yaw = D["yaw"]
        b = s.worldbody.add_body(name="door", pos=list(D["hinge"])); b.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]   # local x: hinge -> free edge, y: toward the robot
        sd = D.get("side", 1.0)                                           # +1: hinge on the robot's right of the handle; -1: mirrored door
        j = b.add_joint(name="door_hinge", type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 0, sd], range=[-0.05, 1.6], damping=D["damping"])   # positive = opening toward the robot on either hand
        j.frictionloss = D["frictionloss"]; j.limited = 1
        W_, t_, H_ = D["width"], D["thick"], D["height"]
        b.add_geom(name="door_panel", type=mj.mjtGeom.mjGEOM_BOX, size=[W_ / 2, t_ / 2, H_ / 2], pos=[W_ / 2, 0, 0], mass=D["mass"], rgba=[0.65, 0.5, 0.35, 1])
        so, r, L, xb, zb = D["standoff"], D["bar_r"], D["bar_half"], D["bar_x"], D["bar_dz"]
        zlo = min(zb, H_ / 2) - 0.004                                     # brackets from the panel's top edge up / out to the bar ends
        for k, sx in enumerate((-1, 1)):
            b.add_geom(name=f"door_bracket{k}", type=mj.mjtGeom.mjGEOM_BOX, size=[0.004, so / 2 + 0.004, (zb - zlo) / 2 + 0.004],
                       pos=[xb + sx * (L - 0.006), sd * (t_ / 2 + so / 2 - 0.004), (zb + zlo) / 2], mass=0.005, rgba=[0.5, 0.5, 0.55, 1])
        g = b.add_geom(name="door_handle", type=mj.mjtGeom.mjGEOM_CAPSULE, size=[r, L, 0], pos=[xb, sd * (t_ / 2 + so), zb],
                       quat=[np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0], mass=0.01, rgba=[0.75, 0.75, 0.8, 1], friction=[1.0, 0.02, 0.001])
        g.condim = 4
        for key in s.keys:
            key.qpos = list(key.qpos) + [0.0]
            if len(key.qvel): key.qvel = list(key.qvel) + [0.0]
        return s


def build_cage_door(body, p, dt, seed, pert, close=False):
    """Palm-down cage on a horizontal handle bar near the door's free edge (bar along the panel, 2.5 cm above the panel's top edge on
    brackets: with the bar mid-panel the open fingers start inside the panel, 258 N, door_diag 2026-11-29; mid-height handles on tall
    panels are outside this grasp: stated limit), then the hand follows the
    handle's arc about the vertical hinge, the fingers turning with the door (the wrist follows the bar's yaw); let go while
    drawing the hand back off the bar, hand up."""
    from movement_law import goals as G
    from .library import perturb, _key_id, _ik_plan
    from .library9 import settled
    from .library40 import _pregrasp_init
    from .library46 import two_handed, _cage, _grip_dir, _chain_ok, two_hand_factory, HANDS
    from movement_law.construct.traj import Plan
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    b2 = settled(two_handed(body), p["stance_compliance"]); mj = _mj()
    m0 = Scene(b2).compile(); d0 = mj.MjData(m0); mj.mj_resetDataKeyframe(m0, d0, _key_id(m0, b2)); mj.mj_forward(m0, d0)
    mp, cav, th = _cage(b2, m0, d0, "right_hand", p["bar_r"])
    c = np.array(d0.xpos[m0.body(b2.root_body).id][:2])
    ang = p["angle"] + p["over"]; a0 = p["start_open"] if close else 0.0; a1 = (a0 - ang) if close else ang
    so = p["standoff"]; t_ = p["thick"]; xb = p["bar_x"]; pick = None; tried = 0; n_self = 0; self_why = None
    from .library40 import _apply_chain, _self_hits
    d_chk = mj.MjData(m0); d_chk.qpos[:] = d0.qpos; mj.mj_forward(m0, d_chk)
    for zh in p["bar_z"]:
        for r in p["r_bar"]:
            for a in p["a_bar"]:
                for side in ((1.0, -1.0) if not p["hinge_side"] else (float(np.sign(p["hinge_side"])),)):   # the hinge on either side of the handle (0: first that is reachable)
                    u = np.array([np.cos(a), np.sin(a)]); nrm = -u                            # panel normal toward the robot
                    bar0 = c + u * r                                                         # handle centre at the door's closed pose
                    w = np.array([-u[1], u[0]]) * side                                       # panel direction hinge -> free edge
                    hinge = bar0 - w * xb - nrm * (t_ / 2 + so)
                    yaw = float(np.arctan2(w[1], w[0]))
                    def at(q):                                                               # handle centre and bar axis at hinge angle q
                        g_ = yaw + side * q                                                  # the mirrored door opens by a negative world rotation
                        R = np.array([[np.cos(g_), -np.sin(g_)], [np.sin(g_), np.cos(g_)]])
                        loc = np.array([xb, (t_ / 2 + so) * side])
                        return np.r_[hinge + R @ loc, zh], np.r_[R @ np.array([1.0, 0.0]), 0.0]
                    qs = np.linspace(a0, a1, p["n_arc"]); P = [at(q) for q in qs]; cl = np.array([0, 0, p["clear"]])
                    tried += 1; ok = None
                    for sg in ((1.0, -1.0) if p["sg_first"] > 0 else (-1.0, 1.0)):
                        ks = [dict(approach=(0.0, 0.0, -1.0), grip_dir=tuple(sg * np.asarray(_grip_dir(ax)))) for _, ax in P]
                        q = mp.chain_q(d0); good = True; Qs = []
                        for (x, _), k in zip([(P[0][0] + cl, None)] + P, [ks[0]] + ks):
                            q, e, aerr = mp.solve(q, np.asarray(x, float), **k)
                            if e > 3e-3 or aerr > 3e-2: good = False; break
                            Qs.append(q)
                        if good:
                            # the arm must not pass through the robot's own body anywhere on the arc (the first layout that IK
                            # accepted drove the wrist 15 mm into the torso for 1.1 s: shoulder pitch at its limit, 2026-11-30)
                            for qa, qb in zip(Qs[:-1], Qs[1:]):
                                for s_ in (0.5, 1.0):
                                    _apply_chain(mp, d_chk, qa + (qb - qa) * s_); hit = _self_hits(m0, d_chk)
                                    if hit: good = False; n_self += 1; self_why = f"{hit[0][0]} / {hit[0][1]} {1000 * hit[0][2]:.0f} mm"; break
                                if not good: break
                        if good: ok = ks; break
                    if ok is None: continue
                    pick = (zh, r, a, side, hinge, yaw, P, ok); break
                if pick: break
            if pick: break
        if pick: break
    if pick is None: raise RuntimeError(f"no reachable door layout (cage orientation along the arc): tried {tried}, {n_self} rejected for self-collision ({self_why})")
    zh, r, a, side, hinge, yaw, P, ks = pick
    # door frame: local x along the panel (hinge -> free edge); with side -1 local y points away from the robot, so the handle and
    # brackets sit at -y and the hinge axis is -z (the joint angle stays positive toward the robot)
    D = dict(hinge=(*(hinge + p["_dxy"]), zh - p["bar_dz"]), yaw=yaw, damping=p["damping"] * p["_mass_scale"], frictionloss=p["frictionloss"] * p["_mass_scale"],
             width=p["width"], thick=t_, height=p["height"], standoff=so, bar_r=p["bar_r"], bar_half=p["bar_half"], bar_x=xb, bar_dz=p["bar_dz"],
             mass=p["mass"] * p["_mass_scale"], side=side)
    def scene(): return _DoorScene(b2, D)
    m1 = scene().compile(dt); d1 = mj.MjData(m1); mj.mj_resetDataKeyframe(m1, d1, _key_id(m1, b2))
    d1.qpos[m1.jnt_qposadr[m1.joint("door_hinge").id]] = a0; mj.mj_forward(m1, d1)
    hg = m1.geom("door_handle").id; got = np.array(d1.geom_xpos[hg])
    if np.linalg.norm(got - P[0][0]) > 0.01: raise RuntimeError(f"door frame mismatch: handle at {np.round(got, 3)} vs planned {np.round(P[0][0], 3)}")
    plans = []; cavs = []; ths = []; joint_q = []; open_act = []; worst = 0.0; cl = np.array([0, 0, p["clear"]])
    for h in HANDS:
        mp_h, cav_h, th_h = _cage(b2, m1, d1, h, p["bar_r"]); cavs.append(cav_h); ths.append(th_h)
        if h == "right_hand":
            q_pre, _, _ = mp_h.solve(mp_h.chain_q(d1), P[0][0] + cl, **ks[0])
            for i, j in enumerate(mp_h.joints): d1.qpos[m1.jnt_qposadr[j]] = q_pre[i]
            mj.mj_forward(m1, d1)
            back = P[-1][0] + np.r_[-(P[-1][0][:2] - hinge) / max(np.linalg.norm(P[-1][0][:2] - hinge), 1e-9) * 0.0, 0.0]
            nb = P[-1][0].copy(); nb[:2] = nb[:2] + (nb[:2] - (hinge + (P[-1][0][:2] - hinge))) * 0.0
            # drawing back: along the handle's outward normal at the end pose (away from the panel)
            ge = yaw + side * a1; out = np.r_[np.array([-np.sin(ge), np.cos(ge)]) * side, 0.0]
            rel = P[-1][0] + out * p["release_back"]
            # grip sized to the door's demand (the hold is a wedge from above, so a full-strength close is reacted by the arm: 50 N
            # down on the bar, shoulder pitch saturated, door traces 2026-11-30): tangential force at the handle from the declared
            # hinge friction, damping and inertia at the planned peak rate, times a safety factor, through the finger's lever
            T_seg = p["turn_s"] / (len(P) - 1); dq = abs(a1 - a0) / (len(P) - 1); w_pk = 1.875 * dq / T_seg; al_pk = 5.77 * dq / T_seg ** 2
            I_h = D["mass"] * p["width"] ** 2 / 3.0; F_t = (D["frictionloss"] + D["damping"] * w_pk + I_h * al_pk) / xb
            fj = [r.joint_id for r in mp_h.fingers if abs(mp_h.max_cmd.get(r.index, 0) - mp_h.open_cmd.get(r.index, 0)) > 1e-6]
            lever = float(max(np.linalg.norm(mp_h.point_pos(d1) - d1.xanchor[j]) for j in fj))
            tau_g = p["grip_safety"] * F_t * lever; grip = "max" if p["grip"] == "max" else f"snug:{tau_g:.3f}"
            grip_info = dict(F_t=round(F_t, 2), lever=round(lever, 3), tau=round(tau_g, 3), grip=grip)
            wps = [(p["settle_s"], None, "open", "settle: the hand open above the handle"), (1.0, tuple(P[0][0]), "open", "descend: the bar into the cage", ks[0]),
                   (1.4, None, "max", "cage closes (1 s ramp)")]
            if grip != "max": wps += [(1.1, None, grip, "relax to the grip the door needs")]
            wps += [(p["turn_s"] / (len(P) - 1), tuple(x), grip, f"{'push' if close else 'pull'} along the arc {i}/{len(P) - 1}", k) for i, ((x, _), k) in enumerate(zip(P[1:], ks[1:]), 1)]
            if p["release"] == "axis":
                # release along the hinge axis: the door cannot move along its own axis, so neither the unseating contacts nor their
                # friction put a moment on it. Unload the squeeze in place first, withdraw with the fingers still, open in free air.
                up = np.array([0.0, 0.0, p["release_up"]])
                wps += [(p["ease_s"], None, "ease", "unload the squeeze in place (fingers hold their measured pose)"),
                        (p["lift_s"], tuple(P[-1][0] + up), "ease", "withdraw along the hinge axis, fingers still", ks[-1]),
                        (1.0, None, "open", "open the hand in free air"), (p["hold_s"], None, "open", "hold")]
            else:
                wps += [(1.0, tuple(rel), "open", "let go while drawing the hand off the bar", ks[-1]), (1.0, tuple(rel + cl), "open", "hand up and clear", ks[-1]),
                        (p["hold_s"], None, "open", "hold")]
            pl, wv = _ik_plan(mp_h, d1, wps); worst = max(worst, wv); door_wps = wps; i_seat = next(i for i, w_ in enumerate(wps) if "along the arc" in w_[3])
            joint_q += [(m1.joint(j).name, float(q_pre[i])) for i, j in enumerate(mp_h.joints)]
        else:
            q0 = mp_h.chain_q(d1); pl = Plan(q0, grip0="open").add(30.0, q0, "open", "left hand holds still")
        open_act += [(m1.actuator(i).name, float(v)) for i, v in mp_h.open_cmd.items()]; plans.append(pl)
    if worst > 3e-3: raise RuntimeError(f"IK misses the door plan by {worst:.3f} m")
    if len(plans[0].segs) != len(door_wps): raise RuntimeError("door plan was detoured; the seat retarget needs one segment per waypoint")
    base_init = _pregrasp_init(b2, rng, p["_noise"], joint_q, open_act)
    def init(m, d):
        base_init(m, d); d.qpos[m.jnt_qposadr[m.joint("door_hinge").id]] = a0; mj.mj_forward(m, d)
    goal = G.AllOf(G.JointRotated(joint="door_hinge", angle=(-p["close_tol"] if close else p["angle"]), sense=(-1 if close else 1)), G.NoForbiddenContact(),
                   G.ArticulationControlled(joint="door_hinge", obj="door", sense=(-1 if close else 1), back_tol=0.05))
    i_ease = next((i + 1 for i, w_ in enumerate(door_wps) if w_[2] == "ease" and w_[1] is None), None)   # the withdrawal that follows the in-place unload
    fac = (seat_retarget_factory(b2, plans, cavs, ths, door_wps, i_seat, compliance=p["stance_compliance"], i_ease=i_ease,
                                 i_land=(1 if p["guarded_landing"] else None), obj="door", f_land=float(p["guarded_landing"]) if p["guarded_landing"] else 2.0,
                                 i_float=(2 if p["float_close"] else None)) if p["seat_retarget"]
           else two_hand_factory(b2, plans, cavs, ths, compliance=p["stance_compliance"]))
    return Episode(lambda: scene().compile(dt), init, Lazy(fac), goal, plans[0].duration + 0.3,
                   objects=("door",), info=dict(bar_z=zh, r=r, a=a, hinge=hinge.tolist(), hinge_side=side, release=p["release"], grip_sizing=grip_info, layouts_tried=tried, self_collision_rejects=n_self, ik_err=worst, grip="palm-down cage on the handle bar", carcass="not modelled"))


DOOR_DEFAULTS = dict(stance_compliance=0.15, bar_z=(0.85, 0.80, 0.90), r_bar=(0.30, 0.33, 0.27, 0.36, 0.39, 0.42), a_bar=(-0.35, -0.2, -0.5, 0.0, -0.65, -0.8),
                     angle=0.6, over=0.15, start_open=0.8, close_tol=0.1, n_arc=8, width=0.30, thick=0.02, height=0.35, standoff=0.05,
                     bar_r=0.009, bar_half=0.05, bar_x=0.24, bar_dz=0.20, damping=0.5, frictionloss=0.2, mass=0.8, clear=0.08,
                     settle_s=0.5, turn_s=3.0, hold_s=0.8, release_back=0.04, sg_first=1.0, offset_m=0.01, noise_rad=0.01, mass_frac=0.3,
                     release="axis", ease_s=1.1, lift_s=1.0, release_up=0.07, hinge_side=0, grip="sized", grip_safety=3.0, seat_retarget=True, float_close=False, guarded_landing=0.0)   # guarded_landing: 0 off, else the hand-object contact force (N) at which the descent stops

for _close, _nm, _desc in ((False, "cage_door_open_legged", "cage a door's handle bar palm-down and pull the door open around its hinge"),
                           (True, "cage_door_close_legged", "cage a door's handle bar palm-down and push the door shut around its hinge")):
    register(Skill(_nm, "constrained_rotation:door", "grasp", frozenset({"legged", "arm", "statically_stable_stance"}),
                   (lambda c: (lambda b, p, dt, s, pe: build_cage_door(b, p, dt, s, pe, close=c)))(_close), _desc,
                   "cabinet, fridge and microwave doors (G1 cage grasp)", defaults=dict(DOOR_DEFAULTS),
                   perturbations=("nominal", "offset", "init_noise", "mass")))
