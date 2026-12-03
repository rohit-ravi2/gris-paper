"""Generic skills, forty-first set (object-aware-dev library39, renamed on the G1 integration branch): object-awareness, second showcase (shovel dig; next step of OBJECT_AWARENESS.md §6). MIT licence.

  shovel_dig  transfer:granular:dig  tool_dig  pick up a shovel whose 'dig' affordance is DERIVED from its geometry (a thin
              blade plate beyond the handle's far end), drive the blade into a walled bed of grains along the blade's plane,
              lift the load, carry it over a tray and tip it out by rolling the tool about its handle.

What the object layer contributes, read from the models: the shovel's spec (handle, blade plate and its frame, mass, COM,
inertia), the 'dig' tag, the GRAIN's spec (radius, mass: one grain is an object too), the PREDICTED LOAD (one layer of grains
over the blade area: n = floor(blade length / 2r) x floor(blade width / 2r) grains at the blade centre; a declared fill rule),
the grasp chosen for the LOADED tool (ObjectSpec.loaded + choose_grasp) and the joint feed-forward that carries the loaded tool.
aware=False: the same controller with the object-blind spec (massless tool, no predicted load): it grasps for leverage at the
grip end, adds no feed-forward, and the load's torque exceeds what the jaws can resist."""
import numpy as np
from movement_law import goals as G
from movement_law import objects as O
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register, ConstructionError
from .library import make_init, perturb, _probe_manip, _ik_plan
from .library38 import _at_q, _rot, _jaw_pose, _seg_dist, _eff_geometry, _footprint, _static_obstacles, STIFF_REF, STIFF_IMP
from .manip import Manip


def _mj():
    import mujoco
    return mujoco


class _DigScene(Scene):
    """Scene + a shovel (one free body: handle box along +x from its grip end, a vertical neck, a thin blade plate below and
    beyond it, blade bottom on the floor), a rest under the grip end, a walled bin of grains open toward the approach, a tray."""
    def __init__(self, body, T, B, R):
        super().__init__(body); self._T = T; self._B = B; self._R = R

    def spec(self):
        mj = _mj(); s = super().spec(); T, B, Rr = self._T, self._B, self._R
        explicit = int(s.compiler.inertiafromgeom) == int(mj.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE)
        y = T["yaw"]; qt = [np.cos(y / 2), 0, 0, np.sin(y / 2)]
        b = s.worldbody.add_body(name="shovel", pos=list(T["pos"])); b.quat = qt; b.add_freejoint(name="shovel_free")
        L, w = T["handle_len"], T["handle_half"]; drop = T["drop"]; bl, bw, bt = T["blade_half"]; nk = T["neck_half"]
        parts = [("shovel", (L / 2, 0, 0), (L / 2, w, w), T["handle_mass"], [0.62, 0.42, 0.22, 1]),
                 ("shovel_neck", (L + nk[0], 0, (-drop + 2 * bt + w) / 2), (nk[0], nk[1], (drop - 2 * bt + w) / 2), T["neck_mass"], [0.5, 0.5, 0.55, 1]),
                 ("shovel_blade", (L + 2 * nk[0] + bl, 0, -drop + bt), (bl, bw, bt), T["blade_mass"], [0.55, 0.57, 0.62, 1])]
        lh = T.get("lip_h", 0.0)                         # side lips along the blade's long edges (a scoop's raised sides), half height
        if lh > 0:
            lt = 0.002
            for k_, sg in enumerate((1, -1)):
                parts.append((f"shovel_lip{k_}", (L + 2 * nk[0] + bl, sg * (bw - lt), -drop + 2 * bt + lh), (bl, lt, lh), 0.004, [0.55, 0.57, 0.62, 1]))
        for nm, pos, half, mass, rgba in parts:
            g = b.add_geom(name=nm, type=mj.mjtGeom.mjGEOM_BOX, size=list(half), pos=list(pos), mass=mass, friction=[1.0, 0.02, 0.001], rgba=rgba)
            if nm == "shovel":
                g.condim = 4; g.priority = 1
                if T.get("stiff", True): g.solref = list(STIFF_REF); g.solimp = list(STIFF_IMP)
        if explicit:
            from .library38 import _boxI
            M = sum(p[3] for p in parts); c = sum(p[3] * np.array(p[1]) for p in parts) / M; I = np.zeros(3)
            for nm, pos, half, mass, _ in parts:
                dd = np.array(pos) - c; I = I + _boxI(mass, half) + mass * np.array([dd[1] ** 2 + dd[2] ** 2, dd[0] ** 2 + dd[2] ** 2, dd[0] ** 2 + dd[1] ** 2])
            b.explicitinertial = True; b.mass = M; b.ipos = c.tolist(); b.inertia = I.tolist()
        r = s.worldbody.add_body(name="shovel_rest", pos=list(T["rest_pos"])); r.quat = qt
        r.add_geom(name="shovel_rest", type=mj.mjtGeom.mjGEOM_BOX, size=list(T["rest_half"]), rgba=[0.35, 0.35, 0.38, 1])
        # bin: back + two side walls, open toward the approach (frame: origin at the open side centre, +u into the bin)
        for nm, (c, half, yaw) in B["walls"].items():
            wb = s.worldbody.add_body(name=nm, pos=list(c)); wb.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            wb.add_geom(name=nm, type=mj.mjtGeom.mjGEOM_BOX, size=list(half), rgba=[0.45, 0.4, 0.35, 1])
        for i, p in enumerate(B["grains"]):
            gb = s.worldbody.add_body(name=f"grain{i}", pos=list(p)); gb.add_freejoint(name=f"grain{i}_free")
            g = gb.add_geom(name=f"grain{i}", type=mj.mjtGeom.mjGEOM_SPHERE, size=[B["r"], 0, 0], mass=B["m"], rgba=[0.80, 0.68, 0.42, 1],
                            friction=list(B["friction"])); g.condim = 6
            if explicit: gb.explicitinertial = True; gb.mass = B["m"]; gb.inertia = [0.4 * B["m"] * B["r"] ** 2] * 3
        for nm, (c, half, yaw) in Rr["walls"].items():
            wb = s.worldbody.add_body(name=nm, pos=list(c)); wb.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            wb.add_geom(name=nm, type=mj.mjtGeom.mjGEOM_BOX, size=list(half), rgba=[0.3, 0.55, 0.75, 1])
        for key in s.keys:
            key.qpos = list(key.qpos) + list(T["pos"]) + qt + [v for p in B["grains"] for v in (list(p) + [1.0, 0, 0, 0])]
        return s


def _box_walls(prefix, c, u, half_in, wall_h, t, open_side):
    """Walls of a rectangular enclosure centred at c (xy) with inner half extents half_in = (along u, across u), on the floor;
    open_side: drop the wall at -u (the bin's mouth). Returns {name: (centre, half, yaw)}."""
    v = np.array([-u[1], u[0]]); yaw = float(np.arctan2(u[1], u[0])); a, b_ = half_in; out = {}
    out[f"{prefix}_back"] = ((*(c + u * (a + t)), wall_h / 2), (t, b_ + 2 * t, wall_h / 2), yaw)
    if not open_side: out[f"{prefix}_front"] = ((*(c - u * (a + t)), wall_h / 2), (t, b_ + 2 * t, wall_h / 2), yaw)
    out[f"{prefix}_left"] = ((*(c + v * (b_ + t)), wall_h / 2), (a + (0 if open_side else 2 * t), t, wall_h / 2), yaw)
    out[f"{prefix}_right"] = ((*(c - v * (b_ + t)), wall_h / 2), (a + (0 if open_side else 2 * t), t, wall_h / 2), yaw)
    return out


def _ins_rot(b, bc0, u, insert):
    """Insertion as a pure rotation of the held tool about the base axis (the one motion a tangential tool on a base-yaw arm makes
    without the plan bending it): the base angle that moves the blade centre by `insert` along its arc, signed so the blade
    advances toward its tip."""
    r = bc0 - b; rb = float(np.linalg.norm(r)); perp = np.array([-r[1], r[0]])
    return float(np.sign(perp @ u) or 1.0) * insert / max(rb, 1e-6)


def _blade_sweep(b, bc0, u, bl, bw, a_from, a_to, n=13):
    """Blade rectangle corners (xy) over the rotation a_from -> a_to; returns (chord unit, its normal, start centre, corners list
    per sample)."""
    out = []
    for a in np.linspace(a_from, a_to, n):
        c = b + _rot(bc0 - b, a); uu = _rot(u, a); vv = np.array([-uu[1], uu[0]])
        out.append([c + sx * bl * uu + sy * bw * vv for sx in (-1, 1) for sy in (-1, 1)])
    c0 = b + _rot(bc0 - b, a_from); c1 = b + _rot(bc0 - b, a_to); ch = (c1 - c0) / max(np.linalg.norm(c1 - c0), 1e-9)
    return ch, np.array([-ch[1], ch[0]]), c0, out


class _Digging:
    """Run the plan (grasp, lift, place the blade at the bin mouth, insert along the blade plane, lift, carry over the tray), then
    tip the load out by rotating the joint whose axis is most parallel to the handle (a roll of the tool about its handle), hold,
    roll back, hold. Feed-forward: the arm's own servo velocity ff (both); the OBJECT-AWARE controller adds the loaded tool's
    weight at its COM (load_ff; the predicted load counted from the insertion's end until the dump)."""
    def __init__(self, mp, plan, t_ins, t_dump, j_roll, P, spec_empty, spec_loaded):
        self.mp = mp; self.plan = plan; self.t_ins = t_ins; self.t_dump = t_dump; self.j = j_roll; self.P = P
        self.se = spec_empty; self.sl = spec_loaded; self.hb = None; mp.servo.vel_ff = True

    def __call__(self, m, d):
        mj = _mj(); t = float(d.time); P = self.P
        if self.hb is None: self.hb = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "shovel")
        spec = self.sl if self.t_ins <= t < self.t_dump + P["t_tip"] else self.se
        ff = O.load_ff(m, d, self.mp, spec, self.hb) if P["aware"] else None
        if t < self.t_dump:
            q, qd, g, _ = self.plan.at(t); self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd), tau_ff=ff)
            self.mp.grip(d, g or "open"); return
        q = np.array(self.plan.at(self.plan.duration)[0], float); u = t - self.t_dump; tt, th = P["t_tip"], P["t_tip_hold"]
        A = np.radians(P["tip_deg"])
        if u < tt: a = A * (1 - np.cos(np.pi * u / tt)) / 2
        elif u < tt + th: a = A
        elif u < 2 * tt + th: a = A * (1 + np.cos(np.pi * (u - tt - th) / tt)) / 2
        else: a = 0.0
        q[self.j] += a
        self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(np.zeros_like(q)), tau_ff=ff); self.mp.grip(d, "close")


def build_shovel_dig(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    Lh, w = p["handle_len"], p["handle_half"]; drop = p["drop"]
    bl, bw, bt = p["blade_len"] / 2, p["blade_wid"] / 2, p["blade_t"] / 2; nk = (0.006, 0.008)
    blade_mass = p["blade_mass"] * p["_mass_scale"]; r_g, m_g = p["grain_r"], p["grain_mass"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    b = mp0.base_xy(d0); L = mp0.reach_length(d0)
    tool_len = Lh + 2 * nk[0] + 2 * bl; s_nom = 0.8 * Lh
    gp_rel_blade = (Lh + 2 * nk[0] + bl)                                           # blade centre along the handle from the grip end
    found = None; why = []
    fp = _footprint(mp0, m0, d0, b); obs = _static_obstacles(mp0, m0, d0); mp1_joints = list(mp0.joints)          # base / skids / pedestals that do not move with an arm
    for gd_try in ((0.0, 1.0, 0.0), None):
        for rf in (0.3, 0.35, 0.25, 0.4, 0.2, 0.45, 0.5):
            gp = b + np.array([rf * L, 0.0])
            q, e, jh, d2 = _jaw_pose(mp0, m0, d0, (*gp, 0.1), gd_try)
            if e > 2e-3: why.append(f"rf {rf}: frame IK {e:.3f}"); continue
            u = np.array([-jh[1], jh[0]])
            if abs(u[0]) >= abs(u[1]): u = u if u[0] >= 0 else -u
            else: u = u if u[1] >= 0 else -u
            dpad, rows = _eff_geometry(mp0, m0, d2, np.array([u[0], u[1], 0.0]))
            tip = max(r_[1] for r_ in rows)
            zh_rel = drop                                                           # handle axis above the blade bottom (= floor)
            if tip - dpad > zh_rel - 0.004: why.append(f"rf {rf}: fingertips below the floor with this drop"); continue
            zg_rel = zh_rel + dpad
            ge = gp - u * s_nom; bc0 = ge + u * gp_rel_blade
            def pose_at(alpha, adv=0.0):                                          # tool rotated alpha about the base, advanced adv along its handle
                g_ = b + _rot(gp - b, alpha); uu = _rot(u, alpha); return g_ + uu * adv, uu
            best = None
            for sg in (1.0, -1.0):
                rb = np.linalg.norm(bc0 - b); a1 = sg * (2 * bl + 0.12) / max(rb, 1e-6)
                g1, u1 = pose_at(a1); mouth = g1 + u1 * (gp_rel_blade - s_nom + bl + p["mouth_gap"])
                a1i = a1 + _ins_rot(b, bc0, u, p["insert"])
                a2 = a1i + sg * (2 * bl + 0.22) / max(rb, 1e-6); g2, u2 = pose_at(a2)
                clear = min(_seg_dist(mouth, ge, ge + u * tool_len), _seg_dist(b + _rot(bc0 - b, a2), ge, ge + u * tool_len)) - 0.09
                if best is None or clear > best[0]: best = (clear, a1, a2)
            clr, a1, a2 = best
            if clr < 0: why.append(f"rf {rf}: bin/tray clearance {clr:.3f}"); continue
            # keep the shovel (+ its rest), the bin and the tray outside the robot footprint (+ 2 cm)
            g1_, u1_ = pose_at(a1); bin_c = g1_ + u1_ * (gp_rel_blade - s_nom + bl + p["mouth_gap"] + p["bin_len"] / 2)
            g2_, u2_ = pose_at(a2); tray_c = g2_ + u2_ * (gp_rel_blade - s_nom)
            fp_clear = min([min(_seg_dist(c, ge, ge + u * tool_len) - bw,
                                float(np.linalg.norm(bin_c - c)) - float(np.hypot(p["bin_len"] / 2 + 0.008, p["bin_wid"] / 2 + 0.02)),
                                float(np.linalg.norm(tray_c - c)) - float(np.sqrt(2) * (p["tray_half"] + 0.004))) - rr for c, rr in obs] or [np.inf]) - 0.02
            if fp_clear < 0: why.append(f"rf {rf}: layout within {fp_clear + 0.02:.3f} m of a static robot part"); continue
            gd_at = (lambda a: None) if gd_try is None else (lambda a, g0=gd_try: (*_rot(np.array(g0[:2]), a), 0.0))
            z_bed = p["blade_clear"] + zg_rel; z_up = z_bed + p["lift"]
            a1i = a1 + _ins_rot(b, bc0, u, p["insert"]); g1, u1 = pose_at(a1); g1i, _ = pose_at(a1i); g2, _ = pose_at(a2)
            pts = [((*(ge + u * s), zg_rel + dz), gd_at(0.0)) for s in (0.04, Lh - 0.02) for dz in (0.0, 0.1)]
            pts += [((*g1, z_bed), gd_at(a1)), ((*g1i, z_bed), gd_at(a1i)), ((*g1i, z_up), gd_at(a1i)), ((*g2, z_up), gd_at(a2))]
            errs = [_jaw_pose(mp0, m0, d0, pt, gd)[1] for pt, gd in pts]
            if max(errs) <= 2e-3: found = (gd_try, gp, u, ge, a1, a2, zh_rel, dpad); break
            why.append(f"rf {rf}: IK {max(errs):.3f}")
        if found: break
    if found is None: raise RuntimeError("no reachable shovel / bin / tray layout: " + "; ".join(why[-6:]))
    gd0, gp, u, ge, a1, a2, zh_rel, dpad = found
    gd_at = (lambda a: None) if gd0 is None else (lambda a: (*_rot(np.array(gd0[:2]), a), 0.0))
    def pose_at(alpha, adv=0.0):
        g_ = b + _rot(gp - b, alpha); uu = _rot(u, alpha); return g_ + uu * adv, uu
    yaw = float(np.arctan2(u[1], u[0]))
    T = dict(pos=(ge[0], ge[1], zh_rel), yaw=yaw, handle_len=Lh, handle_half=w, drop=drop, blade_half=(bl, bw, bt), neck_half=nk,
             handle_mass=p["handle_mass"], neck_mass=0.01, blade_mass=blade_mass, stiff=bool(p["stiff_contacts"]),
             rest_pos=(*(ge + u * 0.008), (zh_rel - w) / 2), rest_half=(0.006, 0.006, (zh_rel - w) / 2))
    # bin: laid along the chord of the blade's insertion sweep (a rotation about the base, see _ins_rot), centred on the swept
    # band, mouth p["mouth_gap"] beyond the blade's leading edge at the start; the side walls must clear the whole sweep
    # a body with planar base slides (mobile base) inserts by TRANSLATING the base along the blade's heading, arm frozen (exact,
    # straight, heading kept); a fixed-base arm inserts by a base rotation (above)
    slides = [k for k, j in enumerate(mp1_joints) if int(m0.jnt_type[j]) == 2]
    translate = len(slides) >= 2
    bc0 = ge + u * gp_rel_blade
    if translate:
        a1i = a1; u1 = _rot(u, a1); v1 = np.array([-u1[1], u1[0]]); c0 = b + _rot(bc0 - b, a1)
        sweep = [[c + u1 * t_ + sx * bl * u1 + sy * bw * v1 for sx in (-1, 1) for sy in (-1, 1)] for t_ in np.linspace(0, p["insert"], 7) for c in (c0,)]
    else:
        a1i = a1 + _ins_rot(b, bc0, u, p["insert"])
        u1, v1, c0, sweep = _blade_sweep(b, bc0, u, bl, bw, a1, a1i)
    al = [float((q_ - c0) @ u1) for q_ in sweep[0]]; lat = [float((q_ - c0) @ v1) for cs in sweep for q_ in cs]
    hin = (p["bin_len"] / 2, p["bin_wid"] / 2); lat_c = (max(lat) + min(lat)) / 2; lat_half = (max(lat) - min(lat)) / 2
    hin = (hin[0], max(hin[1], lat_half + 0.006))                               # side walls 6 mm clear of the swept band (layout,
    # derived from the sweep; bin_wid is a minimum. The grain grid follows the inner width, the goal's k_min does not change)
    tip_end = max(float((q_ - c0) @ u1) for q_ in sweep[-1])
    mouth = c0 + u1 * (max(al) + p["mouth_gap"]) + v1 * lat_c + p["_dxy"]
    if tip_end > max(al) + p["mouth_gap"] + 2 * hin[0] - 0.003: raise RuntimeError("the insertion would drive the blade into the bin's back wall")
    cb = mouth + u1 * hin[0]
    walls = _box_walls("bin", cb, u1, hin, p["bin_wall_h"], 0.004, True)
    sp = 2 * r_g + 0.001; na = int(2 * hin[0] // sp); nb = int(2 * hin[1] // sp); grains = []
    for k in range(p["layers"]):
        for i in range(na):
            for j in range(nb):
                q2 = mouth + u1 * ((i + 0.5) * sp + (0.5 * sp if k % 2 else 0.0) * 0) + v1 * ((j - (nb - 1) / 2) * sp)
                grains.append((q2[0], q2[1], r_g + 0.0005 + k * (2 * r_g + 0.0005)))
    B = dict(walls=walls, grains=grains, r=r_g, m=m_g, friction=(p["grain_mu"], 0.005, p["grain_roll"]))
    # tray under the blade at the carry pose
    g2, u2 = pose_at(a2); tc = g2 + u2 * (gp_rel_blade - s_nom)
    RW = dict(walls=_box_walls("tray", tc, u2, (p["tray_half"], p["tray_half"]), p["tray_wall_h"], 0.004, False))
    scene = lambda: _DigScene(body, T, B, RW)
    mp1, m1, d1 = _probe_manip(body, scene)
    spec_true = O.extract(m1, "shovel", d1)
    if "dig" not in spec_true.affordances: raise RuntimeError(f"the tool is not derived as a digging tool: {spec_true.summary()['affordances']}")
    grain = O.extract(m1, "grain0", d1)
    blade = next(gg for gg in spec_true.geoms if gg["name"] == "shovel_blade"); bh = np.sort(blade["half"])
    n_pred = int((2 * blade["half"][0]) // (2 * grain.radius)) * int((2 * blade["half"][1]) // (2 * grain.radius))
    m_pred = n_pred * grain.mass; load_pt = blade["centre"] + np.array([0, 0, blade["half"][2] + grain.radius])
    spec_loaded_true = spec_true.loaded(m_pred, load_pt)
    if p["aware"]: se, sl = spec_true, spec_loaded_true
    else: se = sl = spec_true.unaware()
    _, _, _, dg = _jaw_pose(mp1, m1, d1, (*(ge + u * s_nom), zh_rel + 0.05), gd_at(0.0))
    cap = O.jaw_capacity(mp1, m1, sl if p["aware"] else se, dg)
    dpad1, rows1 = _eff_geometry(mp1, m1, dg, np.array([u[0], u[1], 0.0]))
    clear_half = max([r_[2] for r_ in rows1 if r_[1] > dpad1 - 0.003] or [cap["pad"] / 2])
    gch = O.choose_grasp(sl, cap, clear_half, margin=p["clear_margin"], g=9.81 + p["a_margin"], s_min=0.008 + 0.006 + clear_half + p["clear_margin"],
                         prefer="margin")
    if p["aware"] and not gch["feasible"]:
        raise ConstructionError(f"body limit: jaws {cap['tau']:.3f} N m vs {gch['safety'] * gch['torque']:.3f} N m for the loaded shovel")
    s = gch["s"]; gpk = ge + u * s; zg = zh_rel + dpad1
    z_bed = p["blade_clear"] + zh_rel + dpad1; z_up = z_bed + p["lift"]
    def grip_pt(alpha):                                                         # where the GRASP point goes when the tool is at that pose
        return b + _rot(gpk - b, alpha)
    k0 = {} if gd0 is None else dict(grip_dir=gd_at(0.0)); k1 = {} if gd0 is None else dict(grip_dir=gd_at(a1)); k2 = {} if gd0 is None else dict(grip_dir=gd_at(a2))
    k1i = {} if gd0 is None else dict(grip_dir=gd_at(a1i))
    wps = [(1.4, (*gpk, zg + 0.08), "open", "over the handle", k0), (0.9, (*gpk, zg), "open", "descend", k0), (0.6, None, "close", "grip handle"),
           (1.0, (*gpk, z_up + 0.02), "close", "lift", k0), (1.6, (*grip_pt(a1), z_up), "close", "to the bin mouth", k1),
           (0.8, (*grip_pt(a1), z_bed), "close", "blade down at the mouth", k1),
           (p["t_insert"], (*grip_pt(a1i), z_bed), "close", "insert (blade swept along its arc into the bed)", k1i),
           (p["t_lift"], (*grip_pt(a1i), z_up + p["carry_extra"]), "close", "lift the load", k1i),
           (p["t_carry"], (*grip_pt(a2), z_up + p["carry_extra"]), "close", "carry over the tray", k2), (0.4, None, "close", "settle")]
    wpk = [wp if (wp[1] is not None and wp[4]) else wp[:4] for wp in wps]
    if not translate:
        plan, worst = _ik_plan(mp1, d1, wpk)
    else:
        plan, worst = _ik_plan(mp1, d1, wpk[:6])
        q = np.array(plan.at(plan.duration)[0], float); dq0 = _at_q(mp1, m1, d1, q)
        A = np.array([np.asarray(dq0.xaxis[mp1.joints[k]], float)[:2] for k in slides]).T          # world xy per unit slide
        dx = np.linalg.lstsq(A, u1 * p["insert"], rcond=None)[0]; q_ins = q.copy()
        for k, v in zip(slides, dx): q_ins[k] += v
        plan.add(p["t_insert"], q_ins, "close", "insert (the base translates the blade along its heading, arm frozen)")
        gins = grip_pt(a1) + u1 * p["insert"]; q = q_ins
        for dur, xyz, gr, lab, kw in ((p["t_lift"], (*gins, z_up + p["carry_extra"]), "close", "lift the load", k1),
                                      (p["t_carry"], (*grip_pt(a2), z_up + p["carry_extra"]), "close", "carry over the tray", k2)):
            qn, ep_, ea = mp1.solve_robust(q, np.asarray(xyz, float), **kw); worst = max(worst, ep_ if not kw or ea <= 2e-2 else max(ep_, 1.0))
            plan.add(dur, qn, gr, lab); q = qn
        plan.add(0.4, q, "close", "settle")
    if worst > 3e-3: raise RuntimeError(f"IK misses the plan by {worst:.3f} m")
    t_ins = sum(wp[0] for wp in wps[:7]); t_dump = plan.duration
    qe = np.array(plan.at(plan.duration)[0], float); de = _at_q(mp1, m1, d1, qe); ue = np.array([*_rot(u, a2), 0.0])
    # the roll joint: axis parallel to the handle (|axis . handle| >= 0.8) and, among those, the one whose axis line passes closest
    # to the handle's line (a roll ABOUT the handle, not a swing of the whole forearm about a parallel elbow/shoulder axis)
    ax = [abs(float(np.asarray(de.xaxis[j]) @ ue)) for j in mp1.joints]
    hp = np.array([*grip_pt(a2), z_up + p["carry_extra"]])
    def _line_dist(j):
        a = np.asarray(de.xaxis[j], float); a = a / max(np.linalg.norm(a), 1e-9); w = hp - np.asarray(de.xanchor[j], float)
        return float(np.linalg.norm(w - (w @ a) * a))
    cand = [k for k in range(len(ax)) if ax[k] >= 0.8]
    if not cand: raise RuntimeError(f"no joint rolls the tool about its handle (best |axis . handle| = {max(ax):.2f})")
    j_roll = min(cand, key=lambda k: _line_dist(mp1.joints[k]))
    P = dict(p)
    tray_c = tc; goal = G.MaterialTransferred(tool="shovel", n_grains=len(grains), tray_c=tuple(tray_c), tray_half=(p["tray_half"], p["tray_half"]),
                                              tray_yaw=float(np.arctan2(u2[1], u2[0])), tray_rim_z=p["tray_wall_h"] + 0.002, k_min=p["k_min"])
    def ctrl(m, d): return _Digging(Manip(body, m, d), plan, t_ins, t_dump, j_roll, P, se, sl)
    horizon = t_dump + 2 * p["t_tip"] + p["t_tip_hold"] + p["hold_s"]
    info = dict(aware=bool(p["aware"]), grasp_s=s, grasp={k: v for k, v in gch.items() if k != "point"}, jaw=cap, spec=spec_true.summary(),
                dig_why=spec_true.affordances["dig"]["why"], grain=grain.summary(), predicted_load=dict(n=n_pred, kg=m_pred), j_roll=j_roll,
                roll_alignment=ax[j_roll], n_grains=len(grains), ik_err=worst, grip_dir=gd0 is not None,
                insertion="base translation" if translate else "base rotation")
    objs = ("shovel",) + tuple(f"grain{i}" for i in range(len(grains)))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctrl), goal, horizon, objects=objs, info=info)


register(Skill("shovel_dig", "transfer:granular:dig", "tool_dig", frozenset({"arm", "grasp", "stable_base"}), build_shovel_dig,
               "pick up a shovel recognised as a digging tool from its own geometry, drive the blade into a bed of grains along the "
               "blade's plane, lift the load with a grasp chosen for the loaded tool, carry it over a tray and tip it out",
               "digging and scooping loose material (soil, gravel, grain, snow) with a held blade tool",
               defaults=dict(aware=True, handle_len=0.20, handle_half=0.008, drop=0.045, blade_len=0.07, blade_wid=0.06, blade_t=0.003,
                             handle_mass=0.04, blade_mass=0.06, grain_r=0.008, grain_mass=0.004, grain_mu=0.8, grain_roll=0.002, layers=2,
                             bin_len=0.07, bin_wid=0.085, bin_wall_h=0.04, mouth_gap=0.012, insert=0.06, blade_clear=0.003, lift=0.07,
                             carry_extra=0.02, tray_half=0.07, tray_wall_h=0.02, k_min=5, t_insert=1.6, t_lift=1.4, t_carry=1.8,
                             t_tip=0.8, t_tip_hold=1.0, tip_deg=75.0, hold_s=0.8, clear_margin=0.004, a_margin=2.0, stiff_contacts=True,
                             offset_m=0.004, noise_rad=0.01, mass_frac=0.15),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(grain_mass=(0.0035, 0.0045), blade_mass=(0.054, 0.066), handle_len=(0.18, 0.22))))
