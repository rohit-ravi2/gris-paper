"""Generic skills, thirty-eighth set: the object-awareness showcase (behaviour #101, approved by Rohit 2026-11-27). New path. MIT licence.

  hammer_nails  drive:fastener:impact  tool_strike  pick up a hammer by its handle with a COM-AWARE grasp, carry it level with the
                held load compensated, and drive a nail into a board with repeated blows of the hammer head.

What the object layer (movement_law.objects) contributes, all read from the hammer's own compiled model: mass, COM and inertia
(ObjectSpec), the handle segment and the head with its striking face (geometry rules), the 'strike' affordance (heavy head on a
long handle), the jaws' pivot-torque capacity on that handle (jaw_capacity), the grasp point (choose_grasp: the most leverage whose
predicted pivot torque, weight plus strike deceleration, the jaws carry with margin) and the joint feed-forward that carries the
hammer's weight at its COM (load_ff). aware=False runs the SAME controller with the object-blind spec (massless tool: it still sees
the geometry and aims, but grasps for leverage at the grip end and adds no load feed-forward): the discriminator."""
import numpy as np
from movement_law import goals as G
from movement_law import objects as O
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register, ConstructionError
from .library import make_init, perturb, _probe_manip, _ik_plan, work_surface, _surface_clear
from .manip import Manip


def _mj():
    import mujoco
    return mujoco


# Stiff constraint parameters (same values as scene.py's thread equality): MuJoCo's default soft friction lets a held handle and a
# friction-held nail CREEP under loads far below their friction limits (seen in the pilot: nail sinking ~4 mm/s under its own 0.12 N
# weight against 40 N of frictionloss; the hammer slowly pivoting in a grip predicted to carry 2x its torque). Applied to the
# hammer's handle (priority 1, so its contacts use them) and to the nail's friction; the robot model is untouched.
STIFF_REF = (0.004, 1.0)
STIFF_IMP = (0.99, 0.999, 0.001, 0.5, 2.0)
# The nail's friction needs the hardest MuJoCo allows: at STIFF values it still crept 8 mm per 0.5 s under a 10 N push against
# 40 N of frictionloss (audit, OBJECT_AWARENESS.md §8); at these it creeps 0.16 mm per 0.5 s at 39 N and slides at 41 N.
NAIL_REF = (0.002, 1.0)
NAIL_IMP = (0.9999, 0.9999, 0.001, 0.5, 2.0)


def _boxI(mass, h):
    return mass / 3.0 * np.array([h[1] ** 2 + h[2] ** 2, h[0] ** 2 + h[2] ** 2, h[0] ** 2 + h[1] ** 2])


class _HammerScene(Scene):
    """Scene + a hammer (one free body: handle box from its grip end along +x, a heavy head box at the far end standing on its
    striking face), a static rest under the grip end, a static board and a nail on a vertical slide (friction resistance
    frictionloss + damping; nail-board contact excluded: the shank is 'in the wood'). Spec edit only."""
    def __init__(self, body, H, N):
        super().__init__(body); self._H = H; self._N = N

    def spec(self):
        mj = _mj(); s = super().spec(); H, N = self._H, self._N
        explicit = int(s.compiler.inertiafromgeom) == int(mj.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE)
        y = H["yaw"]; qt = [np.cos(y / 2), 0, 0, np.sin(y / 2)]
        b = s.worldbody.add_body(name="hammer", pos=list(H["pos"])); b.quat = qt; b.add_freejoint(name="hammer_free")
        L, w, hh = H["handle_len"], H["handle_half"], H["head_half"]
        hc, xc = np.array([L / 2, 0, 0]), np.array([L + hh[0], 0, 0])
        gh = b.add_geom(name="hammer", type=mj.mjtGeom.mjGEOM_BOX, size=[L / 2, w, w], pos=hc.tolist(), mass=H["handle_mass"], friction=[1.0, 0.02, 0.001],
                        rgba=[0.62, 0.42, 0.22, 1])
        gh.condim = 4; gh.priority = 1
        if H.get("stiff", True): gh.solref = list(STIFF_REF); gh.solimp = list(STIFF_IMP)      # its contacts use these (audit: OBJECT_AWARENESS.md §8)
        ghd = b.add_geom(name="hammer_head", type=mj.mjtGeom.mjGEOM_BOX, size=list(hh), pos=xc.tolist(), mass=H["head_mass"], friction=[0.6, 0.005, 0.0001],
                         rgba=[0.45, 0.47, 0.52, 1])
        # Steel face: the audited stiff contact (as the sleeve), mu unchanged. MuJoCo's default 20 ms contact capped a 1.85 m/s
        # blow at ~38 N < the nail's 40 N, 1.4 mm per blow; stiff: 63 N, 13 mm (g1_notes/exp/contact_probe.py, Rohit go 27 Nov).
        if H.get("stiff", True): ghd.priority = 1; ghd.solref = list(STIFF_REF); ghd.solimp = list(STIFF_IMP)
        if explicit:                                                        # robot model ignores geom inertia: give the hammer its own
            M = H["handle_mass"] + H["head_mass"]; c = (H["handle_mass"] * hc + H["head_mass"] * xc) / M
            I = _boxI(H["handle_mass"], (L / 2, w, w)) + _boxI(H["head_mass"], hh)
            for mm, p in ((H["handle_mass"], hc), (H["head_mass"], xc)):
                dd = p - c; I = I + mm * np.array([dd[1] ** 2 + dd[2] ** 2, dd[0] ** 2 + dd[2] ** 2, dd[0] ** 2 + dd[1] ** 2])
            b.explicitinertial = True; b.mass = M; b.ipos = c.tolist(); b.inertia = I.tolist()
        r = s.worldbody.add_body(name="hammer_rest", pos=list(H["rest_pos"])); r.quat = qt
        r.add_geom(name="hammer_rest", type=mj.mjtGeom.mjGEOM_BOX, size=list(H["rest_half"]), rgba=[0.35, 0.35, 0.38, 1])
        bd = s.worldbody.add_body(name="board", pos=list(N["board_pos"])); bd.quat = qt
        bd.add_geom(name="board", type=mj.mjtGeom.mjGEOM_BOX, size=list(N["board_half"]), rgba=[0.76, 0.6, 0.38, 1])
        nb = s.worldbody.add_body(name="nail", pos=list(N["nail_pos"]))
        if N.get("stiff", True): nb.gravcomp = 1.0                     # wood carries the nail's own 0.12 N
        jn = nb.add_joint(name="nail_slide", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], limited=mj.mjtLimited.mjLIMITED_TRUE,
                          range=[-N["prot"] + 0.003, 0.002], damping=N["damping"], frictionloss=N["resist"])
        jn.armature = 0.0
        if N.get("stiff", True): jn.solref_friction = list(NAIL_REF); jn.solimp_friction = list(NAIL_IMP)     # Coulomb: no creep below the resistance
        pr, rh, hz, rs = N["prot"], N["head_r"], N["head_hz"], N["shank_r"]
        nb.add_geom(name="nail_shank", type=mj.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, -0.03, 0, 0, pr], size=[rs, 0, 0], mass=N["mass"] * 0.6, rgba=[0.7, 0.7, 0.72, 1], contype=0, conaffinity=0)
        nb.add_geom(name="nail", type=mj.mjtGeom.mjGEOM_CYLINDER, size=[rh, hz, 0], pos=[0, 0, pr + hz], mass=N["mass"] * 0.4, rgba=[0.8, 0.8, 0.82, 1])
        if explicit:
            M = N["mass"]; nb.explicitinertial = True; nb.mass = M; nb.ipos = [0, 0, pr * 0.6]; nb.inertia = [M * 0.03 ** 2 / 3, M * 0.03 ** 2 / 3, M * rh * rh / 2]
        s.add_exclude(bodyname1="nail", bodyname2="board")
        for key in s.keys: key.qpos = list(key.qpos) + list(H["pos"]) + qt + [0.0]
        return s


def _eff_geometry(mp, m, d, t_dir):
    """(dpad, clear_half, tip): depth of the finger collision geoms' centroid below the working point along the approach axis, and
    each effector collision geom's (depth range, half-extent along t_dir) for clearance tests. Probe state, model only."""
    from movement_law.spec.derive import subtree
    p = mp.point_pos(d); R = d.site_xmat[mp.point[1]].reshape(3, 3) if mp.point[0] == "site" else d.xmat[mp.point[1]].reshape(3, 3)
    a = R @ np.asarray(mp.axis, float); sub = set(subtree(m, mp.eb)); rows = []; fc = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in sub or not (m.geom_contype[g] or m.geom_conaffinity[g]): continue
        Rg = d.geom_xmat[g].reshape(3, 3); c = d.geom_xpos[g] + Rg @ m.geom_aabb[g][:3]; hw = np.abs(Rg) @ m.geom_aabb[g][3:]
        dep = float((c - p) @ a); ha = float(hw @ np.abs(a)); ht = float(hw @ np.abs(t_dir)); off = float(abs((c - p) @ t_dir))
        rows.append((dep - ha, dep + ha, off + ht))
        if int(m.geom_bodyid[g]) != mp.eb: fc.append(dep)
    return (float(np.mean(fc)) if fc else 0.0), rows


class _Hammering:
    """Plan (grasp, lift, rotate to the address pose), then strike cycles on the vertical line over the nail, timed by the plan and
    by touch:
      RAISE (cosine) to `raise_h` above the measured nail top -> TOP dwell -> STRIKE (constant acceleration, timed to meet the
      nail top at t_strike at full speed, aiming `overshoot` through it) -> on head-nail contact (or timeout) REBOUND: lift off the nail (no press: the nail moves by the blow's momentum only) -> next cycle. Stops when the nail is
      seen driven (depth + stop_margin) or after n_strikes; then lifts clear and holds.
    Joint targets come from a precomputed IK line q(z); qd and qdd follow from the z profile. Feed-forward: the arm's own
    M(q) qdd and the servo's velocity feed-forward (both controllers), plus, for the OBJECT-AWARE controller only, the hammer's
    weight at its COM (load_ff) and its inertia in the swing (inertia_ff). The object-blind controller sees a massless tool."""
    def __init__(self, mp, plan, t_app, Z, Q, face_depth, P, spec, nail_head):
        self.mp = mp; self.plan = plan; self.t_app = t_app; self.Z = Z; self.Q = Q; self.fd = face_depth; self.P = P; self.spec = spec
        self.nh = nail_head; self.na = None; self.hg = None; self.hb = None
        self.k = 0; self.phase = None; self.t0 = None; self.zs = None; self.zhold = None; self.done = False; self.t_hit = None
        mp.servo.vel_ff = True

    def q_at(self, z):
        z = float(np.clip(z, self.Z[0], self.Z[-1])); return np.array([np.interp(z, self.Z, self.Q[:, j]) for j in range(self.Q.shape[1])])

    def _derivs(self, z, dz=2e-3):
        q0, qp, qm = self.q_at(z), self.q_at(z + dz), self.q_at(z - dz)
        return q0, (qp - qm) / (2 * dz), (qp - 2 * q0 + qm) / dz ** 2

    def _touch(self, m, d):
        """True on any hammer-subtree contact with the nail (not only a geom named hammer_head)."""
        if self.hb is None or self.nh is None or int(self.nh) < 0: return False
        from movement_law.spec.derive import subtree
        hammers = set(subtree(m, self.hb))
        nails = set(subtree(m, int(m.geom_bodyid[int(self.nh)])))
        for i in range(d.ncon):
            b1 = int(m.geom_bodyid[d.contact[i].geom1]); b2 = int(m.geom_bodyid[d.contact[i].geom2])
            if (b1 in hammers and b2 in nails) or (b2 in hammers and b1 in nails):
                return True
        return False

    def __call__(self, m, d):
        mj = _mj(); t = float(d.time); P = self.P
        if self.hb is None:
            self.hb = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "hammer"); self.hg = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "hammer_head")
            self.na = int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "nail_slide")])
        aware = P["aware"]
        ff = O.load_ff(m, d, self.mp, self.spec, self.hb) if aware else np.zeros(len(self.mp.servo.rows))
        if t < self.t_app:
            q, qd, g, _ = self.plan.at(t); self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd), tau_ff=ff)
            self.mp.grip(d, g or "open"); return
        top = float(d.geom_xpos[self.nh][2]) + float(m.geom_size[self.nh][1])          # measured nail-head top
        zw = float(self.mp.point_pos(d)[2])
        t_dwell = float(P["t_dwell"]); t_reb = float(P.get("t_rebound", t_dwell))
        reb_done = (self.phase == "rebound" and t - self.t0 >= t_dwell
                    and (not self._touch(m, d) or t - self.t0 >= t_dwell + 0.12))
        if self.phase is None or reb_done:
            if self.phase == "rebound": self.k += 1
            if -float(d.qpos[self.na]) >= P["depth"] + P["stop_margin"] or self.k >= P["n_strikes"]: self.done = True
            zimp = top + self.fd; zt = zimp + P["raise_h"]
            self.phase = "lift" if self.done else "raise"; self.t0 = t; self.zs = (zimp, zt, zw); self.t_hit = None
        zimp, zt, zstart = self.zs; tau = t - self.t0; tr, tt, ts = P["t_raise"], P["t_top"], P["t_strike"]
        zdd = 0.0
        if self.phase == "lift":
            zh = zt + P["final_lift"]; s = min(1.0, tau / tr); z = zstart + (zh - zstart) * (1 - np.cos(np.pi * s)) / 2
            zd = (zh - zstart) * np.pi / (2 * tr) * np.sin(np.pi * s) if s < 1 else 0.0
            zdd = (zh - zstart) * (np.pi / tr) ** 2 / 2 * np.cos(np.pi * s) if s < 1 else 0.0
        elif self.phase == "raise" and tau < tr:
            s = tau / tr; z = zstart + (zt - zstart) * (1 - np.cos(np.pi * s)) / 2
            zd = (zt - zstart) * np.pi / (2 * tr) * np.sin(np.pi * s); zdd = (zt - zstart) * (np.pi / tr) ** 2 / 2 * np.cos(np.pi * s)
        elif self.phase == "raise" and tau < tr + tt: z, zd = zt, 0.0
        elif self.phase in ("raise", "strike"):
            self.phase = "strike"; u = tau - tr - tt; acc = 2 * (zt - zimp) / ts ** 2
            z = zt - 0.5 * acc * u * u; zd = -acc * u; zdd = -acc
            mass = float((P.get("blow") or {}).get("mass") or 0.35)
            resist = float((P.get("blow") or {}).get("resist") or P.get("nail_resist") or 40.0)
            v_imp = abs(P.get("v_drop", acc * ts))
            t_let = float(P.get("t_let", mass * v_imp / max(resist, 1e-9)))
            # Cap follow-through travel so the wrist stays off the board (nail prot is 30 mm; 16 mm is the Coulomb stopping distance at v_one).
            d_clear = float(P.get("let_clear", 0.020))
            near = (z <= zimp + 0.02) or (zw <= zimp + 0.02)
            if self.t_hit is None and self._touch(m, d) and near:
                v_use = zd if abs(zd) >= 0.4 * v_imp else -v_imp
                self.t_hit = t; self.z_hit = float(zw); self.zd_hit = float(v_use)
                print(f"BLOW_HIT k={self.k} t={t:.3f} zw={zw:.4f} zd_plan={zd:.3f} v_use={v_use:.3f} slide={-float(d.qpos[self.na]):.5f}", flush=True)
            if self.t_hit is not None:
                tau_h = t - self.t_hit
                # Two-stage follow-through: a short impulse at impact speed, then a slower drive the cage can keep
                # (a 1.8 m/s command for 11 ms slid the handle in the hand: 17 mm of arm, 1.7 mm of nail).
                t_imp = float(P.get("t_impulse", 0.005))
                v_press = float(P.get("v_press", 0.30))
                if self.zd_hit < 0:
                    z_floor = self.z_hit - d_clear
                    if tau_h <= t_imp:
                        z = max(self.z_hit + self.zd_hit * tau_h, z_floor); zd = self.zd_hit
                    else:
                        z = max(self.z_hit + self.zd_hit * t_imp - v_press * (tau_h - t_imp), z_floor)
                        zd = -v_press if z > z_floor + 1e-4 else 0.0
                else:
                    z, zd = self.z_hit, 0.0
                zdd = 0.0
                went_act = abs(float(zw) - self.z_hit)
                t_win = float(P.get("t_let_max", 0.055))
                if went_act >= 0.85 * d_clear or tau_h >= t_win:
                    print(f"BLOW_REBOUND k={self.k} dt={tau_h:.3f} went_act={went_act:.4f} slide={-float(d.qpos[self.na]):.5f}", flush=True)
                    self.phase = "rebound"; self.t0 = t; self.zhold = zw
                    self.zreb = max(zw, zimp) + float(P.get("rebound_h", 0.05))
                    z, zd, zdd = zw, 0.0, 0.0
            elif u > ts + t_let:
                self.phase = "rebound"; self.t0 = t; self.zhold = zw
                self.zreb = max(zw, zimp) + float(P.get("rebound_h", 0.04))
                z, zd, zdd = zw, 0.0, 0.0
        elif self.phase == "rebound":
            z0, z1 = self.zhold, getattr(self, "zreb", self.zhold + float(P.get("rebound_h", 0.04)))
            s = min(1.0, (t - self.t0) / max(t_reb, 1e-6))
            z = z0 + (z1 - z0) * (1 - np.cos(np.pi * s)) / 2
            zd = (z1 - z0) * np.pi / (2 * t_reb) * np.sin(np.pi * s) if s < 1 else 0.0
            zdd = (z1 - z0) * (np.pi / t_reb) ** 2 / 2 * np.cos(np.pi * s) if s < 1 else 0.0
        else:
            z, zd = self.zhold, 0.0
        q, dq, d2q = self._derivs(z); qd = dq * zd; qdd = dq * zdd + d2q * zd * zd
        ff = ff + O.arm_inertia_ff(m, d, self.mp, self.mp.to_servo(qdd))
        if aware: ff = ff + O.inertia_ff(m, d, self.mp, self.spec, self.hb, self.mp.to_servo(qdd))
        self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd), tau_ff=ff); self.mp.grip(d, "max")


def _at_q(mp, m, d, q):
    mj = _mj(); d2 = mj.MjData(m); d2.qpos[:] = d.qpos
    for k, j in enumerate(mp.joints): d2.qpos[m.jnt_qposadr[j]] = q[k]
    mj.mj_forward(m, d2); return d2


def _split_pads(ge, u, hc, hh, nail, zh_rel, w):
    """Axis-aligned (centre xy, half xy) pedestals under the handle rest, the hammer head and the board, each 2 cm wider than
    what stands on it (+ the nail placement offset range on the board)."""
    def box(c, hx, hy):
        ex = abs(u[0]) * hx + abs(u[1]) * hy; ey = abs(u[1]) * hx + abs(u[0]) * hy
        return np.asarray(c, float)[:2], np.array([ex, ey]) + 0.02
    return [box(ge + u * 0.008, 0.006, 0.006), box(hc, hh[0], hh[1]), (np.asarray(nail, float)[:2], np.array([0.05, 0.05]) + 0.01)]


def _rot(v, a):
    c, s = np.cos(a), np.sin(a); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _jaw_pose(mp, m, d, pt, gd):
    """IK at pt (grip_dir gd, or free when None): (q, err, unit horizontal jaw axis, data at that pose)."""
    q, e, _ = mp.solve(mp.chain_q(d), np.array(pt, float), **({"grip_dir": gd} if gd is not None else {}))
    d2 = _at_q(mp, m, d, q)
    R = d2.site_xmat[mp.point[1]].reshape(3, 3) if mp.point[0] == "site" else d2.xmat[mp.point[1]].reshape(3, 3)
    j = (R @ np.asarray(mp.grip_axis, float))[:2]; j = j / max(np.linalg.norm(j), 1e-9)
    return q, float(e), j, d2


def _seg_dist(p, a, b):
    ab = b - a; t = float(np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0, 1)); return float(np.linalg.norm(p - (a + t * ab)))


def _static_obstacles(mp, m, d):
    """[(centre xy, radius)] of every robot geom that does not move with an arm (base, skids, a second arm's fixed pedestal):
    the same selection as _footprint, kept per geom so a far pedestal does not inflate a disc around this arm's base."""
    return _footprint(mp, m, d, np.zeros(2), per_geom=True)


def _obstacle_clear(obs, lo, hi):
    """Smallest gap between the layout rectangle [lo, hi] (xy) and the static robot obstacles (inf when there are none)."""
    return min([_rect_dist(c, lo, hi) - r for c, r in obs] or [np.inf])


def _footprint(mp, m, d, b, per_geom=False):
    """Radius (from the base point b, xy) of the robot geoms that do not move with the arm proper (base, skids): everything outside
    the subtree of the first chain hinge that is not one of the body's planar base joints. Layouts keep objects outside it."""
    from movement_law.spec.derive import subtree
    planar = set()
    for nm in (getattr(mp.body, "raw", {}) or {}).get("base", {}).get("planar_joints", []) or []:
        j = int(m.joint(nm).id) if nm in [m.joint(i).name for i in range(m.njnt)] else -1
        if j >= 0: planar.add(j)
    arm = [j for j in mp.joints if j not in planar and int(m.jnt_type[j]) == 3]
    if not arm: return [] if per_geom else 0.0
    moving = set(subtree(m, int(m.jnt_bodyid[arm[0]]))); r = 0.0; rg = set(mp.body.robot_geoms(m)); out = []
    for bid in range(1, m.nbody):                                   # any arm link (a hinge on its path to the world that is not a
        k = bid                                                     # planar base joint), e.g. the second arm of a dual-arm body
        while k > 0:
            if any(int(m.jnt_type[j]) == 3 and j not in planar for j in range(m.body_jntadr[k], m.body_jntadr[k] + m.body_jntnum[k])):
                moving.add(bid); break
            k = int(m.body_parentid[k])
    for g in range(m.ngeom):
        bid = int(m.geom_bodyid[g])
        if g not in rg or bid in moving: continue
        if not (m.geom_contype[g] or m.geom_conaffinity[g]): continue
        c = d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g][:3]; h = np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_aabb[g][3:]
        if per_geom: out.append((np.array(c[:2], float), float(np.linalg.norm(h[:2])))); continue
        r = max(r, float(np.linalg.norm(c[:2] - b)) + float(np.linalg.norm(h[:2])))
    return out if per_geom else r


def _rect_dist(p, lo, hi):
    q = np.clip(p, lo, hi); return float(np.linalg.norm(p - q))


def build_hammer_nails(body, p, dt, seed, pert):
    """Layout (all derived from the body): the grasp pose's jaw axis fixes the handle direction u (the handle lies across the jaw);
    the hammer rests with its grip end at radius R1; the nail sits where the hammer's head lands after a pure rotation Delta of the
    held hammer about the base axis (carry = lift + rotate, the hammer keeps its pose in the effector frame)."""
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    Lh, w = p["handle_len"], p["handle_half"]; hh = (p["head_half_x"], p["head_half_y"], p["head_half_z"])
    head_mass = p["head_mass"] * p["_mass_scale"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    b = mp0.base_xy(d0); L = mp0.reach_length(d0)
    nail_gap, prot, bh = p["nail_gap"], p["nail_prot"], p["board_h"]; zh_rel = hh[2]; s_nom = 0.8 * Lh
    def frame(R1, z, gd_try):
        gp = b + np.array([R1, 0.0])
        q, e, jh, d2 = _jaw_pose(mp0, m0, d0, (*gp, z), gd_try)
        u = np.array([-jh[1], jh[0]])
        if abs(u[0]) >= abs(u[1]): u = u if u[0] >= 0 else -u                  # radial handle: head outward
        else: u = u if u[1] >= 0 else -u                                       # tangential handle: head counter-clockwise
        return gp, u, e, d2
    def layout(gp, u):
        ge = gp - u * s_nom; hc = ge + u * (Lh + hh[0]); rh = np.linalg.norm(hc - b); best = None
        for sg in (1.0, -1.0):
            dl = sg * (2 * max(hh[0], hh[1]) + nail_gap) / max(rh, 1e-6); nl = b + _rot(hc - b, dl)
            clear = min(_seg_dist(nl, ge, ge + u * (Lh + 2 * hh[0])), float(np.linalg.norm(nl - b)) - 0.12)
            if best is None or clear > best[0]: best = (clear, dl, nl)
        return ge, hc, best[1], best[2], best[0]
    fp = _footprint(mp0, m0, d0, b); obs = _static_obstacles(mp0, m0, d0)
    found = None; why = []; ws0 = work_surface(mp0, d0, 0.1); zf_try = (0.1,) if ws0 <= 0 else (0.1, ws0 + 0.1)
    for gd_try in ((0.0, 1.0, 0.0), None, (1.0, 0.0, 0.0)):                    # radial handle, free, then tangential (a humanoid:
                                                                                # a radial handle's grip end sits over its own hips)
        for rf in (0.35, 0.3, 0.4, 0.25, 0.45, 0.2, 0.5, 0.55):
            R1 = rf * L
            for zf in zf_try:                                                  # the jaw frame at grasp height: the floor rest first,
                gp, u, e, d2 = frame(R1, zf, gd_try)                            # else the body's derived work surface (a humanoid
                if e <= 2e-3: break                                             # cannot reach 0.1 m above its feet standing)
            if e > 2e-3: why.append(f"rf {rf}: frame IK {e:.3f}"); continue
            dpad, rows = _eff_geometry(mp0, m0, d2, np.array([u[0], u[1], 0.0]))
            tip = max(r[1] for r in rows); need = max(0.0, 0.004 + (tip - dpad) - zh_rel); zg_rel = zh_rel + dpad
            ge, hc, dl, nl, clr = layout(gp, u)
            if clr < 0.05 + w + 0.01: why.append(f"rf {rf}: nail clearance {clr:.3f}"); continue
            P3 = [ge, ge + u * (Lh + 2 * hh[0]), nl]; lo_t = np.min(P3, axis=0) - 0.08; hi_t = np.max(P3, axis=0) + 0.08
            oc = _obstacle_clear(obs, lo_t, hi_t)
            if oc < 0.02: why.append(f"rf {rf}: layout within {oc:.3f} m of a static robot part"); continue
            gd_at = lambda a: None if gd_try is None else (*_rot(np.array(gd_try[:2]), a), 0.0)
            for zs in sorted({max(need, z) for z in (0.0, need, work_surface(mp0, d0, zg_rel))}):
                z_face_top = zs + bh + prot + zh_rel + dpad
                pts = [((*(ge + u * s), zs + zg_rel + dz), gd_at(0.0)) for s in (0.03, Lh - 0.02) for dz in (0.0, 0.1)]
                pts += [((*(b + _rot(ge + u * s - b, dl)), z_face_top + dz), gd_at(dl)) for s in (0.03, Lh - 0.02) for dz in (-0.024, 0.11)]
                errs = [_jaw_pose(mp0, m0, d0, pt, gd)[1] for pt, gd in pts]
                if max(errs) <= 2e-3 and zs > 0:                                # the table under hammer + nail must clear the legs
                    P3 = np.array([ge, ge + u * (Lh + 2 * hh[0]), nl]); lo3, hi3 = P3.min(axis=0), P3.max(axis=0)
                    split = not _surface_clear(mp0, d0, lo3, hi3, 0.08, zs)
                    if split:                                                   # one table under everything reaches into the robot:
                        pads = _split_pads(ge, u, hc, hh, nl, zh_rel, w)        # a pedestal under each item instead (rest, head, board)
                        if not all(_surface_clear(mp0, d0, c - h, c + h, 0.0, zs) for c, h in pads):
                            why.append(f"rf {rf} zs {zs:.3f}: table and pedestals hit the robot"); continue
                else: split = False
                if max(errs) <= 2e-3: found = (R1, zs, gd_try, u, ge, hc, dl, nl, split); break
                why.append(f"rf {rf} zs {zs:.3f}: IK {max(errs):.3f}")
            if found: break
        if found: break
    if found is None: raise RuntimeError("no reachable hammer / nail layout: " + "; ".join(why[-6:]))
    R1, zs, gd0, u, ge, hcen, dl, nail, split = found; nail = nail + p["_dxy"]
    gd_at = lambda a: None if gd0 is None else (*_rot(np.array(gd0[:2]), a), 0.0)
    yaw = float(np.arctan2(u[1], u[0])); zh = zs + zh_rel
    H = dict(pos=(ge[0], ge[1], zh), yaw=yaw, handle_len=Lh, handle_half=w, head_half=hh, handle_mass=p["handle_mass"], head_mass=head_mass,
             rest_pos=(*(ge + u * 0.008), zs + (zh_rel - w) / 2), rest_half=(0.006, 0.006, (zh_rel - w) / 2), stiff=bool(p["stiff_contacts"]))
    N = dict(board_pos=(nail[0], nail[1], zs + bh / 2), board_half=(0.05, 0.05, bh / 2), nail_pos=(nail[0], nail[1], zs + bh), prot=prot,
             head_r=p["nail_head_r"], head_hz=0.0015, shank_r=0.0022, resist=p["nail_resist"], damping=p["nail_damping"], mass=0.012, stiff=bool(p["stiff_contacts"]))
    def scene():
        sc = _HammerScene(body, H, N)
        if zs > 0 and split:
            for i, (c, h) in enumerate(_split_pads(ge, u, hcen, hh, nail, zh_rel, w)): sc.add_table(f"surface{i}", (c[0], c[1], 0.0), top=zs, half=tuple(h))
        elif zs > 0:
            P3 = [ge, ge + u * (Lh + 2 * hh[0]), nail]; lo = np.min(P3, axis=0) - 0.08; hi = np.max(P3, axis=0) + 0.08; c = (lo + hi) / 2
            sc.add_table("surface", (c[0], c[1], 0.0), top=zs, half=tuple((hi - lo) / 2))
        return sc
    mp1, m1, d1 = _probe_manip(body, scene)
    spec_true = O.extract(m1, "hammer", d1); spec = spec_true if p["aware"] else spec_true.unaware()
    if "strike" not in spec_true.affordances: raise RuntimeError(f"the tool is not derived as a striking tool: {spec_true.summary()['affordances']}")
    _, _, _, dg = _jaw_pose(mp1, m1, d1, (*(ge + u * s_nom), zh + 0.05), gd_at(0.0))
    mp1.squeeze_cmd = mp1.max_cmd                                             # full-strength grip: the hand's own force limit
    cap = O.jaw_capacity(mp1, m1, spec, dg)
    dpad1, rows1 = _eff_geometry(mp1, m1, dg, np.array([u[0], u[1], 0.0]))
    head_top_depth = dpad1 - hh[2]                                            # depth of the head's top face below the working point
    clear_half = max([r[2] for r in rows1 if r[1] > head_top_depth - 0.003] or [cap["pad"] / 2])
    a_strike = 2 * (p["raise_h"] + p["overshoot"]) / p["t_strike"] ** 2
    gch = O.choose_grasp(spec, cap, clear_half, margin=p["clear_margin"], g=9.81 + a_strike, s_min=0.008 + 0.006 + clear_half + p["clear_margin"])  # pads off the rest
    if p["aware"] and not gch["feasible"]:                                   # object awareness: knows the tool is beyond its grip
        sq = cap["squeeze"]["per_jaw"]
        raise ConstructionError(f"body limit: the jaws squeeze {min(sq) if sq else 0:.2f} N each on this {2 * w * 1000:.0f} mm handle (pivot capacity "
                                f"{cap['tau']:.3f} N m); the {spec_true.mass:.2f} kg hammer needs {gch['safety'] * gch['torque']:.3f} N m at the best "
                                f"reachable grasp (s = {gch['s']:.3f} m)")
    s = gch["s"] if p["grasp_s_override"] is None else float(p["grasp_s_override"])   # override: contact-model audit only
    gp = ge + u * s
    zg = zh + dpad1
    face_depth = zh_rel + dpad1                                               # working point above the hammer face
    nail_top0 = zs + bh + prot + 2 * N["head_hz"]
    addr = b + _rot(gp - b, dl)                                               # the grasp point carried by the rotation that puts the head over the nail
    addr = addr + (nail - (b + _rot(hcen - b, dl)))                           # (+ the nail's placement offset)
    z_addr = nail_top0 + face_depth + p["raise_h"]
    z_lift = max(zg + p["lift"], z_addr)
    k0 = {} if gd0 is None else dict(grip_dir=gd_at(0.0)); k1 = {} if gd0 is None else dict(grip_dir=gd_at(dl))
    wps = [(1.4, (*gp, zg + 0.08), "open", "over the handle", k0), (0.9, (*gp, zg), "open", "descend", k0), (0.6, None, "max", "grip handle"),
           (1.0, (*gp, z_lift), "max", "lift", k0), (1.6, (*addr, z_addr), "max", "rotate over the nail", k1), (0.4, None, "max", "address")]
    plan, worst = _ik_plan(mp1, d1, [wp if (wp[1] is not None and wp[4]) else wp[:4] for wp in wps])
    if worst > 3e-3: raise RuntimeError(f"IK misses the plan by {worst:.3f} m")
    Z = np.arange(nail_top0 - prot + face_depth - p["overshoot"] - 0.004, z_addr + p["final_lift"] + 0.02, 0.004); Qs = []
    q = plan.at(plan.duration)[0]; worst2 = 0.0
    for z in Z[::-1]:
        q, e, _ = mp1.solve(q, np.array([addr[0], addr[1], z]), **k1); worst2 = max(worst2, float(e)); Qs.append(np.array(q))
    if worst2 > 3e-3: raise RuntimeError(f"IK misses the strike line by {worst2:.3f} m")
    Q = np.array(Qs[::-1]); t_app = plan.duration
    use_gd = gd0 is not None; R1 = float(R1)
    P = dict(p, cycle=p["t_raise"] + p["t_top"] + p["t_strike"] + p["t_dwell"])
    goal = G.NailDriven(obj="nail", tool="hammer", joint="nail_slide", depth=p["depth"], n_max=p["n_strikes"], press_max_s=p["press_max_s"], gap_s=p["gap_s"])
    def ctrl(m, d):
        mj = _mj(); nh = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "nail")
        return _Hammering(Manip(body, m, d), plan, t_app, Z, Q, face_depth, P, spec, nh)
    horizon = t_app + p["n_strikes"] * P["cycle"] + p["t_raise"] + p["hold_s"]
    info = dict(aware=bool(p["aware"]), grasp_s=s, grasp=dict({k: v for k, v in gch.items() if k != "point"}), jaw=cap, spec=spec_true.summary(),
                spec_used=spec.summary(), footprint_r=fp, surface_z=zs, layout_R1=R1, grip_dir=use_gd, ik_err=max(worst, worst2), a_strike=a_strike, clear_half=clear_half,
                nail_xy=nail.tolist(), predicted_blow_J=0.5 * (spec_true.mass) * (2 * (p["raise_h"] + p["overshoot"]) / p["t_strike"]) ** 2)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctrl), goal, horizon, objects=("hammer", "nail"), info=info)


register(Skill("hammer_nails", "drive:fastener:impact", "tool_strike", frozenset({"arm", "grasp", "stable_base"}), build_hammer_nails,
               "pick up a hammer by its handle where its weight distribution lets the grip hold it (COM-aware grasp, held load compensated), "
               "carry it to a nail and drive the nail into a board with repeated hammer blows",
               "hammering nails, tapping in pegs and dowels, any job where a held tool's head delivers the blow",
               defaults=dict(aware=True, handle_len=0.20, handle_half=0.008, head_half_x=0.016, head_half_y=0.016, head_half_z=0.035, handle_mass=0.05,
                             head_mass=0.30, nail_gap=0.09, nail_prot=0.03, board_h=0.03, nail_head_r=0.007, nail_resist=40.0, nail_damping=20.0,
                             depth=0.015, n_strikes=8, press_max_s=0.25, gap_s=0.05, raise_h=0.06, overshoot=0.006, t_raise=0.35, t_top=0.1,
                             t_strike=0.15, t_dwell=0.06, lift=0.06, final_lift=0.04, hold_s=1.0, stop_margin=0.003, stiff_contacts=True, grasp_s_override=None, clear_margin=0.004,
                             offset_m=0.004, noise_rad=0.01, mass_frac=0.15),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(head_mass=(0.26, 0.34), nail_resist=(36.0, 44.0), handle_len=(0.18, 0.22))))
