"""Generic skills, set 40 (g1-ports, 2026-11-27): hammer_nails with a CAGE grasp across the palm (a humanoid-hand strategy).
MIT licence.

Why: on the G1 Dex3 hand the human fingertip pinch cannot hold a hammer (measured on the free-floating rig, g1_notes/grip:
16 mm handle, legacy pinch 0.63 N / 0.03 N m = the no-grip floor; full-strength pinch 0.18-0.31 N m about the jaw), while a cage
- the handle across the palm along the index-middle line, fingers curled to their stops at the real 1.4 N m limit - holds
>= 22 N in every direction and 2.1-2.2 N m about the finger direction, 0.8-1.0 N m about the palm normal, 1.6 N m roll.
The strategy therefore puts the hammer's demand on the cage's strong axis: PALM UP under the handle, fingers horizontal and
perpendicular to it, so gravity loads the palm (contact normal, not friction) and the head's weight and the blow's reaction
are a torque about the finger direction (the 2.1 N m axis).

Scene (derived, nothing declared per body): a workbench SLAB (a top, open underneath for the legs) at the lowest height above
which the slab clears the robot's legs and pelvis, its edge toward the robot; the hammer lies on it head down on its face, the
handle over the edge toward the robot on a small rest at the edge (it would tip without it: its COM is 0.6 mm outside the
face); the grasp point is the point nearest the head (COM-aware: least gravity torque) that leaves the hand clear of the slab.
A nail stands in a board on the slab beside the head. Plan: palm-up hand below the handle, rise until the handle sits in the
cage, close at full strength (finger commands at their range ends: saturate at the hand's own limits), lift, carry the head
over the nail, then the library38 strike cycles (object-aware feed-forward, timed by touch). No weld, no lock, real limits.
Requires the effector to have a measured cage cavity (fingers that curl over the palm), else the build refuses."""
import numpy as np
from movement_law import goals as G
from movement_law import objects as O
from .base import Skill, Episode, Lazy, register, ConstructionError
from .library import make_init, perturb, _probe_manip, _ik_plan
from .library38 import _HammerScene, _Hammering
from .manip import Manip
from movement_law.spec.derive import subtree
from movement_law.strategy import analyze_and_choose
from movement_law.strategy.select import drop_timing, strike_speed_cap


def _mj():
    import mujoco
    return mujoco



# Measured on this body's free-floating rig (g1_notes/grip/batch.log). Other bodies must supply their own table; nothing is faked.
_RIG = {
    "unitree_g1_dex3": dict(
        pinch_human=dict(F=0.63, tau=0.03, source="g1_notes/grip/batch.log"),
        cage=dict(F=22.5, tau_strong=2.11, tau_weak=0.78, source="g1_notes/grip/batch.log (handle, wrap_max)"),
    ),
}


def cage_frame(m, d, mp):
    """(cavity point in the effector body frame, palm-normal axis, finger axis) from the hand's geometry at the probe pose:
    finger axis = from the palm toward the finger roots (body frame), palm normal = the side the fingers curl toward (measured:
    the curled fingers' centroid offset); the cavity sits between the thumb root's and the finger roots' extents, one handle
    radius off the palm face. None when the hand has no finger that curls over the palm."""
    mj = _mj(); eb = mp.eb; R = d.xmat[eb].reshape(3, 3); p = d.xpos[eb]
    fing = [r for r in mp.fingers if abs(mp.max_cmd.get(r.index, 0) - mp.open_cmd.get(r.index, 0)) > 1e-6]
    if len(fing) < 2: return None
    def local_aabb(dd, bodies):
        pts = []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) in bodies and (m.geom_contype[g] or m.geom_conaffinity[g]):
                Rg = dd.geom_xmat[g].reshape(3, 3); c = dd.geom_xpos[g] + Rg @ m.geom_aabb[g][:3]
                for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
                    pts.append((c + Rg @ (s * m.geom_aabb[g][3:]) - dd.xpos[eb]) @ dd.xmat[eb].reshape(3, 3))
        return np.array(pts)
    roots = {int(m.jnt_bodyid[r.joint_id]) for r in fing}
    rootpos = np.array([(d.xpos[b] - p) @ R for b in roots])
    ax_f = np.mean(rootpos, axis=0); ax_f = ax_f / np.linalg.norm(ax_f)                     # palm -> finger roots
    d2 = mj.MjData(m); d2.qpos[:] = d.qpos
    for r in fing: d2.qpos[m.jnt_qposadr[r.joint_id]] = float(np.clip(mp.max_cmd[r.index], *m.jnt_range[r.joint_id]))
    mj.mj_kinematics(m, d2)
    allf = set()
    for b in roots: allf |= set(subtree(m, b))
    c_open, c_closed = local_aabb(d, allf).mean(0), local_aabb(d2, allf).mean(0)
    n = c_closed - c_open; n = n - (n @ ax_f) * ax_f
    if np.linalg.norm(n) < 0.01: return None
    n = n / np.linalg.norm(n)
    gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == eb and (m.geom_contype[g] or m.geom_conaffinity[g])]
    gpal = max(gs, key=lambda g: float((d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g][:3] - p) @ R @ ax_f))
    face = float(np.max(local_aabb_g(m, d, eb, [gpal]) @ n))                                   # the distal palm pad's face
    kids = [b for b in range(m.nbody) if int(m.body_parentid[b]) == eb and m.body_jntnum[b] > 0]   # finger/thumb roots on the palm
    thumbs = [b for b in kids if "thumb" in m.body(b).name]; others = [b for b in kids if b not in thumbs]
    fx = float(min(np.min(local_aabb(d, {b}) @ ax_f) for b in others)) if others else None
    tch = set()
    for b in thumbs:
        tch |= {c for c in subtree(m, b) if not any(int(m.jnt_bodyid[r.joint_id]) == c for r in fing)}   # thumb links that do not curl
    tx = float(np.max(local_aabb(d, tch) @ ax_f)) if tch else None
    return dict(face=face, n=n, f=ax_f, x_lo=tx, x_hi=fx)


def local_aabb_g(m, d, eb, geoms):
    pts = []
    for g in geoms:
        Rg = d.geom_xmat[g].reshape(3, 3); c = d.geom_xpos[g] + Rg @ m.geom_aabb[g][:3]
        for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
            pts.append((c + Rg @ (s * m.geom_aabb[g][3:]) - d.xpos[eb]) @ d.xmat[eb].reshape(3, 3))
    return np.array(pts)


class CageManip(Manip):
    """Manip whose working point is the cage cavity (handle centre when caged), approach axis = palm normal, 'grip axis' = the
    finger direction (so grip_dir aims the fingers), open command with the thumb pre-shaped out of the cavity."""
    def __init__(self, body, m, d=None, cav=None, thumb_open=None, **kw):
        super().__init__(body, m, d, **kw)
        self.point = ("bodypoint", self.eb, [float(x) for x in cav["point"]]); self.axis = np.asarray(cav["n"], float)
        self._grip_axis = np.asarray(cav["f"], float); self.tip = 0.0
        if thumb_open: self.open_cmd = {**self.open_cmd, **thumb_open}


LINE_STEP_MAX = 0.25    # rad per line point (4 mm): normal steps are <= 0.11 rad; a branch flip measured 1.94 rad (wrist_yaw)


def strike_line(mp, q0, z0, xy, Z, k):
    """q(z) for the vertical strike line at xy, solved by CONTINUATION from the arm pose q0 at height z0 (the address):
    outward up and down, each point seeded by its neighbour, a large step re-solved in 4 sub-steps. Position-only IK
    accepts several arm branches at the same point; without continuity the line can switch branch mid-way and the
    controller then whips the arm across (seed 1 / offset: wrist_yaw 1.94 rad in one 4 mm step, tool thrown).
    If even the sub-steps jump (the branch runs out of reach), the line is CLIPPED there: higher/lower points hold the last
    continuous pose and do not count toward the position error. Returns (Q in Z order, worst position error over the
    continuous span, worst joint step within it, (z_lo, z_hi) of the continuous span)."""
    Z = np.asarray(Z, float); n = len(Z); Q = [None] * n
    i0 = int(np.argmin(np.abs(Z - z0))); worst_e, worst_step = 0.0, 0.0

    def solve_from(q, z_from, z_to):
        q1, e, _ = mp.solve(q, np.array([xy[0], xy[1], z_to]), **k)
        if np.abs(np.asarray(q1) - q).max() <= LINE_STEP_MAX:
            return np.asarray(q1, float), float(e)
        qq, e = np.asarray(q, float), 0.0
        for z in np.linspace(z_from, z_to, 5)[1:]:
            qq, e, _ = mp.solve(qq, np.array([xy[0], xy[1], z]), **k); qq = np.asarray(qq, float)
        return qq, float(e)

    q, e = solve_from(np.asarray(q0, float), z0, Z[i0]); Q[i0] = q; worst_e = e
    worst_step = float(np.abs(q - np.asarray(q0, float)).max())
    span = [i0, i0]
    for side_, rng_ in ((1, range(i0 + 1, n)), (0, range(i0 - 1, -1, -1))):
        q = Q[i0]; clipped = False
        for i in rng_:
            if clipped:
                Q[i] = q; continue
            prev = i - 1 if i > i0 else i + 1
            qn, e = solve_from(q, Z[prev], Z[i])
            step = float(np.abs(qn - q).max())
            if step > LINE_STEP_MAX:
                clipped = True; Q[i] = q; continue          # branch ends: hold, do not flip
            worst_step = max(worst_step, step); worst_e = max(worst_e, e)
            Q[i] = qn; q = qn; span[side_] = i
    return np.array(Q), worst_e, worst_step, (float(Z[span[0]]), float(Z[span[1]]))


def _slab_scene(body, H, N, slab):
    class S(_HammerScene):
        def spec(self):
            s = super().spec(); mj = _mj(); c, h = slab
            b = s.worldbody.add_body(name="bench", pos=[float(c[0]), float(c[1]), float(c[2])])
            b.add_geom(name="bench", type=mj.mjtGeom.mjGEOM_BOX, size=[float(x) for x in h], rgba=[0.55, 0.42, 0.3, 1])
            return s
    return S(body, H, N)


def _apply_chain(mp, d, q, open_hand=False):
    """Write the arm chain (and optionally the open-hand joint positions) into d and run kinematics+collision."""
    m = mp.m; mj = _mj(); d.qpos[:] = d.qpos
    for k, j in enumerate(mp.joints):
        d.qpos[m.jnt_qposadr[j]] = float(q[k])
    if open_hand:
        for i, v in mp.open_cmd.items():
            d.ctrl[i] = float(v)
            j = int(m.actuator_trnid[i, 0])
            if j >= 0: d.qpos[m.jnt_qposadr[j]] = float(v)
    mj.mj_forward(m, d)


def _world_hits(m, d, world_names):
    """(robot geom name, world geom name, dist) for robot contacts with the named static/tool bodies or geoms."""
    mj = _mj(); world = set()
    for n in world_names:
        g = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n)
        if g >= 0: world.add(g)
        b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n)
        if b >= 0:
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) == b: world.add(g)
    rows = []
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
        for r, o in ((g1, g2), (g2, g1)):
            if o in world and r not in world:
                rows.append((m.geom(r).name or f"g{r}", m.geom(o).name or f"g{o}", float(c.dist)))
    return rows



def _self_hits(m, d, min_pen=0.002):
    """Non-adjacent robot-robot contacts deeper than min_pen: (body1, body2, dist, frozenset ids). Floor/world skipped."""
    rows = []
    for i in range(d.ncon):
        c = d.contact[i]; b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 <= 0 or b2 <= 0 or b1 == b2: continue
        if int(m.body_rootid[b1]) != int(m.body_rootid[b2]): continue   # tool / world contacts are not self-collision
        if int(m.body_parentid[b1]) == b2 or int(m.body_parentid[b2]) == b1: continue
        if float(c.dist) < -min_pen:
            rows.append((m.body(b1).name, m.body(b2).name, float(c.dist), frozenset({b1, b2})))
    return rows


def _yaw_seeds(mp, q):
    """Seeds with the chain's yaw joints offset, to flip a direction-free grip axis (wrist outboard vs folded into the torso)."""
    m = mp.m; out = [np.asarray(q, float)]
    for k, j in enumerate(mp.joints):
        if "yaw" not in m.joint(j).name: continue
        lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi))
        for a in (np.pi, -np.pi, 2.0, -2.0, np.pi / 2, -np.pi / 2):
            q2 = np.asarray(q, float).copy(); q2[k] = float(np.clip(q[k] + a, lo, hi))
            if abs(q2[k] - q[k]) > 0.25: out.append(q2)
    return out



def _outward_shoulder(mp, q, amount=0.5):
    """Unitree G1 tip: bias shoulder_roll outward so the hand and upper arm stay off the torso."""
    m = mp.m; q = np.asarray(q, float).copy()
    for k, j in enumerate(mp.joints):
        if "shoulder_roll" not in m.joint(j).name: continue
        lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi))
        # The wider side of the (asymmetric) range is abduction / outward on this body.
        out = lo if abs(lo) >= abs(hi) else hi
        q[k] = float(np.clip(q[k] + amount * np.sign(out - q[k] or out), lo, hi))
    return q


def _solve_clear(mp, d, xyz, k, ignore, qseed=None):
    """IK at xyz with orientation k; only poses that add no self-collision vs the keyframe ignore set.
    Cheap: one default solve, then at most two wrist-yaw flips if that pose hits the torso."""
    seed = mp.chain_q(d) if qseed is None else np.asarray(qseed, float)
    seed = _outward_shoulder(mp, seed)
    target = np.asarray(xyz, float)
    q, ep, ea = mp.solve(seed, target, **k)
    tried = []
    if ep <= 3e-3 and ea <= 5e-2:
        _apply_chain(mp, d, q, open_hand=True)
        hits = [h for h in _self_hits(mp.m, d) if h[3] not in ignore]
        if not hits:
            return q, ep, ea, "ok"
        tried.append("self " + ",".join(f"{a}/{b}" for a, b, _, _ in hits[:3]))
        base = q
    else:
        tried.append(f"ik {ep:.3f}/{ea:.3f}"); base = seed
    m = mp.m
    yaws = [i for i, j in enumerate(mp.joints) if "wrist_yaw" in m.joint(j).name] or [
        i for i, j in enumerate(mp.joints) if "yaw" in m.joint(j).name]
    if yaws:
        j = mp.joints[yaws[0]]; lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi))
        for a in (np.pi, -np.pi):
            q0 = np.asarray(base, float).copy(); q0[yaws[0]] = float(np.clip(base[yaws[0]] + a, lo, hi))
            if abs(q0[yaws[0]] - base[yaws[0]]) < 0.25: continue
            q2, e2, a2 = mp.solve(q0, target, **k)
            if e2 > 3e-3 or a2 > 5e-2:
                tried.append(f"ik {e2:.3f}/{a2:.3f}"); continue
            _apply_chain(mp, d, q2, open_hand=True)
            hits = [h for h in _self_hits(mp.m, d) if h[3] not in ignore]
            if not hits:
                return q2, e2, a2, "ok-yaw"
            tried.append("self " + ",".join(f"{c}/{b}" for c, b, _, _ in hits[:3]))
    return None, None, None, "; ".join(tried[:4])


def _pregrasp_init(body, rng, noise, joint_q, open_act):
    """Keyframe + optional joint noise, then the arm at the open-hand pregrasp (the first planned pose). Not a weld: the
    hammer is free, the base is free-standing, the fingers are open and not locked. The keyframe buries this body's right
    hand in the workbench, so the episode cannot start there."""
    base = make_init(body, rng, noise)
    def init(m, d):
        mj = _mj(); base(m, d)
        for name, v in joint_q:
            j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
            if j >= 0: d.qpos[m.jnt_qposadr[j]] = float(v)
        for name, v in open_act:
            i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, name)
            if i < 0: continue
            d.ctrl[i] = float(v)
            j = int(m.actuator_trnid[i, 0])
            if j >= 0: d.qpos[m.jnt_qposadr[j]] = float(v)
        mj.mj_forward(m, d)
    return init


def _robot_hits_slab(mp, d, lo, hi, z_top, thick, gap=0.02):
    """Robot geoms (the arm chain and hand excluded) inside the slab box grown by gap: names."""
    m = mp.m; mov = {int(m.jnt_bodyid[j]) for j in mp.joints} | set(subtree(m, mp.eb)); out = []
    root = int(m.body_rootid[mp.eb])
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b == 0 or b in mov or int(m.body_rootid[b]) != root or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0): continue
        R = d.geom_xmat[g].reshape(3, 3); ab = m.geom_aabb[g]; c = d.geom_xpos[g] + R @ ab[:3]; r = np.abs(R) @ ab[3:]
        if c[2] + r[2] < z_top - thick - gap or c[2] - r[2] > z_top + gap: continue
        if np.all(c[:2] + r[:2] >= lo - gap) and np.all(c[:2] - r[:2] <= hi + gap): out.append(m.body(b).name)
    return out



def _hand_holds_tool(m, d, mp, tool="hammer"):
    """C1: the cage is seated when the palm (effector body) AND a finger both touch the tool."""
    mj = _mj()
    hand = set(subtree(m, mp.eb))
    tid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, tool)
    if tid < 0: return False
    toolb = set(subtree(m, tid))
    palm = False; finger = False
    for i in range(d.ncon):
        b1, b2 = int(m.geom_bodyid[d.contact[i].geom1]), int(m.geom_bodyid[d.contact[i].geom2])
        if b1 in toolb: hb = b2
        elif b2 in toolb: hb = b1
        else: continue
        if hb == mp.eb: palm = True
        elif hb in hand: finger = True
    return palm and finger


class _ContactGatedHammering:
    """After the close waypoint, hold until the palm and a finger touch the tool (or 1 s), then retarget the remaining
    plan and the strike line so the seated HANDLE (not the open-hand cavity) goes over the nail. C1 prior."""
    def __init__(self, inner, t_close, tool="hammer", wait_s=1.0, retarget=None):
        self.h = inner; self.t_close = float(t_close); self.tool = tool; self.wait_s = float(wait_s)
        self.shift = 0.0; self.done = False; self.gated = False; self.t_app0 = float(inner.t_app)
        self.retarget = retarget or {}

    def _prep(self, m, d):
        h = self.h
        if h.hb is None:
            mj = _mj(); h.hb = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, self.tool)
            h.hg = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "hammer_head")
            h.na = int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "nail_slide")])

    def _track(self, m, d, t_plan, grip, hold=False):
        h = self.h; self._prep(m, d)
        q, qd, g, _ = h.plan.at(t_plan)
        if hold: qd = 0 * q
        ff = O.load_ff(m, d, h.mp, h.spec, h.hb) if h.P.get("aware") else None
        h.mp.servo.command(m, d, h.mp.to_servo(q), h.mp.to_servo(qd), tau_ff=ff)
        h.mp.grip(d, grip or g or "open")

    def _retarget_handle(self, m, d, t):
        """Once the cage is seated, the handle sits a few centimetres from the open-hand cavity. Shift the remaining
        lift/carry targets and the q(z) strike line by that offset so the head is aimed at the nail."""
        h = self.h; self._prep(m, d); Rtg = self.retarget
        if not Rtg:
            self.shift = t - self.t_close; h.t_app = self.t_app0 + self.shift; return
        mp = h.mp; s_g = float(Rtg["s_g"]); k = Rtg["k"]
        Rh = d.xmat[h.hb].reshape(3, 3); origin = np.array(d.xpos[h.hb])
        handle = origin + Rh @ np.array([s_g, 0.0, 0.0])
        head = origin + Rh @ np.array([float(Rtg["head_s"]), 0.0, 0.0])
        cav = mp.point_pos(d)
        off_h = handle - cav          # for the lift (keep the handle rising off the rest)
        off_head = head - cav         # for carry/strike: put the HEAD on the nail
        lift_t = np.array([*Rtg["gp"], Rtg["zh"] + Rtg["lift"]], float) - off_h
        addr_t = np.array([Rtg["nl"][0], Rtg["nl"][1], Rtg["z_carry"]], float) - off_head
        wps = [(Rtg["lift_s"], tuple(lift_t), "max", "lift (handle-retargeted)", k),
               (Rtg["carry_s"], tuple(addr_t), "max", "carry (handle-retargeted)", k),
               (Rtg["addr_s"], None, "max", "address")]
        plan, worst = _ik_plan(mp, d, wps)
        h.plan = plan
        self.shift = t          # new plan starts at teff=0
        self.t_app0 = plan.duration
        h.t_app = t + plan.duration
        Qn, e_l, step_l, (z_lo, z_hi) = strike_line(mp, plan.at(plan.duration)[0], float(addr_t[2]), addr_t[:2], h.Z, k)
        if z_hi < float(h.Z[-1]) - 1e-9 or z_lo > float(h.Z[0]) + 1e-9:
            print(f"CAGE_LINE_CLIP retargeted strike line continuous on z [{z_lo:.3f}, {z_hi:.3f}] of [{h.Z[0]:.3f}, {h.Z[-1]:.3f}] "
                  f"(branch ends; held, not flipped); max step {step_l:.3f} rad", flush=True)
        if z_lo > float(h.Z[0]) + 1e-9:
            print(f"CAGE_LINE_SHORT the continuous line stops {1000 * (z_lo - h.Z[0]):.1f} mm above the planned strike bottom", flush=True)
        h.Q = Qn
        print(f"CAGE_RETARGET gated={self.gated} off_handle_mm={[round(1000*x,1) for x in off_h]} off_head_mm={[round(1000*x,1) for x in off_head]} plan_s={plan.duration:.2f} ik={worst:.4f}", flush=True)

    def __call__(self, m, d):
        t = float(d.time); h = self.h
        if not self.done:
            if t < self.t_close:
                self._track(m, d, t, None); return
            if _hand_holds_tool(m, d, h.mp, self.tool) or t >= self.t_close + self.wait_s:
                self.gated = _hand_holds_tool(m, d, h.mp, self.tool)
                self._retarget_handle(m, d, t)
                self.done = True
            else:
                self._track(m, d, self.t_close - 1e-4, "max", hold=True); return
        teff = t - self.shift
        if teff < self.t_app0:
            self._track(m, d, teff, None); return
        return h(m, d)


def build_hammer_nails_cage(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    Lh, w = p["handle_len"], p["handle_half"]; hh = (p["head_half_x"], p["head_half_y"], p["head_half_z"])
    head_mass = p["head_mass"] * p["_mass_scale"]
    p, blow = drop_timing(p["handle_mass"] + head_mass, p)
    print(f"BLOW_PRIOR work_J={blow['work_J']:.3f} v_one={blow['v_one']:.3f} v_nblow={blow['v_nblow']:.3f} "
          f"raise_h={p['raise_h']:.3f} t_strike={p['t_strike']:.3f} v_drop={p['v_drop']:.3f} t_let={p['t_let']:.3f}", flush=True)
    mp0, m0, d0 = _probe_manip(body, lambda: _slab_scene(body, *_dummy(p), ((0, 0, -5), (0.1, 0.1, 0.01))))
    cf = cage_frame(m0, d0, mp0)
    if cf is None: raise ConstructionError("body limit: the effector has no fingers that curl over the palm (no cage grasp)")
    x_mid = (cf["x_lo"] + cf["x_hi"]) / 2 if cf["x_lo"] is not None else cf["x_hi"] - w - 0.004
    cav = dict(point=(x_mid * cf["f"] + (cf["face"] + w + 0.002) * cf["n"]).tolist(), n=cf["n"], f=cf["f"])
    # Default open only: forcing thumb_1 to its range end drove thumb_2 18 mm into the wrist and shoved the arm off the pregrasp.
    mp = CageManip(body, m0, d0, cav=cav)
    ignore = {h[3] for h in _self_hits(m0, d0, min_pen=0.0)}
    print(f"CAGE_SEARCH keyframe self-pairs {len(ignore)}", flush=True)
    b = mp.base_xy(d0); zh_rel = hh[2]; s_e = Lh - p["edge_in"]                      # slab edge at arc length s_e from the grip end
    s_g = s_e - p["hand_clear"]                                                     # grasp: nearest the head with the hand off the slab
    nail_gap = p["nail_gap"]; bh, prot = p["board_h"], p["nail_prot"]; fd = zh_rel      # cage point = handle axis, face hh[2] below
    sh = d0.xpos[int(m0.jnt_bodyid[mp.joints[0]])][:2]; side = float(np.sign(sh[1] - b[1]) or -1.0)
    try:
        spec0 = O.extract(m0, "hammer", d0)
        dec0 = analyze_and_choose(body, m0, spec0, s_g, _RIG.get(body.name, {}), raise_h=p["raise_h"], t_strike=p["t_strike"])
        print("LIMITERS binding=", dec0["limiters"]["binding"], "STRATEGY", dec0["strategy"].get("grasp"), dec0["strategy"].get("strike"),
              "why=", dec0["strategy"].get("why"), flush=True)
    except Exception as e:
        print("LIMITERS (early) failed:", type(e).__name__, e, flush=True)
    cands, why = [], []
    kw = lambda gd: dict(approach=(0.0, 0.0, 1.0), grip_dir=gd)
    for zb in p["bench_heights"]:
        for ex in p["edge_x"]:
            for dy in p["grip_dy"]:
                yg = sh[1] + side * dy; ge = np.array([ex - s_e, yg]); gp = ge + np.array([s_g, 0.0])
                hc = ge + np.array([Lh + hh[0], 0.0]); nl = hc + np.array([0.0, side * nail_gap])  # nail outboard of the striking hand, not across the torso
                lo = np.array([ex, min(yg, nl[1]) - 0.09]); hi = np.array([max(hc[0], nl[0]) + 0.09, max(yg, nl[1]) + 0.09])
                hits = _robot_hits_slab(mp, d0, lo, hi, zb, p["bench_thick"])
                if hits: why.append(f"zb {zb} ex {ex}: slab meets {sorted(set(hits))[:3]}"); continue
                zh = zb + zh_rel; nail_top = zb + bh + prot + 0.003
                z_carry = max(zh + p["lift"], nail_top + fd + p["raise_h"])
                addr = gp + (nl - hc)
                def _n(v):
                    a = np.asarray(v, float); return tuple(a / max(np.linalg.norm(a), 1e-9))
                def _under_of(ktry, gp=gp, zh=zh, zb=zb):
                    app = np.asarray(ktry["approach"], float); app = app / max(np.linalg.norm(app), 1e-9)
                    under = np.array([*gp, zh], float) - p["below"] * app
                    z_clear = zb + 0.02
                    if under[2] < z_clear:
                        under[2] = z_clear
                        h = np.array([-app[0], -app[1], 0.0])
                        if np.linalg.norm(h) < 0.2:
                            h = np.array([-1.0, float(side) * 0.4, 0.0])  # off the front edge, outboard
                        h = h / np.linalg.norm(h)
                        under[:2] = np.asarray(gp, float) + p["below"] * h[:2]
                    return under, app
                def _pts(ktry, with_strike=False):
                    under, _ = _under_of(ktry)
                    core = [under, np.array([*gp, zh], float), np.array([*gp, zh + p["lift"]], float)]
                    if not with_strike: return core
                    return core + [np.array([*addr, z_carry], float),
                                   np.array([addr[0], addr[1], nail_top - prot + fd - p["overshoot"] - 0.004], float)]
                orients = [
                    kw((0.0, 1.0, 0.0)), kw((0.0, -1.0, 0.0)),                          # palm-up, gravity on the palm
                    dict(approach=_n((0.0,  0.45, 1.0)), grip_dir=(0.0, 1.0, 0.0)),      # cupped, outboard tilt
                    dict(approach=_n((0.0, -0.45, 1.0)), grip_dir=(0.0, 1.0, 0.0)),
                    dict(approach=_n((0.0,  1.0, -0.35)), grip_dir=(0.0, 0.0, 1.0)),    # palm-left outboard, slightly cupped
                    dict(approach=_n((0.0, -1.0, -0.35)), grip_dir=(0.0, 0.0, 1.0)),
                    dict(approach=(0.0,  1.0, 0.0), grip_dir=(0.0, 0.0, 1.0)),
                    dict(approach=(0.0, -1.0, 0.0), grip_dir=(0.0, 0.0, 1.0)),
                ]
                n_before = len(cands)
                for ktry in orients:
                    pts = _pts(ktry, with_strike=False)
                    q_u, ep, ea, report = _solve_clear(mp, d0, pts[0], ktry, ignore)
                    if q_u is None:
                        why.append(f"zb {zb} ex {ex} dy {dy} k {ktry}: pregrasp {report}"); continue
                    sol = [mp.solve(q_u, xyz, **ktry) for xyz in pts]
                    errs = [max(r[1], 0.0 if r[2] <= 2e-2 else 1.0) for r in sol]
                    if max(errs) > 3e-3:
                        why.append(f"zb {zb} ex {ex} dy {dy} k {ktry}: lift-IK { [round(e,3) for e in errs] }"); continue
                    _apply_chain(mp, d0, q_u, open_hand=True)
                    app = np.asarray(ktry["approach"], float); app = app / max(np.linalg.norm(app), 1e-9)
                    shelf = float(max(0.0, app[2]))                       # palm-up / cupped: gravity on a palm normal
                    out_app = float(max(0.0, side * (-app[1])))           # approach from the outboard side
                    out_w = side * float(d0.xpos[mp.eb][1])
                    score = 10.0 * shelf + 2.0 * out_app + out_w
                    cands.append((score, zb, ex, yg, ge, gp, hc, nl, addr, z_carry, nail_top, ktry, lo, hi, q_u))
                    print(f"CAGE_CAND zb={zb} ex={ex} dy={dy} k={ktry} score={score:.3f} shelf={shelf:.2f} wrist_y={float(d0.xpos[mp.eb][1]):.3f}", flush=True)
                if len(cands) == n_before:
                    print(f"CAGE_MISS zb={zb} ex={ex} dy={dy}: {why[-1] if why else '?'}", flush=True)
                best_shelf = max((c[0] for c in cands), default=0.0)
                if best_shelf >= 4.0:  # at least one cand with shelf >= 0.4
                    break
            best_shelf = max((c[0] for c in cands), default=0.0)
            if best_shelf >= 4.0 or len(cands) >= 6: break
        best_shelf = max((c[0] for c in cands), default=0.0)
        if best_shelf >= 4.0 or len(cands) >= 6: break
    if not cands: raise RuntimeError("no self-clear cage pregrasp: " + "; ".join(why[-8:]))
    cands.sort(key=lambda r: -r[0])
    # The 'offset' perturbation moves the NAIL itself (as library38 does), before the scene is built, so the scene, the carry IK
    # and the strike line all use the moved nail. (It used to shift only the aim after the scene was built: a 3.6 mm aim error
    # on a nail that never moved, which failed seed 1 / offset at both dt.)
    picked = None
    for score, zb, ex, yg, ge, gp, hc, nl, addr, z_carry, nail_top, gd, lo, hi, q_under0 in cands:
        nl = nl + p["_dxy"]; addr = addr + p["_dxy"]
        zh = zb + zh_rel; t = p["bench_thick"]
        H = dict(pos=(ge[0], ge[1], zh), yaw=0.0, handle_len=Lh, handle_half=w, head_half=hh, handle_mass=p["handle_mass"], head_mass=head_mass,
                 rest_pos=(ge[0] + s_e + 0.005, ge[1], zb + (zh_rel - w) / 2), rest_half=(0.005, 0.006, (zh_rel - w) / 2))
        N = dict(board_pos=(nl[0] + 0.03, nl[1], zb + bh / 2), board_half=(0.04, 0.05, bh / 2), nail_pos=(nl[0], nl[1], zb + bh), prot=prot,  # board shifted past the nail so the wrist drop column is clear
                 head_r=p["nail_head_r"], head_hz=0.0015, shank_r=0.0022, resist=p["nail_resist"], damping=p["nail_damping"], mass=0.012)
        slab = (((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, zb - t / 2), ((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, t / 2))
        scene = lambda: _slab_scene(body, H, N, slab)
        mp1, m1, d1 = _probe_manip(body, scene); mpc = CageManip(body, m1, d1, cav=cav)
        k = gd if isinstance(gd, dict) and "approach" in gd else kw(gd)
        app = np.asarray(k["approach"], float); app = app / max(np.linalg.norm(app), 1e-9)
        under = np.array([*gp, zh], float) - p["below"] * app
        z_clear = zb + 0.02
        if under[2] < z_clear:
            under[2] = z_clear
            h = np.array([-app[0], -app[1], 0.0])
            if np.linalg.norm(h) < 0.2:
                h = np.array([-1.0, float(side) * 0.4, 0.0])
            h = h / np.linalg.norm(h)
            under[:2] = np.asarray(gp, float) + p["below"] * h[:2]
        q_under, ep_u, ea_u, report = _solve_clear(mpc, d1, under, k, ignore, qseed=q_under0)
        if q_under is None:
            print(f"CAGE_SCENE_MISS score={score:.3f} k={k}: pregrasp {report}", flush=True)
            why.append(f"scene zb {zb} ex {ex}: pregrasp {report}"); continue
        _apply_chain(mpc, d1, q_under, open_hand=True)
        hits_under = _world_hits(m1, d1, ("bench", "hammer_rest", "board", "nail", "hammer", "hammer_head"))
        if hits_under:
            print(f"CAGE_SCENE_MISS score={score:.3f} k={k}: hits {hits_under[:4]}", flush=True)
            why.append("scene " + ", ".join(f"{a}->{b} ({c:.3f})" for a, b, c in hits_under[:6])); continue
        q_l, e_l, a_l = mpc.solve(q_under, np.array([*gp, zh + p["lift"]]), **k)
        q_a, e_a, a_a = mpc.solve(q_l, np.array([*addr, z_carry]), **k)
        if max(e_a, 0.0 if a_a <= 2e-2 else 1.0) > 8e-3:
            q_a, e_a, a_a = mpc.solve_robust(q_l, np.array([*addr, z_carry]), **k)
        if max(e_l, 0.0 if a_l <= 2e-2 else 1.0) > 3e-3 or max(e_a, 0.0 if a_a <= 2e-2 else 1.0) > 8e-3:
            print(f"CAGE_SCENE_MISS score={score:.3f} k={k}: carry/lift e_l={e_l:.3f} a_l={a_l:.3f} e_a={e_a:.3f} a_a={a_a:.3f}", flush=True)
            why.append(f"scene zb {zb} ex {ex}: carry/lift IK e_l={e_l:.3f} e_a={e_a:.3f}"); continue
        picked = (zb, ex, yg, ge, gp, hc, nl, addr, z_carry, nail_top, gd, lo, hi, q_under, mpc, m1, d1, scene, H, N, k, zh)
        print(f"CAGE_LAYOUT zb={zb} ex={ex} dy_y={yg:.3f} gd={gd} wrist={d1.xpos[mpc.eb]} score={score:.3f}", flush=True)
        break
    if picked is None: raise RuntimeError("no scene-clear cage pregrasp: " + "; ".join(why[-8:]))
    zb, ex, yg, ge, gp, hc, nl, addr, z_carry, nail_top, gd, lo, hi, q_under, mpc, m1, d1, scene, H, N, k, zh = picked
    spec_true = O.extract(m1, "hammer", d1); spec = spec_true if p["aware"] else spec_true.unaware()
    if "strike" not in spec_true.affordances: raise RuntimeError(f"the tool is not derived as a striking tool: {spec_true.summary()['affordances']}")
    nail_top0 = zb + bh + prot + 0.003
    app = np.asarray(k["approach"], float); app = app / max(np.linalg.norm(app), 1e-9)
    under = np.array([*gp, zh], float) - p["below"] * app
    z_clear = zb + 0.02
    if under[2] < z_clear:
        under[2] = z_clear
        h = np.array([-app[0], -app[1], 0.0])
        if np.linalg.norm(h) < 0.2:
            h = np.array([-1.0, float(side) * 0.4, 0.0])
        h = h / np.linalg.norm(h)
        under[:2] = np.asarray(gp, float) + p["below"] * h[:2]
    wps = [(0.6, tuple(under), "open", "pre_reach: along the palm normal, off the handle", k), (1.0, (*gp, zh), "open", "rise: handle into the cage", k),
           (0.7, None, "max", "cage at full strength"), (1.0, (*gp, zh + p["lift"]), "max", "lift", k),
           (1.6, (*addr, z_carry), "max", "carry the head over the nail", k), (0.4, None, "max", "address")]
    plan, worst = _ik_plan(mpc, d1, wps)
    if worst > 3e-3:
        dbg = [(w[3], [round(float(v), 4) for v in mpc.solve_robust(mpc.chain_q(d1), np.asarray(w[1], float), **k)[1:]]) for w in wps if w[1] is not None]
        raise RuntimeError(f"IK misses the plan by {worst:.3f} m (layout zb {zb} ex {ex}; per waypoint from the start pose (ep, ea): {dbg})")
    Z = np.arange(nail_top0 - prot + fd - p["overshoot"] - 0.004, z_carry + p["final_lift"] + 0.02, 0.004); Qs = []
    Q, worst2, step2, (z_lo2, z_hi2) = strike_line(mpc, plan.at(plan.duration)[0], float(z_carry), addr[:2], Z, k)
    if worst2 > 3e-3: raise RuntimeError(f"IK misses the strike line by {worst2:.3f} m")
    # The strike must be one continuous branch from the address down to the cage height at which the face has driven the nail
    # the goal's depth + stop_margin (face = z - fd); the deeper points (flush nail, overshoot) are follow-through margin only.
    z_need = nail_top0 - (p["depth"] + p["stop_margin"]) + fd
    if z_lo2 > z_need + 1e-9:
        raise RuntimeError(f"no joint-continuous strike line from the address pose down to z {z_need:.3f} (the goal depth); branch ends at {z_lo2:.3f}")
    if z_lo2 > float(Z[0]) + 1e-9:
        print(f"CAGE_LINE_CLIP strike line bottom clipped at z {z_lo2:.3f} of {Z[0]:.3f} ({1000 * (z_need - z_lo2):.1f} mm below the goal-depth height; "
              f"follow-through margin only)", flush=True)
    if z_hi2 < float(Z[-1]) - 1e-9:
        print(f"CAGE_LINE_CLIP strike line top clipped at z {z_hi2:.3f} of {Z[-1]:.3f} (final lift shorter; branch held, not flipped)", flush=True)
    t_app = plan.duration
    v_cap = strike_speed_cap(mpc, m1, Z, Q)
    if np.isfinite(v_cap) and v_cap < p["v_drop"]:
        v_use = min(p["v_drop"], max(0.9 * v_cap, blow["v_nblow"]))
        t_s = 2.0 * p["raise_h"] / max(v_use, 1e-6); p = dict(p, t_strike=t_s, v_drop=2.0 * p["raise_h"] / t_s, v_cap=float(v_cap))
        print(f"BLOW_CAP v_cap={v_cap:.3f} -> v_drop={p['v_drop']:.3f} t_strike={p['t_strike']:.3f}", flush=True)
    else:
        p = dict(p, v_cap=float(v_cap) if np.isfinite(v_cap) else None)
        print(f"BLOW_CAP v_cap={v_cap if np.isfinite(v_cap) else float('inf'):.3f} v_drop={p['v_drop']:.3f} (uncapped)", flush=True)
    P = dict(p, cycle=p["t_raise"] + p["t_top"] + p["t_strike"] + p["t_dwell"])
    goal = G.NailDriven(obj="nail", tool="hammer", joint="nail_slide", depth=p["depth"], n_max=p["n_strikes"], press_max_s=p["press_max_s"], gap_s=p["gap_s"])
    t_close = sum(w[0] for w in wps[:3])   # under + rise + close
    def ctrl(m, d):
        nh = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "nail")
        inner = _Hammering(CageManip(body, m, d, cav=cav), plan, t_app, Z, Q, fd, P, spec, nh)
        return _ContactGatedHammering(inner, t_close, retarget=dict(
            k=k, gp=gp, zh=zh, lift=p["lift"], addr=addr, z_carry=z_carry, s_g=s_g, nl=nl, head_s=Lh + hh[0],
            lift_s=wps[3][0], carry_s=wps[4][0], addr_s=wps[5][0]))
    horizon = t_app + 1.0 + p["n_strikes"] * P["cycle"] + p["t_raise"] + p["hold_s"]
    g_t = 9.81 * (head_mass * (Lh + hh[0] - s_g) + p["handle_mass"] * (Lh / 2 - s_g))
    caps = _RIG.get(body.name, {})
    decision = analyze_and_choose(body, m1, spec_true, s_g, caps, raise_h=p["raise_h"], t_strike=p["t_strike"],
                                 torso_clear=True, reachable=True)
    st = decision["strategy"]
    if not st.get("feasible"):
        raise ConstructionError("body limit: " + st.get("why", "no feasible tool strategy"))
    print("STRATEGY", st["grasp"], st["strike"], "binding=", decision["limiters"]["binding"], "why=", st["why"], flush=True)
    info = dict(aware=bool(p["aware"]), grasp=st["grasp"], grasp_s=s_g, cavity_point=cav["point"], bench_z=zb, edge_x=ex,
                gravity_torque_Nm=g_t, cage_capacity_ref="g1_notes/grip/batch.log (handle, wrap_max)", spec=spec_true.summary(), ik_err=max(worst, worst2),
                nail_xy=nl.tolist(), pregrasp_start=True, pregrasp_clear=True, limiters=decision["limiters"], strategy=st,
                v_drop=p.get("v_drop"), v_cap=p.get("v_cap"), raise_h=p["raise_h"], t_strike=p["t_strike"], t_let=p.get("t_let"), blow=p.get("blow"))
    joint_q = [(m1.joint(j).name, float(q_under[k])) for k, j in enumerate(mpc.joints)]
    open_act = [(m1.actuator(i).name, float(v)) for i, v in mpc.open_cmd.items()]
    return Episode(lambda: scene().compile(dt), _pregrasp_init(body, rng, p["_noise"], joint_q, open_act), Lazy(ctrl), goal, horizon, objects=("hammer", "nail"), info=info)


def _dummy(p):
    hh = (p["head_half_x"], p["head_half_y"], p["head_half_z"])
    H = dict(pos=(0, 0, -4), yaw=0.0, handle_len=p["handle_len"], handle_half=p["handle_half"], head_half=hh, handle_mass=p["handle_mass"],
             head_mass=p["head_mass"], rest_pos=(0, 0, -4.5), rest_half=(0.005, 0.005, 0.005))
    N = dict(board_pos=(0.3, 0, -4), board_half=(0.05, 0.05, 0.015), nail_pos=(0.3, 0, -3.98), prot=0.03, head_r=0.007, head_hz=0.0015,
             shank_r=0.0022, resist=40.0, damping=20.0, mass=0.012)
    return H, N


register(Skill("hammer_nails_cage", "drive:fastener:impact", "tool_strike", frozenset({"arm", "grasp", "stable_base"}), build_hammer_nails_cage,
               "pick a hammer up off a workbench in a CAGE across the palm (palm up, the load on the cage's strong axis), carry it to a "
               "nail and drive the nail with repeated blows; the strategy a three-finger humanoid hand uses where a human pinch cannot hold",
               "hammering with hands whose fingertip pinch is too weak for the tool",
               defaults=dict(aware=True, handle_len=0.20, handle_half=0.008, head_half_x=0.016, head_half_y=0.016, head_half_z=0.035, handle_mass=0.05,
                             head_mass=0.30, nail_gap=0.11, nail_prot=0.03, board_h=0.03, nail_head_r=0.007, nail_resist=40.0, nail_damping=20.0,
                             depth=0.015, n_strikes=8, press_max_s=0.25, gap_s=0.05, raise_h=0.06, overshoot=0.006, t_raise=0.35, t_top=0.1,
                             t_strike=0.15, t_dwell=0.06, lift=0.06, final_lift=0.04, hold_s=1.0, stop_margin=0.003, below=0.07,
                             edge_in=0.03, hand_clear=0.055, bench_thick=0.04, bench_heights=(0.80, 0.85, 0.76, 0.90, 0.95),
                             edge_x=(0.24, 0.27, 0.30, 0.33, 0.36), grip_dy=(0.0, 0.05, -0.05, 0.10),
                             offset_m=0.004, noise_rad=0.01, mass_frac=0.15),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(head_mass=(0.26, 0.34), nail_resist=(36.0, 44.0))))


from .library9 import legged as _legged
from .base import REGISTRY as _R
if "hammer_nails_cage_legged" not in _R: register(_legged("hammer_nails_cage"))
