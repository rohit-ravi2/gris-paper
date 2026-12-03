"""Shared, body-derived manipulation machinery: the effector chain servo, approach axis, finger extent, open/close commands,
reachable object spots. Nothing here names a robot; everything is read from the Body and the compiled model."""
import numpy as np
from movement_law.construct.servo import JointServo
from movement_law.construct import ik as IK
from movement_law.spec.derive import body_id, subtree


def _mj():
    import mujoco
    return mujoco


PAD_AXIS_DEG = 5.0


class Manip:
    """Per-episode manipulation helper bound to a compiled scene model m."""
    def __init__(self, body, m, d=None, effector=None, omega_hz=4.0):
        mj = _mj(); self.body = body; self.m = m
        d = d or mj.MjData(m)
        if d.time == 0 and not np.any(d.qpos): d.qpos[:] = self.q_init(m); mj.mj_forward(m, d)
        self.e = body.effector(effector); self.ename = self.e["name"]
        self.joints = body.chain_joint_ids(self.ename, m)
        self.qref = np.array(d.qpos)        # the probe state (keyframe, settled base): non-chain joints for IK/FK (a floating base sits here, not at qpos0)
        rows = body.actuators(m)
        jset = set(self.joints); self.chain_rows = [r for r in rows if r.joint_id in jset]
        self.servo = JointServo(body, m, d, omega_hz=omega_hz, rows=self.chain_rows)
        self.servo_joint = [r.joint_id for r in self.servo.rows]
        self.point = IK.point_of(body, m, self.ename)
        self.eb = body_id(m, self.e["body"])
        self.fingers = body.closing_actuators(self.ename, m) if self.e.get("kind") in ("parallel_jaw", "dex_hand") else []
        self.axis = self._approach_axis(m, d)
        self.tip = self._tip_extent(m, d)
        self.open_cmd, self.close_cmd = self._grip_cmds(m)
        self.max_cmd = self._max_cmds(m)
        if self.e.get("close_strategy") == "max": self.close_cmd = dict(self.max_cmd)     # measured on the body's rig (see its spec)

    def _max_cmds(self, m):
        """Full-strength close: every closing finger's command pushed to the end of its control (else joint) range in the closing
        direction, so on contact the servo saturates at the body's own actuator force limit. The grip a tool skill uses when it
        must not drop the tool: the hardware's real maximum, nothing raised (no gain, gear or force-range change)."""
        out = {}
        for a, c in self.close_cmd.items():
            o = float(self.open_cmd.get(a, c)); r = m.actuator_ctrlrange[a] if m.actuator_ctrllimited[a] else None
            j = int(m.actuator_trnid[a][0])
            if r is None and int(m.actuator_trntype[a]) == 0 and m.jnt_limited[j]: r = m.jnt_range[j]
            if abs(c - o) < 1e-9 or r is None: out[a] = float(c); continue
            out[a] = float(r[1] if c > o else r[0])
        return out

    def q_init(self, m):
        q = np.array(m.qpos0); qb = self.body.initial_qpos(m) if hasattr(self.body, "initial_qpos") else q
        q[:len(qb)] = qb[:len(q)] if len(qb) <= len(q) else qb[:len(q)]
        return q

    def _approach_axis(self, m, d):
        """Local axis of the effector point frame that points from the effector body toward its working point (site, else the
        centroid of its child bodies). A top-down grasp aligns this axis with world -z."""
        mj = _mj()
        if self.point[0] == "site" and int(m.site_bodyid[self.point[1]]) == self.eb and np.linalg.norm(m.site_pos[self.point[1]]) > 1e-6:
            v = np.array(m.site_pos[self.point[1]]); R = np.eye(3)
            q = m.site_quat[self.point[1]]; mj.mju_quat2Mat(R.reshape(-1), q)
            return R.T @ (v / np.linalg.norm(v))                   # in the site frame
        kids = [b for b in subtree(m, self.eb) if b != self.eb]
        if kids:
            Rb = d.xmat[self.eb].reshape(3, 3); c = np.mean([d.xpos[b] for b in kids], axis=0) - d.xpos[self.eb]
            if np.linalg.norm(c) > 1e-6:
                v = Rb.T @ c
                if self.point[0] == "site":
                    Rs = d.site_xmat[self.point[1]].reshape(3, 3); v = Rs.T @ (Rb @ v)
                v = v / np.linalg.norm(v)
                if self.point[0] != "site":
                    vp = self._pad_axis(m, d)
                    # finger body origins can sit off the finger geometry (ALOHA: 12 deg): when the declared pads' collision geometry
                    # points more than PAD_AXIS_DEG away from the origin-derived axis, the geometry wins (smaller disagreements and
                    # bodies without declared pads are unchanged)
                    if vp is not None and np.degrees(np.arccos(np.clip(abs(float(vp @ v)), -1.0, 1.0))) > PAD_AXIS_DEG: v = vp
                return v
        return np.array([0.0, 0.0, 1.0])

    def _pad_axis(self, m, d):
        """Unit vector (effector body frame) from the working point to the centroid of the declared pads' collision geometry."""
        pads = self.e.get("pads") or {}
        if len(pads) < 2: return None
        cs = []
        for pb in pads.values():
            bi = body_id(m, pb); gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bi and (m.geom_contype[g] or m.geom_conaffinity[g])]
            if not gs: return None
            cs.append(np.mean([d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g][:3] for g in gs], axis=0))
        Rb = d.xmat[self.eb].reshape(3, 3); v = Rb.T @ (np.mean(cs, axis=0) - self.point_pos(d)); n = np.linalg.norm(v)
        return v / n if n > 1e-6 else None

    def _world_axis(self, d):
        R = d.site_xmat[self.point[1]].reshape(3, 3) if self.point[0] == "site" else d.xmat[self.point[1]].reshape(3, 3)
        return R @ self.axis

    def _tip_extent(self, m, d):
        """How far the effector's geoms reach beyond the working point along the approach axis (finger length past the site):
        the maximum projection of every effector geom's bounding-box corner."""
        p = self.point_pos(d); a = self._world_axis(d); ext = 0.0; sub = subtree(m, self.eb)
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub]
        col = [g for g in gs if m.geom_contype[g] or m.geom_conaffinity[g]]      # what touches the world: visual-only meshes do not
        for g in (col or gs):
            c = np.asarray(m.geom_aabb[g][:3]); h = np.asarray(m.geom_aabb[g][3:]); R = d.geom_xmat[g].reshape(3, 3)
            corners = d.geom_xpos[g] + (c + signs * h) @ R.T
            ext = max(ext, float(np.max((corners - p) @ a)))
        return ext

    def tip_extent_exact(self, m, d):
        """_tip_extent with each collision geom's TRUE support point along the approach axis instead of its bounding-box corners:
        mesh = its vertices (MuJoCo collides the convex hull, whose support is a vertex), sphere / capsule / cylinder / ellipsoid =
        the analytic support; boxes and other types keep the corner formula (exact for a box). The bounding box of a mesh or of a
        round geom oblique to the axis reaches past the real surface, so a contact height planned from it stops short of the
        surface by that excess. Never larger than _tip_extent."""
        mj = _mj(); p = self.point_pos(d); a = self._world_axis(d); ext = 0.0; sub = subtree(m, self.eb); G = mj.mjtGeom
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub]
        col = [g for g in gs if m.geom_contype[g] or m.geom_conaffinity[g]]
        for g in (col or gs):
            R = d.geom_xmat[g].reshape(3, 3); c0 = float((d.geom_xpos[g] - p) @ a); al = R.T @ a; sz = m.geom_size[g]; t = int(m.geom_type[g])
            if t == int(G.mjGEOM_MESH):
                k = int(m.geom_dataid[g]); v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]; e = c0 + float(np.max(v @ al))
            elif t == int(G.mjGEOM_SPHERE): e = c0 + float(sz[0])
            elif t == int(G.mjGEOM_CAPSULE): e = c0 + float(sz[0]) + float(sz[1]) * abs(float(al[2]))
            elif t == int(G.mjGEOM_CYLINDER): e = c0 + float(sz[0]) * float(np.hypot(al[0], al[1])) + float(sz[1]) * abs(float(al[2]))
            elif t == int(G.mjGEOM_ELLIPSOID): e = c0 + float(np.linalg.norm(sz * al))
            else:
                c = np.asarray(m.geom_aabb[g][:3]); h = np.asarray(m.geom_aabb[g][3:])
                e = float(np.max((d.geom_xpos[g] + (c + signs * h) @ R.T - p) @ a))
            ext = max(ext, e)
        return ext

    def point_pos(self, d):
        if self.point[0] == "bodypoint": return np.array(d.xpos[self.point[1]]) + d.xmat[self.point[1]].reshape(3, 3) @ np.asarray(self.point[2], float)
        return np.array(d.site_xpos[self.point[1]] if self.point[0] == "site" else d.xpos[self.point[1]])

    def _grip_cmds(self, m):
        """open / close commands per closing actuator: the spec's declared values, else MEASURED on the model (which ctrl extreme
        spreads the fingers apart), never a naming or sign convention."""
        e = self.e; op, cl = {}, {}; und = []
        for r in self.fingers:
            if e.get("open") and r.name in e["open"]: op[r.index] = float(e["open"][r.name])
            if e.get("close") and r.name in e["close"]: cl[r.index] = float(e["close"][r.name])
            if not (r.index in op and r.index in cl): und.append(r)
        if und:
            cache = self.body.__dict__.setdefault("_grip_open_is_high", {})        # per body + effector: measured once per process
            key = (self.ename, tuple(r.index for r in und))
            if key not in cache: cache[key] = self._measure_open_is_high(m, und, op, cl)
            hi_open = cache[key]
            for r in und:
                lo, hi = r.ctrlrange if r.ctrlrange else (-1.0, 1.0)
                o, c = (hi, lo) if hi_open.get(r.index, True) else (lo, hi)
                op.setdefault(r.index, o); cl.setdefault(r.index, c)
        return op, cl

    def _measure_open_is_high(self, m, rows, op, cl, settle_s=0.4):
        """For each undeclared closing actuator: simulate the bare model (no scene objects matter: fingers close on air) with the
        actuator at its low and at its high extreme, everything else held at the initial command, and compare the spread of the
        effector's finger geoms. The extreme with the larger spread is 'open'."""
        mj = _mj(); out = {}
        sub = subtree(m, self.eb); fj = {r.index: r for r in rows}
        def spread(a, val):
            d = mj.MjData(m); d.qpos[:] = self.q_init(m); d.ctrl[:] = self.body.initial_ctrl(m)
            d.ctrl[a] = val; mj.mj_forward(m, d)
            for _ in range(int(settle_s / m.opt.timestep)):
                d.ctrl[a] = val; mj.mj_step(m, d)
            # every geom of the effector subtree INCLUDING the effector body (a fixed jaw): one rotating jaw measured alone keeps its
            # own spread at any angle, so the measurement must see it move relative to the palm
            gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub]
            if len(gs) < 2: return 0.0
            P = np.array([d.geom_xpos[g] for g in gs]); return float(np.mean(np.linalg.norm(P - P.mean(axis=0), axis=1)))
        for a, r in fj.items():
            lo, hi = r.ctrlrange if r.ctrlrange else (-1.0, 1.0)
            try: out[a] = spread(a, hi) >= spread(a, lo)
            except Exception: out[a] = True
        return out

    def _grip_target(self, d, state):
        """Commands of a grip state. 'ease': each closing actuator commanded to its joint's MEASURED position at the moment of the
        change, so the position error (the squeeze) goes to zero without the fingers moving: an in-place unload before a release."""
        if state == "open": return dict(self.open_cmd)
        if state == "max": return dict(self.max_cmd)
        if state == "ease":
            m = self.m; last = getattr(self, "_last", {}); out = {}
            for i, v in self.open_cmd.items():
                j = int(m.actuator_trnid[i][0])
                out[i] = float(d.qpos[m.jnt_qposadr[j]]) if int(m.actuator_trntype[i]) == 0 else float(last.get(i, v))
            return out
        if state.startswith("snug:"):
            # a grip sized to the task: each closing finger commanded just past its measured position, by the angle at which its
            # position servo gives the torque tau (N m, the state's suffix), never above the actuator's own limit
            m = self.m; tau = float(state.split(":")[1]); last = getattr(self, "_last", {}); out = {}
            for i, v in self.max_cmd.items():
                o = float(self.open_cmd.get(i, v)); kp = float(m.actuator_gainprm[i][0])
                if abs(v - o) < 1e-9 or int(m.actuator_trntype[i]) != 0 or kp <= 0: out[i] = float(last.get(i, v)); continue
                lim = float(max(abs(m.actuator_forcerange[i][0]), abs(m.actuator_forcerange[i][1]))) if m.actuator_forcelimited[i] else tau
                q = float(d.qpos[m.jnt_qposadr[int(m.actuator_trnid[i][0])]]); step = min(tau, lim) / kp * (1.0 if v > o else -1.0)
                out[i] = float(min(q + step, v) if v > o else max(q + step, v))
            return {**dict(self.open_cmd), **out}
        return dict(self.close_cmd)

    def grip(self, d, state, ramp_s=0.3):
        """Gripper command; a change of state ramps linearly over ramp_s (a slow close does not squirt the object out). The ramp
        starts from this helper's own last command: d.ctrl is not a reliable start, because a whole-body Stance that also holds the
        finger actuators rewrites them to its open pose every step, which made every release an instant snap (door trace 2026-11-30)."""
        if not hasattr(self, "_g"): self._g = (state, -1.0, {}, self._grip_target(d, state))
        if state != self._g[0]:
            last = getattr(self, "_last", {})
            self._g = (state, float(d.time), {i: float(last.get(i, d.ctrl[i])) for i in self.open_cmd}, self._grip_target(d, state))
        st, t0, start, cmd = self._g
        s = 1.0 if t0 < 0 or ramp_s <= 0 else min(1.0, (float(d.time) - t0) / ramp_s)
        self._last = {i: start.get(i, v) + (v - start.get(i, v)) * s for i, v in cmd.items()}
        for i, v in self._last.items(): d.ctrl[i] = v

    def solve(self, q_chain, target, down=True, approach=None, grip_dir=None):
        """IK for the effector (see _solve1). An arm that declares chain_root (a humanoid arm from the torso: short, many joint
        limits, the local solve stalls in limit corners) gets deterministic restarts when the warm-started solve misses: the
        joint-range midpoints and 6 seeded draws, keeping the success closest to q_chain. Other bodies: exactly _solve1."""
        q, ep, ea = self._solve1(q_chain, target, down, approach, grip_dir)
        if not self.e.get("chain_root") or (ep <= 2e-3 and ea <= 2e-2): return q, ep, ea
        lo = np.array([self.m.jnt_range[j][0] if self.m.jnt_limited[j] else -np.pi for j in self.joints])
        hi = np.array([self.m.jnt_range[j][1] if self.m.jnt_limited[j] else np.pi for j in self.joints])
        rng = np.random.default_rng(4242); seeds = [(lo + hi) / 2] + [lo + (hi - lo) * rng.uniform(0.2, 0.8, len(lo)) for _ in range(6)]
        best = (q, ep, ea); best_ok = None
        for sd in seeds:
            r = self._solve1(sd, target, down, approach, grip_dir)
            if r[1] <= 2e-3 and r[2] <= 2e-2:
                dist = float(np.linalg.norm(r[0] - np.asarray(q_chain)))
                if best_ok is None or dist < best_ok[0]: best_ok = (dist, r)
            elif r[1] + r[2] < best[1] + best[2]: best = r
        return best_ok[1] if best_ok is not None else best

    def _solve1(self, q_chain, target, down=True, approach=None, grip_dir=None):
        """approach: world direction for the approach axis (default straight down when down=True; None/False = free).
        grip_dir: world direction for the jaw closing axis (jaw rotation about the approach axis; direction-free). Both None = the original solve."""
        q0 = np.array(self.qref)
        for j, v in zip(self.joints, q_chain): q0[self.m.jnt_qposadr[j]] = v
        if approach is None and grip_dir is None:
            return IK.solve(self.m, q0, self.joints, self.point, target, axis=self.axis if down else None,
                            axis_target=(0, 0, -1) if down else None, iters=400)
        at = approach if approach is not None else ((0, 0, -1) if down else None)
        ga = self.grip_axis if grip_dir is not None else None
        if grip_dir is not None and ga is None: return q0[[self.m.jnt_qposadr[j] for j in self.joints]], float("inf"), float("inf")
        q1, ep1, ea1 = IK.solve(self.m, q0, self.joints, self.point, target, axis=self.axis if at is not None else None, axis_target=at, iters=400)
        if ga is None: return q1, ep1, ea1
        for j, v in zip(self.joints, q1): q0[self.m.jnt_qposadr[j]] = v      # stage 2: jaw rotation refined from the stage-1 pose
        return IK.solve(self.m, q0, self.joints, self.point, target, axis=self.axis if at is not None else None, axis_target=at,
                        axis2=ga, axis2_target=grip_dir, iters=600)

    @property
    def grip_axis(self):
        """Jaw closing axis in the effector point's frame: the line between the two closing fingers' bodies (probe state),
        orthogonalised against the approach axis. None when the effector has fewer than two distinct finger bodies."""
        if "_grip_axis" in self.__dict__: return self._grip_axis
        mj = _mj(); d = mj.MjData(self.m); d.qpos[:] = self.qref; mj.mj_kinematics(self.m, d)
        bs = []
        for r in self.fingers:
            b = int(self.m.jnt_bodyid[r.joint_id]) if r.joint_id is not None and r.joint_id >= 0 else None
            if b is not None and b not in bs: bs.append(b)
        g = None
        if len(bs) < 2:                                    # tendon/coupled jaws: the jointed child bodies under the effector
            from movement_law.spec.derive import subtree as _sub
            bs = [b for b in _sub(self.m, self.eb) if b != self.eb and self.m.body_jntnum[b] > 0][:2]
        if len(bs) >= 2:
            R = d.site_xmat[self.point[1]].reshape(3, 3) if self.point[0] == "site" else d.xmat[self.point[1]].reshape(3, 3)
            v = R.T @ (d.xpos[bs[1]] - d.xpos[bs[0]]); a = np.asarray(self.axis, float); v = v - np.dot(v, a) * a
            if np.linalg.norm(v) > 1e-6: g = v / np.linalg.norm(v)
        self._grip_axis = g; return g

    def solve_robust(self, q_chain, target, down=True, tol=2e-3, n_seeds=8, **kw):
        """solve(); if it misses by more than tol, deterministic restarts (the model's qpos0, the joint-range midpoints, then seeded
        draws inside the ranges, fixed RNG) and keep the success closest to q_chain (else the smallest error). The first attempt is
        exactly solve(), so plans that already converge are unchanged."""
        q, ep, ea = self.solve(q_chain, target, down, **kw)
        if ep <= tol and (not kw or ea <= 2e-2): return q, ep, ea
        lo = np.array([self.m.jnt_range[j][0] if self.m.jnt_limited[j] else -np.pi for j in self.joints])
        hi = np.array([self.m.jnt_range[j][1] if self.m.jnt_limited[j] else np.pi for j in self.joints])
        q0m = np.array([self.m.qpos0[self.m.jnt_qposadr[j]] for j in self.joints]); rng = np.random.default_rng(12345)
        seeds = [q0m, (lo + hi) / 2] + [lo + (hi - lo) * rng.uniform(0.2, 0.8, len(lo)) for _ in range(n_seeds)]
        best = (q, ep, ea); best_ok = None
        for sd in seeds:
            qs, eps, eas = self.solve(sd, target, down, **kw)
            if eps <= tol and (not kw or eas <= 2e-2):
                dist = float(np.linalg.norm(qs - np.asarray(q_chain)))
                if best_ok is None or dist < best_ok[0]: best_ok = (dist, (qs, eps, eas))
            elif eps < best[1]: best = (qs, eps, eas)
        return best_ok[1] if best_ok is not None else best

    def stiffness_z(self, d, q_chain):
        """Vertical stiffness (N/m) of the effector point at chain configuration q_chain, from the servo's joint stiffness (position
        actuators: kp; torque actuators: M_ii w^2) through the point Jacobian: k_z = 1 / (J K^-1 J^T)_zz. A body property, not tuned."""
        mj = _mj(); dd = mj.MjData(self.m); dd.qpos[:] = d.qpos
        for j, v in zip(self.joints, q_chain): dd.qpos[self.m.jnt_qposadr[j]] = v
        mj.mj_forward(self.m, dd); jp = np.zeros((3, self.m.nv))
        if self.point[0] == "site": mj.mj_jacSite(self.m, dd, jp, None, self.point[1])
        elif self.point[0] == "bodypoint":
            w = dd.xpos[self.point[1]] + dd.xmat[self.point[1]].reshape(3, 3) @ np.asarray(self.point[2], float); mj.mj_jac(self.m, dd, jp, None, w, self.point[1])
        else: mj.mj_jacBody(self.m, dd, jp, None, self.point[1])
        sv = self.servo; kq = np.where(np.array([t == "position" for t in sv.type]), sv.kp, sv.Mii * sv.w ** 2)
        J = jp[:, sv.dof]; C = J @ np.diag(1.0 / np.maximum(kq, 1e-9)) @ J.T
        return float(1.0 / max(C[2, 2], 1e-12))

    def press_depth(self, d, q_chain, f_target, declared):
        """Commanded press depth below the contact surface: the declared depth, or deeper when the servo is too soft to produce
        f_target at it (depth = f_target / k_z)."""
        return max(float(declared), float(f_target) / self.stiffness_z(d, q_chain))

    def chain_q(self, d): return np.array([d.qpos[self.m.jnt_qposadr[j]] for j in self.joints])

    def to_servo(self, q_chain):
        """Map chain-joint vector (self.joints order) to the servo's actuated-joint order."""
        lut = dict(zip(self.joints, q_chain)); return np.array([lut[j] for j in self.servo_joint])

    def reach_length(self, d):
        anchors = [d.xanchor[j] for j in self.joints] + [self.point_pos(d)]
        return float(sum(np.linalg.norm(anchors[i + 1] - anchors[i]) for i in range(len(anchors) - 1)))

    def base_xy(self, d):
        """Centre of the rings the spot searches use: the robot's root body, or (an effector that declares chain_root, e.g. a
        humanoid arm starting at the torso) the arm's first joint, so the rings sit around the shoulder, not the pelvis."""
        if self.e.get("chain_root") and self.joints: return np.array(d.xanchor[self.joints[0]][:2])
        return np.array(d.xpos[body_id(self.m, self.body.root_body)][:2])

    def _footprint_clear(self, d, xy, z_top, half=0.09):
        """A humanoid arm (chain_root) works beside its own legs: a spot whose object / pedestal footprint (+-half, the default
        0.07 m pedestal plus 2 cm) overlaps a robot geom that reaches below z_top (legs, pelvis; the moving arm chain excluded)
        would put the object or its table inside the robot. Seen on G1: a lift_hold pedestal against the right knee (1 kN)."""
        m = self.m; mov = {int(m.jnt_bodyid[j]) for j in self.joints}
        from movement_law.spec.derive import subtree as _sub
        mov |= set(_sub(m, self.eb)); root = int(m.body_rootid[body_id(m, self.body.root_body)])
        lo, hi = np.asarray(xy) - half, np.asarray(xy) + half
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b == 0 or b in mov or int(m.body_rootid[b]) != root or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0): continue
            R = d.geom_xmat[g].reshape(3, 3); ab = m.geom_aabb[g]; c = d.geom_xpos[g] + R @ ab[:3]; r = np.abs(R) @ ab[3:]
            if c[2] - r[2] > z_top: continue
            if np.all(c[:2] + r[:2] >= lo) and np.all(c[:2] - r[:2] <= hi): return False
        return True

    def find_spot(self, d, z_center, radii=(0.55, 0.5, 0.6, 0.45, 0.65, 0.4), angles=(0.0, 0.35, -0.35, 0.7, -0.7), clear=0.12, exclude=None, min_sep=0.12):
        """First (x, y) on rings around the base where top-down IK reaches both the grasp point and `clear` above it."""
        L = self.reach_length(d); b = self.base_xy(d); qc = self.chain_q(d)
        for rf in radii:
            for an in angles:
                xy = b + rf * L * np.array([np.cos(an), np.sin(an)])
                if exclude is not None and np.linalg.norm(xy - exclude) < min_sep: continue
                if self.e.get("chain_root") and not self._footprint_clear(d, xy, z_center): continue
                ok = True
                for z in (z_center, z_center + clear):
                    q, ep, ea = self.solve(qc, np.array([xy[0], xy[1], z]))
                    if ep > 2e-3 or ea > 2e-2: ok = False; break
                if ok: return xy
        return None
