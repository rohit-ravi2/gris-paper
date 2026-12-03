"""Generic skills, set 42 (g1-integrate, 2026-11-27): shovel_dig with a CAGE grasp across the palm (a humanoid-hand strategy).
MIT licence.

Same strategy as library40's hammer (measured on the G1 Dex3 rig: the human pinch holds 0.63 N / 0.03 N m, the cage across the
palm >= 22 N and 2.1 N m about the finger direction): PALM UP under the handle, so the tool's weight loads the palm (a contact
normal) and the loaded blade's torque is about the cage's strong axis. The shovel and its spec, the 'dig' affordance, the grain
spec and the predicted load come from library41 (object-aware shovel_dig) unchanged.

Scene (derived): a workbench SLAB at the lowest height whose box clears the robot's legs and pelvis, edge toward the robot. The
shovel lies on the slab blade-down, its handle over the edge toward the robot on a small rest. A walled bin of grains (open
toward the robot) and a tray stand on the slab at the edge, one on each side of the shovel; the hand stays beyond the edge
(off the slab) for the whole task. Plan: palm-up hand below the handle, rise into the cage, close at full strength (finger
commands at their range ends: saturate at the hand's own limits), lift once the palm and a finger touch the handle (C1 gate),
then - retargeted to the SEATED handle - blade down at the bin mouth, insert along the blade's heading (a dense straight line),
lift the load, carry the blade over the tray, roll the hand about the handle axis (an IK line continuous in the tip angle),
hold, roll back, hold. No weld, no lock, real limits. Requires a measured cage cavity, else the build refuses."""
import json
import numpy as np
from movement_law import goals as G
from movement_law import objects as O
from .base import Skill, Episode, Lazy, register, ConstructionError
from .library import perturb, _probe_manip, _ik_plan
from .library40 import (cage_frame, CageManip, _solve_clear, _pregrasp_init, _robot_hits_slab, _world_hits, _self_hits,
                        _hand_holds_tool, _apply_chain, LINE_STEP_MAX, _RIG)
from .library41 import _DigScene, _box_walls
from movement_law.spec.derive import subtree


def _mj():
    import mujoco
    return mujoco


def _bench_scene(body, T, B, R, slab):
    class S(_DigScene):
        def spec(self):
            s = super().spec(); mj = _mj(); c, h = slab
            b = s.worldbody.add_body(name="bench", pos=[float(x) for x in c])
            b.add_geom(name="bench", type=mj.mjtGeom.mjGEOM_BOX, size=[float(x) for x in h], rgba=[0.55, 0.42, 0.3, 1])
            return s
    return S(body, T, B, R)


def _rot_about(v, axis, a):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis); v = np.asarray(v, float)
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * (axis @ v) * (1 - np.cos(a))


SUBSTEP_MAX = 0.10     # rad per 1/16 of a 1 cm step (~0.6 mm): a continuous near-singular move passes, a branch flip does not


def _densify(targets, kws, ds=0.01):
    """Each segment split so consecutive targets are <= ds apart (orientation targets interpolated); returns the dense lists and
    the dense index of every original target."""
    T, K, idx = [], [], []
    for i, (x, kw) in enumerate(zip(targets, kws)):
        x = np.asarray(x, float)
        if i > 0:
            x0 = np.asarray(targets[i - 1], float); n = max(1, int(np.ceil(np.linalg.norm(x - x0) / ds)))
            for j in range(1, n):
                s_ = j / n; kk = dict(kw)
                for key in ("approach", "grip_dir"):
                    if kw.get(key) is not None and kws[i - 1].get(key) is not None:
                        v = (1 - s_) * np.asarray(kws[i - 1][key], float) + s_ * np.asarray(kw[key], float); kk[key] = tuple(v / np.linalg.norm(v))
                T.append((1 - s_) * x0 + s_ * x); K.append(kk)
        T.append(x); K.append(kw); idx.append(len(T) - 1)
    return T, K, idx


def solve_line(mp, q0, targets, kws, dense=False):
    """Dense continuation (segments split to <= 1 cm, see _densify), then the original targets' poses are returned."""
    if dense:
        T, K, idx = _densify(targets, kws)
        Q, e, st, ok = _solve_line(mp, q0, T, K)
        return (Q[idx] if ok else Q), e, st, ok
    return _solve_line(mp, q0, targets, kws)


def _solve_line(mp, q0, targets, kws):
    """Continuation along a list of (xyz, ik kwargs): each point seeded by its neighbour; a step > LINE_STEP_MAX is re-solved
    through 4 interpolated sub-targets; if it still jumps, the line is refused (returns ok=False) - never a branch flip.
    Returns (Q, worst position error, worst joint step, ok)."""
    q = np.asarray(q0, float); Q = []; worst_e = 0.0; worst_s = 0.0; prev = None
    for i, (xyz, kw) in enumerate(zip(targets, kws)):
        xyz = np.asarray(xyz, float)
        qn, e, a = mp.solve(q, xyz, **kw); qn = np.asarray(qn, float)
        sparse = prev is not None and float(np.linalg.norm(xyz - prev)) > 0.02 and kw.get("approach") == kws[i - 1].get("approach")
        if sparse:                                   # a sparse waypoint move (lift, carry): the hammer's criterion, joints interpolated by the plan
            worst_e = max(worst_e, float(e) if a <= 2e-2 else max(float(e), 1.0)); Q.append(qn); q = qn; prev = xyz; continue
        if np.abs(qn - q).max() > LINE_STEP_MAX and prev is not None:
            # near a singularity a short move needs a large joint change; a branch FLIP stays a jump however finely it is divided.
            # Re-solve in 16 sub-steps; accept iff every sub-step <= SUBSTEP_MAX (the jump shrank with the step)
            qq = q; sub_ok = True
            for s in np.linspace(0, 1, 17)[1:]:
                kk = dict(kw)
                if "approach" in kw and "approach" in kws[i - 1]:
                    v = (1 - s) * np.asarray(kws[i - 1]["approach"], float) + s * np.asarray(kw["approach"], float); kk["approach"] = tuple(v / np.linalg.norm(v))
                if kw.get("grip_dir") is not None and kws[i - 1].get("grip_dir") is not None:
                    v = (1 - s) * np.asarray(kws[i - 1]["grip_dir"], float) + s * np.asarray(kw["grip_dir"], float); kk["grip_dir"] = tuple(v / np.linalg.norm(v))
                q_prev_sub = qq
                qq, e, a = mp.solve(qq, (1 - s) * prev + s * xyz, **kk); qq = np.asarray(qq, float)
                if np.abs(qq - q_prev_sub).max() > SUBSTEP_MAX: sub_ok = False
            qn = qq
            if not sub_ok: return np.array(Q), worst_e, float(np.abs(qn - q).max()), False
        step = float(np.abs(qn - q).max()) if prev is not None else 0.0
        worst_e = max(worst_e, float(e) if a <= 2e-2 else max(float(e), 1.0)); worst_s = max(worst_s, step)
        Q.append(qn); q = qn; prev = xyz
    return np.array(Q), worst_e, worst_s, True


def _fk_point(mp, q, _cache={}):
    mj = _mj(); key = id(mp.m)
    if key not in _cache: _cache[key] = mj.MjData(mp.m)
    dd = _cache[key]; dd.qpos[:] = mp.qref
    for j, v in zip(mp.joints, q): dd.qpos[mp.m.jnt_qposadr[j]] = v
    mj.mj_kinematics(mp.m, dd); return mp.point_pos(dd)


def _fk_pose(mp, q, _cache={}):
    """(working point, effector body rotation) of the chain at q (the probe's other joints)."""
    mj = _mj(); key = id(mp.m)
    if key not in _cache: _cache[key] = mj.MjData(mp.m)
    dd = _cache[key]; dd.qpos[:] = mp.qref
    for j, v in zip(mp.joints, q): dd.qpos[mp.m.jnt_qposadr[j]] = v
    mj.mj_kinematics(mp.m, dd); return mp.point_pos(dd), np.array(dd.xmat[mp.eb]).reshape(3, 3)


def _via_correct(mp, q_start, xyz, kws, times, Q, dq=0.08):
    """Sparse moves (> 2 cm, same orientation) are joint-interpolated by the plan, and a redundant arm's interpolation swings the
    effector orientation through its null space between the two ends (shovel12: blade 30 cm, 54 deg). Each such move gets via
    points every dq rad of the interpolation: position = FK of the interpolated joints (the branch the interpolation already takes),
    orientation re-solved to the move's own, seeded by the interpolated joints. A move whose corrected vias break continuity
    (> LINE_STEP_MAX) is left as it was. Returns (xyz, kws, times, Q, old->new index map, number of vias)."""
    X, K, T, QQ, imap = [], [], [], [], {}; nvia = 0; qp = np.asarray(q_start, float); tp = 0.0; xp = None
    for i, (x, kw, t, q) in enumerate(zip(xyz, kws, times, Q)):
        x = np.asarray(x, float); q = np.asarray(q, float)
        sparse = xp is not None and float(np.linalg.norm(x - xp)) > 0.02 and kw.get("approach") == kws[i - 1].get("approach")
        if sparse:
            n = int(np.ceil(np.abs(q - qp).max() / dq)); vx, vq = [], []; ok = True; qprev = qp
            for j in range(1, n):
                qs = qp + (q - qp) * j / n; ps = _fk_point(mp, qs)
                qc, e, a = mp._solve1(qs, ps, True, kw.get("approach"), kw.get("grip_dir")); qc = np.asarray(qc, float)
                if e > 3e-3 or a > 2e-2 or np.abs(qc - qprev).max() > LINE_STEP_MAX: ok = False; break
                vx.append(ps); vq.append(qc); qprev = qc
            if ok and np.abs(q - qprev).max() <= LINE_STEP_MAX:
                for j, (px, qc) in enumerate(zip(vx, vq)):
                    X.append(px); K.append(kw); T.append(tp + (t - tp) * (j + 1) / n); QQ.append(qc); nvia += 1
        imap[i] = len(X); X.append(x); K.append(kw); T.append(t); QQ.append(q); qp = q; tp = t; xp = x
    return X, K, T, np.array(QQ), imap, nvia


def _leverage_audit(mp, m, d, q_cav, Q, xyz, times, i_bed0, i_ins_end, t_dump_end, F_dig, m_load, cage_tau):
    """Static torque / leverage along the solved line (before simulation). At each line pose: every chain joint's gravity torque
    (the robot's own links: arm, and the trunk when the waist is in the chain) + the tool's weight at its COM + the grain load on
    the blade (loaded segment) + the dig resistance at the blade tip (insertion segment, opposing the insertion), from J^T F at
    each point. The tool is rigid in the cage at its caged-pose offset. Compared with each joint's stock actuator limit
    (jnt_actfrcrange). Also the lever arms from the grip and the moment the cage must hold. Returns a dict (printed DIG_LEVERAGE)."""
    mj = _mj(); dd = mj.MjData(m); g = float(-m.opt.gravity[2]); eb = mp.eb
    sb = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "shovel"); bgeo = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "shovel_blade")
    m_tool = float(m.body_subtreemass[sb]); com_w = np.array(d.subtree_com[sb]); bc_w = np.array(d.geom_xpos[bgeo])
    bh = m.geom_size[bgeo]; Rb = d.geom_xmat[bgeo].reshape(3, 3)
    tip_w = bc_w + Rb @ np.array([bh[0], 0.0, 0.0]); load_w = bc_w + Rb @ np.array([0.0, 0.0, bh[2] + 0.008])
    def pose(q):
        dd.qpos[:] = mp.qref
        for j, v in zip(mp.joints, q): dd.qpos[m.jnt_qposadr[j]] = v
        dd.qvel[:] = 0; mj.mj_forward(m, dd); return np.array(dd.xpos[eb]), np.array(dd.xmat[eb]).reshape(3, 3)
    p0, R0 = pose(q_cav)                                            # caged pose: tool points in the hand frame
    loc = {k: R0.T @ (v - p0) for k, v in (("com", com_w), ("tip", tip_w), ("load", load_w))}
    dofs = [int(m.jnt_dofadr[j]) for j in mp.joints]; names = [m.joint(j).name for j in mp.joints]
    lim = np.array([float(m.jnt_actfrcrange[j][1]) if m.jnt_actfrclimited[j] else np.inf for j in mp.joints])
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); peak = np.zeros(len(dofs)); at = [None] * len(dofs); comp = {}
    cav_loc = R0.T @ (mp.point_pos(dd) - p0)                       # the grip (cavity) in the hand frame, still at the caged pose
    seg_ins = (xyz[i_ins_end] - xyz[i_bed0]); u_ins = seg_ins / max(np.linalg.norm(seg_ins), 1e-9)
    for i, q in enumerate(Q):
        pe, Re = pose(q); tau = np.array([float(dd.qfrc_bias[k]) for k in dofs])        # own-link gravity (qvel = 0)
        loads = [("com", np.array([0.0, 0.0, -m_tool * g]))]
        phase = "carry"
        if i_bed0 <= i <= i_ins_end: loads.append(("tip", -F_dig * u_ins)); phase = "insert"
        if i > i_ins_end and times[i] <= t_dump_end: loads.append(("load", np.array([0.0, 0.0, -m_load * g]))); phase = "loaded"
        for k, F in loads:
            pt = pe + Re @ loc[k]; mj.mj_jac(m, dd, jp, jr, pt, eb)
            tau = tau - jp[:, dofs].T @ F                            # actuator torque that holds the load: -(J^T F_ext)
        for k_ in range(len(dofs)):
            if abs(tau[k_]) > peak[k_]: peak[k_] = abs(tau[k_]); at[k_] = (i, phase)
    util = peak / lim; w = int(np.argmax(util))
    r_com = float(np.linalg.norm(loc["com"] - cav_loc)); r_tip = float(np.linalg.norm(loc["tip"] - cav_loc)); r_load = float(np.linalg.norm(loc["load"] - cav_loc))
    M_grip = m_tool * g * r_com + m_load * g * r_load + F_dig * r_tip      # worst-case sum of the moments the cage carries (lever x force)
    return dict(tool_kg=round(m_tool, 3), load_kg=round(m_load, 3), dig_force_n=round(F_dig, 2),
                lever_m=dict(grip_to_com=round(r_com, 3), grip_to_blade_tip=round(r_tip, 3), grip_to_load=round(r_load, 3)),
                grip_moment_nm=round(M_grip, 3), cage_tau_nm=cage_tau, grip_margin=(round(cage_tau / M_grip, 2) if cage_tau and M_grip > 0 else None),
                joints={n.replace("right_", ""): dict(peak_nm=round(float(pk), 2), limit_nm=float(l), util=round(float(u), 2), at=a)
                        for n, pk, l, u, a in zip(names, peak, lim, util, at)},
                limiting=dict(joint=names[w].replace("right_", ""), util=round(float(util[w]), 2), at=at[w]))


class _CageDig:
    """Pick plan until the close; hold (closed, max) until the palm + a finger touch the handle (or wait_s); then replan the rest
    with the targets shifted by the measured handle-vs-cavity offset (the HANDLE follows the planned path), follow the dense dig
    line and the tip line (out and back). Feed-forward: the loaded tool's weight at its COM while loaded (object-aware)."""
    def __init__(self, mp, plan, t_close, rest, P, spec_empty, spec_loaded, wait_s=1.0):
        self.mp = mp; self.plan = plan; self.t_close = float(t_close); self.rest = rest; self.P = P
        self.se = spec_empty; self.sl = spec_loaded; self.wait_s = wait_s; self.hb = None
        self.phase = "pick"; self.t0 = 0.0; self.plan2 = None; self.gated = False; mp.servo.vel_ff = True

    def _ff(self, m, d, loaded):
        if not self.P.get("aware"): return None
        return O.load_ff(m, d, self.mp, self.sl if loaded else self.se, self.hb)

    def _cmd(self, m, d, q, qd, grip, loaded):
        self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd), tau_ff=self._ff(m, d, loaded)); self.mp.grip(d, grip, ramp_s=self.P.get("close_ramp_s", 0.3))

    def _replan(self, m, d, t):
        R = self.rest; mp = self.mp
        Rh = d.xmat[self.hb].reshape(3, 3); origin = np.array(d.xpos[self.hb])
        handle = origin + Rh @ np.array([float(R["s_g"]), 0.0, 0.0]); off = handle - mp.point_pos(d)
        # FULL (SE3) retarget: the tool sits in the cage rotated as well as shifted (shovelwb5: ~7 deg roll scraped the blade edge on
        # the floor, ~10 deg yaw put the blade 3 cm beside the bed). C = planned / actual tool-in-hand rotation; each line pose's hand
        # orientation is turned by C (approach / grip axes re-expressed), and the cavity placed so the HANDLE follows its planned path.
        Rhand = np.array(d.xmat[mp.eb]).reshape(3, 3); QB = np.asarray(R["Q_build"], float)
        _, Rc0 = _fk_pose(mp, QB[0]); C = (Rc0.T @ self.R_tool0) @ (Rhand.T @ Rh).T
        ang = float(np.degrees(np.arccos(np.clip((np.trace(C) - 1) / 2, -1, 1)))); off_h = Rhand.T @ off
        targets, kws_new = [], []
        for i, (x, kw) in enumerate(zip(R["xyz"], R["kws"])):
            _, Rp = _fk_pose(mp, QB[i + 1]); Rn = Rp @ C
            kk = dict(kw)
            if self.P.get("retarget_rot", True) and ang > 1.0:
                kk["approach"] = tuple(float(v) for v in Rn @ np.asarray(mp.axis, float))
                kk["grip_dir"] = tuple(float(v) for v in Rn @ np.asarray(mp._grip_axis, float))
                targets.append(np.asarray(x, float) - Rn @ off_h)
            else: targets.append(np.asarray(x, float) - off)
            kws_new.append(kk)
        R = dict(R, kws=kws_new); self.rest = R
        print(f"DIG_RETARGET_SE3 tool-in-hand rotation {ang:.1f} deg (corrected: {self.P.get('retarget_rot', True) and ang > 1.0})", flush=True)
        q_now = np.asarray(mp.chain_q(d), float)
        Q, e, st, ok = solve_line(mp, q_now, targets, R["kws"])
        if not ok or e > 8e-3:
            # the handle offset is ~1 cm: re-solve each point seeded by the build-time solution for that point (same branch by
            # construction), accepted when it stays within 0.2 rad of it (shovel9: continuation from the closed pose flipped, 3.4 rad)
            # if the full shift is unreachable (a target at the reach / wrist limit), apply the largest feasible fraction of it
            QB = np.asarray(R["Q_build"], float); best = None; log = []
            for frac in (1.0, 0.75, 0.5, 0.25):
                Qs = []; bad = None
                for i, (x, kw) in enumerate(zip(R["xyz"], R["kws"])):
                    xt = np.asarray(x, float) + frac * (targets[i] - np.asarray(x, float))
                    qn, e_, a_ = mp._solve1(QB[i + 1], xt, True, kw.get("approach"), kw.get("grip_dir")); qn = np.asarray(qn, float)
                    # continuity like the build line (a redundant arm drifts in its null space, so closeness to the build
                    # solution is not the test): the step from the previous point within the build's own step there + 0.1 rad
                    qp = Qs[-1] if Qs else q_now; stp = float(np.abs(qn - qp).max()); lim = max(LINE_STEP_MAX, float(np.abs(QB[i + 1] - QB[i]).max()) + 0.1)
                    if i == 0: lim = max(lim, float(np.abs(QB[1] - q_now).max()) + 0.1)
                    if e_ > 8e-3 or a_ > 2e-2 or stp > lim: bad = (i, round(float(e_), 4), round(float(a_), 3), round(stp, 2), round(lim, 2)); break
                    Qs.append(qn)
                log.append((frac, bad))
                if bad is None: best = (frac, np.array(Qs)); break
            dev = 0.0 if best is None else float(np.abs(best[1] - QB[1:]).max()); e2 = 0.0
            if best is not None:
                print(f"DIG_REPLAN_SEEDED frac={best[0]} dev={dev:.3f} tried={log}", flush=True); Q = np.vstack([q_now, best[1]]); ok = True; e = 0.0; st = dev
            else:
                print(f"DIG_REPLAN_FAIL ok={ok} e={e:.4f} step={st:.3f} seeded {log}; keeping the build-time line", flush=True); Q = R["Q_build"]
        else:
            Q = np.vstack([q_now, Q])
        self.Q = Q; self.tl = np.asarray(R["times"], float); self.t0 = t
        print(f"DIG_RETARGET gated={self.gated} off_handle_mm={[round(1000 * float(x), 1) for x in off]} line_pts={len(Q)} max_step={st:.3f} e={e:.4f}", flush=True)

    def _retarget_from(self, m, d, k0):
        """Second SE3 retarget at the bin mouth: the tool creeps in the cage during the carry (shovelwb8: corrected to 5.8 deg, back
        to 7 deg before any contact). Re-measure the tool in the hand and re-solve the remaining line (points k0..) from the current
        pose; the pose at Q index k0 becomes the current one (we are there now). Kept only if continuous and on target."""
        R = self.rest; mp = self.mp
        Rh = np.array(d.xmat[self.hb]).reshape(3, 3); handle = np.array(d.xpos[self.hb]) + Rh @ np.array([float(R["s_g"]), 0.0, 0.0])
        off = handle - mp.point_pos(d); Rhand = np.array(d.xmat[mp.eb]).reshape(3, 3); QB = np.asarray(R["Q_build"], float)
        _, Rc0 = _fk_pose(mp, QB[0]); C = (Rc0.T @ self.R_tool0) @ (Rhand.T @ Rh).T; off_h = Rhand.T @ off
        ang = float(np.degrees(np.arccos(np.clip((np.trace(C) - 1) / 2, -1, 1))))
        targets, kws = [], []
        for i in range(k0, len(R["xyz"])):
            _, Rp = _fk_pose(mp, QB[i + 1]); Rn = Rp @ C; kk = dict(R["kws_plan"][i])
            kk["approach"] = tuple(float(v) for v in Rn @ np.asarray(mp.axis, float)); kk["grip_dir"] = tuple(float(v) for v in Rn @ np.asarray(mp._grip_axis, float))
            kws.append(kk); targets.append(np.asarray(R["xyz"][i], float) - Rn @ off_h)
        q_now = np.asarray(mp.chain_q(d), float)
        Qn, e, st, ok = solve_line(mp, q_now, targets, kws)
        if ok and e <= 8e-3:
            self.Q = np.vstack([self.Q[:k0], q_now[None, :], Qn])
        print(f"DIG_RETARGET_MOUTH tool-in-hand {ang:.1f} deg, handle off {np.round(1000 * off, 1).tolist()} mm: {'applied' if ok and e <= 8e-3 else f'kept (ok={ok} e={e:.4f} step={st:.3f})'}", flush=True)

    def __call__(self, m, d):
        mj = _mj(); t = float(d.time)
        if self.hb is None: self.hb = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "shovel"); self.R_tool0 = np.array(d.xmat[self.hb]).reshape(3, 3)
        if self.phase == "pick":
            if t < self.t_close:
                q, qd, g, _ = self.plan.at(t); self._cmd(m, d, q, qd, g or "open", False); return
            if getattr(self, "t_gate", None) is None and (_hand_holds_tool(m, d, self.mp, "shovel") or t >= self.t_close + self.wait_s):
                self.t_gate = t; self.gated = _hand_holds_tool(m, d, self.mp, "shovel")
            # the cage keeps turning the tool while the fingers finish closing (shovelwb7: yaw 3 deg at the first touch, 7 deg 0.2 s
            # later): hold closed until the tool is still in the hand (or settle_max), THEN measure and retarget
            if getattr(self, "t_gate", None) is not None:
                Rrel = np.array(d.xmat[self.mp.eb]).reshape(3, 3).T @ np.array(d.xmat[self.hb]).reshape(3, 3)
                prev = getattr(self, "_Rrel_prev", None); self._Rrel_prev = Rrel
                still = prev is not None and float(np.degrees(np.arccos(np.clip((np.trace(prev.T @ Rrel) - 1) / 2, -1, 1)))) < 0.002 * 1000 * m.opt.timestep
                if (still and t >= self.t_gate + self.P.get("settle_min", 0.25)) or t >= self.t_gate + self.P.get("settle_max", 0.8):
                    print(f"DIG_SETTLED {t - self.t_gate:.2f} s after the gate", flush=True); self._replan(m, d, t); self.phase = "line"
                else:
                    q, _, _, _ = self.plan.at(self.t_close - 1e-4); self._cmd(m, d, q, 0 * q, "max", False); return
            else:
                q, _, _, _ = self.plan.at(self.t_close - 1e-4); self._cmd(m, d, q, 0 * q, "max", False); return
        u = t - self.t0; tl = self.tl; i_ins = self.rest["i_ins_end"]
        k0 = self.rest.get("i_bed0")
        if self.P.get("retarget_at_mouth", True) and k0 and not getattr(self, "_re2", False) and u >= tl[k0]:
            self._re2 = True; self._retarget_from(m, d, k0)        # look again at the bin mouth, before the blade goes in
        Q = self.Q
        loaded = u >= tl[i_ins]
        if u >= tl[-1]:                                       # tip line done (out and back): hold the last pose
            self._cmd(m, d, Q[-1], 0 * Q[-1], "max", False); return
        k = int(np.searchsorted(tl, u, side="right")) - 1; k = max(0, min(k, len(Q) - 2))
        s = (u - tl[k]) / max(tl[k + 1] - tl[k], 1e-9); s3 = s * s * (3 - 2 * s)
        q = Q[k] + (Q[k + 1] - Q[k]) * s3; qd = (Q[k + 1] - Q[k]) * (6 * s * (1 - s)) / max(tl[k + 1] - tl[k], 1e-9)
        self._cmd(m, d, q, qd, "max", loaded and u < self.rest["t_dump_end"])


def _under(gp, zb, below, side):
    """Open-hand pregrasp: 2 cm above the slab top, 'below' off the grasp point toward the robot and outboard (off the edge)."""
    return np.array([*gp, zb + 0.02]) + below * np.array([-1.0, side * 0.4, 0.0]) / np.linalg.norm([1.0, 0.4])


def build_shovel_dig_cage(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    Lh, w = p["handle_len"], p["handle_half"]; drop = p["drop"]
    bl, bw, bt = p["blade_len"] / 2, p["blade_wid"] / 2, p["blade_t"] / 2; nk = (0.006, 0.008)
    blade_mass = p["blade_mass"] * p["_mass_scale"]; r_g, m_g = p["grain_r"], p["grain_mass"]
    gp_rel_blade = Lh + 2 * nk[0] + bl                                                # blade centre along the handle from the grip end
    tool_far = Lh + 2 * nk[0] + 2 * bl
    T0 = dict(pos=(0, 0, -4), yaw=0.0, handle_len=Lh, handle_half=w, drop=drop, blade_half=(bl, bw, bt), neck_half=nk,
              handle_mass=p["handle_mass"], neck_mass=0.01, blade_mass=blade_mass, stiff=True, lip_h=p["lip_h"], rest_pos=(0, 0, -4.5), rest_half=(0.005, 0.005, 0.005))
    B0 = dict(walls={}, grains=[], r=r_g, m=m_g, friction=(p["grain_mu"], 0.005, p["grain_roll"])); R0 = dict(walls={})
    mp0, m0, d0 = _probe_manip(body, lambda: _bench_scene(body, T0, B0, R0, ((0, 0, -5), (0.1, 0.1, 0.01))))
    cf = cage_frame(m0, d0, mp0)
    if cf is None: raise ConstructionError("body limit: the effector has no fingers that curl over the palm (no cage grasp)")
    x_mid = (cf["x_lo"] + cf["x_hi"]) / 2 if cf["x_lo"] is not None else cf["x_hi"] - w - 0.004
    cav = dict(point=((x_mid + p.get("cav_df", 0.0)) * cf["f"] + (cf["face"] + w + 0.002) * cf["n"]).tolist(), n=cf["n"], f=cf["f"])
    # cav_df: the cavity moved toward the fingertips (shovelwb3: the rising handle met the wrist housing 55 mm short of the finger cavity)
    from .library45 import thumb_clear_open
    # open thumb kept out of the approach (shovel22: an open-hand geom 2-16 mm into the handle at every pre-reach depth)
    th_open = thumb_clear_open(m0, d0, CageManip(body, m0, d0, cav=cav), cav) if p.get("thumb_derived", True) else None
    mp = CageManip(body, m0, d0, cav=cav, thumb_open=th_open)
    ignore = {h[3] for h in _self_hits(m0, d0, min_pen=0.0)}
    b = mp.base_xy(d0); zh_rel = drop                                               # handle axis above the blade bottom (= slab top)
    s_e = Lh - p["edge_in"]; s_g = s_e - p["hand_clear"]                            # slab edge / grasp along the handle from the grip end
    sh = d0.xpos[int(m0.jnt_bodyid[next((j for j in mp.joints if 'shoulder' in (m0.joint(j).name or '')), mp.joints[0])])][:2]; side = float(np.sign(sh[1] - b[1]) or -1.0)   # sh: the shoulder, also when the waist joins the chain (humanize.body_use)
    bin_in = (p["bin_len"] / 2, p["bin_wid"] / 2); t_w = 0.004
    kw = lambda gd: dict(approach=(0.0, 0.0, 1.0), grip_dir=gd)
    orients = [kw((0.0, 1.0, 0.0)), kw((0.0, -1.0, 0.0))]
    cands, why = [], []
    for zb in p["bench_heights"]:
        for ex in p["edge_x"]:
            for dy in p["grip_dy"]:
                for order, gap in [(o_, g_) for g_ in p["station_gaps"] for o_ in (1.0, -1.0)]:   # bin outboard / tray inboard, or reverse
                    yg = sh[1] + side * dy; ge = np.array([ex - s_e, yg]); gp = ge + np.array([s_g, 0.0])
                    zh = zb + zh_rel
                    lat = side * order * gap                                       # lateral offset of the bin (tray: the other side)
                    # bin: mouth at the slab edge + blade reach; the blade enters along +x
                    bc_start = np.array([ex + p["edge_in"] + 2 * nk[0] + bl - p["insert"] + 0.002, yg + lat])
                    mouth = bc_start + np.array([bl + p["mouth_gap"], 0.0])
                    cb = mouth + np.array([bin_in[0], 0.0])
                    tc = np.array([ex + p["edge_in"] + 2 * nk[0] + bl + 0.01, yg - lat])
                    lo = np.array([ex, min(yg - abs(lat), yg) - 0.11]); hi = np.array([cb[0] + bin_in[0] + 0.06, max(yg + abs(lat), yg) + 0.11])
                    hits = _robot_hits_slab(mp, d0, lo, hi, zb, p["bench_thick"])
                    if hits: why.append(f"zb {zb} ex {ex}: slab meets {sorted(set(hits))[:3]}"); continue
                    z_bed = zh + p["blade_clear"]; z_up = z_bed + p["lift"]; z_carry = z_up + p["carry_extra"]
                    g_mouth = np.array([bc_start[0] - (gp_rel_blade - s_g), bc_start[1]])
                    g_ins = g_mouth + np.array([p["insert"], 0.0])
                    g_tray = np.array([tc[0] - (gp_rel_blade - s_g), tc[1]])
                    for ktry in orients:
                        under = _under(gp, zb, p["below"], side)
                        q_u, ep, ea, rep = _solve_clear(mp, d0, under, ktry, ignore)
                        if q_u is None: why.append(f"zb {zb} ex {ex} dy {dy}: pregrasp {rep}"); continue
                        pts = [np.array([*gp, zh]), np.array([*gp, zh + p["lift"]]), np.array([*g_mouth, z_carry]), np.array([*g_mouth, z_bed]),
                               np.array([*g_ins, z_bed]), np.array([*g_ins, z_carry]), np.array([*g_tray, z_carry])]
                        Qc, e, st, ok = solve_line(mp, q_u, pts, [ktry] * len(pts))
                        if not ok or e > 3e-3:
                            Qd, ed, std, okd = solve_line(mp, q_u, pts[:1], [ktry]); seg = "lift" if (okd and ed <= 3e-3) else "grasp"
                            for j in range(2, len(pts) + 1):
                                _, ej, sj, okj = solve_line(mp, q_u, pts[:j], [ktry] * j)
                                if not okj or ej > 3e-3: seg = ["grasp", "lift", "to_mouth", "bed", "inserted", "up", "tray"][j - 1]; break
                            why.append(f"zb {zb} ex {ex} dy {dy} o {order} gap {gap}: line e={e:.3f} ok={ok} first_fail={seg}"); continue
                        # self-collision along the line (poses and joint midpoints): IK ignores it, and the stance arm then
                        # stalls against the body (shovel17: shoulder_yaw_link on torso_link, roll lagging 1.1 rad)
                        qsave = np.array(d0.qpos); sc_hit = None; Qall = [np.asarray(q_u, float)] + [np.asarray(x, float) for x in Qc]
                        for qa_, qb_ in zip(Qall[:-1], Qall[1:]):
                            for s_ in (0.5, 1.0):
                                _apply_chain(mp, d0, qa_ + s_ * (qb_ - qa_))
                                # links two joints apart (wrist roll / yaw across the pitch link) overlap by model construction
                                def _hop2(fs):
                                    a_, b_ = tuple(fs); pa, pb = int(m0.body_parentid[a_]), int(m0.body_parentid[b_])
                                    return int(m0.body_parentid[pa]) == b_ or int(m0.body_parentid[pb]) == a_ or pa == pb
                                new = [h for h in _self_hits(m0, d0, min_pen=0.0) if h[3] not in ignore and not _hop2(h[3])]
                                if new: sc_hit = f"{new[0][0]}/{new[0][1]}"; break
                            if sc_hit: break
                        d0.qpos[:] = qsave; _mj().mj_forward(m0, d0)
                        if sc_hit: why.append(f"zb {zb} ex {ex} dy {dy} o {order} gap {gap}: line self-collision {sc_hit}"); continue
                        cands.append((zb, ex, dy, order, yg, ge, gp, zh, lat, bc_start, mouth, cb, tc, g_mouth, g_ins, g_tray, z_bed, z_carry, ktry, lo, hi, q_u))
                        print(f"DIG_CAND zb={zb} ex={ex} dy={dy} order={order} k={ktry}", flush=True); break
                    if len(cands) >= 3: break
                if len(cands) >= 3: break
            if len(cands) >= 3: break
        if len(cands) >= 3: break
    if not cands:
        import collections, re as _re
        hist = collections.Counter(_re.sub(r"[-0-9.]+", "#", w.split(": ", 1)[-1])[:60] for w in why)
        lines = [w for w in why if "line" in w][:6]
        raise RuntimeError(f"no reachable cage shovel / bin / tray layout: reasons {dict(hist.most_common(6))}; line misses {lines}")
    picked = None; n_why0 = len(why)
    for (zb, ex, dy, order, yg, ge, gp, zh, lat, bc_start, mouth, cb, tc, g_mouth, g_ins, g_tray, z_bed, z_carry, k, lo, hi, q_u0) in cands:
        mouth = mouth + p["_dxy"]; cb = cb + p["_dxy"]                          # 'offset' moves the BIN itself, before the scene
        tbk = p["bench_thick"]
        T = dict(pos=(ge[0], ge[1], zh), yaw=0.0, handle_len=Lh, handle_half=w, drop=drop, blade_half=(bl, bw, bt), neck_half=nk,
                 handle_mass=p["handle_mass"], neck_mass=0.01, blade_mass=blade_mass, stiff=True, lip_h=p["lip_h"],
                 rest_pos=(ge[0] + s_e + 0.005, ge[1], zb + (zh_rel - w) / 2), rest_half=(0.005, 0.006, (zh_rel - w) / 2))
        u1 = np.array([1.0, 0.0])
        walls = {k_: ((c_[0], c_[1], c_[2] + zb), h_, y_) for k_, (c_, h_, y_) in _box_walls("bin", cb, u1, bin_in, p["bin_wall_h"], t_w, True).items()}
        sp = 2 * r_g + 0.001; na = int(2 * bin_in[0] // sp); nb = int(2 * bin_in[1] // sp); grains = []
        for kk in range(p["layers"]):
            for i in range(na):
                for j in range(nb):
                    q2 = mouth + u1 * ((i + 0.5) * sp) + np.array([0.0, 1.0]) * ((j - (nb - 1) / 2) * sp)
                    grains.append((q2[0], q2[1], zb + r_g + 0.0005 + kk * (2 * r_g + 0.0005)))
        Bd = dict(walls=walls, grains=grains, r=r_g, m=m_g, friction=(p["grain_mu"], 0.005, p["grain_roll"]))
        RW = dict(walls={k_: ((c_[0], c_[1], c_[2] + zb), h_, y_) for k_, (c_, h_, y_) in _box_walls("tray", tc, u1, (p["tray_half"], p["tray_half"]), p["tray_wall_h"], t_w, False).items()})
        lo2 = np.minimum(lo, [ex, min(tc[1], cb[1]) - p["tray_half"] - 0.03]); hi2 = np.maximum(hi, [max(cb[0] + bin_in[0], tc[0] + p["tray_half"]) + 0.03, max(tc[1], cb[1]) + p["tray_half"] + 0.03])
        hits2 = _robot_hits_slab(mp, d0, lo2, hi2, zb, tbk)
        if hits2: why.append(f"scene zb {zb}: full slab meets {sorted(set(hits2))[:3]}"); continue
        slab = (((lo2[0] + hi2[0]) / 2, (lo2[1] + hi2[1]) / 2, zb - tbk / 2), ((hi2[0] - lo2[0]) / 2, (hi2[1] - lo2[1]) / 2, tbk / 2))
        scene = lambda T=T, Bd=Bd, RW=RW, slab=slab: _bench_scene(body, T, Bd, RW, slab)
        mp1, m1, d1 = _probe_manip(body, scene); mpc = CageManip(body, m1, d1, cav=cav, thumb_open=th_open)
        # the open hand starts clear of the handle: step the pre-reach further below it until it is (shovel21: a hand geom 4-6 mm into
        # the handle at below=0.07 on every candidate)
        q_under = None
        for bl_ in (p["below"], p["below"] + 0.02, p["below"] + 0.04, p["below"] + 0.06, p["below"] + 0.08, p["below"] + 0.10):
            under = _under(gp, zb, bl_, side)
            q_try, ep_u, ea_u, rep = _solve_clear(mpc, d1, under, k, ignore, qseed=q_u0)
            if q_try is None: why.append(f"scene zb {zb} below {bl_:.2f}: pregrasp {rep}"); continue
            _apply_chain(mpc, d1, q_try, open_hand=True)
            hits_u = _world_hits(m1, d1, ("bench", "shovel_rest", "shovel", "shovel_neck", "shovel_blade", "shovel_lip0", "shovel_lip1"))
            if hits_u: why.append(f"scene below {bl_:.2f} " + ", ".join(f"{a}->{b_} ({c:.3f})" for a, b_, c in hits_u[:2])); continue
            q_under = q_try; p = dict(p, below=bl_); break
        if q_under is None: continue
        picked = (zb, ex, yg, ge, gp, zh, mouth, cb, tc, g_mouth, g_ins, g_tray, z_bed, z_carry, k, q_under, mpc, m1, d1, scene, grains)
        print(f"DIG_LAYOUT zb={zb} ex={ex} dy={dy} order={order} bin_c={np.round(cb, 3)} tray_c={np.round(tc, 3)} k={k}", flush=True); break
    if picked is None: raise RuntimeError(f"no scene-clear cage shovel layout ({len(cands)} candidates): " + "; ".join(why[n_why0:][:8]))
    zb, ex, yg, ge, gp, zh, mouth, cb, tc, g_mouth, g_ins, g_tray, z_bed, z_carry, k, q_under, mpc, m1, d1, scene, grains = picked
    g_mouth = g_mouth + p["_dxy"]; g_ins = g_ins + p["_dxy"]
    spec_true = O.extract(m1, "shovel", d1)
    if "dig" not in spec_true.affordances: raise RuntimeError(f"the tool is not derived as a digging tool: {spec_true.summary()['affordances']}")
    grain = O.extract(m1, "grain0", d1)
    blade = next(gg for gg in spec_true.geoms if gg["name"] == "shovel_blade")
    n_pred = int((2 * blade["half"][0]) // (2 * grain.radius)) * int((2 * blade["half"][1]) // (2 * grain.radius))
    m_pred = n_pred * grain.mass; load_pt = blade["centre"] + np.array([0, 0, blade["half"][2] + grain.radius])
    spec_loaded_true = spec_true.loaded(m_pred, load_pt)
    se, sl = (spec_true, spec_loaded_true) if p["aware"] else (spec_true.unaware(), spec_true.unaware())
    # demand on the cage (loaded tool's gravity torque about the grasp, x(1 + a_margin/g)) vs the measured cage (strong axis)
    caps = _RIG.get(body.name, {})
    tau_dem = 9.81 * (1 + p["a_margin"] / 9.81) * (blade_mass + m_pred) * (gp_rel_blade - s_g) + 9.81 * p["handle_mass"] * abs(Lh / 2 - s_g)
    if caps.get("cage") and caps["cage"]["tau_strong"] < 2.0 * tau_dem:
        raise ConstructionError(f"body limit: cage {caps['cage']['tau_strong']:.2f} N m < 2 x {tau_dem:.3f} N m (loaded shovel)")
    print(f"DIG_STRATEGY cage_palm_support, loaded demand {tau_dem:.3f} N m vs cage {caps.get('cage', {}).get('tau_strong')} N m "
          f"(pinch {caps.get('pinch_human', {}).get('tau')} N m: infeasible the human way); predicted load {n_pred} grains {m_pred:.3f} kg", flush=True)
    # ---- the plan: pick (open/close), then the dig line (dense straight insertion), then the tip line (out and back)
    wps = [(0.6, tuple(_under(gp, zb, p["below"], side)), "open", "pre_reach", k),
           (1.0, (*gp, zh), "open", "rise: handle into the cage", k), (0.7, None, "max", "cage at full strength")]
    plan, worst = _ik_plan(mpc, d1, wps)
    if worst > 3e-3: raise RuntimeError(f"IK misses the pick by {worst:.3f} m")
    t_close = sum(w_[0] for w_ in wps)
    q_start = plan.at(plan.duration)[0]; tried = []
    # the tip either way about the handle (the wrist roll range is one-sided), then shallower: grains leave the blade above the
    # friction angle (atan 0.5 = 27 deg); shovel8: +75 deg jumps at 60 deg (wrist roll limit), -75 at the first step
    pitch = p.get("tip_axis", "pitch") == "pitch"
    # dump: PITCH = tip the blade's open front down (how a person empties a shovel; the side lips would trap a sideways pour, which
    # rolls the grains into the plate-lip gutter, shovel_fine2); ROLL = the original sideways pour about the handle
    tips = ([(1.0, td) for td in (p["tip_pitch_deg"], 20.0, 15.0) if td <= p["tip_pitch_deg"]] if pitch
            else [(sg, td) for td in (p["tip_deg"], 60.0, 50.0, 40.0) if td <= p["tip_deg"] for sg in (p["tip_sign"], -p["tip_sign"])])
    for tip_sign, tip_deg in tips:
        xyz, kws, times = [], [], []
        def add(pt, dur, kk=k):
            xyz.append(np.asarray(pt, float)); kws.append(kk); times.append((times[-1] if times else 0.0) + dur)
        def add_lin(pt, dur, ds=0.015):
            # a straight Cartesian line in steps of ds (solved by continuation): joint interpolation between the two ends of a
            # long move swung the hand orientation through the redundant arm's null space (shovel12: blade swept 30 cm, 54 deg)
            a_ = xyz[-1] if xyz else np.array([*gp, zh]); b_ = np.asarray(pt, float); n_ = max(1, int(np.ceil(np.linalg.norm(b_ - a_) / ds)))
            for j_ in range(1, n_ + 1): add(a_ + (b_ - a_) * j_ / n_, dur / n_)
        add((*gp, zh + p["lift"]), p["t_lift0"])
        add((*g_mouth, z_carry), p["t_to_bin"]); add((*g_mouth, z_bed), p["t_down"])
        n_ins = max(2, int(np.ceil(p["insert"] / 0.01)))
        for i in range(1, n_ins + 1): add((*(g_mouth + (g_ins - g_mouth) * i / n_ins), z_bed), p["t_insert"] / n_ins)
        i_ins_end = len(xyz) - 1
        add((*g_ins, z_carry), p["t_lift"]); add((*g_tray, z_carry), p["t_carry"])
        t_dump0 = times[-1]
        hx = np.array([0.0, 1.0, 0.0]) if pitch else np.array([1.0, 0.0, 0.0])        # pitch: lateral axis (front down for +); roll: the handle axis (the tool lies along +x)
        n_tip = max(2, int(np.ceil(tip_deg / 7.5)))
        for sgn_pass in (1, -1):
            rng_ = range(1, n_tip + 1) if sgn_pass > 0 else range(n_tip - 1, -1, -1)
            for i in rng_:
                a = np.radians(tip_deg) * i / n_tip * tip_sign
                kk = dict(approach=tuple(_rot_about(k["approach"], hx, a)), grip_dir=tuple(_rot_about(k["grip_dir"], hx, a)))
                add((*g_tray, z_carry), p["t_tip"] / n_tip, kk)
            if sgn_pass > 0: add((*g_tray, z_carry), p["t_tip_hold"], kws[-1])
        t_dump_end = times[-1]
        add((*g_tray, z_carry), p["hold_s"], k)
        Qb, e_b, st_b, ok_b = solve_line(mpc, q_start, xyz, kws)
        if ok_b:
            xyz, kws, times, Qb, imap, nvia = _via_correct(mpc, q_start, xyz, kws, times, Qb)
            i_ins_end = imap[i_ins_end]
            print(f"DIG_VIA long moves re-held at the blade orientation: {nvia} via points", flush=True); break
        tried.append(f"tip {tip_sign * tip_deg:+.0f} deg: step {st_b:.3f} rad at segment {len(Qb)} of {len(xyz)} ({'dig' if len(Qb) <= i_ins_end + 2 else 'tip'})")
    if not ok_b: raise RuntimeError(f"no joint-continuous dig / tip line from the caged pose (> {LINE_STEP_MAX} rad): {tried}")
    if e_b > 3e-3: raise RuntimeError(f"IK misses the dig / tip line by {e_b:.3f} m")
    # dig resistance (estimate, checked by the measured blade force in the trace): Rankine passive pressure on the blade face,
    # F = Kp * (weight of the grains in the swept face column), Kp = (1 + sin phi) / (1 - sin phi), phi = atan(grain mu)
    phi = np.arctan(p["grain_mu"]); Kp = (1 + np.sin(phi)) / (1 - np.sin(phi))
    n_face = int((2 * bw) // (2 * r_g)) * p["layers"] * max(1, int(p["insert"] // (2 * r_g)))
    F_dig = float(Kp * n_face * m_g * 9.81)
    i_bed0 = next(i for i in range(len(xyz)) if abs(float(xyz[i][2]) - z_bed) < 1e-6)
    # the gate uses the dig force CALIBRATED on the measured blade force: the close_ramp 1.0 G1 traces read 2.51 / 5.48 N on the blade from the
    # grains vs this estimate's 3.06 N (g1_notes/grip_moment.log) -> x 1.8 (the larger ratio, rounded up); the measured grip moment there (p99 after the close 0.73 / 1.28 N m) sits under the calibrated sum
    cal = float(p.get("dig_force_cal", 1.8))
    est = _leverage_audit(mpc, m1, d1, q_start, Qb, xyz, times, i_bed0, i_ins_end, t_dump_end, F_dig, m_pred, caps.get("cage", {}).get("tau_strong"))
    LEV = _leverage_audit(mpc, m1, d1, q_start, Qb, xyz, times, i_bed0, i_ins_end, t_dump_end, F_dig * cal, m_pred, caps.get("cage", {}).get("tau_strong"))
    LEV["dig_force_basis"] = f"Rankine {F_dig:.2f} N x {cal} (measured calibration)"
    LEV["rankine_only"] = dict(dig_force_n=est["dig_force_n"], grip_moment_nm=est["grip_moment_nm"], grip_margin=est["grip_margin"], limiting=est["limiting"])
    print(f"DIG_LEVERAGE {json.dumps(LEV)}", flush=True)
    if LEV["limiting"]["util"] > 1.0:
        raise ConstructionError(f"body limit: {LEV['limiting']['joint']} needs {LEV['limiting']['util']:.2f} x its stock torque at {LEV['limiting']['at']} (leverage audit)")
    if LEV["grip_margin"] is not None and LEV["grip_margin"] < 1.0:
        raise ConstructionError(f"body limit: the cage holds {LEV['cage_tau_nm']} N m < the {LEV['grip_moment_nm']} N m grip moment (leverage audit)")
    times = [0.0] + times; Qb = np.vstack([q_start, Qb])          # point 0 = the caged pose (u = 0)
    goal = G.MaterialTransferred(tool="shovel", n_grains=len(grains), tray_c=tuple(tc), tray_half=(p["tray_half"], p["tray_half"]), tray_yaw=0.0,
                                 tray_rim_z=zb + p["tray_wall_h"] + 0.002, k_min=p["k_min"])
    P = dict(p)
    rest = dict(s_g=s_g, xyz=xyz, kws=kws, kws_plan=list(kws), times=times, i_ins_end=i_ins_end + 1, t_dump_end=t_dump_end, Q_build=Qb, i_bed0=i_bed0)
    def ctrl(m, d): return _CageDig(CageManip(body, m, d, cav=cav, thumb_open=th_open), plan, t_close, rest, P, se, sl)
    horizon = t_close + 1.0 + times[-1] + 0.2
    joint_q = [(m1.joint(j).name, float(q_under[i])) for i, j in enumerate(mpc.joints)]
    open_act = [(m1.actuator(i).name, float(v)) for i, v in mpc.open_cmd.items()]
    info = dict(leverage=LEV, aware=bool(p["aware"]), grasp_s=s_g, bench_z=zb, edge_x=ex, bin_c=cb.tolist(), tray_c=tc.tolist(), spec=spec_true.summary(),
                dig_why=spec_true.affordances["dig"]["why"], grain=grain.summary(), predicted_load=dict(n=n_pred, kg=m_pred),
                demand_Nm=tau_dem, cage_ref=caps.get("cage"), n_grains=len(grains), ik_err=max(worst, e_b), line_max_step=st_b,
                strategy=dict(grasp="cage_palm_support", why="pinch cannot hold; palm-up cage puts the loaded blade's torque on the strong axis"))
    objs = ("shovel",) + tuple(f"grain{i}" for i in range(len(grains)))
    return Episode(lambda: scene().compile(dt), _pregrasp_init(body, rng, p["_noise"], joint_q, open_act), Lazy(ctrl), goal, horizon, objects=objs, info=info)


register(Skill("shovel_dig_cage", "transfer:granular:dig", "tool_dig", frozenset({"arm", "grasp", "stable_base"}), build_shovel_dig_cage,
               "pick up a shovel off a workbench in a CAGE across the palm (palm up, the loaded blade's torque on the cage's strong "
               "axis), dig a load of grains out of a bin along the blade's heading, carry it over a tray and tip it out by rolling the "
               "hand about the handle; the strategy a three-finger humanoid hand uses where a human pinch cannot hold",
               "digging and scooping loose material with hands whose fingertip pinch is too weak for the tool",
               defaults=dict(aware=True, handle_len=0.20, handle_half=0.008, drop=0.045, blade_len=0.07, blade_wid=0.06, blade_t=0.003,
                             handle_mass=0.04, blade_mass=0.06, grain_r=0.008, grain_mass=0.004, grain_mu=0.8, grain_roll=0.002, layers=2,
                             bin_len=0.07, bin_wid=0.085, bin_wall_h=0.04, mouth_gap=0.012, insert=0.06, blade_clear=0.003, lift=0.07,
                             carry_extra=0.02, tray_half=0.05, tray_wall_h=0.02, k_min=5, station_gaps=(0.09, 0.11, 0.13),
                             t_lift0=1.0, t_to_bin=1.6, t_down=0.8, t_insert=1.6, t_lift=1.4, t_carry=1.8, t_tip=0.8, t_tip_hold=1.0,
                             # hand_clear .12: grip far enough back that the 6 cm insertion keeps the wrist housing short of the handle post (dev sweep .08/.10/.12; lever 23.6 cm, cage margin 2.1x)
                             # lip_h: 12 mm side lips (rolling grains roll ~5/7 of a lateral carry across a flat plate: shovel_fine lost 9 of 13 in the carry)
                             # cav_df 0.04: cavity 4 cm toward the fingertips past the wrist housing (dev sweep .01-.05, 2026-11-28: only .04 cages the handle)
                             tip_deg=75.0, tip_sign=1.0, cav_df=0.04, lip_h=0.006, tip_axis="pitch", tip_pitch_deg=25.0, hold_s=0.8, a_margin=2.0, edge_in=0.03, hand_clear=0.12, close_ramp_s=1.0, dig_force_cal=1.8, bench_thick=0.04,
                             below=0.07, bench_heights=(0.80, 0.85, 0.76, 0.90, 0.95), edge_x=(0.24, 0.27, 0.30, 0.33, 0.36),
                             grip_dy=(0.0, 0.05, -0.05, 0.10), offset_m=0.004, noise_rad=0.01, mass_frac=0.15),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(grain_mass=(0.0035, 0.0045), blade_mass=(0.054, 0.066))))

from .library9 import legged as _legged
from .base import REGISTRY as _R
if "shovel_dig_cage_legged" not in _R: register(_legged("shovel_dig_cage"))
