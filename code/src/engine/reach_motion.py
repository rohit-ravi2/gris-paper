"""S1d REACH MOTION (laundry program, 2026-10-27). Stock G1H (G1 + Dex3), simulator only. Adds to S1 (engine.wholebody), S1b
(engine.wholebody_balance) and S1c (engine.stance); all three are frozen, imported, never edited. No task names, no object names,
no per-target constants: targets are hand frames in the world.

WHY. S1c doubled floor reach but added 6 reach-phase falls on 4 sealed targets (S1/S1b: 0). Each starts with an arm/hand vs leg
contact while the body is moving into a deep crouch. Measured on S1c-equivalent recorded rollouts (dev_probe/, the 4 sealed fall
targets + 4 dev targets, both dt; S1c code, sol passed back in so the rollout is identical):
  (1) S1c's REFERENCE PATH itself breaks the clearance: minimum planned arm-body distance along the PCHIP reference 1.9 mm
      (s404_bimanual_7) and 5.5 mm (s404_bimanual_9) against S1's 15 mm. Cause: after a step the reach solver's Kin is built at
      the post-step posture, and Kin caps every pair's requirement at half its distance in that posture. A toe-out step turns the
      hip-yaw/roll links toward the hanging thumbs, so 6 thumb-hip requirements drop from 14-15 mm to 2-11 mm (on both sides).
  (2) Even with the body tracking (pelvis deviation <= 5 mm), the executed arm-body distance falls below the planned one during
      motion by up to 12.9 mm (1 ms) / see RESULTS for 0.5 ms (arm servo lag, the 20 ms hand loop, body sway): S1's 1.5 cm is
      almost fully consumed in passing runs.
  (3) Two of the four fall targets executed plans 7.7-14.7 mm off (S1c's fallback rule, REFUSE_POS 2 cm), which cannot pass the
      5 mm pose gate; their bodies diverged (pelvis 5-15 cm off the reference) before the contact.

WHAT S1d CHANGES (planning and the execution decision only; the stance transition, the reach controller and every gate are the
frozen S1c/S1b code):
  * Requirements are the ROBOT's, never the start posture's: S1's half-distance cap for structurally close pairs is evaluated in
    the factory settled stance (where S1 evaluated it) and applies only to shoulder links (adjacent to the torso by construction);
    hand/wrist/elbow pairs always get the full requirement (they can move away; at the stand the thumbs are 28 mm from the
    hip-roll links only because the arms hang there).
  * The reach is a sequence of whole-body posture segments, each a PCHIP reference executed by S1b's controller in order:
      A  "clear" (only if needed): arms only, body still. An arm-only QP (min |dq|, linearised pair distances >= requirement, joint
         limits, trust region) moves every arm/hand geom to the motion clearance before anything else moves.
      B  "move": S1b's whole-body solve (v1 envelope) from A's end with every arm pair at R_MOTION = R_HOLD + L_MOTION, where
         L_MOTION is the largest planned-minus-executed arm-body distance loss measured in motion on dev runs whose body tracked.
         So after the worst measured loss the robot keeps S1's own hold clearance while the body moves.
      C  "approach" (only if B ends clearance-bound short of the target): the same solve from B's end at the hold clearance
         R_HOLD = S1's CLEAR_SELF (the hold loss measured <= 3.5 mm).
  * Path-level check: each segment's reference is sampled densely (N_DENSE per segment, in the path parameter); every arm pair
    must keep min(its requirement, its distance at the segment start) - PATH_TOL, and every sample must lie inside S1's static
    balance / trunk envelope (added after dev r1, see SMOKE_NOTES: a projected waypoint had drifted outside the support polygon). S1's solver keeps the requirement AT its
    homotopy waypoints (measured: excess ~0 at every waypoint) but the joint-space PCHIP chords between boundary-riding postures
    cut 2-18 mm inside it. Repair: failing waypoints are projected back (S1's own QP iteration, hands held, every constraint
    hard) and every failing interval gets a projected midpoint, for up to REFINE_ROUNDS rounds; a projection is accepted only if it
    meets every requirement, lies inside the envelope and moved no hinge more than PROJ_MAX; if the check still fails the plan is
    not executable.
  * Execution threshold: a plan executes only if every constraint is met, static torques are within ratings, the residual is
    within the pose gate (<= GATE_POS 5 mm and GATE_ROT 3 deg) and the path check passes. Otherwise the robot does not move
    (no step, no reach). The 5 mm number was suggested post hoc by S1c's sealed set; it is validated only on the new draw.
  * Stance: S1c's candidate grid and transition model (frozen), searched in S1c's order; each candidate's reach is planned with
    the rule above from the candidate's planned posture. Choice: the first candidate whose plan is feasible (reach within S1's
    1 mm / 0.5 deg) and passes the path check; else the smallest-residual executable plan; else refuse (no motion).
  * After a step (and for the no-step case, from the plant's own settled state), the reach executed is the better of (i) the
    planned motion RE-ANCHORED to the measured state (each waypoint moved by S1's QP iteration with the feet at their measured
    poses and the hands on their planned world poses, then the dense check with repair) and (ii) a fresh plan_motion from the
    measured state; "better" = executable, then feasible, then smaller residual. The same threshold applies: if neither is
    executable the robot does not reach (it stands in the new stance).

usage: python -m engine.reach_motion probe <id> <dt> [s1c|s1d] | transient_summary | plan <id> | dev_plans | dev [tag] | sealed
(the pelvis what-if and the tables are results/reach_motion/whatif_pelvis.py and make_tables.py)
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time, hashlib, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import wholebody as WB
from engine import wholebody_balance as WBB
from engine import stance as ST

OUT = f"{_REPO}/results/reach_motion"
SIDES = WB.SIDES

# ---- constants (declared once; nothing per target)
R_HOLD = WB.CLEAR_SELF        # 0.015 m: S1's arm clearance (kept at the end posture / hold)
L_MOTION = 0.014              # m: the largest planned-minus-executed arm-body distance loss in motion (before any contact, samples whose
                              # pelvis is within 1 cm of its reference) over the 12 S1c-equivalent dev probe rollouts (8 targets, both dt
                              # for 4; dev_probe/transient_summary.json): 14.0 mm (passing runs alone 12.9 mm; hold <= 3.7 mm)
R_MOTION = R_HOLD + L_MOTION  # 0.029 m: arm clearance while the body moves
PATH_TOL = 0.001              # m: linearisation tolerance of the dense path check
N_DENSE = 100                 # samples per segment in the dense path check
REFINE_ROUNDS = 4             # dense-check repair rounds per segment (each halves the failing intervals)
PROJ_ITERS = 12               # S1 QP iterations per projected posture
PROJ_TOL = 0.0005             # m: a projection is converged within half the dense check's PATH_TOL (dev r2: an exact >= 0 rejected projections
                              # that converged to -0.08 .. -0.00 mm and so refused s101_bimanual_3 / _5 and s404_bimanual_9)
PROJ_MAX = 0.20               # rad: a projected posture is accepted only within this of its reference (any hinge) and inside S1's balance /
                              # trunk envelope; added after dev r1: an unchecked projection drifted 1.19 rad and put the reference CoM 81 mm
                              # outside the support polygon (s101_bimanual_5, which then fell at both dt)
A_ITERS = 80; A_STEP = 0.05   # arm-clearing QP: iterations, trust region (rad)
GATE_POS = WB.GATE_POS; GATE_ROT = WB.GATE_ROT   # execution threshold = the pose gate (5 mm, 3 deg)


def code_sha():
    h = hashlib.sha256()
    for f in (os.path.abspath(__file__), os.path.abspath(WB.__file__), os.path.abspath(WBB.__file__), os.path.abspath(ST.__file__)):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def _stamp(): return datetime.datetime.now().isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------------ clearance along a path
def motion_pairs(kin):
    """The arm/hand pairs of S1's solver (arm/hand geoms vs torso, pelvis, legs, the other shoulder, the other arm) with their
    requirement in this kin: list of (ga, gb, req)."""
    return [tuple(p) for p in kin.pairs[:kin.n_arm_pairs]]


def clearance(m, kin, d, pairs, cutoff=0.10):
    """Raw distances of `pairs` at the posture in d (kinematics must be current), capped at cutoff."""
    ft = np.zeros(6)
    return np.array([float(mujoco.mj_geomDistance(m, d, p[0], p[1], cutoff, ft)) for p in pairs])


def ref_fn(path, svals):
    """The executed reference of a path (S1/S1b): PCHIP in the path parameter."""
    from scipy.interpolate import PchipInterpolator
    path = np.asarray(path, float); svals = np.asarray(svals, float)
    if len(svals) < 2: return lambda s: path[0].copy()
    f = PchipInterpolator(svals, path, axis=0)
    def q_at(s):
        q = f(float(np.clip(s, 0, 1))); q[3:7] /= np.linalg.norm(q[3:7]); return q
    return q_at


def path_distances(m, kin, path, svals, pairs, n=N_DENSE):
    """Raw pair distances along the PCHIP reference at n+1 uniform s samples (and at every waypoint). Returns (s, D)."""
    q_at = ref_fn(path, svals); d = mujoco.MjData(m)
    S_ = np.unique(np.concatenate([np.linspace(0, 1, n + 1), np.asarray(svals, float)])); D = []
    for s in S_:
        d.qpos[:] = q_at(s); mujoco.mj_kinematics(m, d); D.append(clearance(m, kin, d, pairs))
    return S_, np.array(D)


def pair_name(m, kin, p):
    return f"{kin.bname(int(m.geom_bodyid[p[0]]))}|{kin.bname(int(m.geom_bodyid[p[1]]))}"


def check_segment(m, kin, path, svals, reqs, n=N_DENSE):
    """Dense path check of one segment (no repair): every arm pair keeps min(req, its distance at the segment start) - PATH_TOL
    along the reference, and every sample lies inside S1's static balance / trunk envelope (envelope_ok). reqs: per-pair
    requirement aligned with motion_pairs(kin). Returns dict(ok, worst_excess_mm, s, pair, min_dist_mm, envelope_fail_samples)."""
    pairs = motion_pairs(kin); S_, D, E = _dense(m, kin, path, svals, pairs, n)
    thr = np.minimum(np.asarray(reqs), D[0]) - PATH_TOL; ex = D - thr[None, :]
    i, j = np.unravel_index(int(np.argmin(ex)), ex.shape)
    return dict(ok=bool(ex[i, j] >= 0 and E.all()), worst_excess_mm=round(1000*float(ex[i, j]), 2), s=round(float(S_[i]), 3), pair=pair_name(m, kin, pairs[j]),
                min_dist_mm=round(1000*float(D.min()), 2), envelope_fail_samples=int((~E).sum()))


# ------------------------------------------------------------------------------------------------ requirements of the robot
_FACTORY = {}


def factory_q():
    """The factory settled stance (S1c's planning plant at 1 ms): where S1/S1b evaluated their requirement caps."""
    if "q" not in _FACTORY: _FACTORY["q"] = np.array(ST._planner_model()["q0"])
    return _FACTORY["q"]


def _factory_dist(m, kin):
    key = (id(m), "d")
    if key not in _FACTORY:
        d0 = mujoco.MjData(m); d0.qpos[:] = factory_q(); mujoco.mj_forward(m, d0); ft = np.zeros(6)
        dp = np.array([float(mujoco.mj_geomDistance(m, d0, ga, gb, 1.0, ft)) for ga, gb, _ in kin.pairs])
        df = np.array([float(mujoco.mj_geomDistance(m, d0, kin.floor, g, 1.0, ft)) for g, _ in kin.floor_geoms])
        _FACTORY[key] = (dp, df)
    return _FACTORY[key]


def _structural(m, kin, ga):
    """An arm pair is structurally close only through a shoulder link (adjacent to the torso by construction: shoulder roll 18.9 mm
    and shoulder yaw 27.5 mm from the torso in the settled stance). Hands, wrists and elbows can always move away, so their pairs
    are never capped (at the settled stance the hanging thumbs sit 28 mm from the hip-roll links only because of the arm posture)."""
    return "shoulder" in kin.bname(int(m.geom_bodyid[ga]))


def reach_kin(m, q_start, r_arm):
    """S1's Kin at q_start (posture pull and CoP reference as S1c), with the requirements of the ROBOT, not of the start posture:
    arm pairs r_arm (capped at half the factory-stance distance only for structural shoulder pairs), trunk pairs
    min(CLEAR_TRUNK, half the factory distance), floor geoms min(their S1 value, half the factory distance)."""
    kin = WB.Kin(m, q_start); dp, df = _factory_dist(m, kin)
    pr = []
    for i, (ga, gb, _) in enumerate(kin.pairs):
        if i < kin.n_arm_pairs: req = min(r_arm, 0.5*max(float(dp[i]), 0.0)) if _structural(m, kin, ga) else r_arm
        else: req = min(WB.CLEAR_TRUNK, 0.5*max(float(dp[i]), 0.0))
        pr.append((ga, gb, req))
    kin.pairs = pr
    fl = []
    for k, (g, _) in enumerate(kin.floor_geoms):
        req = WB.CLEAR_FLOOR_HAND if (g in kin.hand_geoms["right"] or g in kin.hand_geoms["left"]) else WB.CLEAR_FLOOR
        fl.append((g, min(req, 0.5*max(float(df[k]), 0.0))))
    kin.floor_geoms = fl
    kin.r_arm = r_arm
    return kin


# ------------------------------------------------------------------------------------------------ the motion plan
def clear_arms(m, kin, q_start, iters=A_ITERS):
    """Phase A: arms only, body still. Each iteration: min |dq|^2 over the 14 arm dofs s.t. linearised arm-pair distance >= its
    requirement, joint limits, |dq| <= A_STEP. Returns (path [q...], worst remaining excess (m))."""
    d = mujoco.MjData(m); d.qpos[:] = q_start; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    dofs = np.array(kin.arm_dof["right"] + kin.arm_dof["left"]); n = len(dofs); pairs = motion_pairs(kin); ft = np.zeros(6)
    path = [d.qpos.copy()]; worst = 0.0
    for it in range(iters + 1):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        rows, stat = WB._pair_rows(kin, d, dofs, pairs, ft); worst = float(min(stat))
        if worst >= 1e-4 or it == iters: break
        Ai = np.array([r[0] for r in rows]); bi = np.array([r[1] for r in rows]) + 1e-4
        lo = np.full(n, -A_STEP); hi = np.full(n, A_STEP)
        for i, dof in enumerate(dofs):
            qa = int(m.jnt_qposadr[int(m.dof_jntid[dof])]); lo[i] = max(-A_STEP, min(0.0, kin.lo[dof] - d.qpos[qa])); hi[i] = min(A_STEP, max(0.0, kin.hi[dof] - d.qpos[qa]))
        dq, ok = WB.qp_solve(np.eye(n), np.zeros(n), None, None, Ai, bi, lo, hi)
        if not ok:   # incompatible linearisation: least-squares repair of the violated rows
            viol = bi > 0; dq = np.clip(np.linalg.lstsq(Ai[viol], bi[viol], rcond=None)[0], lo, hi)
        full = np.zeros(m.nv); full[dofs] = dq; mujoco.mj_integratePos(m, d.qpos, full, 1.0); path.append(d.qpos.copy())
    return path, worst


def _key(sol):
    return max(sol["residual_pos"]) + WB.W_ROT*max(sol["residual_rot"])


def executable(sol):
    """The execution threshold: every constraint met, torques within ratings, residual within the pose gate."""
    return bool(sol["cons_ok"] and sol["torque_ok"] and max(sol["residual_pos"]) <= GATE_POS and max(sol["residual_rot"]) <= GATE_ROT)


def _clear_bound(m, kin, sol):
    arm = {kin.bname(b) for s in SIDES for b in kin.arm_bodies[s]}
    return any(b.startswith("clear:") and any(x in arm for x in b[6:].split("|")) for b in sol["binding"])


def envelope_ok(m, kin, d):
    """S1's static balance and trunk envelope at the posture in d (kinematics + comPos current), with wholebody.evaluate's own
    tolerances: CoP (CoM projection) >= COM_MARGIN - 2 mm inside the foot polygon, lateral within COM_Y_MAX + 2 mm of the feet
    centre, |trunk roll| <= TRUNK_ROLL_MAX + 0.005, trunk pitch >= -TRUNK_BACK_MAX - 0.005."""
    A, b, _ = WB.support_polygon(kin, d); c = d.subtree_com[kin.pelvis][:2]
    yc = 0.5*(d.site_xpos[kin.foot_sites[0]][1] + d.site_xpos[kin.foot_sites[1]][1])
    z = d.xmat[kin.torso].reshape(3, 3)[:, 2]; roll = float(-np.arctan2(z[1], z[2])); pitch = float(np.arctan2(z[0], z[2]))
    return bool(float(np.min(b - A @ c)) >= WB.COM_MARGIN - 0.002 and abs(float(c[1] - yc)) <= WB.COM_Y_MAX + 0.002
                and abs(roll) <= WB.TRUNK_ROLL_MAX + 0.005 and pitch >= -WB.TRUNK_BACK_MAX - 0.005)


def project_posture(m, kin, q, tasks_n, foot_ref, mass, iters=PROJ_ITERS):
    """Push one posture out of the arm-pair requirements with S1's own QP iteration (wholebody._qp_iter: feet fixed 6D, joint limits,
    balance, trunk envelope, every clearance as a hard linearised constraint), the targeted hands held at their pose in q (a soft
    task). Accepted only if every arm pair meets its requirement within PROJ_TOL, the posture is inside S1's balance / trunk
    envelope and no hinge moved more than PROJ_MAX from q. Returns (q', accepted)."""
    d = mujoco.MjData(m); d.qpos[:] = q; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    tk = [dict(t, pos=WB.hand_pose(kin, d, t["side"], t["point"])[0], R=WB.hand_pose(kin, d, t["side"], t["point"])[1]) for t in tasks_n]
    dofs = kin.dofs("wholebody", [t["side"] for t in tasks_n]); pairs = motion_pairs(kin); reqs = np.array([p[2] for p in pairs]); ft = np.zeros(6)
    hinge = np.array([m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE])
    for it in range(iters + 1):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); ex = float((clearance(m, kin, d, pairs) - reqs).min())
        if (ex >= -PROJ_TOL and envelope_ok(m, kin, d)) or it == iters: break
        WB._qp_iter(kin, d, tk, dofs, "wholebody", foot_ref, mass, {}, ft)
    acc = bool(ex >= -PROJ_TOL and envelope_ok(m, kin, d) and float(np.max(np.abs(d.qpos[hinge] - np.asarray(q)[hinge]))) <= PROJ_MAX)
    return (d.qpos.copy() if acc else np.asarray(q, float).copy()), acc


def _dense(m, kin, path, svals, pairs, n=N_DENSE):
    """Pair distances and the S1 envelope flag along the PCHIP reference at n+1 uniform samples and every waypoint."""
    q_at = ref_fn(path, svals); d = mujoco.MjData(m)
    S_ = np.unique(np.concatenate([np.linspace(0, 1, n + 1), np.asarray(svals, float)])); D = []; E = []
    for s in S_:
        d.qpos[:] = q_at(s); mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); D.append(clearance(m, kin, d, pairs)); E.append(envelope_ok(m, kin, d))
    return S_, np.array(D), np.array(E)


def refine_segment(m, kin, path, svals, targets, rounds=REFINE_ROUNDS):
    """Dense path check of one segment with repair. Each waypoint and each N_DENSE sample of the PCHIP reference must keep every
    arm pair at min(requirement, its distance at the segment start) - PATH_TOL AND lie inside S1's static balance / trunk envelope
    (envelope_ok). Failing waypoints (after the first) are projected (project_posture); every failing interval gets its midpoint
    (the reference posture there) projected and inserted; a projection that is not accepted leaves the point as it was (so the
    check keeps failing). Up to `rounds` rounds. Returns (path, svals, check dict)."""
    tasks_n = WB._norm_tasks(targets); mass = float(sum(m.body_mass[b] for b in kin.robot_bodies))
    d0 = mujoco.MjData(m); d0.qpos[:] = path[0]; mujoco.mj_forward(m, d0)
    foot_ref = [(d0.site_xpos[s].copy(), d0.site_xmat[s].reshape(3, 3).copy()) for s in kin.foot_sites]
    pairs = motion_pairs(kin); reqs = np.array([p[2] for p in pairs])
    path = [np.asarray(q, float).copy() for q in path]; svals = [float(x) for x in svals]; n_proj = 0; n_rej = 0
    for r in range(rounds + 1):
        S_, D, E = _dense(m, kin, path, svals, pairs)
        thr = np.minimum(reqs, D[0]) - PATH_TOL; ex = (D - thr[None, :]).min(1)
        bad_mask = (ex < 0) | (~E); i = int(np.argmin(ex)); j = int(np.argmin(D[i] - thr))
        chk = dict(ok=bool(not bad_mask.any()), worst_excess_mm=round(1000*float(ex[i]), 2), s=round(float(S_[i]), 3), pair=pair_name(m, kin, pairs[j]),
                   min_dist_mm=round(1000*float(D.min()), 2), envelope_fail_samples=int((~E).sum()), rounds=r, n_waypoints=len(path), n_projected=n_proj, n_rejected=n_rej)
        if chk["ok"] or r == rounds or len(path) < 2: return path, svals, chk
        bad = S_[bad_mask]; q_at = ref_fn(path, svals); sv = np.array(svals)
        wp_bad = [k for k in range(1, len(path)) if any(abs(svals[k] - b) < 1e-12 for b in bad)]
        ivals = sorted(set(int(np.clip(np.searchsorted(sv, b, side="right") - 1, 0, len(sv) - 2)) for b in bad))
        mids = []
        for k in ivals:
            sm = 0.5*(svals[k] + svals[k + 1]); qm, acc = project_posture(m, kin, q_at(sm), tasks_n, foot_ref, mass); mids.append((sm, qm)); n_rej += (not acc)
        for k in wp_bad:
            path[k], acc = project_posture(m, kin, path[k], tasks_n, foot_ref, mass); n_rej += (not acc)
        n_proj += len(mids) + len(wp_bad)
        pts = sorted(list(zip(svals, path)) + mids, key=lambda x: x[0]); svals = [x[0] for x in pts]; path = [x[1] for x in pts]
    return path, svals, chk


def plan_motion(m, q_start, targets, check=True):
    """The S1d reach plan from posture q_start: segments A (clear), B (move, R_MOTION), C (approach, R_HOLD), each refined by the
    dense path check when check=True. Returns a sol dict in S1b's format (run_target-compatible: segments, feasible, cons_ok, ...;
    the final metrics are wholebody.evaluate at the final posture with the last segment's requirements) plus phases, path_check,
    path_ok, executable."""
    t0 = time.time(); env = dict(WBB.V1_ENVELOPE); tasks_n = WB._norm_tasks(targets)
    kin_m = reach_kin(m, q_start, R_MOTION); kin_h = reach_kin(m, q_start, R_HOLD)
    pathA, exA = clear_arms(m, kin_m, q_start)
    segs = []; phases = [dict(phase="A", n=len(pathA), excess_end_mm=round(1000*exA, 2))]
    def add(path, svals, kin, ph):
        chk = None
        if check: path, svals, chk = refine_segment(m, kin, path, svals, targets); chk["phase"] = ph
        segs.append(dict(path=path, s=svals, kin=kin, phase=ph, check=chk)); return path[-1]
    if len(pathA) > 1: add(pathA, list(np.linspace(0, 1, len(pathA))), kin_m, "A")
    dA = mujoco.MjData(m); dA.qpos[:] = pathA[-1]; mujoco.mj_forward(m, dA)
    solB = WBB.solve(m, dA, targets, kin=kin_m, env=env)
    phases.append(dict(phase="B", feasible=solB["feasible"], cons_ok=solB["cons_ok"], res_mm=round(1000*max(solB["residual_pos"]), 3), binding=solB["binding"], attempt=solB.get("attempt")))
    qB = add(solB["path"], solB["s"], kin_m, "B"); kin_f = kin_m
    if not solB["feasible"] and _clear_bound(m, kin_m, solB):
        dB = mujoco.MjData(m); dB.qpos[:] = qB; mujoco.mj_forward(m, dB)
        solC = WBB.solve(m, dB, targets, kin=kin_h, env=env)
        phases.append(dict(phase="C", feasible=solC["feasible"], cons_ok=solC["cons_ok"], res_mm=round(1000*max(solC["residual_pos"]), 3), binding=solC["binding"], attempt=solC.get("attempt")))
        if (solC["feasible"], -_key(solC)) > (solB["feasible"], -_key(solB)) and solC["cons_ok"]:
            add(solC["path"], solC["s"], kin_h, "C"); kin_f = kin_h
    mass = float(sum(m.body_mass[b] for b in kin_f.robot_bodies)); dF = mujoco.MjData(m); dF.qpos[:] = segs[-1]["path"][-1]; mujoco.mj_forward(m, dF)
    out = WB.evaluate(kin_f, dF, tasks_n, "wholebody", mass, {}); out["q"] = dF.qpos.copy()
    out["segments"] = [dict(path=[np.asarray(q) for q in sg["path"]], s=list(sg["s"]), f0=0.0, f1=0.0) for sg in segs]
    out["path"] = [q for sg in out["segments"] for q in sg["path"]]; out["s"] = list(np.linspace(0, 1, len(out["path"])))
    out["phases"] = phases; out["seg_phase"] = [sg["phase"] for sg in segs]
    out["path_check"] = [sg["check"] for sg in segs] if check else None
    out["path_ok"] = None if not check else all(c["ok"] for c in out["path_check"])
    out["executable"] = bool(executable(out) and (out["path_ok"] is not False))
    out["plan_motion_s"] = round(time.time() - t0, 2)
    return out


def plan_motion_checked(m, q_start, targets):
    return plan_motion(m, q_start, targets, check=True)


def reanchor(m, q_meas, segments, phases, targets, iters=PROJ_ITERS):
    """Re-anchor a planned motion (segments planned from the PLANNED stance posture) to the MEASURED state q_meas: every waypoint is
    moved by S1's QP iteration (feet fixed 6D at their measured poses, the hands on their planned world poses, every constraint
    hard) starting from its planned posture; then each segment gets the dense check with repair and the final posture is
    evaluated. The solver's homotopy is start-sensitive (S1: 84 vs 4.6 mm from two settled stances; dev smoke s404_bimanual_9: 71
    vs 0.8 mm from the measured vs the planned post-step posture); re-anchoring keeps the validated path instead of re-searching."""
    t0 = time.time(); tasks_n = WB._norm_tasks(targets)
    kins = dict(A=reach_kin(m, q_meas, R_MOTION), B=None, C=reach_kin(m, q_meas, R_HOLD)); kins["B"] = kins["A"]
    dm = mujoco.MjData(m); dm.qpos[:] = q_meas; mujoco.mj_forward(m, dm); kin0 = kins["A"]
    foot_ref = [(dm.site_xpos[s_].copy(), dm.site_xmat[s_].reshape(3, 3).copy()) for s_ in kin0.foot_sites]
    mass = float(sum(m.body_mass[b] for b in kin0.robot_bodies)); dofs = kin0.dofs("wholebody", [t["side"] for t in tasks_n]); ft = np.zeros(6)
    d = mujoco.MjData(m); segs = []; prev = np.asarray(q_meas, float).copy(); worst_foot = 0.0
    for sg, ph in zip(segments, phases):
        kin = kins[ph]; path = [prev]
        for q in sg["path"][1:]:
            d.qpos[:] = q; d.qvel[:] = 0; mujoco.mj_forward(m, d)
            tk = [dict(t, pos=WB.hand_pose(kin, d, t["side"], t["point"])[0], R=WB.hand_pose(kin, d, t["side"], t["point"])[1]) for t in tasks_n]
            for _ in range(iters): WB._qp_iter(kin, d, tk, dofs, "wholebody", foot_ref, mass, {}, ft)
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            worst_foot = max(worst_foot, max(float(np.linalg.norm(d.site_xpos[s_] - p_)) for s_, (p_, _) in zip(kin.foot_sites, foot_ref)))
            path.append(d.qpos.copy())
        path, sv, chk = refine_segment(m, kin, path, sg["s"], targets); chk["phase"] = ph
        segs.append(dict(path=path, s=sv, check=chk, phase=ph)); prev = path[-1]
    kin_f = kins[phases[-1]]; dF = mujoco.MjData(m); dF.qpos[:] = segs[-1]["path"][-1]; mujoco.mj_forward(m, dF)
    out = WB.evaluate(kin_f, dF, tasks_n, "wholebody", mass, {}); out["q"] = dF.qpos.copy()
    out["segments"] = [dict(path=[np.asarray(q) for q in sg["path"]], s=list(sg["s"]), f0=0.0, f1=0.0) for sg in segs]
    out["path"] = [q for sg in out["segments"] for q in sg["path"]]; out["s"] = list(np.linspace(0, 1, len(out["path"])))
    out["seg_phase"] = list(phases); out["phases"] = [dict(phase="reanchor", foot_err_max_mm=round(1000*worst_foot, 2))]
    out["path_check"] = [sg["check"] for sg in segs]; out["path_ok"] = all(c["ok"] for c in out["path_check"])
    out["executable"] = bool(executable(out) and out["path_ok"]); out["plan_motion_s"] = round(time.time() - t0, 2)
    return out


def _better(a, b):
    """The better of two plans: executable first, then feasible, then the smaller residual."""
    if b is None: return a
    if a is None: return b
    ka = (a["executable"], a["feasible"], -_key(a)); kb = (b["executable"], b["feasible"], -_key(b))
    return a if ka >= kb else b


def replan(m, q_meas, targets, planned=None):
    """The reach executed from the measured state: the better (_better) of the re-anchored planned motion and a fresh plan_motion."""
    fresh = plan_motion_checked(m, q_meas, targets); fresh["source"] = "fresh"
    ra = None
    if planned is not None:
        ra = reanchor(m, q_meas, [dict(path=[np.asarray(q) for q in sg["path"]], s=sg["s"]) for sg in planned["segments"]], planned["seg_phase"], targets)
        ra["source"] = "reanchored"
    best = _better(ra, fresh); best["alternatives"] = {x["source"]: dict(executable=x["executable"], feasible=x["feasible"], res_mm=round(1000*max(x["residual_pos"]), 3),
                                                                          path_ok=x["path_ok"]) for x in (fresh, ra) if x is not None}
    return best


def slim(sol):
    keys = ("feasible", "cons_ok", "torque_ok", "executable", "path_ok", "path_check", "phases", "seg_phase", "binding", "plan_motion_s")
    out = {k: sol.get(k) for k in keys}
    out["res_pos_mm"] = round(1000*max(sol["residual_pos"]), 3); out["res_rot_deg"] = round(float(np.degrees(max(sol["residual_rot"]))), 3)
    return out


# ------------------------------------------------------------------------------------------------ stance + motion plan
def plan_reach(targets, verbose=False):
    """S1c's candidate grid and transition model in S1c's order; each candidate's reach planned with plan_motion from its planned
    posture. Choice: first feasible with a passing path check; else the smallest-residual executable; else refused."""
    P = ST._planner_model(); m = P["m"]; kin0 = P["kin"]; feet = P["feet"]; q0 = P["q0"]
    d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d); frame = ST.stance_frame(feet, d)
    t0 = time.time(); tried = []; choice = None; execs = []
    for cand in ST.candidates(feet, d, targets):
        ev = ST.eval_candidate(m, kin0, feet, q0, cand, targets, frame, reach=False)
        row = dict(cand=[list(x) for x in cand], transition_margin=ev["transition_margin"], transition_binding=ev["transition_binding"])
        if ev["transition_margin"] < 0:
            tried.append(row); continue
        sol = plan_motion(m, np.array(ev["q_stance"]), targets, check=False)
        row.update(slim(sol))
        if sol["feasible"] or executable(sol):
            sc = plan_motion_checked(m, np.array(ev["q_stance"]), targets); row.update(slim(sc)); sol = sc
        tried.append(row)
        if verbose: print(json.dumps({k: v for k, v in row.items() if k not in ("phases", "refine_tries", "path_check")}, default=float), flush=True)
        if sol["executable"]: row["_plan"] = dict(seg_phase=sol["seg_phase"], segments=[dict(path=[np.asarray(q).tolist() for q in sg["path"]], s=list(sg["s"])) for sg in sol["segments"]])
        if sol["feasible"] and sol["executable"]:
            choice = dict(row, rule="first feasible in transition-cost order with a passing path check"); break
        if sol["executable"]: execs.append(row)
    if choice is None and execs:
        choice = dict(min(execs, key=lambda r: r["res_pos_mm"]), rule="no feasible candidate: the smallest-residual executable plan (residual within the pose gate, constraints met, path check passed)")
    for t in tried:
        if t is not choice: t.pop("_plan", None)
    if choice is not None: choice["planned"] = choice.pop("_plan")
    closest = None
    if choice is None:
        rr = [t for t in tried if t.get("res_pos_mm") is not None]; closest = min(rr, key=lambda t: t["res_pos_mm"]) if rr else None
    return dict(choice=choice, rule=None if choice is None else choice["rule"], refused=choice is None, tried=tried, closest=closest,
                plan_s=round(time.time() - t0, 1), code_sha=code_sha())


def plan_cached(target, verbose=False):
    os.makedirs(f"{OUT}/plans", exist_ok=True)
    path = f"{OUT}/plans/s1d_{target.get('id', 'x')}_{ST._tkey(target)}_{code_sha()}.json"
    if os.path.exists(path): return json.load(open(path))
    pl = plan_reach(target["hands"], verbose=verbose); json.dump(pl, open(path, "w"), indent=1, default=float)
    return pl


def s1c_plan(target):
    """S1c's plan for a target: read-only from results/stance/plans at S1c's frozen sha when cached there, else computed with the
    frozen planner and cached under OUT/plans (stance.plan_cached's slim format)."""
    sha = ST.code_sha(); src = f"{ST.OUT}/plans/{target.get('id', 'x')}_{ST._tkey(target)}_{sha}.json"
    if os.path.exists(src): return json.load(open(src))
    os.makedirs(f"{OUT}/plans", exist_ok=True); path = f"{OUT}/plans/s1c_{target.get('id', 'x')}_{ST._tkey(target)}_{sha}.json"
    if os.path.exists(path): return json.load(open(path))
    pl = ST.plan_stance(None, target["hands"]); ch = pl["choice"]
    sl = dict(rule=pl["rule"], tried=pl["tried"], plan_s=pl["plan_s"], code_sha=pl["code_sha"], closest_infeasible=pl["closest_infeasible"],
              choice=None if ch is None else {k: ch[k] for k in ch if k not in ("steps", "q_stance", "transition_reports")},
              choice_steps=None if ch is None else [{k: v for k, v in s_.items() if k != "frames"} for s_ in ch["steps"]],
              choice_transition=None if ch is None else ch["transition_reports"])
    json.dump(sl, open(path, "w"), indent=1, default=float)
    return sl


# ------------------------------------------------------------------------------------------------ execution
def _refused_sol(sol):
    """A sol that S1b's run_target refuses (the robot does not move; gates still measured over the standing time)."""
    out = dict(sol); out["feasible"] = False; out["cons_ok"] = False; return out


def _reach_rollout(S, target, seed, sol, record):
    orig = WB._plant; WB._plant = lambda dt_, scene=None: S
    try:
        return WBB.run_target(target, S["m"].opt.timestep, seed, env=WBB.V1_ENVELOPE, record=record, sol=sol)
    finally:
        WB._plant = orig


def run_with_reach(target, dt, seed, plan, make_sol, record=False):
    """S1c's execution (frozen transition, S1b's reach controller and gates) with the reach plan from make_sol(m, S, target, seed)
    -> (sol, info). plan: S1c-format plan (choice.cand). Returns (row, sol, info, model)."""
    tw = time.time()
    ch = plan["choice"]; cand = [] if ch is None else [tuple(x) for x in ch["cand"]]
    S = WB._plant(dt); m = S["m"]; base = {}
    if cand:
        d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; d.qpos[0] += 1e-9*(1 + int(seed)); mujoco.mj_forward(m, d)
        kin = WB.Kin(m, S["q_settled"]); feet = ST.Feet(m, kin); ST._set_stance_com_off(m, feet, kin, S["q_settled"])
        trep = ST.execute_transition(S, d, kin, feet, cand)
        base = dict(stance=json.dumps(cand), stance_cand=cand, step={k: v for k, v in trep.items() if k != "trace"}, step_ok=trep["ok"])
        if trep["fall"] is not None or trep["aborted"] or not trep["g_step_done"]:
            reasons = ["step_" + k[7:] for k in ("g_step_done", "g_step_fall", "g_step_self", "g_step_place", "g_step_slip", "g_step_env") if not trep[k]]
            base.update(id=target.get("id"), cls=target.get("cls"), dt=m.opt.timestep, ok=False, reasons=reasons + (["step_aborted"] if trep["aborted"] else []),
                        refused=False, reach_run=False, wall_s=round(time.time() - tw, 1))
            return base, None, None, m
        S["q_settled"], S["v_settled"] = d.qpos.copy(), d.qvel.copy()
    sol, info = make_sol(m, S, target, seed)
    r = _reach_rollout(S, target, seed, sol, record)
    if cand:
        trep = base["step"]
        step_reasons = ["step_" + k[7:] for k in ("g_step_fall", "g_step_self", "g_step_place", "g_step_slip", "g_step_env") if not trep[k]]
        r.update(base); r["reasons"] = list(r.get("reasons", [])) + step_reasons; r["ok"] = bool(r["ok"] and trep["ok"])
    else:
        r.update(stance="none", stance_cand=[], step_ok=True)
    r["reach_run"] = True; r["wall_s"] = round(time.time() - tw, 1)
    return r, sol, info, m


def _start_state(S, seed):
    d = mujoco.MjData(S["m"]); d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; d.qpos[0] += 1e-9*(1 + int(seed)); mujoco.mj_forward(S["m"], d)
    return d


def run_target(target, dt, seed=0, plan=None, record=False):
    """S1d on one target, fresh plant at dt: the planned stance transition (S1c's, frozen) if any, then the reach re-planned from the
    measured state with plan_motion_checked and executed by S1b's controller (frozen) with every S1/S1c gate. Refuses (no motion)
    whenever the plan is not executable. Returns a flat row."""
    tw = time.time(); plan = plan or plan_cached(target)
    if plan["refused"]:   # nothing executable: the robot does not move (S1b's controller holds the stance; gates measured)
        S = WB._plant(dt); m = S["m"]; d = _start_state(S, seed)
        cl = plan.get("closest") or {}
        fake = dict(feasible=False, cons_ok=False, torque_ok=True, residual_pos=[1e-3*(cl.get("res_pos_mm") or 999.0)], residual_rot=[np.radians(cl.get("res_rot_deg") or 0.0)],
                    binding=cl.get("binding") or [], com_margin=0.0, com_y_off=0.0, trunk_roll=0.0, torque_util_max=0.0, torque_util_joint="",
                    segments=[dict(path=[d.qpos.copy()], s=[0.0], f0=0.0, f1=0.0)], path=[d.qpos.copy()], s=[0.0])
        r = _reach_rollout(S, target, seed, fake, record)
        r.update(stance="none_refused", stance_cand=[], step_ok=True, plan_refused=True, plan_rule="refused: no executable plan", reach_run=False,
                 reasons=["refused_plan"] + [x for x in r["reasons"] if x != "refused_infeasible"], wall_s=round(time.time() - tw, 1))
        return r
    info = {}
    def mk(m, S, target, seed):
        t_ = time.time(); d = _start_state(S, seed); sol = replan(m, d.qpos.copy(), target["hands"], plan["choice"].get("planned"))
        info.update(replan=dict(slim(sol), source=sol["source"], alternatives=sol["alternatives"]), replan_s=round(time.time() - t_, 2))
        return (sol if sol["executable"] else _refused_sol(sol)), info
    r, sol, _, m = run_with_reach(target, dt, seed, dict(choice=plan["choice"]), mk, record=record)
    if sol is not None: r["replan_source"] = sol.get("source")
    r.update(plan_refused=False, plan_rule=plan["rule"], plan_res_pos_mm=plan["choice"].get("res_pos_mm"))
    if sol is not None:
        r.update(replan=info.get("replan"), replan_s=info.get("replan_s"), replan_executable=bool(sol["executable"]), seg_phase=sol.get("seg_phase"))
        if not sol["executable"]:
            r["reasons"] = ["refused_replan"] + [x for x in r["reasons"] if x != "refused_infeasible"]; r["ok"] = False; r["reach_run"] = False
    r["wall_s"] = round(time.time() - tw, 1)
    return r


def run_s1c(target, dt, seed=0, plan=None):
    """The frozen S1c arm (stance.run_target) with its plan supplied (so no plan file is written under results/stance)."""
    return ST.run_target(target, dt, seed, plan=plan or s1c_plan(target))


# ------------------------------------------------------------------------------------------------ dev probes (S1c-equivalent rollouts)
def _s1c_reach_sol(m, S, target, seed):
    """The reach plan S1b's run_target computes internally from the (handed-off) settled state (S1c's behaviour)."""
    d = _start_state(S, seed); kin = WB.Kin(m, S["q_settled"])
    return WBB.solve(m, d, target["hands"], kin=kin, env=WBB.V1_ENVELOPE), kin, d


def seg_reference(m, kin, sol):
    """S1b's executed reference q_ref(t) for a sol without wrench: segments in sequence from T_PRE, each PCHIP in its path
    parameter with a min-jerk s(t) over WB.plan_times. Returns (q_of_t, t_end_motion)."""
    t0 = WB.T_PRE; rt = []
    for sg in sol["segments"]:
        path = np.array(sg["path"]); T = WB.plan_times(m, kin, dict(path=path)) if len(path) > 1 else 0.0
        rt.append((t0, T, ref_fn(path, sg["s"]), path)); t0 += T
    def q_of_t(t):
        for k, (ts, T, f, path) in enumerate(rt):
            if t < ts + T or k == len(rt) - 1:
                if T <= 0: return path[0].copy()
                tau = np.clip((t - ts)/T, 0, 1); return f(tau**3*(10 - 15*tau + 6*tau*tau))
    return q_of_t, t0


def transient_profile(m, kin, sol, trace, dt_rec=0.02):
    """Per recorded sample (S1b's record: qpos every 20 ms from t = 0): planned vs executed arm-pair distances. loss_max = the largest
    (planned - executed) over pairs whose planned distance is < 6 cm."""
    pairs = motion_pairs(kin); q_of_t, t1 = seg_reference(m, kin, sol)
    dr = mujoco.MjData(m); da = mujoco.MjData(m); out = []
    kb = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_knee_link") for s in ("left", "right")]
    for i, q in enumerate(trace):
        t = i*dt_rec; dr.qpos[:] = q_of_t(t); mujoco.mj_kinematics(m, dr); da.qpos[:] = q; mujoco.mj_kinematics(m, da)
        Dr = clearance(m, kin, dr, pairs, 0.15); Da = clearance(m, kin, da, pairs, 0.15)
        near = Dr < 0.06; L = np.where(near, Dr - Da, -1.0)
        out.append(dict(t=round(t, 3), motion=bool(WB.T_PRE <= t <= t1), dref_min=float(Dr.min()), dact_min=float(Da.min()),
                        loss_max=float(L.max()) if near.any() else 0.0, worst=pair_name(m, kin, pairs[int(np.argmax(L))]),
                        pelvis_dev=float(np.linalg.norm(da.xpos[kin.pelvis] - dr.xpos[kin.pelvis])),
                        knee_dev=float(max(np.linalg.norm(da.xpos[b] - dr.xpos[b]) for b in kb))))
    return out, t1


def probe_transient(tid, dt, arm="s1c"):
    """Dev probe: a recorded rollout (S1c's reach plan, or S1d's) and its planned-vs-executed clearance along the motion."""
    tg = {t["id"]: t for t in dev_targets()}[tid]
    if arm == "s1c":
        plan = s1c_plan(tg)
        def mk(m, S, target, seed):
            sol, kin, d = _s1c_reach_sol(m, S, target, seed); return sol, dict(kin=kin)
    else:
        pl = plan_cached(tg); plan = dict(choice=pl["choice"])
        def mk(m, S, target, seed):
            d = _start_state(S, seed); sol = replan(m, d.qpos.copy(), target["hands"], pl["choice"].get("planned"))
            return (sol if sol["executable"] else _refused_sol(sol)), dict(kin=reach_kin(m, d.qpos.copy(), R_HOLD))
        if pl["refused"]: return dict(row=dict(id=tid, dt=dt, refused=True))
    r, sol, info, m = run_with_reach(tg, dt, 0, plan, mk, record=True)
    if sol is None: return dict(row=r)
    kin = info["kin"]; prof, t1 = transient_profile(m, kin, sol, r["trace"])
    S_, D = path_distances(m, kin, sol["path"], sol["s"], motion_pairs(kin), n=80)
    r.pop("trace", None); r.pop("diag", None)
    return dict(arm=arm, row={k: v for k, v in r.items() if k != "step"}, t_motion_end=t1, profile=prof,
                plan_path_min=float(D.min()), plan_path_min_s=float(S_[int(np.argmin(D.min(1)))]), plan_path_end=float(D[-1].min()))


# ------------------------------------------------------------------------------------------------ targets
DEV_SEED = 101
SEALED_SEED = 505          # NEW seed: S1 dev 101 / sealed 202, S1b sealed 303, S1c sealed 404
N_DRAW = 20                # per class of wholebody.draw_targets -> 20 floor, 10 floor pair (odd bimanual draws), 20 table, 20 low


def subclass(t):
    return WBB.subclass(t)


def dev_targets():
    """S1c's dev targets (seed 101: 6 floor, 3 floor pair, 3 table, 3 low) + S1c's 4 sealed fall targets (seed 404; now SEEN)."""
    sealed = {t["id"]: t for t in ST.sealed_targets()}
    return ST.dev_targets() + [sealed[i] for i in ("s404_floor_8", "s404_floor_19", "s404_bimanual_7", "s404_bimanual_9")]


def sealed_targets():
    tg = WB.draw_targets(SEALED_SEED, N_DRAW)
    pick = lambda c, k: [t for t in tg if subclass(t) == c][:k]
    return pick("floor", 20) + pick("floor_pair", 10) + pick("table", 6) + pick("low", 6)


# ------------------------------------------------------------------------------------------------ batteries
def _plan_job(args):
    t, which = args
    try:
        if which == "s1d":
            p = plan_cached(t); ch = p["choice"]
            return dict(id=t["id"], planner="s1d", refused=p["refused"], cand=None if ch is None else ch["cand"], res_pos_mm=None if ch is None else ch["res_pos_mm"],
                        feasible=None if ch is None else ch["feasible"], rule=p["rule"], plan_s=p["plan_s"], n_tried=len(p["tried"]),
                        closest_res_mm=None if p["closest"] is None else p["closest"].get("res_pos_mm"))
        p = s1c_plan(t); ch = p["choice"]
        return dict(id=t["id"], planner="s1c", cand=None if ch is None else ch["cand"], res_pos_mm=None if ch is None else ch.get("res_pos_mm"), rule=p["rule"], plan_s=p["plan_s"])
    except Exception as ex:
        import traceback; return dict(id=t["id"], planner=which, error=repr(ex)[:300], tb=traceback.format_exc()[-1500:])


def _job(args):
    target, dt, arm = args
    try:
        r = run_target(target, dt, 0) if arm == "s1d" else run_s1c(target, dt, 0)
        r.pop("trace", None); r.pop("diag", None); r.pop("step_trace", None)
    except Exception as ex:
        import traceback
        r = dict(id=target.get("id"), cls=target.get("cls"), dt=dt, ok=False, reasons=["error"], error=repr(ex)[:300], tb=traceback.format_exc()[-1500:])
    r.update(arm=arm, subcls=subclass(target))
    return r


def plan_all(tag, targets, planners, workers=4):
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); rows = []
    jobs = [(t, w) for w in planners for t in targets]
    with Pool(workers, maxtasksperchild=2) as P, open(f"{OUT}/{tag}_plans.jsonl", "a") as fh:
        for r in P.imap_unordered(_plan_job, jobs, chunksize=1):
            rows.append(r); fh.write(json.dumps(r, default=float) + "\n"); fh.flush(); print("[plan]", json.dumps(r, default=float), f"t={time.time() - t0:.0f}s", flush=True)
    return rows


def run_battery(tag, targets, arms, workers=4, dts=(0.001, 0.0005)):
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    if WB._free_gb() < 8.0: raise SystemExit(f"only {WB._free_gb():.1f} GB available; need > 8")
    jobs = [(t, dt, a) for t in targets for a in arms for dt in dts]; rows = []; t0 = time.time()
    with Pool(workers, maxtasksperchild=6) as P, open(f"{OUT}/{tag}_runs.jsonl", "w") as fh:
        for r in P.imap_unordered(_job, jobs, chunksize=1):
            rows.append(r); fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            print(f"[{len(rows)}/{len(jobs)}] {r.get('arm')} {r.get('id')} dt={r.get('dt')} ok={r.get('ok')} {r.get('reasons')} stance={r.get('stance')} "
                  f"pos={r.get('hold_pos_mm')} self={r.get('self_contact')} wall={r.get('wall_s')} t={time.time() - t0:.0f}s free={WB._free_gb():.1f}GB", flush=True)
    return rows


def is_fall(r):
    """A fall at any time: S1's reach-phase fall gate or a step-phase fall."""
    return (r.get("g_fall") is False) or ("step_fall" in r.get("reasons", [])) or ("fall" in r.get("reasons", []))


def summarize(rows, targets):
    """Per arm: pass at both dt per target by subclass (Wilson 95%), falls (runs and targets), refusals, failures by mechanism;
    paired s1d vs s1c per subclass."""
    arms = sorted(set(r["arm"] for r in rows)); by = {}
    for r in rows: by.setdefault((r["arm"], r["id"]), []).append(r)
    out = dict(arms={}, paired={}, n_targets=len(targets)); okm = {}
    for a in arms:
        cls = {}; mech = {}; okm[a] = {}; fall_runs = 0; fall_t = set(); self_runs = 0; refused = 0
        for t in targets:
            rr = by.get((a, t["id"]), []); ok = len(rr) == 2 and all(x["ok"] for x in rr); okm[a][t["id"]] = ok
            c = cls.setdefault(subclass(t), [0, 0, 0, 0, 0]); c[0] += ok; c[1] += 1
            c[2] += any(x["ok"] for x in rr if abs(x["dt"] - 0.001) < 1e-9); c[3] += any(x["ok"] for x in rr if abs(x["dt"] - 0.0005) < 1e-9)
            for x in rr:
                for y in x.get("reasons", []): mech[y] = mech.get(y, 0) + 1
                if is_fall(x): fall_runs += 1; fall_t.add(t["id"]); c[4] += 1
                self_runs += ("self" in x.get("reasons", [])) or ("step_self" in x.get("reasons", []))
                refused += bool(x.get("refused") or any(y.startswith("refused") for y in x.get("reasons", [])))
        k = sum(okm[a].values()); n = len(targets)
        out["arms"][a] = dict(pass_both=k, n=n, wilson95=WB.wilson(k, n), fall_runs=fall_runs, fall_targets=sorted(fall_t), self_contact_runs=self_runs,
                              refused_runs=refused, failures_by_mechanism=mech,
                              by_class={c: dict(pass_both=v[0], n=v[1], pass_1ms=v[2], pass_05ms=v[3], fall_runs=v[4], wilson95=WB.wilson(v[0], v[1])) for c, v in cls.items()})
    if "s1d" in okm and "s1c" in okm:
        pc = {}
        for t in targets:
            c = pc.setdefault(subclass(t), dict(both=0, s1d_only=0, s1c_only=0, neither=0)); x, y = okm["s1d"][t["id"]], okm["s1c"][t["id"]]
            c["both" if x and y else "s1d_only" if x else "s1c_only" if y else "neither"] += 1
        pc["ALL"] = {k: sum(v[k] for v in pc.values()) for k in ("both", "s1d_only", "s1c_only", "neither")}
        out["paired"]["s1d vs s1c"] = pc
    out["per_target"] = okm
    return out


def recorded_s1c_rows(targets):
    """S1c's recorded rows (frozen code sha dc00c6c6888166c6, verified against stance.code_sha()) for targets it already ran."""
    assert ST.code_sha() == json.load(open(f"{ST.OUT}/sealed_manifest.json"))["code_sha"], "S1c code changed since its sealed run"
    ids = {t["id"] for t in targets}; rows = {}
    for f in ("dev_runs.jsonl", "dev_b_runs.jsonl", "sealed_runs.jsonl"):
        for l in open(f"{ST.OUT}/{f}"):
            r = json.loads(l)
            if r.get("arm") == "s1c" and r["id"] in ids: rows[(r["id"], r["dt"])] = dict(r, arm="s1c", subcls=subclass({"id": r["id"], "cls": r["cls"]}), source=f"results/stance/{f}")
    return list(rows.values())


def manifest():
    files = [os.path.abspath(__file__), os.path.abspath(WB.__file__), os.path.abspath(WBB.__file__), os.path.abspath(ST.__file__)]
    return dict(created=_stamp(), code_sha=code_sha(), s1c_code_sha=ST.code_sha(), files={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files},
                constants={k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple, str))})


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "help"
    os.makedirs(OUT, exist_ok=True)
    if cmd == "probe":
        os.makedirs(f"{OUT}/dev_probe", exist_ok=True); arm = argv[4] if len(argv) > 4 else "s1c"
        res = probe_transient(argv[2], float(argv[3]), arm)
        tag = "" if arm == "s1c" else f"_{arm}"
        json.dump(res, open(f"{OUT}/dev_probe/transient{tag}_{argv[2]}_{argv[3]}.json", "w"), indent=1, default=float)
        r = res["row"]; print(r.get("id"), r.get("dt"), r.get("ok"), r.get("reasons"), r.get("self_contact"))
    elif cmd == "transient_summary": transient_summary()
    elif cmd == "plan":
        tg = {t["id"]: t for t in dev_targets()}[argv[2]]
        pl = plan_cached(tg, verbose=True); print(json.dumps({k: v for k, v in pl.items() if k != "tried"}, default=float)[:3000])
    elif cmd == "dev_plans":
        plan_all(argv[2] if len(argv) > 2 else "dev", dev_targets(), ["s1d"])
    elif cmd == "dev":
        tag = argv[2] if len(argv) > 2 else "dev"; tg = dev_targets()
        plan_all(tag, tg, ["s1d"])
        rows = run_battery(tag, tg, ["s1d"]) + recorded_s1c_rows(tg)
        s = summarize(rows, tg); s.update(created=_stamp(), code_sha=code_sha(), targets=tg, tag=tag,
                                          note="s1c rows are S1c's recorded rows (frozen code, sha verified); s404 targets are S1c's 4 sealed fall targets, now seen (dev)")
        json.dump(s, open(f"{OUT}/{tag}_summary.json", "w"), indent=1, default=float)
        print(json.dumps({k: v for k, v in s.items() if k not in ("per_target", "targets")}, indent=1, default=float))
    elif cmd == "sealed":
        lock = f"{OUT}/sealed.lock"
        if os.path.exists(lock): raise SystemExit(f"sealed set already run ({open(lock).read().strip()}); refusing to run twice")
        if not os.path.exists(f"{OUT}/prediction.json"): raise SystemExit("prediction.json missing: predict before the sealed run")
        mf = manifest(); json.dump(mf, open(f"{OUT}/sealed_manifest.json", "w"), indent=1, default=float)
        open(lock, "w").write(f"{_stamp()} code {code_sha()} seed {SEALED_SEED} arms s1d,s1c\n")
        tg = sealed_targets(); plan_all("sealed", tg, ["s1d", "s1c"])
        rows = run_battery("sealed", tg, ["s1d", "s1c"])
        s = summarize(rows, tg); s.update(created=_stamp(), code_sha=code_sha(), targets=tg, manifest=mf)
        json.dump(s, open(f"{OUT}/sealed_summary.json", "w"), indent=1, default=float)
        print(json.dumps({k: v for k, v in s.items() if k not in ("per_target", "targets", "manifest")}, indent=1, default=float))
    else: raise SystemExit(__doc__)


def transient_summary():
    import glob
    rows = []
    for f in sorted(glob.glob(f"{OUT}/dev_probe/transient_s*.json")):
        r = json.load(open(f)); pr = r.get("profile")
        if not pr: continue
        row = r["row"]; tc = row["self_contact"][0] if row.get("self_contact") else 1e9
        pre = [p for p in pr if p["motion"] and p["t"] < tc - 0.05]; trk = [p for p in pre if p["pelvis_dev"] < 0.01]
        hold = [p["loss_max"] for p in pr if (not p["motion"]) and p["t"] > 1 and p["t"] < tc]
        rows.append(dict(file=os.path.basename(f), id=row["id"], dt=row["dt"], ok=row["ok"], contact=row.get("self_contact"), plan_path_min_mm=round(1000*r["plan_path_min"], 2),
                         loss_motion_max_mm=round(1000*max(p["loss_max"] for p in pre), 2), loss_motion_tracking_max_mm=round(1000*max(p["loss_max"] for p in trk), 2),
                         pelvis_dev_max_mm=round(1000*max(p["pelvis_dev"] for p in pre), 1), loss_hold_max_mm=round(1000*max(hold), 2) if hold else None))
    summ = dict(created=_stamp(), rule="L_MOTION = max over probes of loss_motion_tracking_max_mm (pre-contact motion samples, pelvis within 1 cm of its reference)",
                L_MOTION_mm=max(x["loss_motion_tracking_max_mm"] for x in rows), passing_runs_max_mm=max(x["loss_motion_tracking_max_mm"] for x in rows if x["ok"]),
                hold_max_mm=max(x["loss_hold_max_mm"] for x in rows if x["loss_hold_max_mm"] is not None), rows=rows)
    json.dump(summ, open(f"{OUT}/dev_probe/transient_summary.json", "w"), indent=1); print(json.dumps({k: v for k, v in summ.items() if k != "rows"}))


if __name__ == "__main__":
    main(sys.argv)
