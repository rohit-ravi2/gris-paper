"""F3 REACH-AWARE DRAWING (2026-10-21): choose the WHOLE-BODY posture for a drawing path from the spec, before the stroke.

Why: H4 robustness failed because the drawing arm works at its reach edge in the circle's far quadrant (shoulder yaw within
0.01-0.2 rad of its limit, elbow extending); a 2-3 mm pen-in-hand error then forced a joint snap that knocked the pen out.

What: an optimisation over the body posture x = (waist yaw, waist pitch) [the two driven trunk dof of the stock G1; waist
roll is a held joint and the stance/desk layout stays the H4 layout, so the pick is unchanged]. For each x the arm IK is traced
by continuation along the WHOLE drawing path (every shape stroke, 1 cm arc-length samples) with the drawing hand orientation
of the H4 plan, from 8 starts (branches); for each point it measures, from the arm Jacobian and the declared ratings:
  m_q   joint-limit margin of the 7 arm joints (rad)
  sig   manipulability at the drawing orientation: smallest singular value of J_p N_r (m/rad), N_r = I - J_r^+ J_r the joint
        motions that keep the hand orientation (the stroke holds the hand orientation fixed, so this is the tip's usable
        translational Jacobian; 1/sig = joint motion per metre of tip motion in the worst direction)
  f_m   force margin: min_j (rating_j - |g_j + J_j^T F|)/rating_j for the worst drawing load F = (+-mu_p F_HI tangential, F_HI up)
and the posture-level balance margin (COM projection to the edge of the foot-contact polygon) and hand clearance / body collision.
Score (max-min over the path, each term over its requirement, all constants declared here, none per shape):
  eF    (reported, NOT scored) force-sensing uncertainty: z tip-force error of the proprioceptive estimate with the arm
        joints stuck, sum_j |(J_p^T)^+_zj| f_j over the stock 0.3 N m joint frictionloss
  score = min(m_q / Q_REQ, sig / S_REQ, f_m / F_REQ),  subject to  COM margin >= CM_REQ, palm >= 8 mm above the sheet,
          no arm-body collision, IK residual <= 1 mm, no joint step > SNAP between 1 cm samples (a branch change).
  Q_REQ  = 0.15 rad   the H4 trace: the snap that lost the pen moved shoulder yaw 0.19 rad (2.41 -> 2.60)
  S_REQ  = 0.10 m/rad a 3 mm pen-in-hand pose error must be absorbed by <= 0.03 rad of joint motion
  F_REQ  = 0.50       half the declared rating left after gravity + the worst drawing load
  CM_REQ = 0.03 m     COM projection >= 3 cm inside the foot polygon
  SNAP   = 0.15 rad
Smoke 1 (logged): with the first three terms only, the chosen posture (waist yaw -0.15, pen azimuth +0.24) drew the circle at
0.08 mm RMS but with force band 0.56: the stuck-joint force uncertainty eF rose 2.9-3.8 -> 4.1-4.2 N in the circle and the
force estimate read +1 N high (descent in air 0.85 N). Tried: eF in the max-min (requirement 1 N, the band half-width): eF is
4.0-4.5 N for EVERY posture (a property of this arm: 7 joints x 0.3 N m stiction), so it bound everywhere and dragged the
optimum to the waist-yaw bound with worse manipulability (posture_circle_eFobjective.json) - rejected. Root cause was the
estimator zero, taken in air with the arm static (all joints stuck): fixed in the controller (pen_drawing.F0_SLIDE, zero
taken while sliding in the descent). eF stays a reported diagnostic.
Pen axis: the drawing hand orientation is part of the posture: pen tilt (0-45 deg) and azimuth, with the H4 roll rule (both
signs); the H4 plan picked the first feasible axis of its reach scan (tilt 15 deg, azimuth -45 deg) with no margin criterion.
Redundancy: the 7th arm dof is resolved by a null-space joint-limit push (limit_push, inside Q_ZONE = 0.30 rad of a limit),
the SAME law in the planner (iterated) and in the runtime drawing tracker (3 steps per 2 ms tick).
Search: grid over waist yaw {-0.6..0.6 step 0.2} x pitch {0, .15, .3, .45} x pen tilt {0, 15, 30, 45 deg} x 8 azimuths, then
a coordinate pattern search with halving steps.
The runtime part (pen_drawing.rollout with H4_POSTURE=1): during lift -> high (6.5-8.0 s) the balance controller's stand
targets for waist yaw/pitch ramp to x*, its trunk-tilt reference ramps to the torso tilt of x* (so the hips do not fight the
lean), and the arm reference at the line start is the chosen branch.
usage: reach_posture.py plan [shape]   (shape = circle | square; writes results/hands/F3_reach_aware_drawing/posture_<shape>.json)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import core

OUT = f"{core.RES}/hands/F3_reach_aware_drawing"
Q_REQ, S_REQ, F_REQ, CM_REQ, SNAP = 0.15, 0.10, 0.50, 0.03, 0.15
WAIST = ("waist_yaw_joint", "waist_pitch_joint")
YAWS = np.round(np.arange(-0.6, 0.601, 0.2), 3); PITCHES = (0.0, 0.15, 0.3, 0.45)
TILTS = tuple(np.radians([0, 15, 30, 45])); PSIS = tuple(np.linspace(-np.pi, np.pi, 8, endpoint=False))   # the H4 reach-scan pen-axis set
LB, UB = np.array([-0.6, 0.0, 0.0, -np.pi]), np.array([0.6, 0.45, np.radians(45), np.pi])


Q_ZONE = 2*Q_REQ          # the null-space limit push acts inside 0.30 rad of a limit
K_NULL = 0.5               # push gain per solver step (rad of push per rad of intrusion)


def limit_push(q, lo, hi):
    """Joint-limit avoidance direction (rad): zero beyond Q_ZONE from both limits, rising linearly to 1 x intrusion at the limit."""
    return K_NULL*(np.clip(Q_ZONE - (q - lo), 0, None) - np.clip(Q_ZONE - (hi - q), 0, None))


def ik_step(m, dk, qa, da, lo, hi, hb, loc, p_star, R_star, null=True, dqmax=None):
    """One step of the drawing tracker law: DLS on the 6-d hand task (tip point -> p_star, hand -> R_star) plus, in the task
    null space, the joint-limit push. The planner iterates it to convergence; the runtime tracker applies it 3x per tick."""
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
    R = dk.xmat[hb].reshape(3, 3); p = dk.xpos[hb] + R @ loc
    e_p = p_star - p; Re = R_star @ R.T; e_r = 0.5*np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    mujoco.mj_jac(m, dk, jp, jr, p, hb); Jm = np.vstack([jp[:, da], 0.3*jr[:, da]]); e = np.concatenate([e_p, 0.3*e_r])
    A = Jm.T @ Jm + 1e-5*np.eye(len(da)); dq = np.linalg.solve(A, Jm.T @ e)
    if null:
        q = dk.qpos[qa]; Jp_ = np.linalg.solve(A, Jm.T); dq = dq + (np.eye(len(da)) - Jp_ @ Jm) @ limit_push(q, lo, hi)
    if dqmax is not None: dq = np.clip(dq, -dqmax, dqmax)
    dk.qpos[qa] = np.clip(dk.qpos[qa] + dq, lo, hi); return float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))


def ik_plan(m, dk, qa, da, lo, hi, hb, loc, p_star, R_star, warm=None, iters=300, null=True):
    if warm is not None: dk.qpos[qa] = warm
    for i in range(iters):
        ep, er = ik_step(m, dk, qa, da, lo, hi, hb, loc, p_star, R_star, null, dqmax=0.1)
        if ep < 2e-4 and er < 2e-3 and i > 20: break
    mujoco.mj_kinematics(m, dk); R = dk.xmat[hb].reshape(3, 3)
    return dk.qpos[qa].copy(), (float(np.linalg.norm(p_star - dk.xpos[hb] - R @ loc)), er)


def draw_orientations(H, plan, tilt, psi):
    """Hand orientations for a pen axis tilted 'tilt' toward azimuth psi, by the H4 roll rule (opposition axis in the pen's
    vertical plane, both signs); a vertical pen has a free roll (8 tried)."""
    aw = np.array([np.sin(tilt)*np.cos(psi), np.sin(tilt)*np.sin(psi), np.cos(tilt)])
    if tilt > 1e-6:
        zp = np.array([0, 0, 1.0]) - np.cos(tilt)*aw; zp /= np.linalg.norm(zp)
        return [H.R_hand(plan, sg*zp, aw, plan["sgn"]) for sg in (1.0, -1.0)]
    return [H.R_hand(plan, [np.cos(r), np.sin(r), 0], aw, plan["sgn"]) for r in np.linspace(-np.pi, np.pi, 8, endpoint=False)]


def path_samples(H, shape, step=0.01):
    """Every stroke of the drawing (line + shape) sampled at <= 1 cm of arc length, in drawing order."""
    pts, first = [], []
    for fn, L in H.strokes(shape):
        n = max(int(np.ceil(L/step)), 2); first += [True] + [False]*n; pts += [fn(s) for s in np.linspace(0, 1, n + 1)]
    return pts, first


def support_hull(m, d, S):
    """Foot-contact points (the sole spheres) at the stance -> convex polygon (counter-clockwise)."""
    P = np.array([d.geom_xpos[g][:2] for g in S["foot_geoms"] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE])
    c = P.mean(0); P = P[np.argsort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))]
    return P


def poly_margin(P, x):
    """Signed distance of x inside the convex polygon P (ccw)."""
    out = 1e9
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; t = b - a; n = np.array([t[1], -t[0]])/np.linalg.norm(t)   # outward for ccw
        out = min(out, -float((x - a) @ n))
    return out


class Evaluator:
    def __init__(self, H, S, plan, shape):
        self.H, self.S, self.plan, self.shape = H, S, plan, shape
        m = S["m"]; self.m = m; PP = H.PP; jid, bid = PP._ids(m); self.hb = bid("right_wrist_yaw_link")
        self.qa = np.array([int(m.jnt_qposadr[jid(n)]) for n in H.ARM]); self.da = np.array([int(m.jnt_dofadr[jid(n)]) for n in H.ARM])
        self.lo = np.array([m.jnt_range[jid(n)][0] for n in H.ARM]); self.hi = np.array([m.jnt_range[jid(n)][1] for n in H.ARM])
        self.rating = np.array([float(m.jnt_actfrcrange[jid(n)][1]) for n in H.ARM])
        self.wq = [int(m.jnt_qposadr[jid(n)]) for n in WAIST]
        d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; d.qvel[:] = 0
        for n, v in plan["q"].items(): d.qpos[int(m.jnt_qposadr[jid(n)])] = v
        mujoco.mj_forward(m, d); self.d0 = d; self.hull = support_hull(m, d, S)
        self.lo_ik = self.lo + 0.01; self.hi_ik = self.hi - 0.01; self.zt = H.TOP + H.PAPER_T + H.TIP_R
        self.pts, self.first = path_samples(H, shape); self.tl = H.tip_local(plan)
        self.mu_p = H.PAPER_CONTACT["friction"][0]; self.F = H.F_HI
        self.tb = bid("torso_link"); self.floss = np.array([float(m.dof_frictionloss[i]) for i in self.da])

    def body(self, x):
        dk = mujoco.MjData(self.m); dk.qpos[:] = self.d0.qpos
        for q_, v in zip(self.wq, x): dk.qpos[q_] = v
        return dk

    def point_metrics(self, dk, tang):
        m = self.m; mujoco.mj_forward(m, dk); R = dk.xmat[self.hb].reshape(3, 3); p = dk.xpos[self.hb] + R @ self.tl
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, dk, jp, jr, p, self.hb); Jp = jp[:, self.da]; Jr = jr[:, self.da]
        q = dk.qpos[self.qa]; mq = float(np.min(np.minimum(q - self.lo, self.hi - q)))
        Nr = np.eye(7) - np.linalg.pinv(Jr) @ Jr                             # joint motions that keep the hand orientation
        sig = float(np.linalg.svd(Jp @ Nr, compute_uv=False)[2])
        g = dk.qfrc_bias[self.da]; t3 = np.array([tang[0], tang[1], 0.0]); fm = 1e9
        for sgn in (1.0, -1.0):
            Ftip = np.array([0, 0, self.F]) + sgn*self.mu_p*self.F*t3        # force ON the tip from the paper
            tau = g - Jp.T @ Ftip                                            # servo torque holding gravity + the paper load
            fm = min(fm, float(np.min((self.rating - np.abs(tau))/self.rating)))
        # force-sensing margin: the tip normal force is estimated from arm joint torques (H4, no force sensor); with the arm
        # joints stuck, each joint's dry friction f_j (0.3 N m, stock) is an unknown torque, so the z-force estimate is
        # uncertain by eF = sum_j |(J_p^T)^+_{z j}| f_j. (reported, not scored)
        Pz = np.linalg.pinv(Jp.T)[2]; eF = float(np.abs(Pz) @ self.floss)
        return mq, sig, fm, eF

    def collides(self, dk):
        m = self.m; mujoco.mj_collision(m, dk); n = 0
        for c in dk.contact[:dk.ncon]:
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1])) or ""; b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2])) or ""
            arm = lambda b: any(k in b for k in ("right_shoulder", "right_elbow", "right_wrist", "right_hand"))
            if (arm(b1) or arm(b2)) and not (arm(b1) and arm(b2)) and "obj" not in (b1, b2) and b1 != "world" and b2 != "world" and c.dist < 0.0: n += 1
        return n

    def trace(self, x, q_start, R):
        """Continuation along the path from one start; returns per-path worst metrics or None (infeasible)."""
        H, m = self.H, self.m; dk = self.body(x); w = q_start; rows = []; prev = None; emax = 0.0
        for i, pxy in enumerate(self.pts):
            p_tip = np.array([pxy[0], pxy[1], self.zt])
            w, e = ik_plan(m, dk, self.qa, self.da, self.lo_ik, self.hi_ik, self.hb, self.tl, p_tip, R, w); emax = max(emax, e[0])
            if e[0] > 0.001: return None, dict(fail="ik", i=i, e_mm=round(1000*e[0], 2))
            if prev is not None and not self.first[i] and np.max(np.abs(w - prev)) > SNAP: return None, dict(fail="snap", i=i)
            prev = w.copy(); nb = self.pts[min(i + 1, len(self.pts) - 1)] - self.pts[i] if (self.first[i] or i == 0) else self.pts[i] - self.pts[i - 1]; tg = nb/max(np.linalg.norm(nb), 1e-9)
            dk.qpos[self.qa] = w; rows.append(self.point_metrics(dk, tg))
            if i % 8 == 0 and self.collides(dk): return None, dict(fail="collision", i=i)
        R_ = np.array(rows); mq, sig, fm, eF = float(R_[:, 0].min()), float(R_[:, 1].min()), float(R_[:, 2].min()), float(R_[:, 3].max())
        dk.qpos[self.qa] = w; clear = min(H.lowest_hand_z(m, dk, dk.qpos[self.qa], self.plan["q"]), 9) - (H.TOP + H.PAPER_T)
        # palm clearance at the path centre and the far point
        terms = np.stack([R_[:, 0]/Q_REQ, R_[:, 1]/S_REQ, R_[:, 2]/F_REQ], 1)
        return dict(mq=mq, sig=sig, fm=fm, eF=eF, emax_mm=1000*emax, worst_i=int(np.argmin(terms.min(1))), binding=["joint_margin", "manipulability", "torque_margin"][int(np.argmin(terms.min(0)))],
                    clear_mm=1000*clear, q_end=w.tolist()), None

    def com_margin(self, x):
        dk = self.body(x); mujoco.mj_forward(self.m, dk); return poly_margin(self.hull, dk.subtree_com[0][:2]), dk

    def evaluate(self, xfull, starts=8, seed=0):
        """xfull = (waist yaw, waist pitch, pen tilt, pen azimuth)."""
        H, m = self.H, self.m; xfull = np.asarray(xfull, float); x = xfull[:2]; cm, dk = self.com_margin(x)
        R_t = dk.xmat[self.tb].reshape(3, 3)
        out = dict(x=xfull.tolist(), com_margin_mm=round(1000*cm, 1), score=-9.0, ok=False)
        if cm < CM_REQ: out["fail"] = "balance"; return out
        p0 = np.array([self.pts[0][0], self.pts[0][1], self.zt]); rng = np.random.default_rng(seed)
        best = None; fails = []
        warms = [np.asarray(self.plan["q_draw_c"])] + [self.lo + 0.02 + rng.random(7)*(self.hi - self.lo - 0.04) for _ in range(starts - 1)]
        for ir, R in enumerate(draw_orientations(H, self.plan, xfull[2], xfull[3])):
          seen = []
          for w0 in warms:
            dd = self.body(x); q0, e = ik_plan(m, dd, self.qa, self.da, self.lo_ik, self.hi_ik, self.hb, self.tl, p0, R, w0)
            if e[0] > 0.001 or any(np.max(np.abs(q0 - s)) < 0.05 for s in seen): continue
            seen.append(q0); r, f = self.trace(x, q0, R)
            if r is None: fails.append(f); continue
            sc = min(r["mq"]/Q_REQ, r["sig"]/S_REQ, r["fm"]/F_REQ)
            if r["clear_mm"] < 8: fails.append(dict(fail="clearance", clear_mm=round(r["clear_mm"], 1))); continue
            if best is None or sc > best["score"]: best = dict(r, score=sc, q_start=q0.tolist(), R_draw=R.tolist(), roll_idx=ir)
        if best is None: out["fail"] = fails[:4]; return out
        out.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()}); out["ok"] = True
        out["torso_tilt"] = [float(np.arctan2(R_t[0, 2], R_t[2, 2])), float(-np.arctan2(R_t[1, 2], R_t[2, 2]))]
        return out


def _job(args):
    shape, x = args
    from engine import pen_drawing as H
    S = H.plant(0.001); E = Evaluator(H, S, H.load_plan(), shape); return E.evaluate(x)


def optimise(shape="circle", workers=4):
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    grid = [(shape, (y, p, t, a)) for y in YAWS for p in PITCHES for t in TILTS for a in (PSIS if t > 0 else [0.0])]
    with Pool(workers, maxtasksperchild=4) as pool: G = pool.map(_job, grid, chunksize=1)
    G.sort(key=lambda r: -r["score"]); best = G[0]
    print("grid best", {k: best.get(k) for k in ("x", "score", "mq", "sig", "fm", "eF", "binding", "com_margin_mm")}, f"{time.time() - t0:.0f} s", flush=True)
    # local pattern search around the grid best (halving steps)
    step = np.array([0.1, 0.075, 0.13, 0.39])
    with Pool(workers, maxtasksperchild=4) as pool:
        while step[0] > 0.012:
            x0 = np.array(best["x"]); cand = [x0 + s*np.eye(4)[k]*step for k in range(4) for s in (1, -1)]
            cand = [np.clip(c, LB, UB) for c in cand]
            R = pool.map(_job, [(shape, c.tolist()) for c in cand], chunksize=1); rb = max(R, key=lambda r: r["score"])
            if rb["score"] > best["score"] + 1e-4: best = rb
            else: step = step/2
            G += R
    from engine import pen_drawing as H; P = H.load_plan()
    base = _job((shape, [0.0, float(np.asarray(_settled_waist())[1]), float(P["tilt"]), float(P["psi"])]))
    res = dict(shape=shape, constants=dict(Q_REQ=Q_REQ, S_REQ=S_REQ, F_REQ=F_REQ, CM_REQ=CM_REQ, SNAP=SNAP), baseline_settled=base, best=best,
               grid=[{k: r.get(k) for k in ("x", "score", "mq", "sig", "fm", "eF", "binding", "com_margin_mm", "ok", "fail")} for r in G], wall_s=round(time.time() - t0))
    json.dump(res, open(f"{OUT}/posture_{shape}.json", "w"), indent=1, default=float)
    print("baseline", {k: base.get(k) for k in ("x", "score", "mq", "sig", "fm", "com_margin_mm", "fail")})
    print("best", {k: best.get(k) for k in ("x", "score", "mq", "sig", "fm", "eF", "binding", "com_margin_mm", "clear_mm", "torso_tilt")}, flush=True)
    return res


def _settled_waist():
    from engine import pen_drawing as H
    S = H.plant(0.001); m = S["m"]
    return [float(S["q_settled"][int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])]) for n in WAIST]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    if cmd == "plan": optimise(sys.argv[2] if len(sys.argv) > 2 else "circle", int(os.environ.get("RP_WORKERS", "4")))
    elif cmd == "eval":
        from engine import pen_drawing as H
        S = H.plant(0.001); E = Evaluator(H, S, H.load_plan(), sys.argv[2]); print(json.dumps(E.evaluate(json.loads(sys.argv[3])), default=float))
