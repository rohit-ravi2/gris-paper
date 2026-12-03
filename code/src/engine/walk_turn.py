"""WALK-TO-POSE (v1.0.1 dev, 2026-11-20 Mac session): walk_to with a heading change, so the robot can face a table that is not straight
ahead (L-shaped counters, a second table, objects reached from the side). engine.walk_to stays as benched (translation only).

Same stepping recipe as engine.walk_to (weight transfer to the LIP step-start point, min-jerk swing tracked by the G1 whole-body
controller, landing detected by the law stepper, double-support settle between pairs, one closing correction); what is new:
  * a requested pose (dx, dy, dpsi): N = max(ceil(|D| / STEP), ceil(|dpsi| / TURN_STEP)) step pairs; after pair k the stance is the home
    stance rotated by k dpsi / N about its midpoint and moved by k D / N (D in the START frame);
  * every swing lands at its home offset rotated to the new heading, with the sole yawed to that heading (the WBC swing task tracks the
    landing quaternion instead of holding the lift-off one);
  * the pelvis orientation reference turns with the stance (ramped over each swing), so the trunk faces where the feet face;
  * the lateral weight-transfer direction is the CURRENT stance's lateral axis (not world y);
  * lead foot: on a turn, the foot on the turning side opens first (left for dpsi > 0); otherwise as walk_to (toward dy);
  * closing correction: one more pair if the measured residual is > 2 cm or > 4 deg.
Pass: |position error| <= 3 cm, |heading error| <= 5 deg, never tipped (up > 0.5), upright min > 0.75 (walk_to's gates, heading against
the requested turn instead of zero). Stated limits: as walk_to (G1 plant, settled start, hand-off keeps the pose not the dynamic state).
usage: python -m engine.walk_turn <dx> <dy> <dpsi_deg> [dt]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_R, "results/unified/cycle3"))
os.environ.setdefault("WBC_STEPPER", "margin")
import numpy as np, mujoco

from engine.walk_to import STEP, T_SW, SETTLE
TURN_STEP = float(os.environ.get("WALK_TURN_STEP", "10"))     # deg per step pair. Mac pilot 2026-11-20 (1 ms): 30 deg in 2 x 15 deg pairs left the left foot lifting and yawing after the last landing (midpoint 3.7 cm off); 3 x 10 deg: err 1.7 mm, heading 30.3 deg
HEAD_TOL = 5.0                                                   # deg: heading gate (walk_to's |dyaw| <= 5)


def _rot(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s], [s, c]])


def _yaw_quat(a):
    return np.array([np.cos(a/2), 0.0, 0.0, np.sin(a/2)])


def _qmul(a, b):
    q = np.zeros(4); mujoco.mju_mulQuat(q, np.asarray(a, float), np.asarray(b, float)); return q


def walk_pose(dx, dy, dpsi_deg, dt=1e-3, record=None):
    from wbc.run import make, CTRL_DT, _up
    from wbc.model import backemf_all
    from wbc.step import LawStepper
    from ubal.margin_v6 import MarginV6
    from l4ss_transfer import transfer_ref
    t0w = time.time(); D = np.array([dx, dy], float); psi = np.radians(float(dpsi_deg))
    S, facts, R, ctl = make("G1", dt, {}); m = S["m"]; d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; mujoco.mj_forward(m, d)
    stp = MarginV6(ctl, S, facts, {}, flags="fast,anchor,amomneg"); stp.max_steps = 10**6
    every = int(round(CTRL_DT/dt)); torso = facts["torso"]; Jc = np.zeros((3, m.nv)); pel = ctl.pelvis
    L_, R_ = (7, 13) if stp.home[7][1] > stp.home[13][1] else (13, 7)
    W = abs(stp.home[L_][1] - stp.home[R_][1])
    fc = lambda b: np.asarray(stp._foot_center(d, b), float)
    home = {b: fc(b)[:2].copy() for b in (L_, R_)}; mid0 = 0.5*(home[L_] + home[R_]); q_home = {b: d.xquat[b].copy() for b in (L_, R_)}
    q_home_m = {("L" if b == L_ else "R"): d.xmat[b].reshape(3, 3).copy() for b in (L_, R_)}
    def yaw():
        Rm = d.xmat[pel].reshape(3, 3); return float(np.arctan2(Rm[1, 0], Rm[0, 0]))
    yaw0 = yaw(); up0 = float(_up(d, torso)); mujoco.mj_forward(m, d); ctl.tick(d, 0.0); qp0 = ctl.quat_ref.copy()
    N = 0
    if np.linalg.norm(D) > 1e-4 or abs(psi) > 1e-4:
        N = max(1, int(np.ceil(np.linalg.norm(D)/STEP - 1e-9)), int(np.ceil(abs(np.degrees(psi))/TURN_STEP - 1e-9)))
        # every FOOT's travel per pair inside STEP, not only the midpoint's: turning while walking moves the outer foot further (Mac pilot
        # (0.2, 0, -30 deg) at 0.5 ms: outer foot 8.9 cm per pair, landed 1.8 cm short, timeout landing, tipped in the correction pair)
        def foot_travel(n_):
            return max(float(np.linalg.norm((D/n_ + _rot(psi/n_) @ (home[b] - mid0)) - (home[b] - mid0))) for b in (L_, R_))
        while foot_travel(N) > STEP + 1e-9 and N < 40: N += 1
    if abs(psi) > np.radians(1.0): lead = L_ if psi > 0 else R_
    else: lead = L_ if dy > 1e-4 else R_
    trail = R_ if lead == L_ else L_
    def pose_k(k, n_):         # stance midpoint, heading after pair k of n_
        return mid0 + k*D/n_, k*psi/n_
    plan = []                  # (swing body, sole-centre target xy, heading of the stance after this pair)
    for k in range(1, N + 1):
        c_k, a_k = pose_k(k, N)
        for b in (lead, trail): plan.append((b, c_k + _rot(a_k) @ (home[b] - mid0), a_k))
    def state():
        com = np.asarray(d.subtree_com[0], float); mujoco.mj_jacSubtreeCom(m, d, Jc, 0); v = Jc @ d.qvel
        z = max(com[2] - min(fc(L_)[2], fc(R_)[2]), 0.3); return com, v, float(np.sqrt(9.81/z))
    n_corr = 0; phase = "transfer" if plan else "done"; i = 0; t_phase = 0.0; t_end = 0.0; land_err = []; reason = None; up_min = 1.0; rec = []
    head = 0.0; head_from = 0.0; prog = D/max(N, 1); lands = []; hold = []
    for s in range(int((3.0 + (2.2 + SETTLE)*(len(plan) + 4))/dt)):
        t = s*dt
        if s % every == 0:
            mujoco.mj_forward(m, d); com, v, w = state(); xi = com[:2] + v[:2]/w; delta = W/(np.exp(w*T_SW) + 1.0)
            n = _rot(head) @ np.array([0.0, 1.0])            # the current stance's lateral axis
            if phase in ("transfer", "swing"):
                swing, target, a_tgt = plan[i]; stance = R_ if swing == L_ else L_; c = fc(stance)[:2]; s_st = 1.0 if stance == L_ else -1.0
            if phase == "transfer":
                ctl.com_ref[:2] = transfer_ref(ctl, com, v, w, np.vstack([stp._feet(d)[b] for b in ctl.feet]), c - s_st*delta*n)
                ready = s_st*float(np.dot(xi - c, n)) + delta >= 0 and s_st*float(np.dot(com[:2] - 0.5*(fc(L_)[:2] + fc(R_)[:2]), n)) >= 0
                if (ready and t - t_phase > 0.1) or t - t_phase > 1.5:
                    phase = "swing"; t_phase = t; head_from = head
                    ctr = fc(swing); off = d.xpos[swing] - ctr; da = a_tgt - head_from
                    # the body origin sits off the sole centre: rotate that offset with the foot so the SOLE lands on target
                    corr = (np.r_[_rot(da) @ off[:2], off[2]] - off)[:2]
                    stp._start_step(d, t, swing, np.asarray(target, float) + corr, T_SW, 0.05)
                    ctl.swing["quat"] = _qmul(_yaw_quat(a_tgt), q_home[swing])
            elif phase == "swing":
                if stp.step is not None: LawStepper.update(stp, d, t)
                ctl.com_ref[:2] = c + 0.5*prog
                fr = min(1.0, (t - t_phase)/T_SW); a_now = head_from + fr*(a_tgt - head_from)
                ctl.quat_ref = _qmul(_yaw_quat(a_now), qp0)
                if stp.step is None:
                    land_err.append(float(np.linalg.norm(fc(swing)[:2] - target))); i += 1; t_phase = t; head = a_tgt
                    Rf = d.xmat[swing].reshape(3, 3); lands.append(dict(t=round(t, 3), foot="L" if swing == L_ else "R", target=np.round(target, 4).tolist(), landed=np.round(fc(swing)[:2], 4).tolist(),
                                                                         foot_yaw_deg=round(float(np.degrees(np.arctan2(Rf[1, 0], Rf[0, 0]))), 1), head_tgt_deg=round(float(np.degrees(a_tgt)), 1),
                                                                         mid=np.round(0.5*(fc(L_)[:2] + fc(R_)[:2]) - mid0, 4).tolist(),
                                                                         why=(stp.events[-1].get("why") if stp.events else None), z=round(float(fc(swing)[2]), 4)))
                    ctl.quat_ref = _qmul(_yaw_quat(head), qp0)
                    phase = "transfer" if i < len(plan) else "done"; t_end = t
                    if phase == "transfer" and SETTLE > 0 and i % 2 == 0: phase = "settle"
                    if phase == "done" and n_corr < 2:      # closing correction on the measured residual (> 2 cm or > 4 deg)
                        mid = 0.5*(fc(L_)[:2] + fc(R_)[:2]); res_p = (mid0 + D) - mid; res_a = psi - (yaw() - yaw0)
                        if np.linalg.norm(res_p) > 0.02 or abs(np.degrees(res_a)) > 4.0:
                            n_corr += 1; a_c = (yaw() - yaw0) + res_a
                            ld = (L_ if res_a > 0 else R_) if abs(np.degrees(res_a)) > 4.0 else (L_ if res_p[1] > 0 else R_); tr = R_ if ld == L_ else L_
                            plan += [(b, mid + res_p + _rot(a_c) @ (home[b] - mid0), a_c) for b in (ld, tr)]; phase = "transfer"; prog = res_p; head = yaw() - yaw0
            elif phase == "settle":
                ctl.com_ref[:2] = 0.5*(fc(L_)[:2] + fc(R_)[:2])
                if t - t_phase > SETTLE: phase = "transfer"; t_phase = t
            elif phase == "done":
                ctl.com_ref[:2] = 0.5*(fc(L_)[:2] + fc(R_)[:2])
                if os.environ.get("WALK_TURN_TRACE") and int(round((t - t_end)/CTRL_DT)) % 50 == 0:
                    yw = lambda b_: round(float(np.degrees(np.arctan2(d.xmat[b_][3], d.xmat[b_][0]))), 1)
                    hold.append(dict(t=round(t - t_end, 2), L=np.round(fc(L_)[:2], 4).tolist(), R=np.round(fc(R_)[:2], 4).tolist(), com=np.round(com[:2], 4).tolist(), yawL=yw(L_), yawR=yw(R_), zL=round(float(fc(L_)[2]), 4),
                                     stance=sorted(int(b_) for b_ in ctl.stance), swing=None if ctl.swing is None else int(ctl.swing["body"])))
                if t - t_end > 1.0: break
            ctl.tick(d, t)
        backemf_all(m, d, R); d.xfrc_applied[:] = 0; mujoco.mj_step(m, d)
        if record is not None and s % int(round(1/(30*dt))) == 0: rec.append(d.qpos.copy())
        u_ = float(_up(d, torso)); up_min = min(up_min, u_)
        if u_ < 0.5: reason = "TIPPED"; break
    if phase != "done" and reason is None: reason = "TIMEOUT"
    mid = 0.5*(fc(L_)[:2] + fc(R_)[:2]); disp = mid - mid0; dyaw = float(np.degrees(yaw() - yaw0))
    err = disp - D; herr = dyaw - float(dpsi_deg)
    ok = reason is None and float(np.linalg.norm(err)) <= 0.03 and abs(herr) <= HEAD_TOL and up_min > 0.75
    out = dict(ok=bool(ok), reason=reason, request=[float(dx), float(dy), float(dpsi_deg)], steps_planned=len(plan), steps_done=i, measured=disp.round(4).tolist(),
               err_mm=round(1000*float(np.linalg.norm(err)), 1), dyaw_deg=round(dyaw, 2), head_err_deg=round(herr, 2), upright_min=round(up_min, 3), up0=round(up0, 3),
               land_err_cm=[round(100*e, 1) for e in land_err], corrections=n_corr, dt=dt, wall=round(time.time() - t0w, 1), lands=lands, hold=hold,
               foot_yaw0_deg={k_: round(float(np.degrees(np.arctan2(*(lambda R: (R[1, 0], R[0, 0]))(q_home_m[k_])))), 1) for k_ in q_home_m})
    if record is not None: np.savez_compressed(record, qpos=np.array(rec), fps=30)
    return out


if __name__ == "__main__":
    dx, dy, dp = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); dt = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3
    r = walk_pose(dx, dy, dp, dt); print("WALKPOSE", json.dumps(r), flush=True)
