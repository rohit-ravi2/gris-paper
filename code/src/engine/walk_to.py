"""WALK-TO (2026-11-15 night, B6): replace the labelled re-stand with real stepping. A footstep sequence is planned from the requested
stance displacement D = (dx, dy) (robot frame, metres): N = ceil(|D| / STEP) step pairs, the foot on the leading side first, each foot
landing at its home foothold + k D / N. Executed with the 'hold' stepping recipe that walks 8/8 at both dt (l4ss_gait_pc: weight
transfer to the LIP step-start point, swing with the COM held over the stance centre plus half the progression, landing detected by
the law stepper) on the G1 whole-body controller. Returns the MEASURED stance displacement (feet midpoint, heading) and the gates.
The manipulation step then uses the measured displacement (the table and objects shift by it), so stepping error propagates.
Stated limit: the stepping runs on the G1 balance plant; the manipulation step starts settled on the G1H plant at the measured stance
(the hand-off keeps the pose error, not the dynamic state).
usage: python -m engine.walk_to <dx> <dy> [dt]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_R, "results/unified/cycle3"))
os.environ.setdefault("WBC_STEPPER", "margin")
import numpy as np, mujoco

STEP = float(os.environ.get("WALK_STEP", "0.07"))     # 0.10 per step tipped at dy +-0.20 (both dt); 0.0875 and 0.067 walk; T_SW = float(os.environ.get("WALK_T", "0.35"))
T_SW = float(os.environ.get("WALK_T", "0.35"))
SETTLE = float(os.environ.get("WALK_SETTLE", "0.5"))   # s of double support (COM to the feet midpoint) between step pairs; 0 = off. Default 0.5 since 2026-11-17: fresh seed 31 paired 24/24 vs 17/24 (7 gained, 0 lost).
# Diag 2026-11-17: on dev seeds every multi-pair tip happens on step 4 (the trailing foot of pair 2) at step sizes 5/7/9 cm alike.


def walk_to(dx, dy, dt=1e-3, record=None):
    from wbc.run import make, CTRL_DT, _up
    from wbc.model import backemf_all
    from wbc.step import LawStepper
    from ubal.margin_v6 import MarginV6
    from l4ss_transfer import transfer_ref
    t0w = time.time(); D = np.array([dx, dy], float)
    S, facts, R, ctl = make("G1", dt, {}); m = S["m"]; d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; mujoco.mj_forward(m, d)
    stp = MarginV6(ctl, S, facts, {}, flags="fast,anchor,amomneg"); stp.max_steps = 10**6
    every = int(round(CTRL_DT/dt)); torso = facts["torso"]; Jc = np.zeros((3, m.nv)); pel = ctl.pelvis
    L_, R_ = (7, 13) if stp.home[7][1] > stp.home[13][1] else (13, 7)
    W = abs(stp.home[L_][1] - stp.home[R_][1]); n = np.array([0.0, 1.0])
    fc = lambda b: np.asarray(stp._foot_center(d, b), float)
    home = {b: fc(b)[:2].copy() for b in (L_, R_)}; mid0 = 0.5*(home[L_] + home[R_])
    def yaw():
        Rm = d.xmat[pel].reshape(3, 3); return float(np.arctan2(Rm[1, 0], Rm[0, 0]))
    yaw0 = yaw(); up0 = float(_up(d, torso))
    N = max(1, int(np.ceil(np.linalg.norm(D)/STEP - 1e-9))) if np.linalg.norm(D) > 1e-4 else 0
    lead = L_ if dy > 1e-4 else R_; trail = R_ if lead == L_ else L_
    plan = []
    for k in range(1, N + 1): plan += [(lead, home[lead] + k*D/N), (trail, home[trail] + k*D/N)]
    prog = D/max(N, 1)
    def state():
        com = np.asarray(d.subtree_com[0], float); mujoco.mj_jacSubtreeCom(m, d, Jc, 0); v = Jc @ d.qvel
        z = max(com[2] - min(fc(L_)[2], fc(R_)[2]), 0.3); return com, v, float(np.sqrt(9.81/z))
    mujoco.mj_forward(m, d); ctl.tick(d, 0.0)
    n_corr = 0; phase = "transfer" if plan else "done"; i = 0; t_phase = 0.0; t_end = 0.0; land_err = []; reason = None; up_min = 1.0; rec = []
    for s in range(int((3.0 + (2.2 + SETTLE)*len(plan))/dt)):
        t = s*dt
        if s % every == 0:
            mujoco.mj_forward(m, d); com, v, w = state(); xi = com[:2] + v[:2]/w; delta = W/(np.exp(w*T_SW) + 1.0)
            if phase in ("transfer", "swing"):
                swing, target = plan[i]; stance = R_ if swing == L_ else L_; c = fc(stance)[:2]; s_st = 1.0 if stance == L_ else -1.0
            if phase == "transfer":
                ctl.com_ref[:2] = transfer_ref(ctl, com, v, w, np.vstack([stp._feet(d)[b] for b in ctl.feet]), c - s_st*delta*n)
                ready = s_st*float(np.dot(xi - c, n)) + delta >= 0 and s_st*float(np.dot(com[:2] - 0.5*(fc(L_)[:2] + fc(R_)[:2]), n)) >= 0
                if (ready and t - t_phase > 0.1) or t - t_phase > 1.5:
                    phase = "swing"; t_phase = t; stp._start_step(d, t, swing, np.asarray(target, float), T_SW, 0.05)
            elif phase == "swing":
                if stp.step is not None: LawStepper.update(stp, d, t)
                ctl.com_ref[:2] = c + 0.5*prog
                if stp.step is None:
                    land_err.append(float(np.linalg.norm(fc(swing)[:2] - target))); i += 1; t_phase = t
                    phase = "transfer" if i < len(plan) else "done"; t_end = t
                    if phase == "transfer" and SETTLE > 0 and i % 2 == 0: phase = "settle"
                    if phase == "done" and n_corr < 2:      # closing correction: one more step pair for the measured residual (> 2 cm)
                        res_ = D - (0.5*(fc(L_)[:2] + fc(R_)[:2]) - mid0)
                        if np.linalg.norm(res_) > 0.02:
                            n_corr += 1; ld = L_ if res_[1] > 0 else R_; tr = R_ if ld == L_ else L_
                            plan += [(ld, fc(ld)[:2] + res_), (tr, fc(tr)[:2] + res_)]; phase = "transfer"; prog = res_
            elif phase == "settle":
                ctl.com_ref[:2] = 0.5*(fc(L_)[:2] + fc(R_)[:2])
                if t - t_phase > SETTLE: phase = "transfer"; t_phase = t
            elif phase == "done":
                ctl.com_ref[:2] = 0.5*(fc(L_)[:2] + fc(R_)[:2])
                if t - t_end > 1.0: break
            ctl.tick(d, t)
        backemf_all(m, d, R); d.xfrc_applied[:] = 0; mujoco.mj_step(m, d)
        if record is not None and s % int(round(1/(30*dt))) == 0: rec.append(d.qpos.copy())
        u_ = float(_up(d, torso)); up_min = min(up_min, u_)
        if u_ < 0.5: reason = "TIPPED"; break
    if phase != "done" and reason is None: reason = "TIMEOUT"
    mid = 0.5*(fc(L_)[:2] + fc(R_)[:2]); disp = mid - mid0; dyaw = float(np.degrees(yaw() - yaw0))
    err = disp - D
    ok = reason is None and float(np.linalg.norm(err)) <= 0.03 and abs(dyaw) <= 5.0 and up_min > 0.75        # the torso leans to up 0.82-0.84 while stepping (from 0.997 standing); reported
    out = dict(ok=bool(ok), reason=reason, request=D.tolist(), steps_planned=len(plan), steps_done=i, measured=disp.round(4).tolist(), err_mm=round(1000*float(np.linalg.norm(err)), 1),
               dyaw_deg=round(dyaw, 2), upright_min=round(up_min, 3), up0=round(up0, 3), land_err_cm=[round(100*e, 1) for e in land_err], corrections=n_corr, dt=dt, wall=round(time.time() - t0w, 1))
    if record is not None: np.savez_compressed(record, qpos=np.array(rec), fps=30)
    return out


if __name__ == "__main__":
    dx, dy = float(sys.argv[1]), float(sys.argv[2]); dt = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
    r = walk_to(dx, dy, dt); print("WALKTO", json.dumps(r), flush=True)
