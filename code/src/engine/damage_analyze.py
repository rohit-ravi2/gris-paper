"""Gait asymmetry / compensation metrics from a recorded walk trace (damage_walk replay or gait record).
usage: python engine/damage_analyze.py <trace.npz> [t_from]   -> JSON on stdout
Periodic window: from the 5th touchdown (after N_TRANS = 2 cycles) unless t_from is given."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco, branch_i as BI
from engine import sprint as SP


def rpy(q):
    w, x, y, z = q
    return np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y)), np.arcsin(np.clip(2*(w*y - z*x), -1, 1))


def analyze(path, t_from=None):
    Z = np.load(path); t = Z["t"]; qp = Z["qpos"]; feet = Z["feet"].reshape(-1, 2, 3); load = Z["load"]; tq = Z["tq"]; td = Z["td_all"]
    m = mujoco.MjModel.from_xml_path(BI.ROBOTS["G1"]["mjcf"]); types = SP.driven("G1")
    qa = lambda n: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
    if t_from is None: t_from = float(td[4]) if len(td) > 5 else float(t[0])
    w = t >= t_from
    if w.sum() < 10: w = np.ones_like(t, bool)
    # which trace foot is LEFT: larger y in the pelvis heading frame
    yaw = np.array([np.arctan2(2*(q[0]*q[3] + q[1]*q[2]), 1 - 2*(q[2]**2 + q[3]**2)) for q in qp[:, 3:7]])
    rel = feet - qp[:, None, :3]; ly = [np.mean(-np.sin(yaw)*rel[:, i, 0] + np.cos(yaw)*rel[:, i, 1]) for i in (0, 1)]
    iL = int(np.argmax(ly)); iR = 1 - iL
    # touchdowns: which foot, step length (landing foot ahead of the other, heading frame), step time
    steps = {"L": [], "R": []}; stimes = {"L": [], "R": []}
    for k, tt in enumerate(td):
        if tt < t_from or k == 0: continue
        j = int(np.searchsorted(t, tt + 0.02)); j = min(j, len(t) - 1); j0 = max(int(np.searchsorted(t, tt - 0.03)) - 1, 0)
        i_land = int(np.argmin(load[j0])); s_ = "L" if i_land == iL else "R"          # the foot that was unloaded just before the touchdown; s_ = "L" if i_land == iL else "R"
        d = feet[j, i_land] - feet[j, 1 - i_land]; steps[s_].append(float(np.cos(yaw[j])*d[0] + np.sin(yaw[j])*d[1])); stimes[s_].append(float(tt - td[k - 1]))
    roll_pitch = np.array([rpy(q) for q in qp[:, 3:7]])
    stance = {s_: float(np.mean(load[w, i] > 0.05)) for s_, i in (("L", iL), ("R", iR))}
    out = dict(window_t=[round(float(t_from), 3), round(float(t[-1]), 3)], step_len={k: (round(float(np.mean(v)), 4) if v else None) for k, v in steps.items()},
               step_time={k: (round(float(np.mean(v)), 4) if v else None) for k, v in stimes.items()}, n_steps={k: len(v) for k, v in steps.items()}, stance_frac=stance,
               pelvis_roll_mean=round(float(np.mean(roll_pitch[w, 0])), 4), pelvis_roll_ptp=round(float(np.ptp(roll_pitch[w, 0])), 4),
               pelvis_pitch_mean=round(float(np.mean(roll_pitch[w, 1])), 4), pelvis_pitch_ptp=round(float(np.ptp(roll_pitch[w, 1])), 4),
               load_peak={"L": round(float(load[w, iL].max()), 3), "R": round(float(load[w, iR].max()), 3)})
    trav = {}
    for s_, i in (("L", iL), ("R", iR)):
        on = (load[:, i] > 0.2) & w; best = 0.0; k = 0
        while k < len(t):
            if on[k]:
                k0 = k
                while k < len(t) and on[k]: k += 1
                best = max(best, float(np.max(np.linalg.norm(feet[k0:k, i, :2] - feet[k0, i, :2], axis=1))))
            k += 1
        trav[s_] = round(best, 4)
    out["stance_ankle_travel_max"] = trav          # ankle-body xy travel while the foot carries > 20 % BW (includes rolling; indicative, not the CoP slip gate)
    J = {}
    for base in ("hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll", "shoulder_pitch", "shoulder_roll"):
        for s_, side in (("L", "left"), ("R", "right")):
            n = f"{side}_{base}_joint"; x = qp[w, qa(n)]
            J[f"{base}_{s_}"] = dict(min=round(float(x.min()), 3), max=round(float(x.max()), 3), mean=round(float(x.mean()), 3))
            if n in types: J[f"{base}_{s_}"]["tau_peak"] = round(float(np.abs(tq[w, types.index(n)]).max()), 2); J[f"{base}_{s_}"]["tau_rms"] = round(float(np.sqrt(np.mean(tq[w, types.index(n)]**2))), 2)
    for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
        if n in types: x = qp[w, qa(n)]; J[n] = dict(mean=round(float(x.mean()), 3), ptp=round(float(np.ptp(x)), 3))
    out["joints"] = J
    sl = out["step_len"]
    if sl["L"] and sl["R"]: out["step_len_asym"] = round((sl["L"] - sl["R"])/(0.5*(sl["L"] + sl["R"])), 4)
    st_ = out["step_time"]
    if st_["L"] and st_["R"]: out["step_time_asym"] = round((st_["L"] - st_["R"])/(0.5*(st_["L"] + st_["R"])), 4)
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else None), indent=1))
