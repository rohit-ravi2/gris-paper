"""Summaries for H1 fingertip pointing: per-surface error/force/time, robustness table, technique (trunk vs arm vs wrist vs finger).
usage: fp_analyze.py <tag> -> prints markdown, writes runs/<tag>_summary.json"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import fingertip_pointing as FP
tag = sys.argv[1]; R = f"{FP.OUT}/runs"; out = {}
rows = []
for f in sorted(glob.glob(f"{R}/{tag}_*_dt*ms.json")):
    o = json.load(open(f)); t = o["touches"]; key = f"{o['pert_key']} {o['dt']*1e3:g} ms"
    s = dict(valid=o["valid"], reasons=o["reasons"], n=len(t), foot_mm=o["foot_travel"]*1e3, tilt=o["tilt_max"], T=o["T"])
    for surf in ("table", "panel"):
        c = [x for x in t if x["surf"] == surf and x.get("ok")]
        if c: s[surf] = dict(err_mean=np.mean([x["err"] for x in c])*1e3, err_max=max(x["err"] for x in c)*1e3, errdw_max=max(x["err_max"] for x in c)*1e3,
                             F_dwell_mean=np.mean([x["F_dwell_mean"] for x in c]), F_pk=max(x["F_f_max"] for x in c), F_raw_pk=max(x["F_raw_max"] for x in c),
                             t_mean=np.mean([x["t_touch"] for x in c]), pen_max=max(x["pen"] for x in c)*1e3)
    out[key] = s
    print(f"| {key} | {'PASS' if o['valid'] else 'FAIL'} | {len(t)}/16 | " + " | ".join(
        f"{s[x]['err_mean']:.2f} / {s[x]['err_max']:.2f} | {s[x]['F_dwell_mean']:.2f} / {s[x]['F_pk']:.2f} | {s[x]['t_mean']:.1f}" if x in s else "- | - | -" for x in ("table", "panel"))
          + f" | {s['foot_mm']:.1f} | {s['tilt']:.3f} | {'; '.join(o['reasons'])[:90]} |")
# technique on the nominal 1 ms run: tip displacement from the start pose attributed to joint groups by the Jacobian path integral
f = f"{R}/{tag}_nom_dt1ms.json"; o = json.load(open(f))
if o["touches"] and "q_touch" in o["touches"][0]:
    S = FP.make_plant(0.001); m = S["m"]; d = mujoco.MjData(m); q0 = np.array(S["q_settled"]); tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, FP.TIP_BODY)
    grp = {}
    for j in range(1, m.njnt):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j); da = m.jnt_dofadr[j]
        g = "trunk(waist)" if "waist" in n else "shoulder+elbow" if n.startswith("right_shoulder") or n == "right_elbow_joint" else "wrist" if n.startswith("right_wrist") else "index finger" if "right_hand_index" in n else "legs+base" if any(k in n for k in ("hip", "knee", "ankle")) else None
        if g: grp.setdefault(g, []).append(da)
    grp["legs+base"] += list(range(6)); tech = []
    for c in o["touches"]:
        q1 = np.concatenate([c["base"], c["q_touch"]]); contrib = {g: np.zeros(3) for g in grp}; N = 40
        for k in range(N):
            w = (k + 0.5)/N; q = q0.copy(); q[7:] = q0[7:] + w*(q1[7:] - q0[7:]); q[:3] = q0[:3] + w*(q1[:3] - q0[:3]); q[3:7] = q1[3:7] if w > 0.5 else q0[3:7]
            d.qpos[:] = q; mujoco.mj_forward(m, d); jp = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, None, tb)
            dv = np.zeros(m.nv); mujoco.mj_differentiatePos(m, dv, 1.0, q0, q1)
            for g, ds in grp.items(): contrib[g] += jp[:, ds] @ dv[ds]/N
        tot = sum(np.linalg.norm(v) for v in contrib.values())
        tech.append({g: float(np.linalg.norm(v)/tot) for g, v in contrib.items()} | dict(surf=c["surf"], waist_yaw=float(q1[7 + [i for i in range(m.njnt) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) == "waist_yaw_joint"][0] - 1])))
    out["technique"] = tech
    for surf in ("table", "panel"):
        T = [x for x in tech if x["surf"] == surf]
        print(f"technique {surf}: " + ", ".join(f"{g} {100*np.mean([x[g] for x in T]):.0f}%" for g in grp) + f"; |waist yaw| max {max(abs(x['waist_yaw']) for x in T):.2f} rad")
json.dump(out, open(f"{R}/{tag}_summary.json", "w"), indent=1, default=float)
