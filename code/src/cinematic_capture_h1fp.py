"""Cinematic capture (2026-10-21) for H1 fingertip pointing: replay the VERIFIED nominal run (verify/r2, C3 par, R3 planner) on a
FRESH plant at one dt with recording (qpos every 10 ms), compare with the stored verifier row, save trace + model.
usage: python cinematic_capture_h1fp.py 0.001|0.0005  ->  results/demo/cinematic/cache/h1fp_dt<ms>.*"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from engine import fingertip_pointing as FP
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
dt = float(sys.argv[1]); ms = f"{dt*1e3:g}"
PAR = {"s_arm": 0.7, "g_adm": 10.0, "v_scale": 0.8, "k_int": 6.0, "qd_tr": 1.0, "f_det": 0.3}   # = verify/r2 vrun2.py PAR
stored = json.load(open(f"{FP.OUT}/verify/r2/nom_dt{ms}ms.json"))
assert stored["par"] == PAR, stored["par"]
out = f"{ROOT}/results/demo/cinematic/cache/h1fp_dt{ms}"; os.makedirs(os.path.dirname(out), exist_ok=True)
T = json.load(open(f"{FP.OUT}/targets.json")); t0 = time.time()
S = FP.make_plant(dt, {}); o = FP.rollout(S, T, par=PAR, record=True)
rec = o.pop("rec"); np.savez(out + ".npz", t=np.array([r[0] for r in rec]), Q=np.array([r[1] for r in rec]),
                             F=np.array([r[2] for r in rec]), ph=np.array([str(r[3]) for r in rec]))
mujoco.mj_saveModel(S["m"], out + ".mjb", None)
def summ(r): return dict(valid=r["valid"], n=len(r["touches"]), err_max_mm=1e3*max(c["err"] for c in r["touches"]),
                         err_mean_mm=1e3*float(np.mean([c["err"] for c in r["touches"]])), Fpk=max(c["F_f_max"] for c in r["touches"]),
                         T=r["T"], foot_mm=1e3*r["foot_travel"], stray=r["stray"]["n"])
a, b = summ(stored), summ(o)
match = a["valid"] == b["valid"] and a["n"] == b["n"] and abs(a["err_max_mm"] - b["err_max_mm"]) <= 0.01 and abs(a["Fpk"] - b["Fpk"]) <= 0.01 \
        and abs(a["T"] - b["T"]) <= 0.01 and a["stray"] == b["stray"]
per = [dict(i=c["i"], surf=c["surf"], err_mm=1e3*c["err"], Fpk=c["F_f_max"], t_contact=c["t_contact"], t_touch=c["t_touch"], tgt=c["tgt"]) for c in o["touches"]]
json.dump(dict(dt=dt, par=PAR, ratings=S["ratings"], contract=FP.CONTACT, LAG=FP.LAG, stored=a, replay=b, match=bool(match), touches=per,
               wall=time.time() - t0), open(out + ".json", "w"), indent=1, default=float)
print(ms, "match", match, json.dumps(dict(stored=a, replay=b), default=float), flush=True)
