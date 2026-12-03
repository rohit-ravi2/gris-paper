"""Cinematic capture (2026-10-21) for H2 precision pinch: replay the stored nominal result of one object on fresh plants at 1 ms
(recorded every H2_REC_EVERY steps) and 0.5 ms, compare lift / slip / gate with the stored verification rows, save trace + model.
usage: H2_SEED=0 H2_REC_EVERY=5 python cinematic_capture_h2.py cube3  ->  results/demo/cinematic/cache/h2_<obj>.*"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
import engine.precision_pinch as PP
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
obj = sys.argv[1]; R = f"{ROOT}/results/hands/H2_precision_pinch"
ZF = {"cube2": "cube2/validation_noslip_nativemulti_objoff.json", "cube3": "cube3/validation_noslip_nativemulti_objoff.json", "pen": "pen/search_s5_best.json"}
z = json.load(open(f"{R}/{ZF[obj]}"))["z"]
CAP = {}; _roll = PP.rollout
def rollout(S, *a, **k): CAP["m"] = S["m"]; return _roll(S, *a, **k)
PP.rollout = rollout
out = f"{ROOT}/results/demo/cinematic/cache/h2_{obj}"; os.makedirs(os.path.dirname(out), exist_ok=True)
rs = {}
for dt in (0.001, 0.0005):
    r = PP.run_one(obj, z, dt, None, record=(dt == 0.001)); rs[dt] = r
    if dt == 0.001:
        rec = PP.REC_EVERY*dt; Q = np.asarray(r["trace"]); np.savez(out + ".npz", Q=Q, t=np.arange(len(Q))*rec); mujoco.mj_saveModel(CAP["m"], out + ".mjb", None)
KEYS = ("ok", "lift", "slip", "contacts_lift", "grip_frac")
stored = {dt: json.load(open(f"{R}/verify/{obj}_nominal_dt{dt}.json"))["builder_gate"] for dt in (0.001, 0.0005)}
chk = {str(dt): dict(stored={k: stored[dt].get(k) for k in KEYS}, replay={k: rs[dt].get(k) for k in KEYS}) for dt in rs}
for v in chk.values(): v["match"] = bool(v["stored"]["ok"] == v["replay"]["ok"] and abs(v["stored"]["lift"] - v["replay"]["lift"]) <= 0.0005 and abs(v["stored"]["slip"] - v["replay"]["slip"]) <= 0.0005)
json.dump(dict(obj=obj, z=z, seed=os.environ.get("H2_SEED"), rec_dt=PP.REC_EVERY*0.001, check=chk), open(out + ".json", "w"), indent=1, default=float)
print(obj, json.dumps(chk, default=float))
