"""Cinematic capture (2026-10-21) for H5a held-out objects: replay one stored run (arm B = frozen construction, key, seed) on fresh
plants at 1 ms (recorded every H2_REC_EVERY steps) and 0.5 ms; compare ok / lift / slip with the stored run files.
usage: H2_REC_EVERY=5 python cinematic_capture_h5a.py <obj> [key] [seed]  ->  results/demo/cinematic/cache/h5a_<obj>_<key>_s<seed>.*"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
obj = sys.argv[1]; key = sys.argv[2] if len(sys.argv) > 2 else "nominal"; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
os.environ["GRIP_REFLEX"] = "1"; os.environ["H2_SEED"] = str(seed)
import numpy as np, mujoco
from engine import h5a_heldout as H, precision_pinch as PP
from engine import grip_reflex as GR; GR.LAW = "v1"
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CAP = {}; _roll = PP.rollout
def rollout(S, *a, **k): CAP["m"] = S["m"]; return _roll(S, *a, **k)
PP.rollout = rollout
out = f"{ROOT}/results/demo/cinematic/cache/h5a_{obj}_{key}_s{seed}"; os.makedirs(os.path.dirname(out), exist_ok=True)
rs = {}
for dt in (0.001, 0.0005):
    r = PP.run_one(obj, np.zeros(PP.NZ), dt, H.PERTS.get(key), record=(dt == 0.001)); rs[dt] = r
    if dt == 0.001:
        Q = np.asarray(r["trace"]); np.savez(out + ".npz", Q=Q, t=np.arange(len(Q))*PP.REC_EVERY*dt); mujoco.mj_saveModel(CAP["m"], out + ".mjb", None)
KEYS = ("ok", "lift", "slip", "contacts_lift", "contacts_close", "c_err_mm")
stored = {dt: json.load(open(f"{H.OUT}/runs/{obj}/B/{key}_dt{dt*1e3:g}ms_s{seed}.json")) for dt in (0.001, 0.0005)}
chk = {str(dt): dict(stored={k: stored[dt].get(k) for k in KEYS}, replay={k: rs[dt].get(k) for k in KEYS}) for dt in rs}
for v in chk.values(): v["match"] = bool(v["stored"]["ok"] == v["replay"]["ok"] and abs(v["stored"]["lift"] - v["replay"]["lift"]) <= 0.0005 and abs(v["stored"]["slip"] - v["replay"]["slip"]) <= 0.0005)
json.dump(dict(obj=obj, key=key, seed=seed, rec_dt=PP.REC_EVERY*0.001, check=chk), open(out + ".json", "w"), indent=1, default=float)
print(obj, key, seed, json.dumps(chk, default=float))
