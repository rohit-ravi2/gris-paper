"""Cinematic capture (2026-10-21) for H3 peg-in-hole: replay the verified nominal run (z = 0, start seed 3, no search) on fresh
plants at 1 ms (recorded every H2_REC_EVERY steps) and 0.5 ms; compare ok / depth / offset / slip with the stored
verify/<clr>_nominal_*ms_s3.json rows; save trace + model.  usage: H2_REC_EVERY=5 python cinematic_capture_h3.py c05"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from engine import peg_in_hole as PH, precision_pinch as PP
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
clr = sys.argv[1]; SEED = 3; R = f"{ROOT}/results/hands/H3_peg_in_hole"
CAP = {}; _roll = PH.rollout
def rollout(S, *a, **k): CAP["m"] = S["m"]; return _roll(S, *a, **k)
PH.rollout = rollout
out = f"{ROOT}/results/demo/cinematic/cache/h3_{clr}"; os.makedirs(os.path.dirname(out), exist_ok=True)
rs = {}
for dt in (0.001, 0.0005):
    r = PH.run_one(clr, np.zeros(PH.NZ), dt, None, seed=SEED, record=(dt == 0.001)); rs[dt] = r
    if dt == 0.001:
        Q = np.asarray(r.pop("trace")); np.savez(out + ".npz", Q=Q, t=np.arange(len(Q))*PP.REC_EVERY*dt); mujoco.mj_saveModel(CAP["m"], out + ".mjb", None)
MAP = dict(ok="builder_ok", depth_end_mm="builder_depth_end_mm", off_end_mm="builder_off_end_mm", slip_in_hand_ins_mm="builder_slip_ins_mm", depth_at_release_mm="depth_at_release_mm")
chk = {}
for dt, r in rs.items():
    s = json.load(open(f"{R}/verify/{clr}_nominal_{dt*1000:g}ms_s{SEED}.json"))
    st = {k: s[v] for k, v in MAP.items()}; rp = {k: r[k] for k in MAP}
    match = st["ok"] == rp["ok"] and all(abs(st[k] - rp[k]) <= 0.01 for k in MAP if k != "ok")
    chk[str(dt)] = dict(stored=st, replay=rp, match=bool(match), F_ins_true_max_N=r["F_ins_true_max_N"], F_lat_true_max_N=r["F_lat_true_max_N"], t_insert_s=r["t_insert_s"], grip_frac=r["grip_frac"])
json.dump(dict(clr=clr, z=0, seed=SEED, rec_dt=PP.REC_EVERY*0.001, check=chk), open(out + ".json", "w"), indent=1, default=float)
print(clr, json.dumps(chk, default=float))
