"""Cinematic capture (2026-10-21) for H4 pen drawing: replay the verified nominal run (z = 0, seed 0, no search) on a fresh
plant at <dt> (recorded every H4_REC_EVERY steps when dt = 1 ms); compare ok / line+circle RMS / force band / slip with the
stored verify_physics/nominal_dt<dt>_s0.json row; save trace + draw log + model.  usage: H4_REC_EVERY=10 python cinematic_capture_h4.py 0.001"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from engine import pen_drawing as H
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
dt = float(sys.argv[1]); SEED = 0; R = f"{ROOT}/results/hands/H4_pen_drawing/verify_physics"
CAP = {}; _roll = H.rollout
def rollout(S, *a, **k): CAP["m"] = S["m"]; return _roll(S, *a, **k)
H.rollout = rollout
os.environ["H2_SEED"] = str(SEED)
out = f"{ROOT}/results/demo/cinematic/cache/h4_pen"; os.makedirs(os.path.dirname(out), exist_ok=True)
rec = dt == 0.001
r = H.run_one(np.zeros(H.NZ) if hasattr(H, "NZ") else None, dt, None, record=rec)
if rec:
    Q = np.asarray(r.pop("trace")); dl = r.pop("draw_log")
    ink = {str(k): np.array([[row[0]] + list(row[3]) + [row[2]] for row in v if row is not None and row[3] is not None]) for k, v in dl.items()}
    np.savez(out + ".npz", Q=Q, t=np.arange(len(Q))*H.REC_EVERY*dt, ink0=ink["0"], ink1=ink["1"]); mujoco.mj_saveModel(CAP["m"], out + ".mjb", None)
s = json.load(open(f"{R}/nominal_dt{dt:g}_s{SEED}.json"))
MAP = dict(ok="builder_ok", line_rms="builder_line_rms", circle_rms="builder_circle_rms", line_band="builder_line_band", circle_band="builder_circle_band", slip_mm="builder_slip_mm")
rp = dict(ok=r["ok"], line_rms=r["line"]["rms_mm"], circle_rms=r["circle"]["rms_mm"], line_band=r["line"]["force_band"], circle_band=r["circle"]["force_band"], slip_mm=r["slip_mm"])
st = {k: s[v] for k, v in MAP.items()}
match = st["ok"] == rp["ok"] and all(abs(st[k] - rp[k]) <= 0.002 for k in MAP if k != "ok")
res = dict(dt=dt, seed=SEED, z=0, stored=st, replay=rp, match=bool(match), line=r["line"], circle=r["circle"], grip_frac=r["grip_frac"])
json.dump(res, open(f"{out}_{dt:g}.json", "w"), indent=1, default=float); print(json.dumps(res, default=float))
