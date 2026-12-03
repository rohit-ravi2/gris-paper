"""Cinematic capture (2026-10-26) of a research-loop grasp run under a named construction (pinch_v1 / pinch_v2): re-run one
seen_h5a condition on fresh plants at 1 ms (recorded) and 0.5 ms, and check ok / lift against the lab card that scored it.
usage: H2_REC_EVERY=5 python cinematic_capture_lab.py <construction> <obj> <cond>
   -> results/demo/cinematic/cache/lab_<construction>_<obj>_<cond>.*"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
cons, obj, cond = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ["GRIP_REFLEX"] = "0"; os.environ["GRIP_LAW"] = "v1"; os.environ["H2_SEED"] = "0"
for k in ("H2_SAGCORR", "H2_PRECLEAR", "H2_REACHSCAN"): os.environ[k] = "0"
os.environ.pop("H2_APPROACH", None)
import numpy as np, mujoco
from engine import h5a_heldout as H, precision_pinch as PP
PP.use_construction(cons); PP.PLAN_FILE = f"{H.OUT}/plans.json"
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CARD = {"pinch_v1": "lalima-h5a-baseline-03", "pinch_v2": "lalima-h5a-rated-bodyik-preshape-07"}[cons]
CAP = {}; _roll = PP.rollout
def rollout(S, *a, **k): CAP["m"] = S["m"]; return _roll(S, *a, **k)
PP.rollout = rollout
pert = {} if cond == "nom" else PP.PERTS[cond]
out = f"{ROOT}/results/demo/cinematic/cache/lab_{cons}_{obj}_{cond}"; os.makedirs(os.path.dirname(out), exist_ok=True)
rs = {}
for dt in (0.001, 0.0005):
    r = PP.run_one(obj, np.zeros(PP.NZ), dt, pert, seed=0, reflex=False, record=(dt == 0.001)); rs[dt] = r
    if dt == 0.001:
        Q = np.asarray(r["trace"]); np.savez(out + ".npz", Q=Q, t=np.arange(len(Q))*PP.REC_EVERY*dt); mujoco.mj_saveModel(CAP["m"], out + ".mjb", None)
lab = {r["dt"]: r for r in json.load(open(f"{ROOT}/results/lab/runs/{CARD}.json"))["rows"] if r["obj"] == obj and r["cond"] == cond}
chk = {str(dt): dict(lab=dict(ok=lab[dt]["ok"], lift=lab[dt]["lift"]), replay=dict(ok=bool(rs[dt]["ok"]), lift=rs[dt].get("lift")),
                     match=bool(lab[dt]["ok"] == bool(rs[dt]["ok"]) and abs(float(lab[dt]["lift"] or 0) - float(rs[dt].get("lift") or 0)) <= 0.0005))
       for dt in rs}
json.dump(dict(construction=cons, obj=obj, cond=cond, card=CARD, rec_dt=PP.REC_EVERY*0.001, check=chk,
               reasons={str(dt): rs[dt].get("reasons") for dt in rs}), open(out + ".json", "w"), indent=1, default=float)
print(cons, obj, cond, json.dumps(chk, default=float), flush=True)
