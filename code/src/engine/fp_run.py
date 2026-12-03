"""Driver: one fingertip-pointing rollout on a FRESH plant. usage: fp_run.py <dt> <pert|nom> <tag> [json par overrides]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import fingertip_pointing as FP
dt = float(sys.argv[1]); pk = sys.argv[2]; tag = sys.argv[3]; par = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
pert = FP.PERTS.get(pk, {}); T = json.load(open(f"{FP.OUT}/targets.json")); t0 = time.time()
S = FP.make_plant(dt, pert); o = FP.rollout(S, T, par=par)
o["wall"] = time.time() - t0; o["pert_key"] = pk; o["pert"] = pert; o["ratings"] = S["ratings"]; o["contract"] = dict(FP.CONTACT, tag=FP.CONTRACT_TAG)
for c in o["touches"]: c.pop("diag", None)
def cv(x):
    if isinstance(x, (np.floating, np.integer)): return x.item()
    if isinstance(x, np.ndarray): return x.tolist()
    return str(x)
json.dump(o, open(f"{FP.OUT}/runs/{tag}_{pk}_dt{dt*1e3:g}ms.json", "w"), indent=1, default=cv)
print(tag, pk, dt, o["valid"], o["reasons"], "wall %.0f" % o["wall"], flush=True)
