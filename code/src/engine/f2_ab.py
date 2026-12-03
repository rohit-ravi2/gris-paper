"""F2 creep-aware slip A/B/C driver. Arms (same z, same seed, fresh plant per job, both dt; a key passes only if it passes at both dt):
  A = body-derived construction, reflex in monitor mode with the v2 detector's diagnostics (physics identical to H-B arm A)
  B = H-B grip reflex (v1 law) active
  C = F2 creep-aware law (v2) active
Sampled perturbation keys R00..R63 (independent draws, seed 2026) from the envelope of the registered P1-P4/V1-V3 sets:
dx, dy ~ U(-12, 12) mm, yaw ~ U(-0.25, 0.25) rad, mass x U(0.85, 1.30), mu x U(0.80, 0.90). Independence is at the KEY level
(one start seed per key), as VERIFY_REFLEX.md asked. Writes results/hands/F2_creep_aware_slip/runs/<task>/<arm>/<key>_dt<ms>_s<seed>.json.
usage: f2_ab.py <workers> <tasks> <arms> <keys: default | R:<n> | k1,k2> <seeds>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import core
os.environ.setdefault("GR_OUT", f"{core.RES}/hands/F2_creep_aware_slip/runs"); os.environ["F2_A_DIAG"] = "v2"
from engine import grip_reflex_ab as GA, precision_pinch as PP


def sampled(n=64, seed=2026):
    rng = np.random.default_rng(seed); out = {}
    for i in range(n):
        out[f"R{i:02d}"] = dict(dx=round(float(rng.uniform(-0.012, 0.012)), 4), dy=round(float(rng.uniform(-0.012, 0.012)), 4),
                                yaw=round(float(rng.uniform(-0.25, 0.25)), 3), mass=round(float(rng.uniform(0.85, 1.30)), 3), mu=round(float(rng.uniform(0.80, 0.90)), 3))
    return out


RKEYS = sampled(); PP.PERTS.update(RKEYS)

if __name__ == "__main__":
    nw = int(sys.argv[1]); tasks = sys.argv[2].split(","); arms = sys.argv[3].split(","); seeds = [int(s) for s in sys.argv[5].split(",")]
    json.dump(RKEYS, open(f"{core.RES}/hands/F2_creep_aware_slip/sampled_keys.json", "w"), indent=1)
    jobs = []
    for sd in seeds:
        for task in tasks:
            ka = sys.argv[4]
            keys = GA.DEFAULT_KEYS[task] if ka == "default" else [f"R{i:02d}" for i in range(int(ka[2:]))] if ka.startswith("R:") else ka.split(",")
            for k in keys:
                for dt in (0.001, 0.0005):
                    for arm in arms: jobs.append((task, arm, k, dt, sd))
    from multiprocessing import Pool
    with Pool(nw, maxtasksperchild=1) as p:
        for o in p.imap_unordered(GA.run, jobs):
            rx = o.get("reflex") or {}
            print(json.dumps(dict(job=o["job"], ok=o.get("ok"), skipped=o.get("skipped", False), reasons=o.get("reasons"), wall=o.get("wall"), rss=o.get("rss"),
                                  G_mean=rx.get("G_mean"), mu_min=rx.get("mu_est_min"), slip_ev=rx.get("slip_events"), v2=rx.get("v2"))), flush=True)
