"""Physics verifier for the H2 repair (2026-10-21). Reuses the audited stepper (verify_h2_physics) through h2_repair.run.
Fresh plants, dt 1 ms and 0.5 ms, 3 NEW perturbations W1-W3 (distinct from P1-P4, V1-V3, T1-T2) x 3 NEW seeds (10-12) of the
1 nm start offset, for pen (s5), disc_edge (z0), cube2, cube3. Plus reproducibility re-runs of builder seeds (R jobs).
Usage: python engine/verify_h2_repair.py <workers>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import h2_repair as H, verify_h2_physics as V, precision_pinch as PP
W = {"W1": dict(dx=0.011, dy=0.004, yaw=0.12, mass=0.95, mu=0.83),
     "W2": dict(dx=-0.005, dy=0.011, yaw=-0.20, mass=1.25, mu=0.86),
     "W3": dict(dx=-0.011, dy=-0.010, yaw=0.08, mass=1.05, mu=0.81)}
V.VPERTS.update(W)
BASE = f"{PP.OUT}/verify_repair"
REPRO = [("pen", 0.001, "V3", s) for s in (0, 1, 2)] + [("disc_edge", 0.0005, "P1", 0)]
JOBS = [("R",) + j for j in REPRO] + [("N", o, dt, k, s) for s in (10, 11, 12) for o in ("pen", "disc_edge", "cube2", "cube3") for dt in (0.001, 0.0005) for k in W]
def run(job):
    for k in ("H2_GRIP", "H2_REACHSCAN", "H2_PRECLEAR"): os.environ.pop(k, None)   # builder defaults
    V.OUT = f"{BASE}/{'repro' if job[0] == 'R' else 'new'}"; os.makedirs(V.OUT, exist_ok=True)
    return H.run(job[1:])
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(int(sys.argv[1]), maxtasksperchild=1) as p:
        for o in p.imap_unordered(run, JOBS):
            g = o["builder_gate"]; i = o["indep"]
            print(o["obj"], o["key"], o["dt"], "seed", o["seed"], g["ok"], g["reasons"], "slip", g["slip"], "indep", i["slip_from_lift"], "lift", g["lift"], "hold", list(i["hold_bodies"]), "nonhand", i["lifted_nonhand_contacts"], "unw", i["unwanted"], "xfrc", i["max_applied_force_on_obj"], o["wall_s"], "s", o["maxrss_mb"], "MB", flush=True)
