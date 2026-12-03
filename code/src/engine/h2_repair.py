"""H2 repair driver: re-runs configs through the audited verifier (verify_h2_physics.run) on fresh plants, writing to repair/<tag>/.
Construction switches come from env (H2_GRIP etc.). Usage: python engine/h2_repair.py <tag> <workers> obj:dt:key[,obj:dt:key...] | all"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import verify_h2_physics as V, precision_pinch as PP
from engine import precision_pinch_edge as PE
V.VPERTS.update(PP.PERTS)
EXTRA = {}
def _wrap(f):
    def g(*a, **k):
        r = f(*a, **k); EXTRA.clear(); EXTRA.update({k_: r.get(k_) for k_ in ("ik_err_mm", "tilt_scan", "pre_clear_mm", "margin_mm", "c_err_mm", "slip_hold", "rise_max", "nose_mm", "push", "ik_edge_mm", "contacts_close", "overhang_target_mm", "reflex")}); return r
    return g
PP.rollout = _wrap(PP.rollout); PE.rollout_edge = _wrap(PE.rollout_edge)
def run(job):
    base = V.OUT
    if len(job) == 4: os.environ["H2_SEED"] = str(job[3]); V.OUT = f"{base}/s{job[3]}"; os.makedirs(V.OUT, exist_ok=True)
    o = V.run(job[:3]); o["extra"] = dict(EXTRA); o["seed"] = job[3] if len(job) == 4 else None
    json.dump(o, open(f"{V.OUT}/{o['obj']}_{o['key']}_dt{o['dt']}.json", "w"), indent=1, default=float); return o
KEYS = ["nominal", "P1", "P2", "P3", "P4", "V1", "V2", "V3"]
if __name__ == "__main__":
    tag, nw = sys.argv[1], int(sys.argv[2]); V.OUT = f"{PP.OUT}/repair/{tag}"
    if sys.argv[3] == "all": jobs = [(o, dt, k) for o in sys.argv[4].split(",") for dt in (0.001, 0.0005) for k in KEYS]
    elif sys.argv[3] == "rep":       # rep <objs> <nseeds> [keys]: every (obj, dt, key) x seeds 0..n-1
        ks = sys.argv[6].split(",") if len(sys.argv) > 6 else KEYS[1:]
        jobs = [(o, dt, k, sd) for sd in range(int(sys.argv[5])) for o in sys.argv[4].split(",") for dt in (0.001, 0.0005) for k in ks]
    else: jobs = [(a.split(":")[0], float(a.split(":")[1]), a.split(":")[2]) for a in sys.argv[3].split(",")]
    from multiprocessing import Pool
    with Pool(nw, maxtasksperchild=1) as p:
        for o in p.imap_unordered(run, jobs):
            g = o["builder_gate"]; print(o["obj"], o["key"], o["dt"], "seed", o.get("seed"), g["ok"], g["reasons"], "slip", g["slip"], "frac", g["grip_frac"], "lift", g["lift"], "pen", g["pen_min_mm"], "hold", o["indep"]["hold_bodies"], o["extra"], o["wall_s"], "s", o["maxrss_mb"], "MB", flush=True)
