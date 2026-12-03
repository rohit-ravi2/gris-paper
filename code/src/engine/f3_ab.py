"""F3 reach-aware drawing: paired A/B driver. Each job = (shape, arm, key, dt, seed) on a FRESH plant in its own process.
arm A = the H4 construction (H4_POSTURE=0, z = 0); arm B = + the reach-aware whole-body posture (engine/reach_posture.py,
with its null-space joint-limit tracker law and the sliding in-air force zero F0_SLIDE); arm C = A + F0_SLIDE only (attribution).
Same z (0), same seeds, same perturbations; grip reflex in monitor mode in both (the H4 default).
shape = circle (the H4 task) or square (held out: the 6 cm square, posture chosen by the same optimiser, no other change).
F3 gate (declared in PREDICTION.md before any run): the H4 gate (ok) AND line RMS <= 0.5 mm AND shape RMS <= 0.5 mm.
Writes results/hands/F3_reach_aware_drawing/runs/<shape>/<arm>/<key>_dt<ms>_s<seed>.json (skips existing: resumable).
usage: f3_ab.py <workers> <shapes> <arms> <keys|default> <seeds>    e.g. 4 circle A,B default 0,1,2"""
import sys, os, json, time, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import core
from engine.grip_reflex_ab import _dict_literal, _strip, SRC
OUT = os.environ.get("F3_OUT", f"{core.RES}/hands/F3_reach_aware_drawing/runs")
KEYS = ["nominal", "P1", "P2", "P3", "P4", "V1", "V2", "V3", "W1", "W2", "W3"]
RMS_MAX_MM = 0.5


def f3_ok(r):
    if not r.get("ok"): return False
    return all((r.get(k) or {}).get("rms_mm") is not None and r[k]["rms_mm"] <= RMS_MAX_MM for k in ("line", "circle"))


def run(job):
    shape, arm, key, dt, seed = job
    path = f"{OUT}/{shape}/{arm}/{key}_dt{dt*1e3:g}ms_s{seed}.json"
    if os.path.exists(path): return dict(job=job, skipped=True)
    os.environ["GRIP_REFLEX"] = "0"; os.environ["H2_SEED"] = str(seed); t0 = time.time()
    try:
        from engine import pen_drawing as H
        H.POSTURE = (arm == "B"); H.F0_SLIDE = arm in ("B", "C"); H.SHAPE = shape
        P = dict(H.PERTS); P.update(_dict_literal(f"{SRC}/engine/verify_h4_pen.py", "VPERTS"))
        z0 = json.load(open(f"{core.RES}/hands/H4_pen_drawing/z0.json"))["z"]
        r = _strip(H.run_one(z0, dt, P.get(key)))
    except Exception as ex:
        import traceback; r = dict(ok=False, reasons=[f"error {ex!r}"], tb=traceback.format_exc()[-1500:])
    r.update(shape=shape, arm=arm, key=key, dt=dt, seed=seed, f3_ok=f3_ok(r), wall_s=round(time.time() - t0, 1),
             maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    def cv(x):
        if isinstance(x, (np.floating, np.integer, np.bool_)): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        return str(x)
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(r, open(path, "w"), indent=1, default=cv)
    return dict(job=job, ok=r["ok"], f3=r["f3_ok"], reasons=r.get("reasons"), wall=r["wall_s"], rss=r["maxrss_mb"],
                rms=((r.get("line") or {}).get("rms_mm"), (r.get("circle") or {}).get("rms_mm")))


if __name__ == "__main__":
    nw = int(sys.argv[1]); shapes = sys.argv[2].split(","); arms = sys.argv[3].split(","); seeds = [int(s) for s in sys.argv[5].split(",")]
    keys = KEYS if sys.argv[4] == "default" else sys.argv[4].split(",")
    jobs = [(sh, arm, k, dt, sd) for sd in seeds for sh in shapes for k in keys for dt in (0.001, 0.0005) for arm in arms]
    from multiprocessing import Pool
    with Pool(nw, maxtasksperchild=1) as p:
        for o in p.imap_unordered(run, jobs): print(json.dumps(o, default=str), flush=True)
