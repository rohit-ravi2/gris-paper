"""F1 touchdown force law: one H1 rollout on a FRESH plant, seeded. usage: f1_run.py <nw> <arms> <keys|default> <seeds> [outdir]
arm A = H1 C3 construction as run in the grip-reflex A/B (unified contract), arm B = A + touchdown force law (par tdl=1)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
ROOT = _REPO; OUT = f"{ROOT}/results/hands/F1_touchdown_force_law/runs"
KEYS = ["nominal", "F1", "F2", "F3", "F4", "V1", "V2", "V3", "W1", "W2", "W3"]
PAR_A = {"s_arm": 0.7, "g_adm": 10.0, "v_scale": 0.8, "k_int": 6.0, "qd_tr": 1.0, "f_det": 0.3}     # R2 nominal par (= grip_reflex_ab h1)
ARMS = {"A": PAR_A, "B": dict(PAR_A, tdl=1)}


def run(job):
    arm, key, dt, seed, out = job
    path = f"{out}/{arm}/{key}_dt{dt*1e3:g}ms_s{seed}.json"
    if os.path.exists(path): return dict(job=job, skipped=True)
    os.environ["FP_SEED"] = str(seed)
    from engine import fingertip_pointing as FP
    VP = dict(FP.PERTS); VP.update({"W1": dict(dn=+0.002, mu=0.7, soft=1.4, noise=0.014, seed=31), "W2": dict(dn=-0.005, mass=1.04, noise=0.012, seed=32),
                                    "W3": dict(dn=-0.001, mu=1.1, soft=0.8, mass=0.97, noise=0.018, seed=33)})
    t0 = time.time(); T = json.load(open(f"{FP.OUT}/targets.json")); S = FP.make_plant(dt, VP.get(key, {}))
    try:
        o = FP.rollout(S, T, par=ARMS[arm])
    except Exception as ex:
        import traceback; o = dict(valid=False, reasons=[f"error {ex!r}"], tb=traceback.format_exc()[-1500:], touches=[])
    for c in o.get("touches", []): c.pop("diag", None)
    if o.get("last"): o["last"].pop("diag", None)
    o.update(ok=bool(o["valid"]), arm=arm, key=key, dt=dt, seed=seed, start_seed=S.get("start_seed"), contract=dict(FP.CONTACT, tag=FP.CONTRACT_TAG),
             wall_s=round(time.time() - t0, 1), maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    def cv(x):
        if isinstance(x, (np.floating, np.integer, np.bool_)): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        return str(x)
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(o, open(path, "w"), indent=1, default=cv)
    return dict(job=job[:4], ok=o["ok"], reasons=o["reasons"][:4], wall=o["wall_s"], rss=o["maxrss_mb"])


if __name__ == "__main__":
    nw = int(sys.argv[1]); arms = sys.argv[2].split(","); keys = KEYS if sys.argv[3] == "default" else sys.argv[3].split(","); seeds = [int(s) for s in sys.argv[4].split(",")]
    out = sys.argv[5] if len(sys.argv) > 5 else OUT
    jobs = [(a, k, dt, sd, out) for sd in seeds for k in keys for dt in (0.001, 0.0005) for a in arms]
    from multiprocessing import Pool
    with Pool(nw, maxtasksperchild=1) as p:
        for o in p.imap_unordered(run, jobs): print(json.dumps(o), flush=True)
