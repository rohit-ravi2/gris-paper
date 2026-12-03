"""GRIP REFLEX A/B driver (H-B). Each job = (task, arm, key, dt, seed) on a FRESH plant in its own process.
arm A = body-derived construction (reflex monitor only), arm B = + active grip reflex (GRIP_REFLEX=1). Same z in both arms
(no new search). H1 has no grasp: run as arm U (unified contract; the reflex is not wired into a pointing task).
Writes results/hands/grip_reflex/runs/<task>/<arm>/<key>_dt<ms>_s<seed>.json (skips existing: resumable).
usage: grip_reflex_ab.py <workers> <task[,task]> <arms> <keys|default> <seeds>   e.g. 5 pen,disc_edge A,B default 0,1,2"""
import sys, os, json, time, ast, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import core
OUT = os.environ.get("GR_OUT", f"{core.RES}/hands/grip_reflex/runs")
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _dict_literal(path, name):
    """Top-level dict literal(s) assigned to `name` in a script that must not be imported (it runs on import)."""
    out = {}
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            for k, v in zip(node.value.keys, node.value.values):
                out[ast.literal_eval(k)] = {kw.arg: ast.literal_eval(kw.value) for kw in v.keywords}
    return out


H2_OBJ = ("pen", "disc_edge", "cube2", "cube3")
DEFAULT_KEYS = {**{o: ["nominal", "P1", "P2", "P3", "P4", "V1", "V2", "V3"] for o in H2_OBJ},
                "h4": ["nominal", "P1", "P2", "P3", "P4", "V1", "V2", "V3", "W1", "W2", "W3"],
                "h3_c05": ["nominal", "P1", "P2", "P3", "P4"], "h3_c10": ["nominal", "P1", "P2", "P3", "P4"],
                "h1": ["nominal", "F1", "F2", "F3", "F4", "V1", "V2", "V3", "W1", "W2", "W3"]}


def _strip(r):
    return {k: v for k, v in r.items() if k not in ("trace", "draw_log", "reflex_trace")}


def run(job):
    task, arm, key, dt, seed = job
    path = f"{OUT}/{task}/{arm}/{key}_dt{dt*1e3:g}ms_s{seed}.json"
    if os.path.exists(path): return dict(job=job, skipped=True)
    os.environ["GRIP_REFLEX"] = "1" if arm in ("B", "C") else "0"
    os.environ["GRIP_LAW"] = "v2" if arm == "C" or (arm == "A" and os.environ.get("F2_A_DIAG") == "v2") else "v1"   # F2: C = creep-aware law
    os.environ["H2_SEED"] = str(seed); os.environ["FP_SEED"] = str(seed)
    t0 = time.time()
    from engine import grip_reflex as GR; GR.LAW = os.environ["GRIP_LAW"]
    try:
        if task in H2_OBJ:
            from engine import h2_repair as HR, verify_h2_physics as V, precision_pinch as PP
            V.VPERTS.update(PP.PERTS); V.OUT = f"{OUT}/{task}/{arm}/_verify_s{seed}"; os.makedirs(V.OUT, exist_ok=True)
            o = V.run((task, dt, key)); o["extra"] = dict(HR.EXTRA)
            g = o["builder_gate"]; r = dict(ok=bool(g["ok"]), reasons=g["reasons"], slip=g["slip"], lift=g["lift"], gate=g, indep=o["indep"],
                                           reflex=o["extra"].get("reflex"), extra={k: v for k, v in o["extra"].items() if k != "reflex"}, model_audit=o.get("model"))
        elif task == "h4":
            from engine import pen_drawing as H
            P = dict(H.PERTS); P.update(_dict_literal(f"{SRC}/engine/verify_h4_pen.py", "VPERTS"))
            z0 = json.load(open(f"{core.RES}/hands/H4_pen_drawing/z0.json"))["z"]
            r = _strip(H.run_one(z0, dt, P.get(key)))
        elif task.startswith("h3_"):
            from engine import peg_in_hole as PH
            r = _strip(PH.run_one(task[3:], np.zeros(PH.NZ), dt, PH.PERTS.get(key), seed))
        elif task == "h1":
            from engine import fingertip_pointing as FP
            VP = dict(FP.PERTS); VP.update({"W1": dict(dn=+0.002, mu=0.7, soft=1.4, noise=0.014, seed=31), "W2": dict(dn=-0.005, mass=1.04, noise=0.012, seed=32),
                                            "W3": dict(dn=-0.001, mu=1.1, soft=0.8, mass=0.97, noise=0.018, seed=33)})       # verify/vrun2.py W1-W3
            PAR = {"s_arm": 0.7, "g_adm": 10.0, "v_scale": 0.8, "k_int": 6.0, "qd_tr": 1.0, "f_det": 0.3}                       # R2 nominal par (vrun2.py)
            T = json.load(open(f"{FP.OUT}/targets.json")); S = FP.make_plant(dt, VP.get(key, {}))
            o = FP.rollout(S, T, par=PAR)
            for c in o.get("touches", []): c.pop("diag", None)
            r = dict(ok=bool(o["valid"]), reasons=o["reasons"], contract=dict(FP.CONTACT, tag=FP.CONTRACT_TAG), start_seed=S.get("start_seed"),
                     touches=[{k: c.get(k) for k in ("i", "surf", "ok", "Fpk", "err_mm", "F_mean", "reasons") if k in c} for c in o.get("touches", [])],
                     **{k: v for k, v in o.items() if k not in ("touches", "valid", "reasons", "trace")})
        else: raise ValueError(task)
    except Exception as ex:
        import traceback; r = dict(ok=False, reasons=[f"error {ex!r}"], tb=traceback.format_exc()[-1500:])
    r.update(task=task, arm=arm, key=key, dt=dt, seed=seed, wall_s=round(time.time() - t0, 1), maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    def cv(x):
        if isinstance(x, (np.floating, np.integer, np.bool_)): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        return str(x)
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(r, open(path, "w"), indent=1, default=cv)
    return dict(job=job, ok=r["ok"], reasons=r.get("reasons"), wall=r["wall_s"], rss=r["maxrss_mb"], reflex=(r.get("reflex") or {}))


if __name__ == "__main__":
    nw = int(sys.argv[1]); tasks = sys.argv[2].split(","); arms = sys.argv[3].split(","); seeds = [int(s) for s in sys.argv[5].split(",")]
    jobs = []
    for sd in seeds:
        for task in tasks:
            keys = DEFAULT_KEYS[task] if sys.argv[4] == "default" else sys.argv[4].split(",")
            for k in keys:
                for dt in (0.001, 0.0005):
                    for arm in arms: jobs.append((task, arm, k, dt, sd))
    from multiprocessing import Pool
    with Pool(nw, maxtasksperchild=1) as p:
        for o in p.imap_unordered(run, jobs):
            rx = o.get("reflex") or {}
            print(json.dumps(dict(job=o["job"], ok=o.get("ok"), skipped=o.get("skipped", False), reasons=o.get("reasons"), wall=o.get("wall"), rss=o.get("rss"),
                                  G_mean=rx.get("G_mean"), frac_mean=rx.get("frac_mean"), slip_ev=rx.get("slip_events"), loss=rx.get("loss"))), flush=True)
