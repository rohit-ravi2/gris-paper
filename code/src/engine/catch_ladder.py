"""CATCH LADDER (2026-11-13): the same catch, faster and heavier, to the limit. Toss from 3 m with shorter flights (higher arrival
speed) and heavier balls; same reach-scanned pose, same arrival gate. Pass = held 2 s after arrival.
usage: catch_ladder.py run <dt> [workers]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "unified", "cycle3", "night"); os.makedirs(OUT, exist_ok=True)
RUNGS = [dict(T=0.75, mass=0.145), dict(T=0.55, mass=0.145), dict(T=0.42, mass=0.145), dict(T=0.33, mass=0.145), dict(T=0.27, mass=0.145),
         dict(T=0.75, mass=0.30), dict(T=0.75, mass=0.50), dict(T=0.55, mass=0.30), dict(T=0.55, mass=0.50), dict(T=0.42, mass=0.30)]


def one(args):
    rung, dt = args; os.environ.setdefault("MUJOCO_GL", "egl"); os.environ["CATCH_BALL_M"] = str(rung["mass"])
    for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v_] = "1"
    from engine import catch as CT
    CT.BALL_M = float(rung["mass"]); CT.LAUNCH["toss"] = dict(p0=CT.P_C + np.array([3.0, 0.0, 0.2]), T=rung["T"]); t0 = time.time()
    try: r = CT.run("toss", dt, 0.10, None, verbose=False); row = dict(rung, dt=dt, ok=bool(r["ok"]), fail=r.get("fail"), arrival=r.get("arrival_speed"), contacts=r.get("contacts_end"), events=r.get("events"), secs=round(time.time() - t0))
    except Exception as ex: row = dict(rung, dt=dt, ok=False, fail="error: " + str(ex)[:160], secs=round(time.time() - t0))
    print(f"  [catch T {rung['T']} m {rung['mass']} dt {dt}] ok {row['ok']} {row.get('fail')} arrival {row.get('arrival')} {row['secs']} s", flush=True); return row


if __name__ == "__main__":
    dt = float(sys.argv[2]); workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers) as pool: rows = list(pool.imap_unordered(one, [(r, dt) for r in RUNGS]))
    json.dump(rows, open(f"{OUT}/catch_ladder_{dt:g}.json", "w"), indent=1, default=float)
    for r in sorted(rows, key=lambda r: (r["mass"], r["T"])): print("LADDER", r["mass"], "kg", r["T"], "s", "arrival", r.get("arrival"), "m/s", "ok", r["ok"], r.get("fail"), flush=True)
