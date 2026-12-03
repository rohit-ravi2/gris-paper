"""B2 catch sweep (2026-11-15 night): drawn tosses (task_compiler.draw_catch) at both dt, one JSON line per task with the diagnostics
needed to see why a catch drops (arrival speed, close lead, first contacts, ball end).
usage: python -m engine.catch_sweep <seed> <k0> <k1> [T_close]     (appends to $REMOTE_OUT/catch_sweep_s<seed>.jsonl)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import catch as CT, task_compiler as TC

if __name__ == "__main__":
    seed, k0, k1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); Tc = float(sys.argv[4]) if len(sys.argv) > 4 else 0.10
    out = f"{os.environ.get('REMOTE_OUT', '.')}/catch_sweep_s{seed}{os.environ.get('CS_TAG', '')}.jsonl"
    for k in range(k0, k1):
        cfg = TC.draw_catch(np.random.default_rng([seed, k]), k); row = dict(seed=seed, k=k, cfg=cfg, runs=[])
        for dt in tuple(float(x) for x in os.environ.get("CS_DTS", "0.001,0.0005").split(",")):
            import gc, throw as T_; T_._CACHE.clear(); gc.collect()     # OOM fix: every toss is a new scene; cached plants grew 2.8 GB in 5 tasks
            t0 = time.time(); CT.LAUNCH["toss"] = dict(p0=CT.P_C + np.array(cfg["p0"]), T=cfg["T"]); r = CT.run("toss", dt, Tc, None, verbose=False)
            ev = {e["event"]: e for e in r.get("events", [])}
            row["runs"].append(dict(dt=dt, ok=bool(r["ok"]), fail=r.get("fail"), held=r.get("held"), v_arr=r.get("arrival_speed"), reach_mm=r.get("reach_mm"), roll=r.get("roll_deg"),
                                    lead=(None if "close" not in ev else ev["close"].get("time_to_arrival")), arrive=ev.get("arrive"), t_close=r.get("t_close"), t_arrive=r.get("t_arrive"),
                                    contacts_end=r.get("contacts_end"), ball_end=r.get("ball_end"), upright=r.get("upright_min"), secs=round(time.time() - t0, 1)))
        open(out, "a").write(json.dumps(row, default=float) + "\n")
        print("CS", k, cfg["p0"], cfg["T"], [(o["dt"], o["ok"], o["fail"], o["v_arr"]) for o in row["runs"]], flush=True)
