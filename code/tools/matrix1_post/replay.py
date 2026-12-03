"""Open-loop replay control for one cell (stage 3, declared in an addendum before its data). Records the control signal of the
skill's own controller on the nominal rollout of one instance at the coarse timestep, then replays it with a zero-order hold
(no feedback) on the same instance: nominal at both timesteps and every declared perturbation at the coarse timestep.
Prints one JSON record. usage: replay.py <body> <skill> --out DIR [--seeds 1000] [--dts 1e-3,5e-4] [--heldout]"""
import os, sys, json, time, argparse
os.environ.setdefault("MUJOCO_GL", "disable")
import numpy as np

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("body"); ap.add_argument("skill"); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0"); ap.add_argument("--dts", default="1e-3,5e-4"); ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--no-nulls", action="store_true"); ap.add_argument("--no-repeat", action="store_true")   # accepted, unused (lane driver passes them)
    a = ap.parse_args(); seed = int(a.seeds.split(",")[0]); dts = [float(x) for x in a.dts.split(",")]
    rec = dict(body=a.body, skill=a.skill, seed=seed, dts=dts, heldout=bool(a.heldout), kind="replay"); t0 = time.time()
    try:
        from movement_law.spec import load_body
        from movement_law import skills as S
        from movement_law.runner import run_episode
        b = load_body(a.body); sk = S.get(a.skill); log = {"t": [], "u": []}
        def recorder(m, d, ep):
            inner = ep.controller
            def ctl(m, d):
                inner(m, d); log["t"].append(float(d.time)); log["u"].append(np.array(d.ctrl))
            return ctl
        kw = dict(seed=seed, instance=seed, allow_heldout=a.heldout)
        src = run_episode(b, sk, dt=dts[0], perturbation="nominal", controller_factory=recorder, **kw)
        rec["source_ok"] = bool(src["ok"]); rec["source_reasons"] = src.get("reasons", [])[:2]; rec["steps"] = len(log["u"])
        if not log["u"]: raise RuntimeError("no control samples recorded")
        T = np.array(log["t"]); U = np.array(log["u"]); t_first = T[0]
        def replay(m, d, ep):
            def ctl(m, d):
                k = int(np.searchsorted(T, float(d.time) + 1e-12, side="right")) - 1
                d.ctrl[:] = U[min(max(k, 0), len(U) - 1)]
            return ctl
        runs = []
        grid = [(dt, "nominal") for dt in dts] + [(dts[0], p) for p in sk.perturbations if p != "nominal"]
        for dt, p in grid:
            r = run_episode(b, sk, dt=dt, perturbation=p, controller_factory=replay, **kw)
            runs.append(dict(dt=dt, perturbation=p, ok=bool(r["ok"]), reasons=[str(x)[:160] for x in r.get("reasons", [])[:2]]))
        rec["runs"] = runs; rec["status"] = "done"
        rec["replay_same"] = runs[0]["ok"]; rec["replay_fine_dt"] = all(r["ok"] for r in runs if r["perturbation"] == "nominal" and r["dt"] != dts[0])
        pr = [r for r in runs if r["perturbation"] != "nominal"]; rec["n_pert"] = len(pr); rec["n_pert_ok"] = sum(r["ok"] for r in pr)
        rec["certified"] = all(r["ok"] for r in runs)       # "the replay passes everything it was given" (field name shared with the lane driver)
        rec["n_runs"] = len(runs); rec["n_ok"] = sum(r["ok"] for r in runs)
        os.makedirs(a.out, exist_ok=True); np.savez_compressed(os.path.join(a.out, "ctrl.npz"), t=T, u=U)
    except Exception as ex:
        rec["status"] = "error"; rec["certified"] = False; rec["error"] = f"{type(ex).__name__}: {ex}"[:400]
    rec["wall_s"] = round(time.time() - t0, 2); print(json.dumps(rec), flush=True)

if __name__ == "__main__": main()
