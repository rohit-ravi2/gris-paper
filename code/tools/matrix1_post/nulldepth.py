"""Full null screen and step-level determinism for one cell (stage 4, declared in addendum 3 before its data).
(a) Each null controller (ctrl0, hold) is run on every instance x every declared perturbation at the coarse timestep; the frozen
    screen ran them on the nominal rollout of the first instance only.
(b) The skill's own controller is run twice on the nominal rollout of the first instance; a SHA-256 over the control vector,
    joint positions and joint velocities at every control call must be identical (the frozen check compared verdict and metrics).
Prints one JSON record. usage: nulldepth.py <body> <skill> --out DIR [--seeds 1000,1001,1002] [--dts 1e-3] [--heldout]"""
import os, sys, json, time, argparse, hashlib
os.environ.setdefault("MUJOCO_GL", "disable")
import numpy as np

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("body"); ap.add_argument("skill"); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--dts", default="1e-3"); ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--no-nulls", action="store_true"); ap.add_argument("--no-repeat", action="store_true")   # accepted, unused (lane driver passes them)
    a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]; dt = float(a.dts.split(",")[0])
    rec = dict(body=a.body, skill=a.skill, seeds=seeds, dt=dt, heldout=bool(a.heldout), kind="nulldepth"); t0 = time.time()
    try:
        from movement_law.spec import load_body
        from movement_law import skills as S
        from movement_law.runner import run_episode
        from movement_law.certify.vacuity import FACTORIES, NULLS
        b = load_body(a.body); sk = S.get(a.skill); perts = list(sk.perturbations)
        runs = []
        for n in NULLS:
            for s in seeds:
                for p in perts:
                    r = run_episode(b, sk, dt=dt, seed=s, instance=s, perturbation=p, allow_heldout=a.heldout, controller_factory=FACTORIES[n])
                    runs.append(dict(null=n, seed=s, perturbation=p, ok=bool(r["ok"]), construction_error=bool(r.get("construction_error"))))
        rec["runs"] = runs; rec["n_runs"] = len(runs); rec["n_null_pass"] = sum(r["ok"] for r in runs)
        rec["null_pass_frozen_slot"] = any(r["ok"] for r in runs if r["seed"] == seeds[0] and r["perturbation"] == ("nominal" if "nominal" in perts else perts[0]))
        rec["null_pass_any"] = rec["n_null_pass"] > 0
        rec["null_pass_by"] = {n: sum(r["ok"] for r in runs if r["null"] == n) for n in NULLS}
        digs = []; steps = []
        for _ in range(2):
            h = hashlib.sha256(); cnt = [0]
            def recorder(m, d, ep, h=h, cnt=cnt):
                inner = ep.controller
                def ctl(m, d):
                    inner(m, d); h.update(np.ascontiguousarray(d.ctrl).tobytes()); h.update(np.ascontiguousarray(d.qpos).tobytes()); h.update(np.ascontiguousarray(d.qvel).tobytes()); cnt[0] += 1
                return ctl
            r = run_episode(b, sk, dt=dt, seed=seeds[0], instance=seeds[0], perturbation="nominal" if "nominal" in perts else perts[0], allow_heldout=a.heldout, controller_factory=recorder)
            digs.append(h.hexdigest()); steps.append(cnt[0]); rec["wrapped_ok"] = bool(r["ok"])
        rec["traj_sha256"] = digs[0]; rec["traj_steps"] = steps[0]; rec["traj_equal"] = bool(digs[0] == digs[1] and steps[0] == steps[1] and steps[0] > 0)
        rec["certified"] = (not rec["null_pass_any"]) and rec["traj_equal"]   # "no null passes anywhere and the repeat is step-identical" (field name shared with the lane driver)
        rec["n_ok"] = rec["n_runs"] - rec["n_null_pass"]; rec["status"] = "done"
    except Exception as ex:
        rec["status"] = "error"; rec["certified"] = False; rec["error"] = f"{type(ex).__name__}: {ex}"[:400]
    rec["wall_s"] = round(time.time() - t0, 2); print(json.dumps(rec), flush=True)

if __name__ == "__main__": main()
