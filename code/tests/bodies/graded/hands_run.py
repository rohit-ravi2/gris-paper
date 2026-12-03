"""P-B3 / P-B4-H hand runner (frozen protocol: tests/bodies/prereg/PB_AMENDMENT_20261123.md). H5b construction unchanged.
usage: hands_run.py <hand_id> <obj> <pilot|search_validate|shadow_replay> <outdir>      (H5b venv; workers = H5_WORKERS, default 4)"""
import json, os, sys, time, shutil, multiprocessing as mp
os.environ.setdefault("H2_SEED", "0"); os.environ.setdefault("H5_CLOSE", "h2"); os.environ.setdefault("H5_COUPLE", "equal")
mp.set_start_method("fork", force=True)      # registrations (SH.HANDS, A9 dispatcher) must reach the Pool workers
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "src")); sys.path.insert(0, os.path.join(HERE, ".."))
from engine import second_hand as SH
from bodyspec.adapters import hands as A
hid, obj, stage, out = sys.argv[1:5]; W = int(os.environ.get("H5_WORKERS", "4")); t0 = time.time()
reg = A.register(hid); print("register", {k: v for k, v in reg.items() if k != "entry"}, flush=True)
assert not reg["unmet"], reg["unmet"]
def strip(r): return {k: v for k, v in r.items() if k != "trace"}
with A.results_dir(out):
    if stage == "shadow_replay":
        import run_hands_port as P
        os.makedirs(f"{out}/{hid}", exist_ok=True); shutil.copy(f"{P.H5B}/shadow/plans.json", f"{out}/{hid}/plans.json")
        V0 = json.load(open(f"{P.H5B}/shadow/{obj}/validation_h2_zA.json"))
        V = SH.validate(hid, obj, V0["z"], workers=W, tag="_port_replay")
        same = {k: V["rows"][k]["ok"] == V0["rows"][k]["ok"] for k in V0["rows"]}
        rep = dict(summary=V["summary"], recorded_summary=V0["summary"], ok_equal_rows=f"{sum(same.values())}/{len(same)}", differing=[k for k, v in same.items() if not v])
    else:
        SH.predict(hid)                                          # writes plans.json into the redirected OUT
        if stage == "pilot":
            r = strip(SH.run_one(hid, obj, [0.0]*SH.NZ, 0.001)); rep = dict(pilot=r)
        else:
            best = SH.search(hid, obj, iters=30, seed=1, workers=W)
            rep = dict(search=dict(cost=best[0], z=best[1], ok=(best[2] or {}).get("ok")))
            V = SH.validate(hid, obj, best[1], workers=W)
            cert = {k: V["rows"][k]["ok"] for k in [f"s0/{c}@{dt}ms" for c in ("nominal", "P1", "P2", "P3", "P4") for dt in ("1", "0.5")]}
            rep.update(validation_summary=V["summary"], port1_H_certificate_rows=cert, port1_H_passes=f"{sum(cert.values())}/10")
rep.update(hand=hid, obj=obj, stage=stage, wall_s=round(time.time() - t0, 1), env={k: os.environ[k] for k in ("H2_SEED", "H5_CLOSE", "H5_COUPLE")})
json.dump(rep, open(f"{out}/RESULT_{hid}_{obj}_{stage}.json", "w"), indent=1, default=float); print("RESULT", json.dumps(rep, default=float)[:3000], flush=True)
