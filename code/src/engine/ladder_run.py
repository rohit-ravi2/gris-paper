"""Autonomous capability ladder (2026-10-29): box jump -> sprint -> lift predictors, no language model in the loop.

Each stage ratchets its own target upward and promotes only on the existing validation gates (both dt, perturbations).
A failed rung is retried with a new seed, warm-started from the last success; after MAX_TRIES failures the stage is
marked STALLED and the run moves on. Every rung is appended to results/ladder/ledger.jsonl, committed, and notified.

usage: nohup .venv/bin/python src/engine/ladder_run.py > results/ladder/run.log 2>&1 &
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import json
import os
import subprocess
import sys
import time

ROOT = _REPO
PY = f"{ROOT}/.venv/bin/python"
OUT = f"{ROOT}/results/ladder"
LEDGER = f"{OUT}/ledger.jsonl"
BJ = f"{ROOT}/results/movements/M3b_box_jump"
MAX_TRIES = 2
BJ_HEIGHTS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]   # 0.20 m is validated first, not re-searched
BJ_ITERS, BJ_WALL = 120, 8 * 3600
SPRINT_SPEEDS = "2.0,2.25,2.5,2.75,3.0,3.25"   # cold ladders find a stride at 2.0 m/s (results/sprint/ladder_G1_cont_lag10ms*)


def log(stage, **kw):
    os.makedirs(OUT, exist_ok=True)
    row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), stage=stage, **kw)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    print(json.dumps(row, default=str), flush=True)
    return row


def notify(msg):
    subprocess.run([os.path.expanduser("~/bin/notify"), msg[:150], "ladder"], check=False)


def commit(msg):
    subprocess.run(["git", "-C", ROOT, "add", "results/ladder", "results/movements/M3b_box_jump", "results/sprint"], check=False)
    subprocess.run(["git", "-C", ROOT, "commit", "-q", "-m", msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"],
                   check=False)


def run(cmd, env=None, cwd=ROOT):
    e = dict(os.environ, PYTHONPATH=f"{ROOT}/src", **(env or {}))
    return subprocess.run(cmd, cwd=cwd, env=e).returncode


def box_jump():
    warm = f"{BJ}/G1_h020_s10R/search_h0.20.json"   # the verified 0.20 m jump (robust 3/4) is the starting point
    rc = run([PY, "src/engine/boxjump2.py", "validate", "G1", "0.2", warm, "ladder_G1_h0.20_validate"])
    vp = f"{BJ}/ladder_G1_h0.20_validate/validation_h0.20.json"
    v = json.load(open(vp)) if os.path.exists(vp) else {}
    best = 0.20 if v.get("robust") else None
    log("box_jump", height=0.20, tag="ladder_G1_h0.20_validate", rc=rc, robust=bool(v.get("robust")), perturb_pass=v.get("n_pass"),
        note="re-validation of the stored 0.20 m jump")
    if best is None:
        notify("ladder: stored 0.20 m box jump failed re-validation; stopping box jump stage")
        return None
    for h in BJ_HEIGHTS:
        passed = False
        for k in range(MAX_TRIES):
            tag = f"ladder_G1_h{h:.2f}_t{k}"
            rc = run([PY, "src/engine/boxjump2.py", "search", "G1", f"{h}", str(100 + k), str(BJ_ITERS), str(BJ_WALL), tag]
                     + ([warm] if warm and os.path.exists(warm) else []), env=dict(BJ2_ROBUST="1"))
            vpath = f"{BJ}/{tag}/validation_h{h:.2f}.json"
            v = json.load(open(vpath)) if os.path.exists(vpath) else {}
            ok = bool(v.get("robust"))
            log("box_jump", height=h, tag=tag, rc=rc, robust=ok, nominal_both=v.get("nominal", {}).get("valid_both"),
                perturb_pass=v.get("n_pass"))
            if ok:
                passed, best = True, h
                warm = f"{BJ}/{tag}/search_h{h:.2f}.json"
                notify(f"ladder: box jump {h:.2f} m robust (both dt, {v.get('n_pass')}/4 perturbations)")
                break
        commit(f"test(ladder): box jump {h:.2f} m {'robust' if passed else 'not robust'}")
        if not passed:
            log("box_jump", status="STALLED", height=h, best=best)
            notify(f"ladder: box jump STALLED at {h:.2f} m, best robust {best}")
            break
    return best


def sprint():
    tag = "_ladder"
    rc = run([PY, "src/engine/sprint.py", "ladder", "G1", SPRINT_SPEEDS, "60", "12", "6", tag])
    path = f"{ROOT}/results/sprint/ladder_G1{tag}.json"
    rungs = json.load(open(path))["rungs"] if os.path.exists(path) else []
    ok = [r["v"] for r in rungs if r.get("ok_both_dt")]
    best = max(ok) if ok else None
    log("sprint", rc=rc, rungs_ok=ok, best=best, n_rungs=len(rungs))
    notify(f"ladder: sprint best valid both dt {best} m/s")
    commit(f"test(ladder): sprint ladder best {best} m/s")
    return best


def lifts():
    rc = run([PY, "engine/lift_capacity.py"], cwd=f"{ROOT}/src")
    log("lifts", rc=rc, note="spec-only capacity predictor; lift constructions not built yet",
        result="results/lift/capacity.json")
    subprocess.run(["git", "-C", ROOT, "add", "results/lift"], check=False)
    commit("test(ladder): lift capacity predictors")


if __name__ == "__main__":
    stages = sys.argv[1:] or ["box_jump", "sprint", "lifts"]
    notify(f"ladder started: {', '.join(stages)}")
    res = {}
    for s in stages:
        res[s] = globals()[s]()
    log("done", results=res)
    notify(f"ladder finished: {json.dumps(res, default=str)}")
    commit("test(ladder): run finished")
