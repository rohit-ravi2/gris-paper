"""One CLI for the unified repo.

    python -m movement_law <task> --robot g1 --dt 1e-3 [task options]

Tasks register themselves in TASKS: name -> (help, function(args) -> dict). Every run writes
its record to results/unified/cli/<task>_<robot>_<dt>.json unless --out is given, and prints
one summary line. Stock models only; the record lists the model file and every override.
"""
import os

# Determinism: multithreaded BLAS reorders float sums, and replays then drift by ~1e-6 run to run
# (measured 2026-11-02 on the hand R1/R2 replay; single-threaded runs are bit-identical).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import subprocess
import sys
import time

from movement_law.paths import REPO, RESULTS, SRC

ROBOTS = {"g1": "G1", "h1": "H1", "t1": "T1"}
TASKS = {}


def task(name, help_):
    def deco(fn):
        TASKS[name] = (help_, fn)
        return fn
    return deco


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    return str(v)


# ---------------------------------------------------------------- push (battery v1 cells)
BATTERY_V1_PUSHES = {
    "B1": ([45, 0.11, [1, 0, 0]], "forward"), "B2": ([45, 0.11, [-1, 0, 0]], "backward"),
    "B3": ([45, 0.11, [0, 1, 0]], "left"), "B4": ([45, 0.11, [0, -1, 0]], "right"),
}
BATTERY_V1_THRESHOLDS = dict(contact_n=5.0, quiet_s=0.4, v_max=0.20, w_max=0.6, up_end=0.90, h_frac=0.75, h_fall=0.55)


@task("push", "battery-v1 push cells (45 N, 0.11 s, 4 directions) under the balance law, k=1")
def run_push(a):
    from balance_law.body import prepare
    from balance_law.law import predict
    from balance_law.sim import Trial
    robot = ROBOTS[a.robot]
    S, facts = prepare(robot, {})
    native = float(S["m"].opt.timestep)
    overrides = []
    if a.dt and abs(a.dt - native) > 1e-12:
        # dt-consistent plant (defect A4): held-joint servo gains rebuilt at I/dt^2 and the stance re-settled.
        # Setting opt.timestep alone leaves native-dt holds up to 16x too soft (G1 native is 4 ms).
        import branch_i as BI
        from balance_law.body import discover
        BI.apply_dt(S, float(a.dt))
        f2 = discover(S)
        for k in ("cond", "stair_rect", "bar_rect", "rail_pos"):
            f2[k] = facts.get(k)
        facts = f2
        overrides = [f"BI.apply_dt {native:g} -> {a.dt:g} (held kp=I/dt^2, re-settle, iterations=50)"]
    rows = []
    for pid in (a.push or sorted(BATTERY_V1_PUSHES)):
        push, name = BATTERY_V1_PUSHES[pid]
        pred = predict(facts, {}, push)
        out = Trial(S, facts, {}, "law", 1.0, 0.0).run(push, horizon=2.5, t_push=0.5,
                                                        thresholds=BATTERY_V1_THRESHOLDS)
        rows.append(dict(push=pid, name=name, ok=bool(out["ok"]), reason=out["reason"],
                         decision=out["decision"], n_steps=out["n_steps"], end_v=out["end_v"],
                         pred_choice=pred.get("choice"), pred_recoverable=bool(pred.get("recoverable"))))
    n = sum(r["ok"] for r in rows)
    return dict(summary=f"push {robot} {n}/{len(rows)} at dt={S['m'].opt.timestep:g} (native {native:g})",
                native_dt=native, dt=float(S["m"].opt.timestep), rows=rows,
                model_overrides=overrides)


# ---------------------------------------------------------------- wrappers around existing harnesses
def _sh(cmd, env=None):
    t0 = time.time()
    e = dict(os.environ, **(env or {}))
    p = subprocess.run(cmd, cwd=REPO, env=e, capture_output=True, text=True)
    return dict(cmd=cmd, returncode=p.returncode, seconds=round(time.time() - t0, 1),
                stdout_tail=p.stdout[-4000:], stdout=p.stdout, stderr_tail=p.stderr[-2000:])


@task("battery", "zero-shot battery v1 (all bodies); --repro writes a labelled reproduction file")
def run_battery(a):
    out = a.out_battery or str(RESULTS / "unified" / "battery_v1_repro" / "battery_v1.json")
    env = {"BATTERY_OUT": out, "BATTERY_REPRO": "1"} if a.repro else {}
    r = _sh([sys.executable, str(SRC / "engine" / "battery_zero.py"), a.mode or "--run"], env)
    r["summary"] = f"battery {a.mode or '--run'} rc={r['returncode']} -> {out if a.repro else 'scored v1 file'}"
    return r


@task("hand-regress", "hand line regressions R1/R2 (head-carry 32 kg, hands-only 4/5 kg) via scripts/palm_regress.py")
def run_hand_regress(a):
    out = str(RESULTS / "unified" / "hand_regress")
    r = _sh([sys.executable, str(REPO / "scripts" / "palm_regress.py"), a.which or "all"], {"PALM_REGRESS_OUT": out})
    r["summary"] = f"hand-regress rc={r['returncode']} -> {out}/regress_R1R2.json"
    return r


@task("hand-r3", "hand regression R3: grasp_lab default grid (palm wrap through the shake); stdout to results/unified/hand_regress/regress_R3.log")
def run_hand_r3(a):
    out = RESULTS / "unified" / "hand_regress" / "regress_R3.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    r = _sh([sys.executable, str(SRC / "engine" / "grasp_lab.py")])
    out.write_text(r.pop("stdout"))
    r["log"] = str(out)
    r["summary"] = f"hand-r3 rc={r['returncode']} -> {out}"
    return r


@task("stand", "J1: WBC quiet stand (default 30 s) at --dt; graded by the battery balance pass rule")
def run_stand(a):
    from wbc.run import rollout
    r = rollout(ROBOTS[a.robot], dt=a.dt, T=a.T)
    r["summary"] = f"stand {ROBOTS[a.robot]} {a.T:g}s dt={r['dt']:g} ok={r['ok']} reason={r['reason']} qp_fail={r['qp_fail']}/{r['ticks']}"
    return r


@task("wbc-push", "J1: battery-v1 pushes (45 N, 0.11 s) on the WBC at --dt")
def run_wbc_push(a):
    from wbc.run import rollout, make
    from wbc.acceptance import PUSHES
    plant = make(ROBOTS[a.robot], a.dt)
    rows = []
    for pid in (a.push or sorted(PUSHES)):
        plant[3].stats.update(ticks=0, fail=0, solve_s=0.0, max_solve_s=0.0)
        plant[3]._prob = None
        r = rollout(ROBOTS[a.robot], dt=a.dt, T=2.5, push=PUSHES[pid], plant=plant)
        r.pop("trace")
        rows.append(dict(push=pid, **r))
    n = sum(r["ok"] for r in rows)
    return dict(summary=f"wbc-push {ROBOTS[a.robot]} {n}/{len(rows)} dt={rows[0]['dt']:g}", rows=rows)


@task("test", "the pytest suite (pass -m 'not slow' etc. after --)")
def run_tests(a):
    r = _sh([sys.executable, "-m", "pytest", "-q", *a.rest])
    r["summary"] = f"pytest rc={r['returncode']}: {r['stdout_tail'].strip().splitlines()[-1] if r['stdout_tail'].strip() else ''}"
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m movement_law", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=sorted(TASKS), help="; ".join(f"{k}: {v[0]}" for k, v in sorted(TASKS.items())))
    ap.add_argument("--robot", default="g1", choices=sorted(ROBOTS))
    ap.add_argument("--dt", type=float, default=None, help="physics timestep override (s); default: model native")
    ap.add_argument("--out", default=None, help="record path (json)")
    ap.add_argument("--push", nargs="*", help="push ids for `push` (B1..B4)")
    ap.add_argument("--repro", action="store_true", help="battery: labelled reproduction, separate file")
    ap.add_argument("--mode", default=None, help="battery: --run/--push/--reach/... (default --run)")
    ap.add_argument("--out-battery", dest="out_battery", default=None)
    ap.add_argument("--T", type=float, default=30.0, help="stand: duration (s)")
    ap.add_argument("--which", default=None, help="hand-regress: R1|R2|all")
    a, rest = ap.parse_known_args(argv)
    a.rest = rest[1:] if rest[:1] == ["--"] else rest
    if a.rest and a.task != "test":
        ap.error(f"unrecognized arguments: {a.rest}")
    t0 = time.time()
    rec = TASKS[a.task][1](a)
    rec.update(task=a.task, robot=a.robot, argv=sys.argv[1:] if argv is None else argv,
               seconds_total=round(time.time() - t0, 1))
    dt_tag = f"{a.dt:g}" if a.dt else "native"
    out = a.out or str(RESULTS / "unified" / "cli" / f"{a.task}_{a.robot}_{dt_tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(_jsonable(rec), f, indent=1)
    print(rec.get("summary", a.task), "->", out, flush=True)
    return rec


if __name__ == "__main__":
    main()
