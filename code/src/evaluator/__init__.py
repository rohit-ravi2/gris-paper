"""The independent evaluator (overnight campaign plan, 2026-11-03, §2 and §6).

Not a learning program. It owns the benchmark, the sealed holdout, the feasibility checks and the registry. Research
code may call it; research code may not change it or the files it hashes. The five rules it enforces mechanically:
no benchmark alteration (hash check), no silent infeasibility (every verdict carries the constraint families and
the diverged/limit flags), no structural claim (the families stay separate; the verdict never says "safe"), no
promotion from training results alone (a verdict is "provisional" until both timestep tests and the sealed holdout
are recorded), no hardware (nothing here touches a robot).

Usage: PYTHONPATH=src python -m evaluator freeze     record the benchmark hash at the current commit
       PYTHONPATH=src python -m evaluator check      refuse if the frozen files changed
       PYTHONPATH=src python -m evaluator holdout    (re)generate the sealed holdout row list (seed stays sealed)
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from movement_law.paths import RESULTS, SRC

EVAL = RESULTS / "unified" / "evaluator"
REGISTRY = RESULTS / "unified" / "registry.jsonl"
# the frozen surface: the gb1 benchmark, its pass rule and situations, the scorer, the two timestep tests
FROZEN = ["wbc/run.py", "wbc/bench_g1.py", "wbc/grid.py", "wbc/model.py", "ufall/capacity.py", "evaluator/__init__.py"]


def benchmark_hash():
    h = hashlib.sha256()
    for rel in FROZEN:
        p = SRC / rel
        h.update(rel.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SRC.parent, text=True).strip()
    except Exception:
        return None


def freeze():
    EVAL.mkdir(parents=True, exist_ok=True)
    rec = dict(hash=benchmark_hash(), commit=commit(), files=FROZEN, frozen_at=time.strftime("%Y-%m-%d %H:%M"))
    (EVAL / "frozen.json").write_text(json.dumps(rec, indent=1))
    print("FROZEN", rec["hash"][:12], rec["commit"][:8] if rec["commit"] else None)
    return rec


def check():
    """Raise if the frozen surface changed since `freeze`. Every evaluation calls this first."""
    f = json.loads((EVAL / "frozen.json").read_text())
    h = benchmark_hash()
    if h != f["hash"]:
        raise RuntimeError(f"evaluator: frozen benchmark surface changed (frozen {f['hash'][:12]} at {f['commit']}, now {h[:12]}); "
                           "results are not comparable — re-freeze only with Rohit's approval")
    return f


def holdout(n=200):
    """Sealed holdout pushes: the seed lives only in this directory; agents evaluate on it, never train or tune on it."""
    from capacity_learning.experiments import draw
    import numpy as np
    EVAL.mkdir(parents=True, exist_ok=True)
    sp = EVAL / "holdout_seed.txt"
    if not sp.exists():
        sp.write_text(str(int.from_bytes(os.urandom(4), "little")))
    seed = int(sp.read_text())
    rng = np.random.default_rng(seed)
    rows = [dict(draw(rng), id=f"H{i:03d}", set="sealed") for i in range(n)]
    (EVAL / "holdout_rows.json").write_text(json.dumps(rows))
    print("HOLDOUT", n, "rows written (seed sealed)")
    return rows


def register(hypothesis, config, outcome, status, cost_cpu_h=None, seeds=None, notes=None, program=None):
    """One registry line per experiment. status ∈ {provisional, validated, rejected, archived}."""
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    e = dict(t=time.strftime("%Y-%m-%d %H:%M"), commit=commit(), benchmark=benchmark_hash()[:12], program=program,
             hypothesis=hypothesis, config=config, seeds=seeds, cost_cpu_h=cost_cpu_h, outcome=outcome, status=status,
             notes=notes)
    with REGISTRY.open("a") as f:
        f.write(json.dumps(e) + "\n")
    return e


def verdict(rec_1ms, rec_same_dt=None, rec_pipeline_dt=None, holdout_rec=None):
    """A verdict never says 'safe'. It says which modelled constraints held, what the families read, and whether the
    independent checks exist. Promotion requires all three checks present and passing."""
    def held(r):
        return bool(r) and not r.get("diverged") and not r.get("head_hit") and r.get("settled", r.get("ok", False)) \
            and r.get("util_limit", 0.0) <= 1.0 and r.get("util_speed", 0.0) <= 1.0
    checks = dict(primary=held(rec_1ms), same_state_dt=held(rec_same_dt) if rec_same_dt else None,
                  pipeline_dt=held(rec_pipeline_dt) if rec_pipeline_dt else None,
                  sealed_holdout=holdout_rec.get("ok") if holdout_rec else None)
    status = "validated" if all(v is True for v in checks.values()) else ("rejected" if checks["primary"] is False else "provisional")
    return dict(status=status, checks=checks, families=(rec_1ms or {}).get("families"),
                note="modelled constraints only; links and stops are unrated — not a structural safety statement")


