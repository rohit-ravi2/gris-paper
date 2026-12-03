"""The construction (engine/construct.py, scenario "throw", unchanged procedure and budget) re-run on the hard-rule plant
(baselines.hr_plant: published ratings on driven and held joints, 10 ms lag), with an exact count of the simulated time it
consumes (every throw.rollout call: release step x dt) and its process CPU time.
usage: construct_hr.py <seed> [iters] [pop]  -> results/baselines/construct_hr/throw_s<seed>.json (+ _budget.json)"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import throw as T
from baselines import hr_plant as HP
from engine import construct as C

OUT = os.environ.get("CONSTRUCT_HR_OUT", f"{_REPO}/results/baselines/construct_hr")
CNT = dict(sim_s=0.0, rollouts=0, steps=0)
_roll = T.rollout
def counted(x, S, *a, **k):
    r = _roll(x, S, *a, **k); CNT["sim_s"] += float(r["t_rel"]); CNT["rollouts"] += 1; CNT["steps"] += int(round(r["t_rel"]/S["m"].opt.timestep)); return r
T.rollout = counted

def make_task(robot, effect):
    t, d = HP.throw_task(); return t, d
C.make_task = make_task

if __name__ == "__main__":
    seed = int(sys.argv[1]); iters = int(sys.argv[2]) if len(sys.argv) > 2 else 150; pop = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    os.makedirs(OUT, exist_ok=True); c0 = time.process_time(); w0 = time.time()
    led = C.construct("G1", "throw", seed, iters, pop, out_dir=OUT)
    b = dict(seed=seed, evals=iters*pop, sim_s=CNT["sim_s"], rollouts=CNT["rollouts"], steps=CNT["steps"], cpu_s=time.process_time() - c0, wall_s=time.time() - w0,
             value=led["result"]["value"], valid_both_dt=led["result"]["valid_both_dt"], meas=led["result"]["meas"], lag=T.LAG_TAU)
    json.dump(b, open(f"{OUT}/throw_s{seed}_budget.json", "w"), indent=1, default=float); print(json.dumps(b, default=float), flush=True)
