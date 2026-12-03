"""PPO on G1 walking at 0.75 m/s, the M5 plant (track A_rl_baseline).
usage: train_walk.py train <seed> [max_hours]   -> results/baselines/walk_ppo/s<seed>/
       train_walk.py verify <policy.pt>         -> deterministic policy on fresh plants at 1 ms and 0.5 ms with the full gate set"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import torch  # noqa: import before scipy users
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from baselines.walk_env import WalkEnv
from baselines import ppo

OUT = f"{_REPO}/results/baselines/walk_ppo"
UNIT = 40000.0          # sim-s; the construction's G1 0.75 chain is bounded 11.7k..74k sim-s (RL_BASELINE.md); unit only names checkpoints


def run_det(ag, norm, env):
    o = env.reset(); done = False; n0 = env.sim_steps
    while not done:
        with torch.no_grad(): a = ag.pi(torch.as_tensor(norm(o), dtype=torch.float32)).numpy()
        o, r, done, info = env.step(a)
    return info, (env.sim_steps - n0)*env.dt


def evaluate(ag, norm, evs):
    i1, s1 = run_det(ag, norm, evs[0])
    out = dict(det_valid_1ms=bool(i1["valid"]), det_reasons_1ms=i1["reasons"], det_t_run=round(i1["t_run"], 2), det_v=round(i1["value"], 3), det_mean_vx=round(i1["mean_vx"], 3),
               det_per_n=i1["per_n"], det_n_td=i1["n_td"], det_slip=round(i1["slip_max"], 4), _sim=s1, valid_both=False, value=i1["value"])
    if i1["valid"]:
        i2, s2 = run_det(ag, norm, evs[1]); out["_sim"] += s2; out.update(det_valid_05ms=bool(i2["valid"]), det_reasons_05ms=i2["reasons"], det_v_05=round(i2["value"], 3), valid_both=bool(i2["valid"]))
    return out


def verify(path):
    res = {}
    for dt in (0.001, 0.0005):
        env = WalkEnv(dt, full_gates=True); ag, nm = ppo.load(path, env.obs_dim, env.act_dim); info, _ = run_det(ag, nm, env)
        res[str(dt)] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}
    res["valid_both_dt"] = all(res[k]["valid"] for k in ("0.001", "0.0005")); return res


if __name__ == "__main__":
    if sys.argv[1] == "train":
        seed = int(sys.argv[2]); mh = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
        best = ppo.train(lambda: WalkEnv(0.001), lambda: [WalkEnv(0.001, full_gates=True), WalkEnv(0.0005, full_gates=True)], f"{OUT}/s{seed}", seed, UNIT, mults=(1, 2),
                         std0=0.8, n_steps=4096, epochs=5, mb=512, gamma=0.99, lam=0.95, rew_scale=1.0, max_hours=mh, evaluate=evaluate, tag="walk", eval_every=5)
        print("best", best, flush=True)
    else:
        out = verify(sys.argv[2]); print(json.dumps(out, indent=1, default=float)); json.dump(out, open(sys.argv[2].replace(".pt", "_verify.json"), "w"), indent=1, default=float)
