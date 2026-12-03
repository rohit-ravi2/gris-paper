"""Post-hoc evaluation of the throw PPO policies (one process): every v2 snapshot deterministic at 1 ms and 0.5 ms on fresh plants
(the RL env, whose gates equal throw.rollout's: checked by verify), and the v1 checkpoints beyond 2x + every v2 best.pt replayed
through throw.rollout itself. -> results/baselines/throw_posthoc.json"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import torch  # noqa
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.throw_env import ThrowEnv
from baselines import ppo
from baselines.train_throw import run_det, verify
R = f"{_REPO}/results/baselines"
e1, e2 = ThrowEnv(0.001, fresh=True), ThrowEnv(0.0005, fresh=True)
out = dict(snaps={}, verify={})
for s in (0, 1, 2):
    rows = []
    for p in sorted(glob.glob(f"{R}/throw_ppo_v2/s{s}/snaps/u*.pt")):
        ck = torch.load(p, weights_only=False); ag, nm = ppo.load(p, e1.obs_dim, e1.act_dim)
        i1, _ = run_det(ag, nm, e1); i2, _ = run_det(ag, nm, e2)
        rows.append(dict(upd=ck["upd"], sim=round(ck["sim"], 1), cpu=round(ck["cpu"], 1), v1=round(i1["speed"], 3), ok1=i1["valid"], r1=i1["reasons"], v05=round(i2["speed"], 3), ok05=i2["valid"], r05=i2["reasons"], t_rel=i1["t_rel"]))
    out["snaps"][f"s{s}"] = rows; print(s, [(r["sim"], r["v1"], r["ok1"] and r["ok05"]) for r in rows], flush=True)
for p in sorted(glob.glob(f"{R}/throw_ppo/s*/ckpt_*x.pt") + glob.glob(f"{R}/throw_ppo/s*/final.pt") + glob.glob(f"{R}/throw_ppo_v2/s*/best.pt") + glob.glob(f"{R}/throw_ppo_v2/s*/final.pt")):
    v = verify(p); ck = torch.load(p, weights_only=False); v["sim"] = ck.get("sim"); out["verify"][p.replace(R + "/", "")] = v
    print(p, v.get("sim"), v["valid_both_dt"], v["0.001"]["rollout_speed"], v["0.0005"]["rollout_speed"], v["0.001"]["rollout_reasons"], v["0.0005"]["rollout_reasons"], flush=True)
json.dump(out, open(f"{R}/throw_posthoc.json", "w"), indent=1, default=float)
