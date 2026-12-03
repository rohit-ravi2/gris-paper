"""W1 verifier: re-run MPPI N64 I16 pdtmatch under a friction perturbation that actually reaches the contacts.
The model has explicit <pair> contacts, so perturb_throw's geom_friction edit (mu0.7) is a no-op; here floor-foot pair_friction
(tangential, both columns) is set to 0.7. usage: verify_mpc_mu.py <seed>"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["MPC_PLAN_DT"] = "match"
import numpy as np, mujoco
from baselines import mpc_throw as M
import throw as T
from baselines import hr_plant as HP
_orig_p, _orig_r = M.perturb, M.restore


def perturb(S, name):
    if name != "mu0.7p": return _orig_p(S, name)
    m = S["m"]; feet = set(S["foot_geoms"]); fl = S["floor"]
    fp = [p for p in range(m.npair) if {int(m.pair_geom1[p]), int(m.pair_geom2[p])} & {fl} and {int(m.pair_geom1[p]), int(m.pair_geom2[p])} & feet]
    saved = ("pair", m.pair_friction.copy()); m.pair_friction[fp, 0] = 0.7; m.pair_friction[fp, 1] = 0.7
    print("floor-foot pairs", len(fp), flush=True); return saved


def restore(S, saved):
    if saved[0] == "pair": S["m"].pair_friction[:] = saved[1]; T.LAG_TAU = HP.LAG; return
    return _orig_r(S, saved)


M.perturb, M.restore, M.PLAN_DT = perturb, restore, "match"
if __name__ == "__main__":
    T.LAG_TAU = HP.LAG; seed = int(sys.argv[1]); out = {}
    fn = f"{_REPO}/results/baselines/mpc/verify/mu07pair_mppi_N64_I16_s{seed}.json"
    for dt in (0.001, 0.0005):
        r = M.run_mpc("mppi", 64, seed, dt, "mu0.7p", 16); r.pop("log"); out[str(dt)] = r
        print(dt, r["speed"], r["valid"], r["reasons"], r["t_rel"], flush=True); json.dump(out, open(fn, "w"), indent=1, default=float)
