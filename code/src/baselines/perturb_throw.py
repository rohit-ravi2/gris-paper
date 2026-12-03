"""Fresh-perturbation robustness of the construction and PPO throws (same 4 perturbations, both dt, fresh plants each):
P1/P2 robot body mass+inertia x N(1, 0.05) clipped +-10 % (seeds 1, 2); P3 floor+foot friction mu 0.7; P4 actuator lag +25 % (12.5 ms).
Robust = valid at 1 ms AND 0.5 ms in >= 3/4. Also the J22 'recoverable release' measures (both feet >= 0.10 BW, |v_com| <= 0.6, cp <= 0.10)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import torch  # noqa
import sys, os, json, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import throw as T
from baselines import hr_plant as HP, ppo
from baselines.throw_env import ThrowEnv
from baselines.train_throw import run_det
R = f"{_REPO}/results/baselines"; PERTS = ["nominal", "mass1", "mass2", "mu0.7", "lag+25%"]

def perturb(S, name):
    m = S["m"]; saved = (m.body_mass.copy(), m.body_inertia.copy(), m.geom_friction.copy(), T.LAG_TAU)
    if name.startswith("mass"):
        rng = np.random.default_rng(int(name[-1])); f = np.clip(rng.normal(1.0, 0.05, m.nbody), 0.9, 1.1)
        for b in S["robot_bodies"]: m.body_mass[b] *= f[b]; m.body_inertia[b] *= f[b]
        mujoco.mj_setConst(m, mujoco.MjData(m))
    elif name == "mu0.7":
        g = [S["floor"]] + sorted(S["foot_geoms"]); m.geom_friction[g, 0] = 0.7
    elif name == "lag+25%": T.LAG_TAU = HP.LAG*1.25
    return saved

def restore(S, saved):
    m = S["m"]; m.body_mass[:], m.body_inertia[:], m.geom_friction[:] = saved[0], saved[1], saved[2]; T.LAG_TAU = saved[3]; mujoco.mj_setConst(m, mujoco.MjData(m))

def construct_runner(path):
    led = json.load(open(path)); ref = pickle.load(open(path.replace(".json", "_ref.pkl"), "rb")); z = np.asarray(led["z"])
    def run(dt, pert):
        task, dem = HP.throw_task(); S = task.plant(dem, dt, fresh=True); task._refs[(id(S["m"]), None, dem.get("capacity_mode", "power"))] = ref
        p = task.unpack(S, dem, z); p["amp"] = float(led["result"]["amp"]); p["tscale"] = float(led["result"]["tscale"])
        sv = perturb(S, pert)
        try: r = task.rollout(S, dem, p, ctrl_fn=task.controller(S, dem, p))
        finally: restore(S, sv)
        T.LAG_TAU = HP.LAG
        return dict(v=round(r["value"], 3), ok=bool(r["valid"] and not r["reasons"]), reasons=r["reasons"], feet=None)
    return run

def ppo_runner(path):
    def run(dt, pert):
        env = ThrowEnv(dt, fresh=True); ag, nm = ppo.load(path, env.obs_dim, env.act_dim); sv = perturb(env.S, pert)
        try: info, _ = run_det(ag, nm, env)
        finally: restore(env.S, sv)
        T.LAG_TAU = HP.LAG
        return dict(v=round(info["speed"], 3), ok=bool(info["valid"]), reasons=info["reasons"])
    return run

if __name__ == "__main__":
    sols = {f"construct_s{s}": construct_runner(f"{R}/construct_hr/throw_s{s}.json") for s in (0, 1, 2)}
    sols.update({f"ppo_v2_s{s}_best(2x)": ppo_runner(f"{R}/throw_ppo_v2/s{s}/best.pt") for s in (0, 1, 2)})
    sols.update({f"ppo_v1_s{s}_final(~4.8x)": ppo_runner(f"{R}/throw_ppo/s{s}/final.pt") for s in (0, 1)})
    out = {}
    for k, run in sols.items():
        res = {pn: {str(dt): run(dt, pn) for dt in (0.001, 0.0005)} for pn in PERTS}
        okp = [all(res[pn][d]["ok"] for d in res[pn]) for pn in PERTS[1:]]
        out[k] = dict(res=res, nominal_ok=all(res["nominal"][d]["ok"] for d in res["nominal"]), n_ok=int(sum(okp)), robust=bool(sum(okp) >= 3))
        print(k, "nominal", out[k]["nominal_ok"], res["nominal"]["0.001"]["v"], "perturbed ok", out[k]["n_ok"], "/4", {pn: (res[pn]["0.001"]["v"], res[pn]["0.001"]["reasons"], res[pn]["0.0005"]["reasons"]) for pn in PERTS[1:]}, flush=True)
    json.dump(out, open(f"{R}/throw_perturb.json", "w"), indent=1, default=float)
