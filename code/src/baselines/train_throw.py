"""PPO on the G1 max-speed throw, hard-rule plant (track A_rl_baseline).
usage: train_throw.py train <seed> [max_mult] [max_hours]      -> results/baselines/throw_ppo/s<seed>/
       train_throw.py verify <policy.pt>                       -> replays the deterministic policy through throw.rollout itself
                                                                  (the construction's rollout) on fresh plants at 1 ms and 0.5 ms
BUDGET_SIM_S: the construction's 2400-eval budget in simulated seconds, measured by count_construct (written to budget.json)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import torch  # noqa: import before scipy users (scipy array_api probe vs partially initialised torch)
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, mujoco
from baselines.throw_env import ThrowEnv
from baselines import ppo, hr_plant as HP
import throw as T, branch_i as BI

OUT = os.environ.get("THROW_OUT", f"{_REPO}/results/baselines/throw_ppo")
STD0 = [0.1]*17 + [0.3]; BIAS = [0.0]*17 + [-0.2]       # exploration scale = the construction's CMA sigma (0.10 in activation units)


def run_det(ag, norm, env):
    o = env.reset(); done = False; n0 = env.sim_steps
    while not done:
        with torch.no_grad(): a = ag.pi(torch.as_tensor(norm(o), dtype=torch.float32)).numpy()
        o, r, done, info = env.step(a)
    return info, (env.sim_steps - n0)*env.dt


def evaluate(ag, norm, evs):
    i1, s1 = run_det(ag, norm, evs[0]); out = dict(det_speed_1ms=round(i1["speed"], 3), det_valid_1ms=bool(i1["valid"]), det_reasons_1ms=i1["reasons"], det_t_rel=round(i1["t_rel"], 3), _sim=s1)
    out["valid_both"] = False; out["value"] = i1["speed"]
    if i1["valid"]:
        i2, s2 = run_det(ag, norm, evs[1]); out["_sim"] += s2
        out.update(det_speed_05ms=round(i2["speed"], 3), det_valid_05ms=bool(i2["valid"]), det_reasons_05ms=i2["reasons"], valid_both=bool(i2["valid"]))
    return out


def budget():
    return json.load(open(f"{_REPO}/results/baselines/budget.json"))["throw"]["sim_s_2400"]


def verify(path):
    """Replay through throw.rollout (not the RL env) on fresh plants: exact gate code of the construction."""
    res = {}
    for dt in (0.001, 0.0005):
        env = ThrowEnv(dt, fresh=True); ag, nm = ppo.load(path, env.obs_dim, env.act_dim)
        info, _ = run_det(ag, nm, env); t_rel = info["t_rel"]
        S = env.S; nT = env.nT; a_hold = np.array([S["a_hold"][t] for t in S["types"]]); alpha = 1.0 - np.exp(-dt/T.LAG_TAU)
        st = dict(act=a_hold.copy(), run=[0.0, 0.0], cur=np.zeros(nT))
        sup = S.get("support", (0, 1)); fl = S["floor"]; feet = S["feet"]; nsub = env.nsub
        def ctrl(tt, d, S_, st=st):
            s = int(round(tt/dt))
            if s > 0:                                   # bookkeeping of the step just taken (as the env does after mj_step)
                ff = [0.0, 0.0]; fv = np.zeros(6)
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    if fl not in (c.geom1, c.geom2): continue
                    mujoco.mj_contactForce(env.m, d, ci, fv); o = c.geom2 if c.geom1 == fl else c.geom1
                    if o in feet[0]: ff[0] += fv[0]
                    elif o in feet[1]: ff[1] += fv[0]
                for i_f in sup:
                    if s - 1 > 5 and ff[i_f] < 1.0: st["run"][i_f] += dt
            if s % nsub == 0:
                ob = np.concatenate([d.qpos[2:], d.qvel, st["act"], [s*dt/T.HOR, st["run"][0]/0.02, st["run"][1]/0.02]])
                with torch.no_grad(): a = ag.pi(torch.as_tensor(nm(ob), dtype=torch.float32)).numpy()
                st["cur"] = np.clip(a[:nT], -1.0, 1.0)
            st["act"] = st["act"] + alpha*(a_hold + st["cur"] - st["act"])
            return st["cur"]
        x = np.zeros(nT*T.NK + 1); x[-1] = 2*(t_rel - T.T_REL_MIN)/(T.HOR - T.T_REL_MIN) - 1
        r = T.rollout(x, S, ctrl_fn=ctrl)
        res[str(dt)] = dict(env_speed=round(info["speed"], 3), env_valid=bool(info["valid"]), env_reasons=info["reasons"], t_rel=t_rel,
                            rollout_speed=round(r["speed"], 3), rollout_valid=bool(r["valid"] and r["in_cone"]), rollout_reasons=r["reasons"] + ([] if r["in_cone"] else ["OUT_OF_CONE"]),
                            elev_deg=round(np.degrees(r["elev"]), 1), az_deg=round(np.degrees(r["az"]), 1), overspeed=round(r["overspeed"], 3), com_speed=round(r["com_speed"], 3),
                            feet_bw=[round(f, 3) for f in r["feet_bw"]], cp_err_rel=round(r["cp_err_rel"], 3), W_act=round(r["W_act"], 1), work=r["work"])
    res["valid_both_dt"] = all(res[k]["rollout_valid"] for k in ("0.001", "0.0005")); return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        seed = int(sys.argv[2]); mm = int(sys.argv[3]) if len(sys.argv) > 3 else 16; mh = float(sys.argv[4]) if len(sys.argv) > 4 else None
        B = budget(); mults = tuple(k for k in (1, 2, 4, 8, 16) if k <= mm)
        best = ppo.train(lambda: ThrowEnv(0.001), lambda: [ThrowEnv(0.001, fresh=True), ThrowEnv(0.0005, fresh=True)], f"{OUT}/s{seed}", seed, B, mults=mults,
                         std0=STD0, mean_bias=BIAS, n_steps=2048, gamma=0.999, rew_scale=0.1, max_hours=mh, evaluate=evaluate, tag="throw", snap_every=int(os.environ.get("SNAP_EVERY", 0)))
        print("best", best, flush=True)
    elif cmd == "verify":
        out = verify(sys.argv[2]); print(json.dumps(out, indent=1, default=float))
        json.dump(out, open(sys.argv[2].replace(".pt", "_verify.json"), "w"), indent=1, default=float)
