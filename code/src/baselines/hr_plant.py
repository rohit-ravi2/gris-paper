"""Hard-rule throw plant shared by the construction re-run and the RL baseline (track A_rl_baseline, 2026-10-20).
Stock Menagerie G1 (the EffectTask 'throw' scene: 0.145 kg merged at the right palm), published ratings
min(MJCF peak, Unitree URDF effort, vendor 120 N m) on driven AND held joints (engine.kick_goal.rating_table),
first-order actuator lag LAG = 10 ms (throw.LAG_TAU). Geometry, masses, ranges, speeds unchanged."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import throw as T, branch_i as BI
from engine import core
from engine.kick_goal import rating_table
from tasks.effect import EffectTask
from engine.construct import SCENARIOS, make_task

LAG = 0.010


def rate(S):
    """Apply the published ratings to plant S in place (idempotent) and re-settle at its dt."""
    if S.get("_hr"): return S
    rt = rating_table(); m = S["m"]
    for i, t in enumerate(S["types"]):
        if t in rt: S["jarr"]["tau"][i] = min(float(S["jarr"]["tau"][i]), rt[t])
    for t in S["types"]:
        S["tmap"][t] = [(jid, dof, qad, min(tau, rt.get(t, tau)), om, sgn, aid) for (jid, dof, qad, tau, om, sgn, aid) in S["tmap"][t]]
    held = []
    for (a, dof, qad, tau, kp, kv) in S["held"]:
        jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])); held.append((a, dof, qad, min(tau, rt.get(jn, tau)), kp, kv))
    S["held"] = held
    BI.apply_dt(S, m.opt.timestep); S["_hr"] = True
    return S


class HRThrowTask(EffectTask):
    """EffectTask whose every plant is the hard-rule plant (the construction sees exactly what RL sees)."""
    def plant(self, demand, dt=core.DT_OPT, fresh=False):
        return rate(super().plant(demand, dt, fresh))


def throw_task():
    T.LAG_TAU = LAG
    eff = SCENARIOS["throw"]; t = HRThrowTask("G1"); d = dict(t.demand_default(), **{k: v for k, v in eff.items() if k not in ("type", "robot")})
    return t, d


def ratings_report(S):
    out = {t: float(x) for t, x in zip(S["types"], S["jarr"]["tau"])}
    m = S["m"]
    for (a, dof, qad, tau, kp, kv) in S["held"]: out[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) + " (held)"] = float(tau)
    return out
