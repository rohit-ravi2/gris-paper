"""One H1 reach for target M. The prediction is read, not refit.

1 ms only. The G1 thresholds are transferred. A peak of a thousandth of
a radian does not become evidence that the G1 law transferred.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import mujoco
from engine import core
from tasks.reach import ReachTask

STIFF = 200.45699299400522


def main():
    name = "M"
    prior = os.path.join(ROOT, "results", "generalize_auto", "pitch_sign_prior_M.json")
    pred = json.load(open(prior))
    if pred.get("name") != name or pred.get("robot") != "H1":
        raise SystemExit("prior is not the locked H1 row")
    out = os.path.join(ROOT, "results", "generalize_auto", "pitch_sign_roll_M.json")
    if os.path.exists(out):
        raise SystemExit("row already written")
    target = [float(x) for x in pred["target"]]
    task = ReachTask("H1")
    demand = dict(
        task.demand_default(),
        target_world=target,
        tol=0.06,
        hold=0.15,
        omega_servo=120.0,
        trunk_cap=0.0,
        approach="direct",
        tilt_ref=True,
    )
    S = task.plant(demand, dt=0.001)
    if abs(float(S["m"].opt.timestep) - 0.001) > 1e-9:
        raise SystemExit("timestep moved")
    stiff = float(core.landing_controller(S, "H1")[0].p["stiff"])
    if abs(stiff - STIFF) > 1e-6:
        raise SystemExit(f"stiff moved: {stiff}")
    n = task.n_params(S, demand)
    z0 = np.zeros(n)
    z0[-1] = (1.0 - 0.87) / 0.3
    p = task.unpack(S, demand, z0)
    seen = {"tr": [], "next": 0.0}

    def observe(t, d, S_):
        if t + 1e-9 < seen["next"]:
            return
        seen["tr"].append(np.array(d.qpos))
        seen["next"] = float(t) + 0.02

    rec = task.rollout(S, demand, p, ctrl_fn=observe)
    Q = np.asarray(seen["tr"], float)
    m = S["m"]
    d = mujoco.MjData(m)
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    d.qpos[:] = Q[0]
    mujoco.mj_forward(m, d)
    z0c = float(d.subtree_com[pelvis][2])
    d.qpos[:] = Q[-1]
    mujoco.mj_forward(m, d)
    fell = float(d.subtree_com[pelvis][2]) < z0c - 0.15
    base_dx = float(Q[-1][0] - Q[0][0])
    cp = float(rec["extra"].get("cp_err_max", -1))
    call = pred["prediction"]
    if fell or call == "none":
        confirmed = None
    elif call == "slide":
        confirmed = bool(base_dx > 0.05 and cp > 0.08)
    elif call == "hold":
        confirmed = bool(abs(base_dx) <= 0.02 and cp < 0.08)
    else:
        raise SystemExit(f"unknown prediction {call}")
    row = dict(
        name=name, robot="H1", target=target, prediction=call, torso_prior=pred["torso"],
        valid=bool(rec["valid"]), reasons=list(rec["reasons"]),
        cp_err_max=cp, base_dx=round(base_dx, 4), fell=bool(fell),
        confirmed=confirmed, n=int(len(Q)), dt=0.001,
    )
    trace = os.path.join(ROOT, "results", "generalize_auto", "pitch_sign_traces", "M.npz")
    os.makedirs(os.path.dirname(trace), exist_ok=True)
    np.savez(trace + ".tmp.npz", Q=Q, dt=np.array(0.02), scene=np.array(str(S["mjcf"])))
    os.replace(trace + ".tmp.npz", trace)
    json.dump(row, open(out + ".tmp", "w"), indent=1)
    os.replace(out + ".tmp", out)
    print(
        f"M prediction={call} base_dx={base_dx:+.4f} cp={cp:.4f} "
        f"confirmed={confirmed} valid={row['valid']} fell={fell} reasons={row['reasons']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
