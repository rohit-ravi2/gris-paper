"""The same E and F predictions at 0.5 ms. Thresholds are not refit.

Reads the committed prior files. Slide and hold use the 1 ms definitions.
A fall is unscored. A prior of none is written and not counted.
Output files are separate from the 1 ms rows.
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

NAMES = ("E", "F")
DT = 0.0005


def main():
    name = sys.argv[1]
    if name not in NAMES:
        raise SystemExit("name must be E or F")
    if abs(DT - 0.0005) > 1e-15:
        raise SystemExit("timestep lock moved")
    prior = os.path.join(ROOT, "results", "generalize_auto", f"pitch_sign_prior_{name}.json")
    if not prior.startswith(ROOT + os.sep) or not os.path.exists(prior):
        raise SystemExit("prior is not on disk")
    pred = json.load(open(prior))
    if pred.get("name") != name:
        raise SystemExit("prior name mismatch")
    out = os.path.join(ROOT, "results", "generalize_auto", f"pitch_sign_roll05_{name}.json")
    if not out.startswith(ROOT + os.sep) or os.path.exists(out):
        raise SystemExit("refusing to write")
    target = [float(x) for x in pred["target"]]
    task = ReachTask("G1")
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
    S = task.plant(demand, dt=DT)
    if abs(float(S["m"].opt.timestep) - DT) > 1e-12:
        raise SystemExit(f"timestep {S['m'].opt.timestep}")
    if abs(float(core.DT_CHECK) - DT) > 1e-12:
        raise SystemExit("check timestep moved")
    stiff = float(core.landing_controller(S, "G1")[0].p["stiff"])
    if abs(stiff - 368.13313409671275) > 1e-6:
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
        name=name, dt=DT, target=target, prediction=call, torso_prior=pred["torso"],
        valid=bool(rec["valid"]), reasons=list(rec["reasons"]),
        cp_err_max=cp, base_dx=round(base_dx, 4), fell=bool(fell),
        confirmed=confirmed, n=int(len(Q)),
    )
    trace = os.path.join(ROOT, "results", "generalize_auto", "pitch_sign_traces", f"{name}_dt0.0005.npz")
    os.makedirs(os.path.dirname(trace), exist_ok=True)
    np.savez(trace + ".tmp.npz", Q=Q, dt=np.array(0.02), scene=np.array(str(S["mjcf"])))
    os.replace(trace + ".tmp.npz", trace)
    json.dump(row, open(out + ".tmp", "w"), indent=1)
    os.replace(out + ".tmp", out)
    print(
        f"{name} dt=0.0005 prediction={call} base_dx={base_dx:+.4f} cp={cp:.4f} "
        f"confirmed={confirmed} valid={row['valid']} fell={fell} reasons={row['reasons']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
