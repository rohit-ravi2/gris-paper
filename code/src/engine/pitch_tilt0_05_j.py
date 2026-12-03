"""Same J reference, torso target held vertical. 0.5 ms. No new target.

Locked with the 1 ms row, before either run. Same hold gates. The
sign-rule files are not overwritten.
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

DT = 0.0005


def main():
    if abs(DT - 0.0005) > 1e-15:
        raise SystemExit("timestep lock moved")
    prior = os.path.join(ROOT, "results", "generalize_auto", "pitch_sign_prior_J.json")
    pred = json.load(open(prior))
    if pred.get("name") != "J" or pred.get("prediction") != "slide":
        raise SystemExit("prior is not the locked J slide")
    if abs(float(pred["torso"]) - 0.4287) > 1e-6:
        raise SystemExit("prior torso is not the positive cap")
    out = os.path.join(ROOT, "results", "generalize_auto", "pitch_tilt0_05_J.json")
    if not out.startswith(ROOT + os.sep) or os.path.exists(out):
        raise SystemExit("refusing to write")
    scored = os.path.join(ROOT, "results", "generalize_auto", "pitch_sign_roll05_J.json")
    if not os.path.exists(scored):
        raise SystemExit("scored 0.5 ms slide row missing")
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
        tilt_ref=False,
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
    confirmed = None if fell else bool(abs(base_dx) <= 0.02 and cp < 0.08)
    row = dict(
        name="J", intervention="tilt_ref_false", dt=DT, target=target,
        prediction="hold", torso_prior=pred["torso"],
        valid=bool(rec["valid"]), reasons=list(rec["reasons"]),
        cp_err_max=cp, base_dx=round(base_dx, 4), fell=bool(fell),
        confirmed=confirmed, n=int(len(Q)),
    )
    trace = os.path.join(
        ROOT, "results", "generalize_auto", "pitch_sign_traces", "J_tilt0_dt0.0005.npz"
    )
    os.makedirs(os.path.dirname(trace), exist_ok=True)
    np.savez(trace + ".tmp.npz", Q=Q, dt=np.array(0.02), scene=np.array(str(S["mjcf"])))
    os.replace(trace + ".tmp.npz", trace)
    json.dump(row, open(out + ".tmp", "w"), indent=1)
    os.replace(out + ".tmp", out)
    print(
        f"J tilt0 dt=0.0005 prediction=hold base_dx={base_dx:+.4f} cp={cp:.4f} "
        f"confirmed={confirmed} valid={row['valid']} fell={fell} reasons={row['reasons']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
