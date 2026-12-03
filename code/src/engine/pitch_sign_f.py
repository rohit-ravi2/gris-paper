"""Prior torso pitch for one gap target. No rollout.

Same rule as pitch_sign_prior.py. The prediction uses only the peak.
The end pitch and the frame index are recorded and do not enter the rule.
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

TARGET = [0.33, 0.16, 0.88]
OUT = os.path.join(ROOT, "results", "generalize_auto", "pitch_sign_prior_F.json")


def predict(torso):
    if torso > 0.30:
        return "slide"
    if torso < 0.0:
        return "hold"
    return "none"


def main():
    if os.path.exists(OUT):
        raise SystemExit("prior already written")
    task = ReachTask("G1")
    demand = dict(
        task.demand_default(),
        target_world=list(TARGET),
        tol=0.06,
        hold=0.15,
        omega_servo=120.0,
        trunk_cap=0.0,
        approach="direct",
        tilt_ref=False,
    )
    S = task.plant(demand, dt=0.001)
    stiff = float(core.landing_controller(S, "G1")[0].p["stiff"])
    if abs(stiff - 368.13313409671275) > 1e-6:
        raise SystemExit(f"stiff moved: {stiff}")
    ref = task.ref(S, demand)
    Qr = np.asarray(ref["Q"], float)
    m = S["m"]
    d = mujoco.MjData(m)
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    best, torso, i_best = 0.0, 0.0, 0
    end_torso = 0.0
    for i, q in enumerate(Qr):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        z = d.xmat[tb].reshape(3, 3)[:, 2]
        tp = float(np.arctan2(z[0], z[2]))
        end_torso = tp
        if abs(tp) >= best:
            best, torso, i_best = abs(tp), tp, i
    torso_r = round(torso, 4)
    row = dict(
        name="F", target=list(TARGET), torso=torso_r, prediction=predict(torso_r),
        end_torso=round(end_torso, 4), peak_i=int(i_best),
    )
    trace = os.path.join(ROOT, "results", "generalize_auto", "pitch_sign_traces", "prior_F.npz")
    os.makedirs(os.path.dirname(trace), exist_ok=True)
    np.savez(trace + ".tmp.npz", Q=Qr, dt=np.array(0.01), scene=np.array(str(S["mjcf"])))
    os.replace(trace + ".tmp.npz", trace)
    json.dump(row, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(
        f"F torso={torso_r:+.4f} end={row['end_torso']:+.4f} "
        f"i={i_best} prediction={row['prediction']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
