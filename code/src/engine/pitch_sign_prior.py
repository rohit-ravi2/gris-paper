"""Prior torso pitch for four new reaches. No rollout.

The rule is fit on the two already scored priors. Above +0.30 rad
predicts a forward slide. Below 0 predicts the base stays. Between
those, no prediction. This does not roll out.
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

TARGETS = {
    "A": [0.45, -0.28, 0.90],
    "B": [0.40, -0.05, 0.90],
    "C": [0.32, 0.10, 0.88],
    "D": [0.36, 0.28, 0.90],
}
OUT = os.path.join(ROOT, "results", "generalize_auto", "pitch_sign_prior.json")


def predict(torso):
    if torso > 0.30:
        return "slide"
    if torso < 0.0:
        return "hold"
    return "none"


def one(name):
    target = TARGETS[name]
    task = ReachTask("G1")
    demand = dict(
        task.demand_default(),
        target_world=list(target),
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
    best, torso = 0.0, 0.0
    for q in Qr:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        z = d.xmat[tb].reshape(3, 3)[:, 2]
        tp = float(np.arctan2(z[0], z[2]))
        if abs(tp) >= best:
            best, torso = abs(tp), tp
    torso_r = round(torso, 4)
    pred = predict(torso_r)
    print(f"{name} torso={torso_r:+.4f} prediction={pred}", flush=True)
    return dict(name=name, target=list(target), torso=torso_r, prediction=pred)


def main():
    if not OUT.startswith(ROOT + os.sep):
        raise SystemExit("output left the worktree")
    if os.path.exists(OUT):
        raise SystemExit("prior file already exists")
    # one target per process, so the plant cache cannot cross
    if len(sys.argv) == 2:
        row = one(sys.argv[1])
        part = OUT.replace(".json", f"_{sys.argv[1]}.json")
        json.dump(row, open(part + ".tmp", "w"), indent=1)
        os.replace(part + ".tmp", part)
        return
    import subprocess
    rows = []
    for name in TARGETS:
        subprocess.check_call([sys.executable, os.path.abspath(__file__), name])
        part = OUT.replace(".json", f"_{name}.json")
        rows.append(json.load(open(part)))
    doc = dict(
        rule="torso > +0.30 slide; torso < 0 hold; otherwise none",
        rows=rows,
    )
    json.dump(doc, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
