"""Knee torque at 0.05 s on the closed light-stack first reach.

Not a new grade. Same scene and the same demand as the knee replay.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import mujoco
from engine import compose as C, core, world as W
from tasks.reach import ReachTask
from engine import stack_light as SL

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_tau.json")


def _joint(m, name):
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise SystemExit(f"missing {name}")
    hits = [a for a in range(m.nu) if int(m.actuator_trnid[a][0]) == jid]
    if len(hits) != 1:
        raise SystemExit(f"{name} actuators {hits}")
    return hits[0], int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid])


def _snap(m, d, name):
    aid, qad, dof = _joint(m, name)
    kp = float(m.actuator_gainprm[aid][0])
    kv = -float(m.actuator_biasprm[aid][2])
    tau = float(m.actuator_forcerange[aid][1])
    q = float(d.qpos[qad])
    cmd = float(d.ctrl[aid])
    qv = float(d.qvel[dof])
    raw = kp * (cmd - q) - kv * qv
    applied = float(d.actuator_force[aid])
    return dict(joint=name, q=q, cmd=cmd, qvel=qv, kp=kp, kv=kv, tau=tau,
                raw=raw, applied=applied)


def main():
    if not OUT.startswith(ROOT + os.sep):
        raise SystemExit("output left the worktree")
    ReachTask._plant_orig = ReachTask.plant
    ReachTask.plant = SL._plant
    objs, surfs, _base, _free = SL._scene((0.0, 0.0, 0.0))
    scene = W.build_scene("G1", objs, surfs)
    task = ReachTask("G1", scene=scene, objects=objs, surfaces=surfs)
    d1 = dict(task.demand_default(), target_object="free", tol=0.03, hold=0.15,
              grasp_on_reach="free", omega_servo=120.0)
    S0 = task.plant(d1, dt=core.DT_OPT)
    n = task.n_params(S0, d1)
    z0 = np.zeros(n)
    z0[-1] = (1.0 - 0.87) / 0.3
    if abs(float(S0["m"].opt.timestep) - 0.001) > 1e-12:
        raise SystemExit("timestep is not 1 ms")
    seen = {"row": None}

    def observe(step_i, phase, t, d, S_):
        if step_i != 0 or phase != "primary" or seen["row"] is not None:
            return
        if t < 0.05 - 1e-9:
            return
        m = S_["m"]
        seen["row"] = dict(t=float(t), knee=_snap(m, d, "right_knee_joint"),
                           waist=_snap(m, d, "waist_pitch_joint"))

    C.run_sequence("G1", [dict(task=task, demand=d1, z=z0)], settle_T=0,
                   adapt_iters=0, freeze_T=0, dt=core.DT_OPT, observe=observe)
    row = seen["row"]
    if row is None:
        raise SystemExit("no sample at 0.05 s")
    k = row["knee"]
    asks = abs(k["raw"]) > k["tau"]
    at_limit = abs(abs(k["applied"]) - k["tau"]) <= 0.05 * max(k["tau"], 1e-9)
    holds = bool(asks and at_limit and (k["q"] - k["cmd"]) > 0.05)
    out = dict(
        prediction=(
            "At 0.05 s the right knee is more than 0.05 rad past its command, the "
            "gains ask for a torque past the actuator limit, and the applied force "
            "is at that limit."
        ),
        prediction_holds=holds,
        kept=False,
        asks_past_limit=bool(asks),
        at_limit=bool(at_limit),
        row=row,
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(
        f"TAU holds={holds} q-cmd={k['q'] - k['cmd']:.4f} raw={k['raw']:.2f} "
        f"applied={k['applied']:.2f} tau={k['tau']:.2f} kp={k['kp']:.1f} kv={k['kv']:.2f}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
