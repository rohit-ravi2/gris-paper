"""First reach of the closed light-stack cell. Knee command against knee angle.

Not a new grade. Same scene, same demand, same prior. One step only.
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

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_knee.json")
SERIES_PEL = 0.3439


def _aid(m, jname):
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid < 0:
        raise SystemExit(f"missing {jname}")
    hits = [a for a in range(m.nu) if int(m.actuator_trnid[a][0]) == jid]
    if len(hits) != 1:
        raise SystemExit(f"{jname} actuators {hits}")
    return jid, hits[0], int(m.jnt_qposadr[jid])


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

    seen = {"samples": [], "next": 0.0, "pel": None}

    def observe(step_i, phase, t, d, S_):
        if step_i != 0 or phase != "primary":
            return
        if t + 1e-9 < seen["next"]:
            return
        m = S_["m"]
        floor = int(S_["floor"])
        feet = [set(S_["feet"][0]), set(S_["feet"][1])]
        ff = [0.0, 0.0]
        for ci in range(d.ncon):
            c = d.contact[ci]
            pair = (int(c.geom1), int(c.geom2))
            if floor not in pair:
                continue
            other = pair[1] if pair[0] == floor else pair[0]
            fv = np.zeros(6)
            mujoco.mj_contactForce(m, d, ci, fv)
            for i_f in (0, 1):
                if other in feet[i_f]:
                    ff[i_f] += float(fv[0])
        pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        row = dict(t=round(float(t), 4), pel_z=round(float(d.xpos[pel][2]), 4),
                   foot_n=[round(ff[0], 2), round(ff[1], 2)])
        for name in ("right_knee_joint", "left_knee_joint", "waist_pitch_joint"):
            _jid, aid, qad = _aid(m, name)
            row[name] = round(float(d.qpos[qad]), 4)
            row[name + "_cmd"] = round(float(d.ctrl[aid]), 4)
        seen["samples"].append(row)
        if seen["pel"] is None and t >= 0.30 - 1e-9:
            seen["pel"] = row
        seen["next"] = float(t) + 0.01

    C.run_sequence("G1", [dict(task=task, demand=d1, z=z0)], settle_T=0,
                   adapt_iters=0, freeze_T=0, dt=core.DT_OPT, observe=observe)
    pel = seen["pel"]
    if pel is None:
        raise SystemExit("no sample at 0.30 s")
    settled = None
    for row in seen["samples"]:
        if row["t"] <= 1e-9:
            settled = row
            break
    if settled is None:
        raise SystemExit("no sample at the start")
    early = [r for r in seen["samples"] if 0.02 - 1e-9 <= r["t"] <= 0.20 + 1e-9]
    if len(early) < 10:
        raise SystemExit("not enough early samples")
    feet_hold = all(r["foot_n"][0] > 20.0 and r["foot_n"][1] > 20.0 for r in early)
    knee_flex = pel["right_knee_joint"] >= settled["right_knee_joint"] + 0.20
    cmd_holds = abs(pel["right_knee_joint_cmd"] - settled["right_knee_joint"]) <= 0.05
    pel_match = abs(pel["pel_z"] - SERIES_PEL) <= 0.01
    holds = bool(pel_match and knee_flex and cmd_holds and feet_hold)
    out = dict(
        prediction=(
            "At 0.30 s the pelvis matches the recorded replay within 1 cm, the right "
            "knee is at least 0.20 rad past its settled angle, the knee command is "
            "within 0.05 rad of that settled angle, and from 0.02 s through 0.20 s "
            "each foot carries more than 20 N."
        ),
        prediction_holds=holds,
        kept=False,
        pel_match=pel_match,
        knee_flex=knee_flex,
        cmd_holds=cmd_holds,
        feet_hold=feet_hold,
        settled_knee=settled["right_knee_joint"],
        at_030=pel,
        n_early=len(early),
        samples=seen["samples"],
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(
        f"KNEE holds={holds} pel_match={pel_match} flex={knee_flex} cmd={cmd_holds} "
        f"feet={feet_hold} knee={pel['right_knee_joint']:.3f} "
        f"cmdv={pel['right_knee_joint_cmd']:.3f} pel={pel['pel_z']:.3f}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
