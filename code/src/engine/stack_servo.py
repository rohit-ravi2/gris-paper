"""Put the declared leg servo on the closed stack's first reach.

The knee and waist actuators were unit-gain motors. This installs the
balance controller's existing stiff gain on the leg joints, and the closed
stack's arm servo of 120 on the waist and the arm. Not a new gain. Not a
stack grade.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import mujoco
import branch_i as BI
from engine import compose as C, core, world as W
from tasks.reach import ReachTask
from engine import stack_light as SL

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_servo.json")
LEG = ("hip", "knee", "ankle")
ARM = ("waist", "shoulder", "elbow", "wrist")


def _joint_name(m, a):
    jid = int(m.actuator_trnid[a][0])
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""


def _class(name):
    if any(k in name for k in LEG):
        return "leg"
    if any(k in name for k in ARM):
        return "arm"
    return None


def _save(m, a):
    return (int(m.actuator_gaintype[a]), np.array(m.actuator_gainprm[a]),
            int(m.actuator_biastype[a]), np.array(m.actuator_biasprm[a]),
            np.array(m.actuator_ctrlrange[a]), np.array(m.actuator_forcerange[a]),
            int(m.actuator_ctrllimited[a]), int(m.actuator_forcelimited[a]))


def _restore(m, saved):
    for a, (gt, gp, bt, bp, cr, fr, cl, fl) in saved.items():
        m.actuator_gaintype[a] = gt
        m.actuator_gainprm[a][:] = gp
        m.actuator_biastype[a] = bt
        m.actuator_biasprm[a][:] = bp
        m.actuator_ctrlrange[a][:] = cr
        m.actuator_forcerange[a][:] = fr
        m.actuator_ctrllimited[a] = cl
        m.actuator_forcelimited[a] = fl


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
    stiff = float(core.landing_controller(S0, "G1")[0].p["stiff"])
    if not np.isfinite(stiff) or stiff <= 0:
        raise SystemExit(f"stiff {stiff}")
    omega = {"leg": stiff, "arm": 120.0}
    state = {"saved": None, "m": None, "at05": None, "at30": None}

    def install(m, S):
        Minv = S["Minv_key"]
        for a in range(m.nu):
            kind = _class(_joint_name(m, a))
            if kind is None:
                continue
            jid = int(m.actuator_trnid[a][0])
            dof = int(m.jnt_dofadr[jid])
            ieff = 1.0 / float(Minv[dof, dof])
            om = omega[kind]
            kp = om * om * ieff
            tau = float(m.actuator_forcerange[a][1])
            if tau <= 0:
                tau = float(S["jarr"]["tau"][0])
            BI._as_servo(m, a, kp, 2.0 * np.sqrt(kp * ieff), tau)

    def observe(step_i, phase, t, d, S_):
        if step_i != 0 or phase != "primary":
            return
        m = S_["m"]
        if state["saved"] is None:
            state["m"] = m
            state["saved"] = {a: _save(m, a) for a in range(m.nu) if _class(_joint_name(m, a))}
        install(m, S_)
        if state["at05"] is None and t >= 0.05 - 1e-9:
            aid = next(a for a in range(m.nu) if _joint_name(m, a) == "right_knee_joint")
            qad = int(m.jnt_qposadr[int(m.actuator_trnid[aid][0])])
            pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
            state["at05"] = dict(t=float(t), kp=float(m.actuator_gainprm[aid][0]),
                                 q=float(d.qpos[qad]), cmd=float(d.ctrl[aid]),
                                 pel_z=float(d.xpos[pel][2]))
        if state["at30"] is None and t >= 0.30 - 1e-9:
            aid = next(a for a in range(m.nu) if _joint_name(m, a) == "right_knee_joint")
            qad = int(m.jnt_qposadr[int(m.actuator_trnid[aid][0])])
            pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
            state["at30"] = dict(t=float(t), q=float(d.qpos[qad]), cmd=float(d.ctrl[aid]),
                                 pel_z=float(d.xpos[pel][2]),
                                 kp=float(m.actuator_gainprm[aid][0]))

    try:
        C.run_sequence("G1", [dict(task=task, demand=d1, z=z0)], settle_T=0,
                       adapt_iters=0, freeze_T=0, dt=core.DT_OPT, observe=observe)
    finally:
        if state["saved"] is not None:
            _restore(state["m"], state["saved"])
    if state["at05"] is None or state["at30"] is None:
        raise SystemExit("missing sample")
    a5, a30 = state["at05"], state["at30"]
    holds = bool(a5["kp"] > 100.0 and abs(a30["q"] - a30["cmd"]) <= 0.05 and a30["pel_z"] >= 0.70)
    out = dict(
        prediction=(
            "With the existing leg stiffness and the closed arm servo installed on "
            "the named joints, at 0.05 s the right-knee gain is above 100, and at "
            "0.30 s the knee is within 0.05 rad of its command and the pelvis is "
            "at least 0.70 m up."
        ),
        prediction_holds=holds,
        kept=False,
        stiff=stiff,
        arm_omega=120.0,
        at_005=a5,
        at_030=a30,
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(
        f"SERVO holds={holds} stiff={stiff:.3f} kp05={a5['kp']:.1f} "
        f"q30={a30['q']:.3f} cmd30={a30['cmd']:.3f} pel30={a30['pel_z']:.3f}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
