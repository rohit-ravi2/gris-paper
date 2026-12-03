"""First reach with the declared servo. Does the hand approach while the feet are loaded?

Same install as the cell that just failed the stack grade. One step. Not a new gain.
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

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_servo_stance.json")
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


def _aid(m, name):
    hits = [a for a in range(m.nu) if _joint_name(m, a) == name]
    if len(hits) != 1:
        raise SystemExit(f"{name} {hits}")
    return hits[0]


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
    stiff = float(core.landing_controller(S0, "G1")[0].p["stiff"])
    if abs(stiff - 368.13313409671275) > 1e-6:
        raise SystemExit(f"stiff moved: {stiff}")
    omega = {"leg": stiff, "arm": 120.0}
    models = {}
    seen = {"samples": [], "next": 0.0, "trace": [], "next_tr": 0.0}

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
            tau = float(max(m.actuator_forcerange[a][1], 1e-6))
            BI._as_servo(m, a, kp, 2.0 * np.sqrt(kp * ieff), tau)

    def observe(step_i, phase, t, d, S_):
        if step_i != 0 or phase != "primary":
            return
        m = S_["m"]
        key = id(m)
        if key not in models:
            models[key] = (m, {a: _save(m, a) for a in range(m.nu) if _class(_joint_name(m, a))})
        install(m, S_)
        if t + 1e-9 >= seen["next_tr"]:
            seen["trace"].append(np.array(d.qpos))
            seen["next_tr"] = float(t) + 0.02
        if t + 1e-9 < seen["next"]:
            return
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
        free_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "free")
        knee = _aid(m, "right_knee_joint")
        sh = _aid(m, "right_shoulder_pitch_joint")
        kq = int(m.jnt_qposadr[int(m.actuator_trnid[knee][0])])
        sq = int(m.jnt_qposadr[int(m.actuator_trnid[sh][0])])
        seen["samples"].append(dict(
            t=round(float(t), 4),
            pel_z=round(float(d.xpos[pel][2]), 4),
            palm_free=round(float(np.linalg.norm(d.site_xpos[int(S_["site"])] - d.xpos[free_id])), 4),
            foot_n=[round(ff[0], 2), round(ff[1], 2)],
            knee_q=round(float(d.qpos[kq]), 4),
            knee_cmd=round(float(d.ctrl[knee]), 4),
            shoulder_q=round(float(d.qpos[sq]), 4),
            shoulder_cmd=round(float(d.ctrl[sh]), 4),
        ))
        seen["next"] = float(t) + 0.05

    try:
        res = C.run_sequence("G1", [dict(task=task, demand=d1, z=z0)], settle_T=0,
                             adapt_iters=0, freeze_T=0, dt=core.DT_OPT, observe=observe)
    finally:
        for m, saved in models.values():
            _restore(m, saved)
    samples = seen["samples"]
    if not samples or samples[0]["t"] > 1e-9:
        raise SystemExit("no start sample")
    start = samples[0]["palm_free"]
    loaded = [s for s in samples if s["foot_n"][0] > 1.0 and s["foot_n"][1] > 1.0]
    best = min(loaded, key=lambda s: s["palm_free"]) if loaded else None
    holds = bool(best is not None and best["palm_free"] <= start - 0.05)
    out = dict(
        prediction=(
            "While both feet carry more than 1 N, the palm gets at least 5 cm closer "
            "to the free box than it was at the start."
        ),
        prediction_holds=holds,
        kept=False,
        start_palm_free=start,
        best_loaded=best,
        reasons=res["steps"][0]["reasons"],
        samples=samples,
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)
    tr = np.asarray(seen["trace"], float)
    np.savez(os.path.join(ROOT, "results", "generalize_auto", "stack_servo_stance_trace.npz"),
             Q=tr, dt=np.array(0.02), scene=np.array(scene))
    print(
        f"STANCE holds={holds} start={start:.3f} best={None if best is None else round(best['palm_free'], 3)} "
        f"t={None if best is None else best['t']} reasons={res['steps'][0]['reasons']}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
