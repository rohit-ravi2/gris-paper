"""One place from above, with the welded box asked to stand upright.

Same lift-end start, same servo, same palm target as the on-base place.
The one change is the reach's existing orientation item: the box up axis,
frozen in the palm at the weld, is asked to point up. The three-step cell
is not run.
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
from engine import core, world as W
from tasks.reach import ReachTask
from engine import stack_light as SL

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_upright_via.json")
TRACE = os.path.join(ROOT, "results", "generalize_auto", "stack_upright_via_trace.npz")
TARGET = (0.2551, -0.2145, 0.7797)
AXIS = (-0.6510, -0.4730, 0.5936)
LEG = ("hip", "knee", "ankle")
ARM = ("waist", "shoulder", "elbow", "wrist")
PREDICTION = (
    "At the end of the place the box up axis is at least 0.95, "
    "and the palm ends within 3 cm of the reference palm."
)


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
    if not OUT.startswith(ROOT + os.sep) or not TRACE.startswith(ROOT + os.sep):
        raise SystemExit("output left the worktree")
    if abs(float(core.DT_OPT) - 0.001) > 1e-12:
        raise SystemExit(f"DT_OPT moved: {core.DT_OPT}")
    saved_trace = np.load(
        os.path.join(ROOT, "results", "generalize_auto", "stack_capcell_trace.npz"),
        allow_pickle=True)
    q_lift = np.asarray(saved_trace["Q"][149], float)
    scene_saved = str(saved_trace["scene"])
    objs, surfs, base, free = SL._scene((0.0, 0.0, 0.0))
    scene = W.build_scene("G1", objs, surfs)
    if scene != scene_saved:
        raise SystemExit(f"scene changed: {scene}")
    task = ReachTask("G1", scene=scene, objects=objs, surfaces=surfs)
    orient = [dict(body="palm", axis=[float(x) for x in AXIS], target=[0.0, 0.0, 1.0], k=4.0)]
    demand = dict(task.demand_default(), target_world=[float(x) for x in TARGET], tol=0.06,
                  hold=0.15, release_at_end=True, omega_servo=120.0, trunk_cap=0.0,
                  approach="above", held=["free"], orient=orient)
    S = task.plant(demand, dt=core.DT_OPT)
    if abs(float(S["m"].opt.timestep) - 0.001) > 1e-12:
        raise SystemExit(f"timestep {S['m'].opt.timestep}")
    if q_lift.shape != (S["m"].nq,):
        raise SystemExit(f"qpos length {q_lift.shape}")
    m0 = S["m"]
    d0 = mujoco.MjData(m0)
    d0.qpos[:] = q_lift
    mujoco.mj_forward(m0, d0)
    palm = int(S["site"])
    box_id = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "free")
    base_id = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "base")
    dist0 = float(np.linalg.norm(d0.site_xpos[palm] - d0.xpos[box_id]))
    base0 = d0.xpos[base_id][:2].copy()
    if dist0 > 0.10:
        raise SystemExit(f"held box would be teleported: {dist0}")
    wd0 = task.world(S)
    if wd0.fingers or "free" not in wd0.eq:
        raise SystemExit("weld missing or fingers present")
    stiff = float(core.landing_controller(S, "G1")[0].p["stiff"])
    if abs(stiff - 368.13313409671275) > 1e-6:
        raise SystemExit(f"stiff moved: {stiff}")
    n = task.n_params(S, demand)
    z0 = np.zeros(n)
    z0[-1] = (1.0 - 0.87) / 0.3
    ya = int(m0.jnt_qposadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, "waist_yaw_joint")])
    omega = {"leg": stiff, "arm": 120.0}
    models = {}
    seen = {"trace": [], "next_tr": 0.0}

    def install(m, S_):
        Minv = S_["Minv_key"]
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

    def observe(t, d, S_):
        m = S_["m"]
        key = id(m)
        if key not in models:
            models[key] = (m, {a: _save(m, a) for a in range(m.nu) if _class(_joint_name(m, a))})
        install(m, S_)
        if t + 1e-9 < seen["next_tr"]:
            return
        seen["trace"].append(np.array(d.qpos))
        seen["next_tr"] = float(t) + 0.02

    with core.handoff(S, q_lift, np.zeros(S["m"].nv)):
        if not np.allclose(S["q_settled"], q_lift):
            raise SystemExit("handoff did not take")
        ref = task.ref(S, demand)
        if not np.allclose(S["q_settled"], q_lift):
            raise SystemExit("the reference lookup wiped the handoff")
        Qref = np.asarray(ref["Q"], float)
        ia = min(int(float(ref["takeoff_ref"]) * ref["fps"]), len(Qref) - 1)
        yaw_max = float(np.max(np.abs(Qref[:, ya] - Qref[0, ya])))
        miss = float(ref["miss"])
        via = ref.get("via")
        print(f"REF miss={miss:.4f} yaw_max={yaw_max:.4f} via={via} legs={ref.get('legs')}",
              flush=True)
        dm = mujoco.MjData(m0)
        dm.qpos[:] = Qref[ia]
        mujoco.mj_forward(m0, dm)
        ref_palm = dm.site_xpos[palm].copy()
        ref_up = float((dm.site_xmat[palm].reshape(3, 3) @ np.asarray(AXIS, float))[2])
        print(f"REF up={ref_up:.4f}", flush=True)
        if via is None or float(np.asarray(via, float)[2]) < 0.84 or miss > 0.02 or yaw_max > 1e-3 or ref.get("legs") or ref_up < 0.95:
            raise SystemExit("reference is not the upright via prior; rollout does not start")
        p = task.unpack(S, demand, z0)
        try:
            rec = task.rollout(S, demand, p, ctrl_fn=observe)
        finally:
            for m, saved in models.values():
                _restore(m, saved)
    q, v = rec["extra"]["final_state"]
    d1 = mujoco.MjData(m0)
    d1.qpos[:] = q
    mujoco.mj_forward(m0, d1)
    end_palm = d1.site_xpos[palm].copy()
    base1 = d1.xpos[base_id][:2].copy()
    palm_err = float(np.linalg.norm(end_palm - ref_palm))
    travel = float(np.linalg.norm(base1 - base0))
    box_up = float(d1.xmat[box_id].reshape(3, 3)[2, 2])
    holds = bool(box_up >= 0.95 and palm_err <= 0.03)
    grade = SL._grade(task, S, q, v)
    out = dict(
        prediction=PREDICTION,
        prediction_holds=holds,
        kept=False,
        target=[float(x) for x in TARGET],
        ref_miss=miss,
        ref_yaw_max=yaw_max,
        via=[round(float(x), 4) for x in np.asarray(via, float)],
        palm_err=palm_err,
        box_up=box_up,
        ref_box_up=ref_up,
        base_travel=travel,
        ref_palm=[round(float(x), 4) for x in ref_palm],
        end_palm=[round(float(x), 4) for x in end_palm],
        base_start=[round(float(x), 4) for x in base0],
        base_end=[round(float(x), 4) for x in base1],
        valid=bool(rec["valid"]),
        reasons=list(rec["reasons"]),
        grade=grade,
        dist0=round(dist0, 4),
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w"), indent=1, default=float)
    os.replace(OUT + ".tmp", OUT)
    tr = np.asarray(seen["trace"], float)
    np.savez(TRACE + ".tmp.npz", Q=tr, dt=np.array(0.02), scene=np.array(scene))
    os.replace(TRACE + ".tmp.npz", TRACE)
    print(
        f"UPRIGHT holds={holds} box_up={box_up:.4f} travel={travel:.4f} palm_err={palm_err:.4f} "
        f"grade_ok={grade['ok']} dxy={grade['dxy']:.3f} gap={grade['gap']:.3f}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
