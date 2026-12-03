"""One place that asks the balance law to hold the reference torso tilt.

Grasp and lift match the upright cell. The place target rule is the same.
The only change is demand tilt_ref True on the place. That flag already
exists: False holds the torso vertical and the hip term can pitch the
pelvis. This does not replace the closed 0 of 4. reach.py is not edited.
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

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_tilt_place.json")
TRACE = os.path.join(ROOT, "results", "generalize_auto", "stack_tilt_place_trace.npz")
LEG = ("hip", "knee", "ankle")
ARM = ("waist", "shoulder", "elbow", "wrist")
MASK = 0.061
RISE = 0.002
PREDICTION = (
    "On the place, the peak pelvis pitch against the lift-end quaternion "
    "is under 0.08 rad."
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
    if ReachTask.plant is SL._plant:
        raise SystemExit("the wiping plant is installed")
    objs, surfs, base, free = SL._scene((0.0, 0.0, 0.0))
    scene = W.build_scene("G1", objs, surfs)
    task = ReachTask("G1", scene=scene, objects=objs, surfaces=surfs)
    place_nom, lift, _rules = SL._targets(base, free)
    d1 = dict(task.demand_default(), target_object="free", tol=0.03, hold=0.15,
              grasp_on_reach="free", omega_servo=120.0, trunk_cap=0.0)
    d_lift = dict(task.demand_default(), target_object="free", offset=[float(x) for x in lift],
                  tol=0.05, hold=0.15, omega_servo=120.0, trunk_cap=0.0)
    S = task.plant(d1, dt=core.DT_OPT)
    if abs(float(S["m"].opt.timestep) - 0.001) > 1e-12:
        raise SystemExit(f"timestep {S['m'].opt.timestep}")
    wd0 = task.world(S)
    if wd0.fingers or "free" not in wd0.eq:
        raise SystemExit("weld missing or fingers present")
    lean = SL._lean(S, place_nom)
    if lean["applied"]:
        raise SystemExit("the lean was applied")
    stiff = float(core.landing_controller(S, "G1")[0].p["stiff"])
    if abs(stiff - 368.13313409671275) > 1e-6:
        raise SystemExit(f"stiff moved: {stiff}")
    n = task.n_params(S, d1)
    z0 = np.zeros(n)
    z0[-1] = (1.0 - 0.87) / 0.3
    m0 = S["m"]
    ya = int(m0.jnt_qposadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, "waist_yaw_joint")])
    pa = int(m0.jnt_qposadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")])
    omega = {"leg": stiff, "arm": 120.0}
    models = {}
    seen = {"trace": [], "next_tr": 0.0, "n_mask": 0, "min_h": None,
            "open": False, "first_open": None}
    steps = []
    orig_palm = W.World.palm_dist

    def palm_dist(self, d, name):
        dist = float(orig_palm(self, d, name))
        if name != "free" or name not in self.bid:
            return dist
        palm = np.asarray(d.site_xpos[self.palm], float)
        box = np.asarray(d.xpos[self.bid[name]], float)
        horiz = float(np.linalg.norm(palm[:2] - box[:2]))
        top = float(box[2] + SL.FREE_HALF)
        if float(palm[2]) >= top - 1e-9:
            if seen["min_h"] is None or horiz < seen["min_h"]:
                seen["min_h"] = horiz
            if (not seen["open"] and seen["min_h"] <= float(SL.FREE_HALF) + 1e-12
                    and horiz >= seen["min_h"] + RISE):
                seen["open"] = True
                seen["first_open"] = dict(
                    dist=round(dist, 4), horiz=round(horiz, 4),
                    min_h=round(float(seen["min_h"]), 4),
                    palm_z=round(float(palm[2]), 4),
                    box=[round(float(x), 4) for x in box],
                )
        if not seen["open"] and dist <= 0.06 + 1e-12:
            seen["n_mask"] += 1
            return MASK
        return dist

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

    def write(doc):
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(doc, open(OUT + ".tmp", "w"), indent=1, default=float)
        os.replace(OUT + ".tmp", OUT)
        tr = np.asarray(seen["trace"], float) if seen["trace"] else np.zeros((0, m0.nq))
        np.savez(TRACE + ".tmp.npz", Q=tr, dt=np.array(0.02), scene=np.array(scene))
        os.replace(TRACE + ".tmp.npz", TRACE)
        print(
            f"CELL holds={doc['prediction_holds']} stopped={doc.get('stopped')} "
            f"grade_ok={None if not doc.get('grade') else doc['grade']['ok']}",
            flush=True,
        )
        print("wrote", OUT, flush=True)

    def ref_stats(ref):
        Qref = np.asarray(ref["Q"], float)
        yaw_max = float(np.max(np.abs(Qref[:, ya] - Qref[0, ya])))
        pitch_max = float(np.max(Qref[:, pa]))
        return Qref, yaw_max, float(ref["miss"]), pitch_max

    def step_row(name, rec):
        ex = rec["extra"]
        return dict(name=name, valid=bool(rec["valid"]), reasons=list(rec["reasons"]),
                    cp_err_max=float(ex.get("cp_err_max", -1)),
                    held_after=list(ex.get("held_after") or []))

    def run_step(demand, q, v):
        ctx = core.handoff(S, q, v) if q is not None else _null()
        seen["next_tr"] = 0.0
        with ctx:
            if q is not None and not np.allclose(S["q_settled"], q):
                write(dict(prediction=PREDICTION, prediction_holds=False, kept=False,
                           stopped="handoff did not take", steps=steps,
                           n_mask=int(seen["n_mask"]), first_open=seen["first_open"]))
                raise SystemExit("handoff did not take")
            ref = task.ref(S, demand)
            if q is not None and not np.allclose(S["q_settled"], q):
                write(dict(prediction=PREDICTION, prediction_holds=False, kept=False,
                           stopped="the reference lookup wiped the handoff", steps=steps,
                           n_mask=int(seen["n_mask"]), first_open=seen["first_open"]))
                raise SystemExit("the reference lookup wiped the handoff")
            p = task.unpack(S, demand, z0)
            try:
                rec = task.rollout(S, demand, p, ctrl_fn=observe)
            finally:
                for m, saved in models.values():
                    _restore(m, saved)
        return ref, rec

    # Grasp reference from the stance. No task rollout yet.
    ref_g = task.ref(S, d1)
    Qg, yaw_g, miss_g, pitch_g = ref_stats(ref_g)
    print(f"REF grasp miss={miss_g:.4f} yaw_max={yaw_g:.4f} pitch_max={pitch_g:.4f} legs={ref_g.get('legs')}",
          flush=True)
    if yaw_g > 1e-3 or miss_g > 0.02 or ref_g.get("legs") or pitch_g < 0.40:
        raise SystemExit("grasp reference left the cap; rollout does not start")

    W.World.palm_dist = palm_dist
    try:
        _ref, rec_g = run_step(d1, None, None)
    finally:
        W.World.palm_dist = orig_palm
    steps.append(step_row("grasp", rec_g))
    held = list(rec_g["extra"].get("held_after") or [])
    q, v = rec_g["extra"]["final_state"]
    if "free" not in held:
        write(dict(prediction=PREDICTION, prediction_holds=False, kept=False, stopped="grasp did not hold the box",
                   steps=steps, n_mask=int(seen["n_mask"]), first_open=seen["first_open"]))
        return

    d_lift = dict(d_lift, held=held)
    with core.handoff(S, q, v):
        if not np.allclose(S["q_settled"], q):
            write(dict(prediction=PREDICTION, prediction_holds=False, kept=False,
                       stopped="handoff did not take", steps=steps,
                       n_mask=int(seen["n_mask"]), first_open=seen["first_open"]))
            raise SystemExit("handoff did not take")
        ref_l = task.ref(S, d_lift)
        if not np.allclose(S["q_settled"], q):
            write(dict(prediction=PREDICTION, prediction_holds=False, kept=False,
                       stopped="the reference lookup wiped the handoff", steps=steps,
                       n_mask=int(seen["n_mask"]), first_open=seen["first_open"]))
            raise SystemExit("the reference lookup wiped the handoff")
    _Ql, yaw_l, miss_l, _pitch_l = ref_stats(ref_l)
    print(f"REF lift miss={miss_l:.4f} yaw_max={yaw_l:.4f} legs={ref_l.get('legs')}", flush=True)
    if yaw_l > 1e-3 or miss_l > 0.02 or ref_l.get("legs"):
        write(dict(prediction=PREDICTION, prediction_holds=False, kept=False,
                   stopped="lift reference left the cap", steps=steps,
                   n_mask=int(seen["n_mask"]), first_open=seen["first_open"],
                   lift_miss=miss_l, lift_yaw_max=yaw_l))
        return
    W.World.palm_dist = palm_dist
    try:
        _ref, rec_l = run_step(d_lift, q, v)
    finally:
        W.World.palm_dist = orig_palm
    steps.append(step_row("lift", rec_l))
    held = list(rec_l["extra"].get("held_after") or [])
    q, v = rec_l["extra"]["final_state"]
    if "free" not in held:
        write(dict(prediction=PREDICTION, prediction_holds=False, kept=False, stopped="lift let go of the box",
                   steps=steps, n_mask=int(seen["n_mask"]), first_open=seen["first_open"]))
        return

    palm = int(S["site"])
    box_id = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "free")
    base_id = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "base")
    dm = mujoco.MjData(m0)
    dm.qpos[:] = q
    mujoco.mj_forward(m0, dm)
    dist_lift = float(np.linalg.norm(dm.site_xpos[palm] - dm.xpos[box_id]))
    if dist_lift > 0.10:
        write(dict(prediction=PREDICTION, prediction_holds=False, kept=False,
                   stopped="held box would be teleported", dist_lift=dist_lift, steps=steps,
                   n_mask=int(seen["n_mask"]), first_open=seen["first_open"]))
        return
    Rw = dm.site_xmat[palm].reshape(3, 3).copy()
    rel = Rw.T @ (dm.xpos[box_id] - dm.site_xpos[palm])
    axis = (Rw.T @ dm.xmat[box_id].reshape(3, 3)) @ np.array([0.0, 0.0, 1.0])
    base_pos = dm.xpos[base_id].copy()
    Rbase = dm.xmat[base_id].reshape(3, 3).copy()
    box_goal = base_pos + Rbase @ np.array([0.0, 0.0, SL.BASE_HALF + SL.FREE_HALF])
    tgt1 = box_goal - Rw @ rel

    with core.handoff(S, q, v):
        if not np.allclose(S["q_settled"], q):
            write(dict(prediction=PREDICTION, prediction_holds=False, kept=False,
                       stopped="handoff did not take", steps=steps,
                       n_mask=int(seen["n_mask"]), first_open=seen["first_open"]))
            raise SystemExit("handoff did not take")
        d_kin = dict(task.demand_default(), target_world=[float(x) for x in tgt1], tol=0.06,
                     hold=0.15, omega_servo=120.0, trunk_cap=0.0, approach="above", held=["free"])
        ref1 = task.ref(S, d_kin)
        if not np.allclose(S["q_settled"], q):
            write(dict(prediction=PREDICTION, prediction_holds=False, kept=False,
                       stopped="the reference lookup wiped the handoff", steps=steps,
                       n_mask=int(seen["n_mask"]), first_open=seen["first_open"]))
            raise SystemExit("the reference lookup wiped the handoff")
        Q1, _yaw1, _miss1, _pitch1 = ref_stats(ref1)
        ia = min(int(float(ref1["takeoff_ref"]) * ref1["fps"]), len(Q1) - 1)
        dm.qpos[:] = Q1[ia]
        mujoco.mj_forward(m0, dm)
        Rarr = dm.site_xmat[palm].reshape(3, 3).copy()
        tgt2 = np.round(box_goal - Rarr @ rel, 4)
        axis_r = np.round(axis, 4)
        orient = [dict(body="palm", axis=[float(x) for x in axis_r], target=[0.0, 0.0, 1.0], k=4.0)]
        d2 = dict(task.demand_default(), target_world=[float(x) for x in tgt2], tol=0.06, hold=0.15,
                  release_at_end=True, omega_servo=120.0, trunk_cap=0.0, approach="above",
                  held=["free"], orient=orient, tilt_ref=True)
        ref2 = task.ref(S, d2)
        if not np.allclose(S["q_settled"], q):
            write(dict(prediction=PREDICTION, prediction_holds=False, kept=False,
                       stopped="the reference lookup wiped the handoff", steps=steps,
                       n_mask=int(seen["n_mask"]), first_open=seen["first_open"]))
            raise SystemExit("the reference lookup wiped the handoff")
        Q2, yaw2, miss2, _pitch2 = ref_stats(ref2)
        ia2 = min(int(float(ref2["takeoff_ref"]) * ref2["fps"]), len(Q2) - 1)
        dm.qpos[:] = Q2[ia2]
        mujoco.mj_forward(m0, dm)
        ref_up = float((dm.site_xmat[palm].reshape(3, 3) @ axis_r)[2])
        via = ref2.get("via")
        print(f"REF place miss={miss2:.4f} yaw_max={yaw2:.4f} via={via} legs={ref2.get('legs')} up={ref_up:.4f} "
              f"tgt={[float(x) for x in tgt2]}", flush=True)
        bad = (via is None or float(np.asarray(via, float)[2]) < 0.84 or miss2 > 0.02
               or yaw2 > 1e-3 or ref2.get("legs") or ref_up < 0.95)
    if bad:
        write(dict(prediction=PREDICTION, prediction_holds=False, kept=False,
                   stopped="place reference is not the upright via prior", steps=steps,
                   target=[float(x) for x in tgt2], axis=[float(x) for x in axis_r],
                   ref_miss=miss2, ref_yaw_max=yaw2, ref_box_up=ref_up,
                   via=None if via is None else [round(float(x), 4) for x in np.asarray(via, float)],
                   n_mask=int(seen["n_mask"]), first_open=seen["first_open"], dist_lift=round(dist_lift, 4)))
        return

    n_before = len(seen["trace"])
    _ref, rec_p = run_step(d2, q, v)
    steps.append(step_row("place", rec_p))
    q2, v2 = rec_p["extra"]["final_state"]
    d1s = mujoco.MjData(m0)
    d1s.qpos[:] = q2
    mujoco.mj_forward(m0, d1s)
    box_up = float(d1s.xmat[box_id].reshape(3, 3)[2, 2])
    grade = SL._grade(task, S, q2, v2)
    Qp = np.asarray(seen["trace"][n_before:], float)
    q_hold = np.asarray(q[3:7], float)
    peak = 0.0
    base_travel = 0.0
    b0 = None
    min_gap = 1.0
    for i in range(len(Qp)):
        d1s.qpos[:] = Qp[i]
        mujoco.mj_forward(m0, d1s)
        a = np.zeros(9); b = np.zeros(9)
        mujoco.mju_quat2Mat(a, q_hold)
        mujoco.mju_quat2Mat(b, np.asarray(Qp[i][3:7], float))
        R = a.reshape(3, 3).T @ b.reshape(3, 3)
        pitch = float(np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2])))
        peak = max(peak, abs(pitch))
        bp = d1s.xpos[base_id].copy()
        if b0 is None:
            b0 = bp[:2].copy()
        base_travel = max(base_travel, float(np.linalg.norm(bp[:2] - b0)))
        bx = d1s.xpos[box_id]
        gap = float((bx[2] - SL.FREE_HALF) - (bp[2] + SL.BASE_HALF))
        if np.linalg.norm(bx[:2] - bp[:2]) < 0.10:
            min_gap = min(min_gap, gap)
    holds = bool(len(Qp) > 10 and peak < 0.08)
    write(dict(
        prediction=PREDICTION, prediction_holds=holds, kept=False, stopped=None,
        tilt_ref=True, peak_pitch=round(peak, 4),
        base_travel=round(base_travel, 4), min_center_gap=round(float(min_gap), 4),
        target=[float(x) for x in tgt2], axis=[float(x) for x in axis_r],
        ref_miss=miss2, ref_yaw_max=yaw2, ref_box_up=ref_up,
        via=[round(float(x), 4) for x in np.asarray(via, float)],
        box_up=box_up, grade=grade, steps=steps,
        n_mask=int(seen["n_mask"]), first_open=seen["first_open"],
        dist_lift=round(dist_lift, 4),
        base_at_lift=[round(float(x), 4) for x in base_pos],
    ))


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
