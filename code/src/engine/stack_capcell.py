"""One nominal stack cell on the yaw-capped prior.

The derived place point, 1 ms, the declared servo, trunk_cap 0 on every
reach, and the same turnaround weld. The nudge arm is not run. The shifted
cell is not run. reach.py is not edited. A pass on this cell does not
replace the closed 0 of 4.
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

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_capcell.json")
TRACE = os.path.join(ROOT, "results", "generalize_auto", "stack_capcell_trace.npz")
LEG = ("hip", "knee", "ankle")
ARM = ("waist", "shoulder", "elbow", "wrist")
MASK = 0.061
RISE = 0.002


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
    ReachTask._plant_orig = ReachTask.plant
    ReachTask.plant = SL._plant
    objs, surfs, base, free = SL._scene((0.0, 0.0, 0.0))
    scene = W.build_scene("G1", objs, surfs)
    task = ReachTask("G1", scene=scene, objects=objs, surfaces=surfs)
    place, lift, _rules = SL._targets(base, free)
    d1 = dict(task.demand_default(), target_object="free", tol=0.03, hold=0.15,
              grasp_on_reach="free", omega_servo=120.0, trunk_cap=0.0)
    d_lift = dict(task.demand_default(), target_object="free", offset=[float(x) for x in lift],
                  tol=0.05, hold=0.15, omega_servo=120.0, trunk_cap=0.0)
    d2 = dict(task.demand_default(), target_world=[float(x) for x in place], tol=0.06, hold=0.15,
              release_at_end=True, omega_servo=120.0, trunk_cap=0.0)
    S0 = task.plant(d1, dt=core.DT_OPT)
    wd0 = task.world(S0)
    if wd0.fingers:
        raise SystemExit(f"finger joints present: {sorted(wd0.fingers)}")
    if "free" not in wd0.eq:
        raise SystemExit("grasp weld for free is missing")
    lean = SL._lean(S0, place)
    if lean["applied"]:
        raise SystemExit("the lean was applied")
    n = task.n_params(S0, d1)
    z0 = np.zeros(n)
    z0[-1] = (1.0 - 0.87) / 0.3
    stiff = float(core.landing_controller(S0, "G1")[0].p["stiff"])
    if abs(stiff - 368.13313409671275) > 1e-6:
        raise SystemExit(f"stiff moved: {stiff}")

    def _qadr(name):
        jid = mujoco.mj_name2id(S0["m"], mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise SystemExit(name)
        return int(S0["m"].jnt_qposadr[jid])

    ya, pa = _qadr("waist_yaw_joint"), _qadr("waist_pitch_joint")
    for name, dem in (("grasp", d1), ("lift", d_lift), ("place", d2)):
        ref = task.ref(S0, dem)
        Qref = np.asarray(ref["Q"], float)
        yaw_max = float(np.max(np.abs(Qref[:, ya] - Qref[0, ya])))
        miss = float(ref["miss"])
        pitch_max = float(np.max(Qref[:, pa]))
        if yaw_max > 1e-3 or miss > 0.02 or ref.get("legs"):
            raise SystemExit(f"{name} reference left the cap: yaw_max={yaw_max} miss={miss} legs={ref.get('legs')}")
        if name == "grasp" and pitch_max < 0.40:
            raise SystemExit(f"grasp pitch {pitch_max}")
        print(f"REF {name} miss={miss:.4f} yaw_max={yaw_max:.4f} pitch_max={pitch_max:.4f}", flush=True)
    omega = {"leg": stiff, "arm": 120.0}
    models = {}
    seen = {"trace": [], "next_tr": 0.0, "n_mask": 0, "min_h": None,
            "open": False, "first_open": None}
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
        if phase != "primary":
            return
        m = S_["m"]
        key = id(m)
        if key not in models:
            models[key] = (m, {a: _save(m, a) for a in range(m.nu) if _class(_joint_name(m, a))})
        install(m, S_)
        # Each step's clock restarts at 0. Reset the sample gate or the later steps are dropped.
        if step_i != seen.get("step", -1):
            seen["step"] = step_i
            seen["next_tr"] = 0.0
        if t + 1e-9 < seen["next_tr"]:
            return
        seen["trace"].append(np.array(d.qpos))
        seen["next_tr"] = float(t) + 0.02

    W.World.palm_dist = palm_dist
    try:
        res = C.run_sequence(
            "G1",
            [dict(task=task, demand=d1, z=z0),
             dict(task=task, demand=d_lift, z=z0),
             dict(task=task, demand=d2, z=z0)],
            settle_T=0, adapt_iters=0, freeze_T=0, dt=core.DT_OPT, observe=observe)
    finally:
        W.World.palm_dist = orig_palm
        for m, saved in models.values():
            _restore(m, saved)
    if res.get("final_state") is None:
        raise SystemExit("no final state")
    q, v = res["final_state"]
    grade = SL._grade(task, S0, q, v)
    holds = bool(grade["ok"])
    steps = [dict(valid=s["valid"], reasons=s["reasons"]) for s in res["steps"]]
    out = dict(
        prediction="The closed stack grade passes on this one nominal cell.",
        prediction_holds=holds,
        kept=False,
        grade=grade,
        steps=steps,
        n_mask=int(seen["n_mask"]),
        first_open=seen["first_open"],
        place=[round(float(x), 4) for x in place],
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w"), indent=1, default=float)
    os.replace(OUT + ".tmp", OUT)
    tr = np.asarray(seen["trace"], float)
    np.savez(TRACE + ".tmp.npz", Q=tr, dt=np.array(0.02), scene=np.array(scene))
    os.replace(TRACE + ".tmp.npz", TRACE)
    print(
        f"CAPCELL holds={holds} ok={grade['ok']} dxy={grade['dxy']:.3f} "
        f"gap={grade['gap']:.3f} up={grade['up']:.2f} n_mask={seen['n_mask']} "
        f"reasons={[s['reasons'] for s in steps]}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
