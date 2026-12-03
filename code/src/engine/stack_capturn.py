"""Capped reach prior, weld offered at the turnaround.

The same prior with the weld withheld puts the palm 1.1 cm off the center
of the top face and 1.0 cm above it, and the feet stay loaded. The weld
stays masked until the horizontal offset has been inside the box half-width
and has started to grow. The rise and the half-width are the ones already
used. The cap is not changed.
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

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_capturn.json")
TRACE = os.path.join(ROOT, "results", "generalize_auto", "stack_capturn_trace.npz")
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


def _aid(m, name):
    hits = [a for a in range(m.nu) if _joint_name(m, a) == name]
    if len(hits) != 1:
        raise SystemExit(f"{name} {hits}")
    return hits[0]


def _qadr(m, name):
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise SystemExit(name)
    return int(m.jnt_qposadr[jid])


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
    objs, surfs, _base, _free = SL._scene((0.0, 0.0, 0.0))
    scene = W.build_scene("G1", objs, surfs)
    task = ReachTask("G1", scene=scene, objects=objs, surfaces=surfs)
    d1 = dict(task.demand_default(), target_object="free", tol=0.03, hold=0.15,
              grasp_on_reach="free", omega_servo=120.0, trunk_cap=0.0)
    S0 = task.plant(d1, dt=core.DT_OPT)
    wd0 = task.world(S0)
    if wd0.fingers:
        raise SystemExit(f"finger joints present: {sorted(wd0.fingers)}")
    if "free" not in wd0.eq:
        raise SystemExit("grasp weld for free is missing")
    n = task.n_params(S0, d1)
    z0 = np.zeros(n)
    z0[-1] = (1.0 - 0.87) / 0.3
    stiff = float(core.landing_controller(S0, "G1")[0].p["stiff"])
    if abs(stiff - 368.13313409671275) > 1e-6:
        raise SystemExit(f"stiff moved: {stiff}")
    ref = task.ref(S0, d1)
    Qref = np.asarray(ref["Q"], float)
    m0 = S0["m"]
    ya, pa = _qadr(m0, "waist_yaw_joint"), _qadr(m0, "waist_pitch_joint")
    yaw_max = float(np.max(np.abs(Qref[:, ya] - Qref[0, ya])))
    pitch_max = float(np.max(Qref[:, pa]))
    miss = float(ref["miss"])
    if yaw_max > 1e-3 or pitch_max < 0.40 or miss > 0.02 or ref.get("legs"):
        raise SystemExit(
            f"reference is not the capped prior: yaw_max={yaw_max} pitch_max={pitch_max} "
            f"miss={miss} legs={ref.get('legs')}"
        )
    print(
        f"REF miss={miss:.4f} yaw_max={yaw_max:.4f} pitch_max={pitch_max:.4f} legs={ref.get('legs')}",
        flush=True,
    )
    omega = {"leg": stiff, "arm": 120.0}
    models = {}
    seen = {"samples": [], "next": 0.0, "trace": [], "next_tr": 0.0,
            "n_mask": 0, "min_h": None, "open": False, "first_open": None}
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
                    dist=round(dist, 4),
                    horiz=round(horiz, 4),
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
        free_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "free")
        eid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_free")
        if eid < 0:
            raise SystemExit("grasp_free equality missing at rollout")
        yaw = _aid(m, "waist_yaw_joint")
        pitch = _aid(m, "waist_pitch_joint")
        yq = int(m.jnt_qposadr[int(m.actuator_trnid[yaw][0])])
        pq = int(m.jnt_qposadr[int(m.actuator_trnid[pitch][0])])
        palm = np.asarray(d.site_xpos[int(S_["site"])], float)
        box = np.asarray(d.xpos[free_id], float)
        seen["samples"].append(dict(
            t=round(float(t), 4),
            yaw_q=round(float(d.qpos[yq]), 4),
            yaw_cmd=round(float(d.ctrl[yaw]), 4),
            pitch_q=round(float(d.qpos[pq]), 4),
            pitch_cmd=round(float(d.ctrl[pitch]), 4),
            palm_free=round(float(np.linalg.norm(palm - box)), 4),
            horiz=round(float(np.linalg.norm(palm[:2] - box[:2])), 4),
            palm_z=round(float(palm[2]), 4),
            box=[round(float(x), 4) for x in box],
            welded=bool(d.eq_active[eid]),
            foot_n=[round(ff[0], 2), round(ff[1], 2)],
        ))
        seen["next"] = float(t) + 0.05

    W.World.palm_dist = palm_dist
    try:
        res = C.run_sequence("G1", [dict(task=task, demand=d1, z=z0)], settle_T=0,
                             adapt_iters=0, freeze_T=0, dt=core.DT_OPT, observe=observe)
    finally:
        W.World.palm_dist = orig_palm
        for m, saved in models.values():
            _restore(m, saved)
    samples = seen["samples"]
    if not samples or abs(samples[0]["t"]) > 1e-9:
        raise SystemExit("no start sample")
    window = [s for s in samples if 0.20 - 1e-9 <= s["t"] <= 0.60 + 1e-9]
    if len(window) < 5:
        raise SystemExit("not enough samples")
    best = min(samples, key=lambda s: s["palm_free"])
    welded = [s for s in samples if s["welded"]]
    start_box = np.asarray(samples[0]["box"], float)
    feet_ok = False
    box_move = None
    first = None
    if welded:
        first = welded[0]
        box_move = float(np.linalg.norm(np.asarray(first["box"], float) - start_box))
        after = [s for s in samples if first["t"] - 1e-9 <= s["t"] <= first["t"] + 0.20 + 1e-9]
        feet_ok = len(after) >= 3 and all(
            s["foot_n"][0] > 20.0 and s["foot_n"][1] > 20.0 for s in after)
        holds = bool(box_move <= 0.02 and first["horiz"] < 0.028 and feet_ok)
    else:
        holds = False
    out = dict(
        prediction="The weld engages with the box center still within 2 cm of the start and the horizontal offset under 0.028 m, and from that sample through the next 0.20 s both feet carry more than 20 N.",
        prediction_holds=holds,
        kept=False,
        feet_ok=bool(feet_ok),
        welded_any=bool(welded),
        n_mask=int(seen["n_mask"]),
        min_h=None if seen["min_h"] is None else round(float(seen["min_h"]), 4),
        first_open=seen["first_open"],
        first_weld=first,
        box_move_at_weld=None if box_move is None else round(box_move, 4),
        ref_miss=round(miss, 4),
        ref_pitch_max=round(pitch_max, 4),
        ref_yaw_max=round(yaw_max, 6),
        best_palm=best,
        reasons=res["steps"][0]["reasons"],
        samples=samples,
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)
    tr = np.asarray(seen["trace"], float)
    np.savez(TRACE + ".tmp.npz", Q=tr, dt=np.array(0.02), scene=np.array(scene))
    os.replace(TRACE + ".tmp.npz", TRACE)
    print(
        f"CAPTURN holds={holds} feet_ok={feet_ok} best={best['palm_free']:.4f} "
        f"t={best['t']} n_mask={seen['n_mask']} welded_any={out['welded_any']} "
        f"box_move={out['box_move_at_weld']} reasons={res['steps'][0]['reasons']}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
