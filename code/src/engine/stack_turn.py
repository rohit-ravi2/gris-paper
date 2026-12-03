"""Weld the free box at the hand's closest side offset, not at the first crossing.

Same servo as the reach where the hand came to 4.5 cm and then left. While
the palm is above the box top, remember the smallest horizontal offset.
Offer the true palm distance only after that smallest offset has been at
most the free-box half-size and the current offset is 2 mm larger. Until
then a distance of 0.06 m or less is reported as 0.061 m. reach.py stays
as it is. The samples record the true distance.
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

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_turn.json")
TRACE = os.path.join(ROOT, "results", "generalize_auto", "stack_turn_trace.npz")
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
    objs, surfs, _base, _free = SL._scene((0.0, 0.0, 0.0))
    scene = W.build_scene("G1", objs, surfs)
    task = ReachTask("G1", scene=scene, objects=objs, surfaces=surfs)
    d1 = dict(task.demand_default(), target_object="free", tol=0.03, hold=0.15,
              grasp_on_reach="free", omega_servo=120.0)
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
        palm = np.asarray(d.site_xpos[int(S_["site"])], float)
        box = np.asarray(d.xpos[free_id], float)
        seen["samples"].append(dict(
            t=round(float(t), 4),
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
    if not samples or samples[0]["t"] > 1e-9:
        raise SystemExit("no start sample")
    start_box = np.asarray(samples[0]["box"], float)
    opened = seen["first_open"]
    welded = next((s for s in samples if s["welded"]), None)
    window = []
    dist_span = None
    carried = None
    box_at_open = None
    if welded is not None:
        window = [s for s in samples if welded["t"] - 1e-9 <= s["t"] <= welded["t"] + 0.20 + 1e-9]
        if window:
            dist_span = max(abs(s["palm_free"] - welded["palm_free"]) for s in window)
            carried = float(np.linalg.norm(np.asarray(window[-1]["box"], float) - np.asarray(welded["box"], float)))
    if opened is not None:
        box_at_open = float(np.linalg.norm(np.asarray(opened["box"], float) - start_box))
    holds = bool(
        opened is not None and welded is not None and box_at_open is not None
        and box_at_open <= 0.002 and opened["horiz"] < 0.028 and len(window) >= 4
        and dist_span is not None and dist_span <= 0.002
        and carried is not None and carried > 0.01
    )
    out = dict(
        prediction=(
            "The weld is first offered with the box center still within 2 mm of its "
            "start and the side offset under 0.028 m. From the first welded sample "
            "through the next 0.20 s, the palm-to-box distance stays within 2 mm of "
            "that sample, and the box center moves more than 1 cm."
        ),
        prediction_holds=holds,
        kept=False,
        n_mask=int(seen["n_mask"]),
        min_h=None if seen["min_h"] is None else round(float(seen["min_h"]), 4),
        first_open=opened,
        box_at_open=None if box_at_open is None else round(box_at_open, 4),
        first_welded=welded,
        window_n=len(window),
        dist_span=None if dist_span is None else round(float(dist_span), 4),
        carried=None if carried is None else round(float(carried), 4),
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
        f"TURN holds={holds} open={opened} welded_t={None if welded is None else welded['t']} "
        f"span={dist_span} carried={carried} n_mask={seen['n_mask']} "
        f"reasons={res['steps'][0]['reasons']}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
