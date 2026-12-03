"""One replay of the closed light-stack nominal task-law cell at 1 ms.

Names the first non-foot floor contact. Not a new grade. Does not write
stack_light.json. The place point, the nudge, the servo, and the timescale
stay the ones already scored.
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

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_fall.json")
STORED = os.path.join(ROOT, "results", "generalize_auto", "stack_light.json")
ARM_TOKENS = ("hand", "wrist", "elbow", "shoulder", "palm")


def _xy_box(m, d, g):
    typ = int(m.geom_type[g])
    size = np.asarray(m.geom_size[g], float)
    R = d.geom_xmat[g].reshape(3, 3)
    c = np.asarray(d.geom_xpos[g], float)
    if typ == int(mujoco.mjtGeom.mjGEOM_BOX):
        pts = [c + R @ (np.array([sx, sy, sz], float) * size)
               for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
    elif typ == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(size[0])
        pts = [c + np.array([sx, sy, 0.0]) for sx in (-r, r) for sy in (-r, r)]
    elif typ in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
        r = float(size[0])
        hz = float(size[1])
        axis = R[:, 2]
        pts = []
        for s in (-1.0, 1.0):
            p = c + s * hz * axis
            pts.append(p + np.array([r, 0.0, 0.0]))
            pts.append(p + np.array([-r, 0.0, 0.0]))
            pts.append(p + np.array([0.0, r, 0.0]))
            pts.append(p + np.array([0.0, -r, 0.0]))
    else:
        rb = float(m.geom_rbound[g])
        pts = [c + np.array([sx, sy, 0.0]) for sx in (-rb, rb) for sy in (-rb, rb)]
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return min(xs), max(xs), min(ys), max(ys)


def _foot_box(m, d, foot_geoms):
    boxes = [_xy_box(m, d, g) for g in foot_geoms]
    return (min(b[0] for b in boxes), max(b[1] for b in boxes),
            min(b[2] for b in boxes), max(b[3] for b in boxes))


def _inside(box, xy):
    return box[0] <= float(xy[0]) <= box[1] and box[2] <= float(xy[1]) <= box[3]


def _gname(m, g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or str(int(g))


def _bname(m, g):
    bid = int(m.geom_bodyid[int(g)])
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or str(bid)


def main():
    if not OUT.startswith(ROOT + os.sep):
        raise SystemExit("output left the worktree")
    doc = json.load(open(STORED))
    stored = None
    for row in doc["rows"]:
        if row["arm"] == "task_law" and abs(row["dt"] - 0.001) < 1e-9 and row["shift"] == [0.0, 0.0, 0.0]:
            stored = row
            break
    if stored is None:
        raise SystemExit("stored nominal task-law cell is missing")
    if "FELL" not in stored["steps"][0]["reasons"] or "NONFOOT_CONTACT" not in stored["steps"][0]["reasons"]:
        raise SystemExit("stored first step is not the fall this replay is about")

    ReachTask._plant_orig = ReachTask.plant
    ReachTask.plant = SL._plant
    objs, surfs, base, free = SL._scene((0.0, 0.0, 0.0))
    scene = W.build_scene("G1", objs, surfs)
    task = ReachTask("G1", scene=scene, objects=objs, surfaces=surfs)
    place, lift, _rules = SL._targets(base, free)
    d1 = dict(task.demand_default(), target_object="free", tol=0.03, hold=0.15,
              grasp_on_reach="free", omega_servo=120.0)
    d_lift = dict(task.demand_default(), target_object="free", offset=[float(x) for x in lift],
                  tol=0.05, hold=0.15, omega_servo=120.0)
    d2 = dict(task.demand_default(), target_world=[float(x) for x in place], tol=0.06,
              hold=0.15, release_at_end=True, omega_servo=120.0)
    S0 = task.plant(d1, dt=core.DT_OPT)
    n = task.n_params(S0, d1)
    z0 = np.zeros(n)
    z0[-1] = (1.0 - 0.87) / 0.3
    if abs(float(S0["m"].opt.timestep) - 0.001) > 1e-12:
        raise SystemExit("timestep is not 1 ms")

    seen = {"com_out_t": None, "contact_t": None, "contacts": [], "t0_inside": None,
            "t0_nonfoot": [], "series": [], "next_sample": 0.0, "t0_box": None, "t0_com": None}

    def observe(step_i, phase, t, d, S_):
        if step_i != 0 or phase != "primary":
            return
        m = S_["m"]
        foot_geoms = set(S_["feet"][0]) | set(S_["feet"][1])
        floor = int(S_["floor"])
        robot_geoms = set(S_.get("robot_geoms", ()))
        box = _foot_box(m, d, foot_geoms)
        com = np.asarray(d.subtree_com[0][:2], float)
        inside = _inside(box, com)
        hits = []
        for ci in range(d.ncon):
            c = d.contact[ci]
            pair = (int(c.geom1), int(c.geom2))
            if floor not in pair:
                continue
            other = pair[1] if pair[0] == floor else pair[0]
            if other in robot_geoms and other not in foot_geoms:
                hits.append(dict(geom=_gname(m, other), body=_bname(m, other),
                                 dist=float(c.dist)))
        if seen["t0_inside"] is None:
            seen["t0_inside"] = bool(inside)
            seen["t0_nonfoot"] = list(hits)
            seen["t0_box"] = [round(float(x), 4) for x in box]
            seen["t0_com"] = [round(float(x), 4) for x in com]
        if (not inside) and seen["com_out_t"] is None:
            seen["com_out_t"] = float(t)
        if hits and seen["contact_t"] is None:
            seen["contact_t"] = float(t)
            seen["contacts"] = hits
        if t + 1e-9 >= seen["next_sample"]:
            tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
            up = float(d.xmat[tb].reshape(3, 3)[2, 2]) if tb >= 0 else 0.0
            palm = int(S_["site"])
            free_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "free")
            pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
            palm_d = float(np.linalg.norm(d.site_xpos[palm] - d.xpos[free_id]))
            seen["series"].append(dict(
                t=round(float(t), 4), inside=bool(inside),
                com=[round(float(x), 4) for x in com],
                pel_z=round(float(d.xpos[pel][2]), 4), up=round(up, 4),
                palm_free=round(palm_d, 4)))
            seen["next_sample"] = float(t) + 0.05

    steps = [
        dict(task=task, demand=d1, z=z0),
        dict(task=task, demand=d_lift, z=z0),
        dict(task=task, demand=d2, z=z0),
    ]
    res = C.run_sequence("G1", steps, settle_T=0, adapt_iters=0, freeze_T=0,
                         dt=core.DT_OPT, observe=observe)
    q, v = res["final_state"]
    grade = SL._grade(task, S0, q, v)
    dxy_ok = abs(grade["dxy"] - stored["grade"]["dxy"]) <= 1e-4
    up_ok = abs(grade["up"] - stored["grade"]["up"]) <= 1e-4
    matched = bool(dxy_ok and up_ok)
    bodies = [c["body"].lower() for c in seen["contacts"]]
    arm = any(any(tok in b for tok in ARM_TOKENS) for b in bodies)
    holds = bool(
        matched
        and seen["t0_inside"] is True
        and not seen["t0_nonfoot"]
        and seen["com_out_t"] is not None
        and seen["contact_t"] is not None
        and seen["com_out_t"] < seen["contact_t"]
        and not arm
    )
    out = dict(
        prediction=(
            "On the closed nominal task-law cell at 1 ms, the center of mass starts "
            "inside the foot box with no non-foot floor contact, leaves that box "
            "strictly before the first non-foot floor contact, and that contact is not an arm."
        ),
        prediction_holds=holds,
        kept=False,
        matched=matched,
        grade_dxy=grade["dxy"],
        grade_up=grade["up"],
        stored_dxy=stored["grade"]["dxy"],
        stored_up=stored["grade"]["up"],
        t0_inside=seen["t0_inside"],
        t0_nonfoot=seen["t0_nonfoot"],
        t0_box=seen["t0_box"],
        t0_com=seen["t0_com"],
        com_out_t=seen["com_out_t"],
        contact_t=seen["contact_t"],
        contacts=seen["contacts"],
        arm_contact=bool(arm),
        first_step_reasons=res["steps"][0]["reasons"],
        series=seen["series"],
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(
        f"FALL matched={matched} holds={holds} com_out={seen['com_out_t']} "
        f"contact={seen['contact_t']} bodies={[c['body'] for c in seen['contacts']]} "
        f"dxy={grade['dxy']:.4f} up={grade['up']:.4f}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
