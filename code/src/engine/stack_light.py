"""Light two-box stack. Locked before the rollouts. No search.

The place point is the base box's top, or it is a fixed nudge that does not
read the base. The eight pick-place configs are refused. Nothing is written
outside this worktree. The waist lean is computed and not executed.
"""
import copy
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import branch_i as BI
from engine import core, compose as C, world as W
from tasks.reach import ReachTask

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_light.json")
TABLE = (0.42, -0.20, 0.62)
TABLE_SIZE = (0.36, 0.32, 0.02)
BASE_POS = (0.30, -0.22, 0.68)
FREE_POS = (0.30, -0.36, 0.67)
BASE_HALF = 0.04
FREE_HALF = 0.03
BASE_MASS = 0.30
FREE_MASS = 0.15
SHIFT = (0.04, 0.04, 0.0)
RULES_NUDGE = (0.08, 0.10, 0.04)
RULES_LIFT = 0.10
# The published pick-place eight. This script stops if a box is placed on one.
EIGHT = [
    (0.25, -0.25, 0.73), (0.22, -0.32, 0.73), (0.25, -0.25, 0.75),
    (0.25, -0.25, 0.63), (0.22, -0.25, 0.81), (0.18, -0.22, 0.73),
    (0.25, -0.28, 0.72),
]
PREDICTION = (
    "On the four cells, nominal and shifted at both timesteps, the derived place "
    "point passes strictly more cells than the fixed nudge."
)


def _plant(self, demand, dt=core.DT_OPT, fresh=False):
    S = ReachTask._plant_orig(self, demand, dt=dt, fresh=fresh)
    BI.apply_dt(S, dt)
    if abs(float(S["m"].opt.timestep) - float(dt)) > 1e-12:
        raise SystemExit(f"timestep {S['m'].opt.timestep} != {dt}")
    return S


def _forbidden(pos):
    p = tuple(np.round(pos, 5))
    return any(np.allclose(p, e, atol=1e-6) for e in EIGHT)


def _scene(shift):
    base = tuple(np.asarray(BASE_POS) + np.asarray(shift))
    free = tuple(np.asarray(FREE_POS) + np.asarray(shift))
    if _forbidden(base) or _forbidden(free):
        raise SystemExit("a box landed on one of the eight")
    objs = [
        W.obj("base", kind="box", size=(BASE_HALF, BASE_HALF, BASE_HALF), mass=BASE_MASS, pos=base, rgba=(0.45, 0.32, 0.18, 1)),
        W.obj("free", kind="box", size=(FREE_HALF, FREE_HALF, FREE_HALF), mass=FREE_MASS, pos=free, rgba=(0.2, 0.45, 0.85, 1)),
    ]
    surfs = [W.surface("table", pos=TABLE, size=TABLE_SIZE)]
    return objs, surfs, base, free


def _targets(base, free):
    base = np.asarray(base, float)
    free = np.asarray(free, float)
    base_top = base[2] + BASE_HALF
    place = np.array([base[0], base[1], base_top + FREE_HALF])
    lift = np.array([0.0, 0.0, (base_top + 2 * FREE_HALF) - free[2]])
    rules = free + np.asarray(RULES_NUDGE, float)
    return place, lift, rules


def _lean(S, place):
    """Requested waist pitch. Recorded. Not sent to the controller."""
    import mujoco
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]
    mujoco.mj_forward(m, d)
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")
    if jid < 0:
        raise SystemExit("no waist pitch")
    bid = int(m.jnt_bodyid[jid])

    def above(b):
        seen = 0
        while b > 0 and seen < 40:
            if b == bid:
                return True
            b = int(m.body_parentid[b])
            seen += 1
        return False
    upper = float(sum(m.body_mass[b] for b in range(m.nbody) if above(b)))
    if upper <= 0:
        raise SystemExit("no mass above the waist")
    dx = float(place[0] - d.subtree_com[0][0])
    shift = (FREE_MASS / upper) * dx
    h = max(float(d.xpos[bid][2]), 0.05)
    pitch = float(np.arctan2(shift, h))
    lo, hi = m.jnt_range[jid]
    q0 = float(d.qpos[m.jnt_qposadr[jid]])
    pitched = float(np.clip(q0 + pitch, lo + 0.01, hi - 0.01))
    return dict(upper_mass=upper, dx=dx, shift_m=shift, pitch=pitch, applied=False,
                q_settled=q0, q_request=pitched)


def _grade(task, S, q, v):
    import mujoco
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = v
    mujoco.mj_forward(m, d)
    wd = task.world(S)
    for e in wd.eq.values():
        d.eq_active[e] = 0
    saved = []
    for a in range(m.nu):
        saved.append((int(m.actuator_gaintype[a]), m.actuator_gainprm[a].copy(),
                      int(m.actuator_biastype[a]), m.actuator_biasprm[a].copy()))
        jid = int(m.actuator_trnid[a][0])
        dof = int(m.jnt_dofadr[jid])
        ieff = 1.0 / max(float(np.linalg.inv(_fullM(m, d))[dof, dof]), 1e-9)
        kp = ieff / m.opt.timestep ** 2
        BI._as_servo(m, a, kp, 2.0 * np.sqrt(kp * ieff), 1e4)
        d.ctrl[a] = d.qpos[m.jnt_qposadr[jid]]
    try:
        for _ in range(int(0.5 / m.opt.timestep)):
            mujoco.mj_step(m, d)
    finally:
        for a, (gt, gp, bt, bp) in enumerate(saved):
            m.actuator_gaintype[a] = gt
            m.actuator_gainprm[a] = gp
            m.actuator_biastype[a] = bt
            m.actuator_biasprm[a] = bp
    free = wd.pos(d, "free")
    base = wd.pos(d, "base")
    table_top = TABLE[2] + TABLE_SIZE[2]
    free_bottom = float(free[2] - FREE_HALF)
    base_top = float(base[2] + BASE_HALF)
    base_bottom = float(base[2] - BASE_HALF)
    dxy = float(np.linalg.norm(free[:2] - base[:2]))
    gap = float(free_bottom - base_top)
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    up = float(d.xmat[tb].reshape(3, 3)[:, 2][2]) if tb >= 0 else 0.0
    on_base = dxy <= 0.04 and abs(gap) <= 0.02
    base_on = abs(base_bottom - table_top) <= 0.03
    held = bool(wd.held(d, "free"))
    upright = up >= 0.9
    ok = bool(on_base and base_on and not held and upright)
    return dict(ok=ok, dxy=dxy, gap=gap, base_on=base_on, held=held, up=up,
                free=[round(float(x), 4) for x in free], base=[round(float(x), 4) for x in base])


def _fullM(m, d):
    import mujoco
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, M, d.qM)
    return M


def _run_one(shift, arm, dt, save_trace=False):
    objs, surfs, base, free = _scene(shift)
    scene = W.build_scene("G1", objs, surfs)
    task = ReachTask("G1", scene=scene, objects=objs, surfaces=surfs)
    place, lift, rules = _targets(base, free)
    if arm == "task_law":
        carry = place
        lift_off = lift
    elif arm == "rules":
        carry = rules
        lift_off = np.array([0.0, 0.0, RULES_LIFT])
    else:
        raise SystemExit(arm)
    d1 = dict(task.demand_default(), target_object="free", tol=0.03, hold=0.15, grasp_on_reach="free", omega_servo=120.0)
    d_lift = dict(task.demand_default(), target_object="free", offset=[float(x) for x in lift_off], tol=0.05, hold=0.15, omega_servo=120.0)
    d2 = dict(task.demand_default(), target_world=[float(x) for x in carry], tol=0.06, hold=0.15, release_at_end=True, omega_servo=120.0)
    S = task.plant(d1, dt=dt)
    n = task.n_params(S, d1)
    z0 = np.zeros(n)
    z0[-1] = (1.0 - 0.87) / 0.3
    lean = _lean(S, place)
    if lean["applied"]:
        raise SystemExit("the lean was applied")
    steps = [
        dict(task=task, demand=d1, z=z0),
        dict(task=task, demand=d_lift, z=z0),
        dict(task=task, demand=d2, z=z0),
    ]
    res = C.run_sequence("G1", steps, settle_T=0, adapt_iters=0, freeze_T=0, dt=dt)
    q, v = res["final_state"]
    grade = _grade(task, S, q, v)
    row = dict(arm=arm, dt=float(dt), shift=[float(x) for x in shift], ok=grade["ok"],
               grade=grade, lean=lean,
               place=[round(float(x), 4) for x in place],
               carry=[round(float(x), 4) for x in carry],
               steps=[dict(valid=s["valid"], reasons=s["reasons"]) for s in res["steps"]])
    print(f"STACK {arm} dt={dt} shift={shift[0]:.2f} ok={row['ok']} dxy={grade['dxy']:.3f} gap={grade['gap']:.3f} up={grade['up']:.2f}",
          flush=True)
    if save_trace:
        row["_trace"] = res["trace"]
        row["_scene"] = scene
    return row


def main():
    if not OUT.startswith(ROOT + os.sep):
        raise SystemExit("output left the worktree")
    ReachTask._plant_orig = ReachTask.plant
    ReachTask.plant = _plant
    rows = []
    for shift in ((0.0, 0.0, 0.0), SHIFT):
        for arm in ("rules", "task_law"):
            for dt in (core.DT_OPT, core.DT_CHECK):
                rows.append(_run_one(shift, arm, dt))
    def npass(arm):
        return sum(1 for r in rows if r["arm"] == arm and r["ok"])
    holds = npass("task_law") > npass("rules")
    doc = dict(prediction=PREDICTION, prediction_holds=bool(holds), kept=bool(holds),
               passes=dict(task_law=npass("task_law"), rules=npass("rules")),
               lean_applied=False, rows=rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(doc, open(OUT, "w"), indent=1)
    print(f"PREDICTION holds {holds} task {npass('task_law')} rules {npass('rules')}", flush=True)
    print("wrote", OUT, flush=True)


def clips():
    """Replay the two nominal 1 ms attempts for a clip. Not a new nudge."""
    doc = json.load(open(OUT))
    want = {(r["arm"], round(r["dt"], 6), tuple(np.round(r["shift"], 5))): r for r in doc["rows"]}
    ReachTask._plant_orig = ReachTask.plant
    ReachTask.plant = _plant
    dest = os.path.join(ROOT, "results", "generalize_auto", "renders")
    os.makedirs(dest, exist_ok=True)
    for arm, stem in (("task_law", "stack_task_n0_1ms"), ("rules", "stack_rules_n0_1ms")):
        row = _run_one((0.0, 0.0, 0.0), arm, core.DT_OPT, save_trace=True)
        graded = want[(arm, 0.001, (0.0, 0.0, 0.0))]
        if abs(row["grade"]["dxy"] - graded["grade"]["dxy"]) > 1e-6 or abs(row["grade"]["up"] - graded["grade"]["up"]) > 1e-6:
            raise SystemExit(f"{stem} replay does not match")
        tr = row.pop("_trace")
        scene = row.pop("_scene")
        ts = np.asarray([t for t, _q in tr], float)
        QQ = np.asarray([q for _t, q in tr], float)
        if len(ts) < 2:
            raise SystemExit(f"{stem} has no trace")
        grid = np.arange(0.0, float(ts[-1]) + 1e-9, 0.01)
        idx = np.clip(np.searchsorted(ts, grid), 0, len(QQ) - 1)
        np.savez(os.path.join(dest, stem + ".npz"), Q=QQ[idx], dt=np.array(0.01),
                 scene=np.array(scene), lookat=np.array([0.30, -0.28, 0.72]))
        print("CLIP", stem, "frames", len(grid), "t", round(float(ts[-1]), 3), flush=True)
    print("stack clips match", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--clips":
        clips()
    else:
        main()
