"""One waist-roll counterbalance on the servo'd first reach.

The roll is computed from the right arm's mass shift in the reach prior,
and from the sign of waist roll on this body. One value. Not a sweep.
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

OUT = os.path.join(ROOT, "results", "generalize_auto", "stack_counter.json")
LEG = ("hip", "knee", "ankle")
ARM = ("waist", "shoulder", "elbow", "wrist")
PROBE = 0.05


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


def _com(m, d, bodies):
    mass = 0.0
    c = np.zeros(3)
    for b in bodies:
        mb = float(m.body_mass[b])
        mass += mb
        c += mb * np.asarray(d.xpos[b], float)
    if mass <= 0:
        raise SystemExit("no mass")
    return c / mass, mass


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
    m = S0["m"]
    ref = task.ref(S0, d1)
    Q = np.asarray(ref["Q"])
    if Q.shape[1] != m.nq:
        raise SystemExit(f"prior width {Q.shape[1]} != {m.nq}")
    wd = task.world(S0)
    robot = list(wd.robot_bodies)
    arm = [b for b in robot if any(s in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")
                                   for s in ("right_shoulder", "right_elbow", "right_wrist", "right_hand"))]
    if len(arm) < 3:
        raise SystemExit(f"arm bodies {len(arm)}")
    tgt = np.asarray(task.target_world(S0, d1), float)
    d = mujoco.MjData(m)
    palm_d = []
    for i in range(len(Q)):
        d.qpos[:] = Q[i]
        mujoco.mj_forward(m, d)
        palm_d.append(float(np.linalg.norm(d.site_xpos[int(S0["site"])] - tgt)))
    i_best = int(np.argmin(palm_d))
    d.qpos[:] = S0["q_settled"]
    mujoco.mj_forward(m, d)
    c_arm0, m_arm = _com(m, d, arm)
    c_rob0, m_rob = _com(m, d, robot)
    d.qpos[:] = Q[i_best]
    mujoco.mj_forward(m, d)
    c_arm1, _ = _com(m, d, arm)
    dy = float(c_arm1[1] - c_arm0[1])
    aid = _aid(m, "waist_roll_joint")
    jid = int(m.actuator_trnid[aid][0])
    qad = int(m.jnt_qposadr[jid])
    lo, hi = [float(x) for x in m.jnt_range[jid]]
    d.qpos[:] = S0["q_settled"]
    mujoco.mj_forward(m, d)
    y0 = _com(m, d, robot)[0][1]
    q_probe = np.array(S0["q_settled"])
    q_probe[qad] = float(np.clip(q_probe[qad] + PROBE, lo + 0.01, hi - 0.01))
    d.qpos[:] = q_probe
    mujoco.mj_forward(m, d)
    slope = float((_com(m, d, robot)[0][1] - y0) / PROBE)
    if abs(slope) < 1e-4:
        raise SystemExit(f"waist roll does not move the com ({slope})")
    desired = -dy * m_arm / m_rob
    roll = float(desired / slope)
    d.qpos[:] = S0["q_settled"]
    mujoco.mj_forward(m, d)
    print(
        f"ROLL dy={dy:.4f} m_arm={m_arm:.3f} m_rob={m_rob:.3f} slope={slope:.4f} "
        f"roll={roll:.4f} prior_palm={palm_d[i_best]:.4f} frame={i_best}",
        flush=True,
    )
    omega = {"leg": stiff, "arm": 120.0}
    models = {}
    seen = {"samples": [], "next": 0.0}

    def install(m_, S):
        Minv = S["Minv_key"]
        for a in range(m_.nu):
            kind = _class(_joint_name(m_, a))
            if kind is None:
                continue
            j = int(m_.actuator_trnid[a][0])
            dof = int(m_.jnt_dofadr[j])
            ieff = 1.0 / float(Minv[dof, dof])
            om = omega[kind]
            kp = om * om * ieff
            tau = float(max(m_.actuator_forcerange[a][1], 1e-6))
            BI._as_servo(m_, a, kp, 2.0 * np.sqrt(kp * ieff), tau)

    def observe(step_i, phase, t, d_, S_):
        if step_i != 0 or phase != "primary":
            return
        m_ = S_["m"]
        key = id(m_)
        if key not in models:
            models[key] = (m_, {a: _save(m_, a) for a in range(m_.nu) if _class(_joint_name(m_, a))})
        install(m_, S_)
        a_roll = _aid(m_, "waist_roll_joint")
        j = int(m_.actuator_trnid[a_roll][0])
        lo_, hi_ = [float(x) for x in m_.jnt_range[j]]
        d_.ctrl[a_roll] = float(np.clip(d_.ctrl[a_roll] + roll, lo_ + 0.01, hi_ - 0.01))
        if t + 1e-9 < seen["next"]:
            return
        floor = int(S_["floor"])
        feet = [set(S_["feet"][0]), set(S_["feet"][1])]
        ff = [0.0, 0.0]
        for ci in range(d_.ncon):
            c = d_.contact[ci]
            pair = (int(c.geom1), int(c.geom2))
            if floor not in pair:
                continue
            other = pair[1] if pair[0] == floor else pair[0]
            fv = np.zeros(6)
            mujoco.mj_contactForce(m_, d_, ci, fv)
            for i_f in (0, 1):
                if other in feet[i_f]:
                    ff[i_f] += float(fv[0])
        free_id = mujoco.mj_name2id(m_, mujoco.mjtObj.mjOBJ_BODY, "free")
        seen["samples"].append(dict(
            t=round(float(t), 4),
            palm_free=round(float(np.linalg.norm(d_.site_xpos[int(S_["site"])] - d_.xpos[free_id])), 4),
            foot_n=[round(ff[0], 2), round(ff[1], 2)],
            roll_cmd=round(float(d_.ctrl[a_roll]), 4),
        ))
        seen["next"] = float(t) + 0.05

    try:
        res = C.run_sequence("G1", [dict(task=task, demand=d1, z=z0)], settle_T=0,
                             adapt_iters=0, freeze_T=0, dt=core.DT_OPT, observe=observe)
    finally:
        for m_, saved in models.values():
            _restore(m_, saved)
    samples = seen["samples"]
    window = [s for s in samples if 0.20 - 1e-9 <= s["t"] <= 0.60 + 1e-9]
    if len(window) < 5 or not samples:
        raise SystemExit("not enough samples")
    feet_ok = all(s["foot_n"][0] > 20.0 and s["foot_n"][1] > 20.0 for s in window)
    start = samples[0]["palm_free"]
    best = min(s["palm_free"] for s in samples)
    holds = bool(feet_ok and best <= start - 0.05)
    out = dict(
        prediction=(
            "From 0.20 s through 0.60 s both feet carry more than 20 N, and the palm "
            "gets at least 5 cm closer to the free box than it was at the start."
        ),
        prediction_holds=holds,
        kept=False,
        dy=dy,
        m_arm=m_arm,
        m_robot=m_rob,
        slope=slope,
        roll=roll,
        prior_palm=palm_d[i_best],
        prior_frame=i_best,
        feet_ok=bool(feet_ok),
        start_palm_free=start,
        best_palm_free=best,
        reasons=res["steps"][0]["reasons"],
        samples=samples,
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(
        f"COUNTER holds={holds} feet={feet_ok} start={start:.3f} best={best:.3f} "
        f"roll={roll:.4f} reasons={res['steps'][0]['reasons']}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
