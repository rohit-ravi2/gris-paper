"""The same pitch identity on the H1 robot. Not a stack grade.

Targets are the settled right palm plus a locked offset. The dev offset
stays on the palm's side. The side offset crosses to positive y. No gain
is changed. reach.py is not edited.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import mujoco
from engine import core
from tasks.reach import ReachTask

OUT = os.path.join(ROOT, "results", "generalize_auto", "pitch_law_h1.json")
TRACE_DIR = os.path.join(ROOT, "results", "generalize_auto", "pitch_h1_traces")
OFF = {"D": (0.15, -0.05, 0.05), "side": (0.10, 0.40, 0.00)}
PALM0 = (0.2974, -0.2134, 1.0729)
ORDER = (("D", False), ("D", True), ("side", False), ("side", True))
STIFF = 200.45699299400522


def _pitch(q0, q1):
    a = np.zeros(9)
    b = np.zeros(9)
    mujoco.mju_quat2Mat(a, np.asarray(q0, float))
    mujoco.mju_quat2Mat(b, np.asarray(q1, float))
    R = a.reshape(3, 3).T @ b.reshape(3, 3)
    return float(np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2])))


def _one(name, tilt, target, dt=0.001):
    task = ReachTask("H1")
    demand = dict(
        task.demand_default(),
        target_world=[float(x) for x in target],
        tol=0.06,
        hold=0.15,
        omega_servo=120.0,
        trunk_cap=0.0,
        approach="direct",
        tilt_ref=bool(tilt),
    )
    S = task.plant(demand, dt=dt)
    if abs(float(S["m"].opt.timestep) - dt) > 1e-9:
        raise SystemExit(f"timestep {S['m'].opt.timestep}")
    stiff = float(core.landing_controller(S, "H1")[0].p["stiff"])
    if abs(stiff - STIFF) > 1e-6:
        raise SystemExit(f"stiff moved: {stiff}")
    n = task.n_params(S, demand)
    z0 = np.zeros(n)
    z0[-1] = (1.0 - 0.87) / 0.3
    ref = task.ref(S, demand)
    Qr = np.asarray(ref["Q"], float)
    fps = float(ref["fps"])
    seen = {"tr": [], "next": 0.0}

    def observe(t, d, S_):
        if t + 1e-9 < seen["next"]:
            return
        seen["tr"].append(np.array(d.qpos))
        seen["next"] = float(t) + 0.02

    p = task.unpack(S, demand, z0)
    rec = task.rollout(S, demand, p, ctrl_fn=observe)
    Q = np.asarray(seen["tr"], float)
    m = S["m"]
    d = mujoco.MjData(m)
    palm = int(S["site"])
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    hip_l = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_hip_pitch")])
    hip_r = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "right_hip_pitch")])
    q0 = Q[0][3:7].copy()
    h0 = 0.5 * (float(Q[0][hip_l]) + float(Q[0][hip_r]))
    d.qpos[:] = Q[0]
    mujoco.mj_forward(m, d)
    z_com0 = float(d.subtree_com[pelvis][2])
    peak_i, peak = 0, 0.0
    for i in range(len(Q)):
        th = abs(_pitch(q0, Q[i][3:7]))
        if th > peak:
            peak, peak_i = th, i
    pitch = _pitch(q0, Q[peak_i][3:7])
    dhip = 0.5 * (float(Q[peak_i][hip_l]) + float(Q[peak_i][hip_r])) - h0
    t = peak_i * 0.02
    i_r = min(int(round(t * fps)), len(Qr) - 1)
    d.qpos[:] = Qr[i_r]
    mujoco.mj_forward(m, d)
    z_prior = float(d.site_xpos[palm][2])
    pel = d.xpos[pelvis].copy()
    palm_p = d.site_xpos[palm].copy()
    q_sub = Qr[i_r].copy()
    q_sub[3:7] = Q[peak_i][3:7]
    d.qpos[:] = q_sub
    mujoco.mj_forward(m, d)
    z_quat = float(d.site_xpos[palm][2])
    d.qpos[:] = Q[-1]
    mujoco.mj_forward(m, d)
    fell = float(d.subtree_com[pelvis][2]) < z_com0 - 0.15
    drop = z_prior - z_quat
    pred = float(palm_p[0] - pel[0]) * np.sin(pitch)
    law_hip = abs(pitch + dhip) <= 0.04
    law_drop = abs(drop - pred) <= 0.015
    peak_palm = 0.0
    for i in range(len(Q)):
        d.qpos[:] = Q[i]
        mujoco.mj_forward(m, d)
        peak_palm = max(peak_palm, float(d.site_xpos[palm][2]))
    row = dict(
        name=name, tilt_ref=bool(tilt), dt=dt,
        target=[round(float(x), 4) for x in target],
        valid=bool(rec["valid"]), reasons=list(rec["reasons"]),
        cp_err_max=float(rec["extra"].get("cp_err_max", -1)),
        fell=bool(fell), n=int(len(Q)), t_peak=round(t, 3),
        pitch=round(pitch, 4), dhip=round(dhip, 4),
        hip_sum=round(pitch + dhip, 4),
        drop=round(float(drop), 4), drop_pred=round(float(pred), 4),
        drop_err=round(float(drop - pred), 4),
        dx=round(float(palm_p[0] - pel[0]), 4),
        peak_palm=round(peak_palm, 4),
        law_hip=bool(law_hip), law_drop=bool(law_drop),
        scored=bool((not fell) and len(Q) > 10),
    )
    print(
        f"{name} tilt={tilt} pitch={pitch:+.3f} dhip={dhip:+.3f} "
        f"sum={pitch+dhip:+.3f} drop={drop:+.3f} pred={pred:+.3f} "
        f"valid={row['valid']} fell={fell} reasons={row['reasons']}",
        flush=True,
    )
    return row, Q, str(S["mjcf"])


def main():
    if not OUT.startswith(ROOT + os.sep) or not TRACE_DIR.startswith(ROOT + os.sep):
        raise SystemExit("output left the worktree")
    if abs(float(core.DT_OPT) - 0.001) > 1e-12 or abs(float(core.DT_CHECK) - 0.0005) > 1e-12:
        raise SystemExit("timesteps moved")
    task = ReachTask("H1")
    S = task.plant(task.demand_default(), dt=0.001)
    d = mujoco.MjData(S["m"])
    d.qpos[:] = S["q_settled"]
    mujoco.mj_forward(S["m"], d)
    palm = d.site_xpos[int(S["site"])]
    if np.max(np.abs(palm - np.asarray(PALM0))) > 0.001:
        raise SystemExit(f"stance palm moved: {palm}")
    targets = {k: [round(float(palm[i] + OFF[k][i]), 4) for i in range(3)] for k in OFF}
    rows = []
    packed = []
    for name, tilt in ORDER:
        row, Q, scene = _one(name, tilt, targets[name])
        rows.append(row)
        packed.append((name, tilt, Q, scene))
    by = {(r["name"], r["tilt_ref"]): r for r in rows}
    df, dt_ = by[("D", False)], by[("D", True)]
    sf, st = by[("side", False)], by[("side", True)]
    doc = dict(
        prediction=(
            "On H1, at peak pitch, pitch plus the mean hip-pitch change is "
            "within 0.04 rad, and the quaternion-only palm drop matches "
            "(palm_x - pelvis_x) sin(pitch) within 1.5 cm, on the dev target "
            "and on the other-side target, with the torso held vertical. "
            "tilt_ref True cuts the peak pitch to under half on each target."
        ),
        robot="H1",
        palm0=[round(float(x), 4) for x in palm],
        offsets={k: list(v) for k, v in OFF.items()},
        targets=targets,
        rows=rows,
        dev_law=bool(df["scored"] and df["law_hip"] and df["law_drop"]),
        side_law=bool(sf["scored"] and sf["law_hip"] and sf["law_drop"]),
        dev_tilt_cuts=bool(
            df["scored"] and dt_["scored"] and abs(dt_["pitch"]) < 0.5 * abs(df["pitch"])
        ),
        side_tilt_cuts=bool(
            sf["scored"] and st["scored"] and abs(st["pitch"]) < 0.5 * abs(sf["pitch"])
        ),
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    os.makedirs(TRACE_DIR, exist_ok=True)
    json.dump(doc, open(OUT + ".tmp", "w"), indent=1, default=float)
    os.replace(OUT + ".tmp", OUT)
    for name, tilt, Q, scene in packed:
        path = os.path.join(TRACE_DIR, f"{name}_tilt{int(tilt)}.npz")
        np.savez(path + ".tmp.npz", Q=Q, dt=np.array(0.02), scene=np.array(scene))
        os.replace(path + ".tmp.npz", path)
    print(
        f"H1LAW dev={doc['dev_law']} side={doc['side_law']} "
        f"tilt={doc['dev_tilt_cuts']} side_tilt={doc['side_tilt_cuts']}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
