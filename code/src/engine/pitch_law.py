"""Pelvis pitch against hip flexion, on reaches that are not the stack.

Locked targets. tilt_ref False holds the torso vertical. tilt_ref True
holds the reference torso. No gain is changed. reach.py is not edited.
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

OUT = os.path.join(ROOT, "results", "generalize_auto", "pitch_law.json")
TARGETS = {
    "D1": [0.35, -0.28, 0.90],
    "D1h": [0.35, -0.28, 0.98],
    "H1": [0.28, 0.22, 0.85],
}
ORDER = (
    ("D1", False, 0.001),
    ("D1", True, 0.001),
    ("D1", False, 0.0005),
    ("D1", True, 0.0005),
    ("D1h", False, 0.001),
    ("H1", False, 0.001),
    ("H1", True, 0.001),
)


def _pitch(q0, q1):
    a = np.zeros(9)
    b = np.zeros(9)
    mujoco.mju_quat2Mat(a, np.asarray(q0, float))
    mujoco.mju_quat2Mat(b, np.asarray(q1, float))
    R = a.reshape(3, 3).T @ b.reshape(3, 3)
    return float(np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2])))


def _one(name, tilt, dt):
    task = ReachTask("G1")
    demand = dict(
        task.demand_default(),
        target_world=list(TARGETS[name]),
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
    stiff = float(core.landing_controller(S, "G1")[0].p["stiff"])
    if abs(stiff - 368.13313409671275) > 1e-6:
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
    hip_l = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_hip_pitch_joint")])
    hip_r = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "right_hip_pitch_joint")])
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
    d.qpos[:] = Q[int(np.argmax([0]))]  # keep a forward for the peak palm
    peak_palm = 0.0
    for i in range(len(Q)):
        d.qpos[:] = Q[i]
        mujoco.mj_forward(m, d)
        peak_palm = max(peak_palm, float(d.site_xpos[palm][2]))
    row = dict(
        name=name, tilt_ref=bool(tilt), dt=dt,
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
        f"{name} tilt={tilt} dt={dt} pitch={pitch:+.3f} dhip={dhip:+.3f} "
        f"sum={pitch+dhip:+.3f} drop={drop:+.3f} pred={pred:+.3f} "
        f"valid={row['valid']} fell={fell}",
        flush=True,
    )
    return row


def main():
    if not OUT.startswith(ROOT + os.sep):
        raise SystemExit("output left the worktree")
    if abs(float(core.DT_OPT) - 0.001) > 1e-12 or abs(float(core.DT_CHECK) - 0.0005) > 1e-12:
        raise SystemExit("timesteps moved")
    rows = []
    for name, tilt, dt in ORDER:
        rows.append(_one(name, tilt, dt))
    by = {(r["name"], r["tilt_ref"], r["dt"]): r for r in rows}
    d1f = by[("D1", False, 0.001)]
    d1t = by[("D1", True, 0.001)]
    d1h = by[("D1h", False, 0.001)]
    h1f = by[("H1", False, 0.001)]
    h1t = by[("H1", True, 0.001)]
    doc = dict(
        prediction=(
            "At peak pitch, pitch plus the mean hip-pitch change is within "
            "0.04 rad, and the quaternion-only palm drop matches "
            "(palm_x - pelvis_x) sin(pitch) within 1.5 cm. tilt_ref True "
            "cuts the peak pitch to under half of tilt_ref False. Raising "
            "the dev target 8 cm does not raise the peak palm by more than 2 cm."
        ),
        rows=rows,
        dev_law=bool(d1f["scored"] and d1f["law_hip"] and d1f["law_drop"]),
        dev_tilt_cuts=bool(
            d1f["scored"] and d1t["scored"] and abs(d1t["pitch"]) < 0.5 * abs(d1f["pitch"])
        ),
        dev_height=bool(abs(d1h["peak_palm"] - d1f["peak_palm"]) <= 0.02),
        heldout_law=bool(h1f["scored"] and h1f["law_hip"] and h1f["law_drop"]),
        heldout_tilt_cuts=bool(
            h1f["scored"] and h1t["scored"] and abs(h1t["pitch"]) < 0.5 * abs(h1f["pitch"])
        ),
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(doc, open(OUT + ".tmp", "w"), indent=1, default=float)
    os.replace(OUT + ".tmp", OUT)
    print(
        f"LAW dev={doc['dev_law']} tilt_cuts={doc['dev_tilt_cuts']} "
        f"height={doc['dev_height']} held={doc['heldout_law']} "
        f"held_tilt={doc['heldout_tilt_cuts']}",
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
