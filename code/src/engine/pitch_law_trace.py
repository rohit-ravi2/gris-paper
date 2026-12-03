"""Video reproduction of the locked pitch law. Not a new grade.

The scored file is pitch_law.json. This run writes traces only. If any
rounded field disagrees with that file, it writes nothing and exits.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import mujoco
from engine import core
from engine import pitch_law as PL
from tasks.reach import ReachTask

TRACE_DIR = os.path.join(ROOT, "results", "generalize_auto", "pitch_traces")
FIELDS = (
    "name", "tilt_ref", "dt", "valid", "reasons", "fell", "n", "t_peak",
    "pitch", "dhip", "hip_sum", "drop", "drop_pred", "drop_err", "dx",
    "peak_palm", "law_hip", "law_drop", "scored",
)


def _one(name, tilt, dt):
    task = ReachTask("G1")
    demand = dict(
        task.demand_default(),
        target_world=list(PL.TARGETS[name]),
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
        th = abs(PL._pitch(q0, Q[i][3:7]))
        if th > peak:
            peak, peak_i = th, i
    pitch = PL._pitch(q0, Q[peak_i][3:7])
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
    return row, Q, str(S["mjcf"])


def main():
    if not TRACE_DIR.startswith(ROOT + os.sep):
        raise SystemExit("output left the worktree")
    scored = __import__("json").load(open(PL.OUT))
    fresh = []
    packed = []
    for name, tilt, dt in PL.ORDER:
        row, Q, scene = _one(name, tilt, dt)
        fresh.append(row)
        packed.append((name, tilt, dt, Q, scene))
        print(f"repro {name} tilt={tilt} dt={dt} pitch={row['pitch']:+.4f}", flush=True)
    by = {(r["name"], r["tilt_ref"], r["dt"]): r for r in scored["rows"]}
    for row in fresh:
        key = (row["name"], row["tilt_ref"], row["dt"])
        old = by[key]
        for f in FIELDS:
            if row[f] != old[f]:
                raise SystemExit(f"mismatch {key} {f}: {row[f]!r} != {old[f]!r}")
    os.makedirs(TRACE_DIR, exist_ok=True)
    for name, tilt, dt, Q, scene in packed:
        path = os.path.join(TRACE_DIR, f"{name}_tilt{int(tilt)}_dt{dt:.4f}.npz")
        np.savez(path + ".tmp.npz", Q=Q, dt=np.array(0.02), scene=np.array(scene))
        os.replace(path + ".tmp.npz", path)
        print("wrote", path, flush=True)
    print("REPRO_OK", flush=True)


if __name__ == "__main__":
    main()
