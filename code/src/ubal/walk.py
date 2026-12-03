"""L4: walking as repeated recovery. No push; the margin policy is given a goal and must bring the COM within the
arrival radius and be quiet there (gb1 quiet rule) within T. Usage:
PYTHONPATH=src python -m ubal.walk <flags> <gx> <gy> [v_goal] [T] [dt] [kind]   e.g. fast,anchor,amomneg 2 0 0.3 10"""
import json, os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")
import numpy as np, mujoco
from wbc.run import make, CTRL_DT, _up, _bad_contact, TH
from wbc.model import backemf_all
from ubal.margin_v6 import MarginV6
from ubal.rec import Recorder

def walk(flags, gx, gy, v_goal=0.3, T=10.0, dt=1e-3, sit=None, sign=1.0):
    sit = sit or {}
    S, facts, R, ctl = make("G1", dt, sit); m = S["m"]; d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; mujoco.mj_forward(m, d)
    h0 = float(d.subtree_com[0][2]); torso = facts["torso"]
    stp = MarginV6(ctl, S, facts, sit, flags=flags); stp.max_steps = 10**6
    stp.goal = dict(xy=[gx, gy], v=v_goal, radius=0.15, sign=sign) if v_goal > 0 else None
    every = max(1, int(round(CTRL_DT / dt))); n = int(round(T / dt))
    clip = Recorder(dt, dict(kind="walk", flags=flags, goal=[gx, gy], v_goal=v_goal, sit=sit)) if os.environ.get("REC_NPZ") else None
    reason = None; t_arrive = None; Jc = np.zeros((3, m.nv)); window = []
    for s in range(n):
        t = s * dt
        if s % every == 0:
            mujoco.mj_forward(m, d); stp.update(d, t); ctl.tick(d, t)
        backemf_all(m, d, R); d.xfrc_applied[:] = 0; mujoco.mj_step(m, d)
        if clip: clip.step(d, s, t)
        com = d.subtree_com[0]; z, up = float(com[2]), float(_up(d, torso))
        if _bad_contact(m, d, facts, TH["contact_n"]): reason = "FORBIDDEN_CONTACT"
        elif z < TH["h_fall"] * h0: reason = "COLLAPSED"
        elif up < 0.5: reason = "TIPPED"
        if reason: break
        dist = float(np.hypot(com[0] - gx, com[1] - gy))
        if t_arrive is None and dist < 0.15: t_arrive = t
        if t >= T - TH["quiet_s"]:
            mujoco.mj_jacSubtreeCom(m, d, Jc, 0); vel = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, torso, vel, 0)
            window.append((float(np.linalg.norm(Jc @ d.qvel)), float(np.linalg.norm(vel[:3])), up, z))
    com = d.subtree_com[0]; dist = float(np.hypot(com[0] - gx, com[1] - gy))
    quiet = bool(window) and all(np.mean([w[i] for w in window]) < lim if i < 2 else np.mean([w[i] for w in window]) >= lim for i, lim in enumerate((TH["v_max"], TH["w_max"], TH["up_end"], TH["h_frac"] * h0)))
    ok = reason is None and dist < 0.15 and quiet
    rec = dict(flags=flags, goal=[gx, gy], v_goal=v_goal, sign=sign, T=T, dt=dt, sit=sit, ok=ok, reason=reason, dist_end=round(dist, 3), t_arrive=t_arrive, quiet=quiet, n_steps=stp.n_steps,
               triggers=[round(e["t"], 3) for e in stp.events if e.get("ev") == "trigger"][:12])
    if clip: clip.save(os.environ["REC_NPZ"], ok=ok, reason=reason, n_steps=stp.n_steps, t_arrive=t_arrive)
    print("WALK", json.dumps(rec), flush=True); return rec

if __name__ == "__main__":
    a = sys.argv[1:]
    walk(a[0], float(a[1]), float(a[2]), float(a[3]) if len(a) > 3 else 0.3, float(a[4]) if len(a) > 4 else 10.0, float(a[5]) if len(a) > 5 else 1e-3, sign=float(a[6]) if len(a) > 6 else 1.0)
