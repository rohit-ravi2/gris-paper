"""Standing backflip feasibility from the stock models (no search). For each robot: mass, COM height, pitch inertia about the COM
standing and in the tightest tuck the joint ranges allow (random search over hip/knee/waist/shoulder/elbow inside their ranges),
then for a range of takeoff speeds: flight time, rotation needed in the air, angular momentum needed, and the average COM offset
behind the centre of pressure the push would have to hold to generate it."""
import os, sys, json, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from movement_law.paths import MENAGERIE
M = str(MENAGERIE)
ROBOTS = {"G1": "unitree_g1/g1.xml", "H1": "unitree_h1/h1.xml", "T1": "booster_t1/t1.xml", "Apollo": "apptronik_apollo/apptronik_apollo.xml"}
G = 9.81; out = {}
def pitch_I(m, d):
    mujoco.mj_forward(m, d); c = d.subtree_com[0].copy(); I = 0.0
    for b in range(1, m.nbody):
        R = d.xmat[b].reshape(3, 3); Ib = R @ np.diag(m.body_inertia[b]) @ R.T; r = d.xipos[b] - c
        I += Ib[1, 1] + m.body_mass[b]*(r[0]**2 + r[2]**2)
    return I, c
for name, rel in ROBOTS.items():
    p = f"{M}/{rel}"
    if not os.path.exists(p):
        alt = [f for f in os.listdir(os.path.dirname(p)) if f.endswith(".xml") and "scene" not in f] if os.path.isdir(os.path.dirname(p)) else []
        if not alt: print(name, "no model"); continue
        p = os.path.join(os.path.dirname(p), sorted(alt)[0])
    m = mujoco.MjModel.from_xml_path(p); d = mujoco.MjData(m)
    if m.nkey: d.qpos[:] = m.key_qpos[0]
    mass = float(m.body_subtreemass[0] if m.body_subtreemass[0] > 0 else m.body_mass.sum())
    I_st, c = pitch_I(m, d); q0 = d.qpos.copy()
    js = [j for j in range(m.njnt) if m.jnt_type[j] == 3 and m.jnt_limited[j] and any(k in (mujoco.mj_id2name(m, 3, j) or "").lower() for k in ("hip_pitch", "knee", "waist", "torso", "shoulder_pitch", "elbow"))]
    rng = np.random.default_rng(0); best = (I_st, q0.copy())
    for _ in range(4000):
        q = best[1].copy() if rng.random() < 0.7 else q0.copy()
        for j in js:
            lo, hi = m.jnt_range[j]; a = m.jnt_qposadr[j]
            q[a] = np.clip(q[a] + rng.normal(0, 0.3*(hi - lo)), lo, hi) if rng.random() < 0.5 else q[a]
        d.qpos[:] = q; I_t, _ = pitch_I(m, d)
        if I_t < best[0]: best = (I_t, q)
    I_tk = best[0]
    # vertical stroke available: COM height standing minus deepest crouch the legs reach (sampled the same way, legs only)
    rows = []
    for vz in (2.0, 2.5, 3.0, 3.5, 4.0):
        drop = 0.10                                       # landing in a crouch: COM 10 cm lower than at takeoff
        T = (vz + np.sqrt(vz*vz + 2*G*drop))/G            # flight time
        th_air = 2*np.pi - 0.8                            # ~0.5 rad of rotation before liftoff, ~0.3 rad absorbed at landing
        L = I_tk*th_air/T                                 # tuck immediately after takeoff (best case); extended-body takeoff spin = L/I_st
        w0 = L/I_st; s = 0.30; t_push = 2*s/vz             # 30 cm push stroke, constant acceleration
        x_avg = L/(mass*(vz + G*t_push))                  # average COM-behind-CoP offset that makes L from the vertical push (impulse m(vz + g t))
        rows.append(dict(vz=vz, T=round(T, 3), L=round(L, 1), w_takeoff=round(w0, 2), w_tuck=round(L/I_tk, 2), x_avg_m=round(x_avg, 3)))
    out[name] = dict(model=os.path.relpath(p, M), mass=round(mass, 1), com_h=round(float(c[2]), 3), I_stand=round(I_st, 2), I_tuck=round(I_tk, 2), rows=rows)
    print(json.dumps({name: out[name]}), flush=True)
json.dump(out, open(os.path.join(os.environ.get("REMOTE_OUT", "."), "backflip_feasibility.json"), "w"), indent=1)
