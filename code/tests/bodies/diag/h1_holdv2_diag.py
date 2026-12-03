"""H1 HoldV2 5 s fall diagnosis (engineering, ungraded): time course of attitude, COM vs foot contacts, static-solve residual,
actuator saturation, contact count. Same setup as smoke.episode(hold='v2')."""
import sys, json, numpy as np, mujoco
sys.path.insert(0, "src")
from bodyspec.adapters import spec as S, smoke as SM, control as C, mjcf as X
bid = sys.argv[1] if len(sys.argv) > 1 else "unitree_h1"; dt = 0.001
b = S.get(bid); m = mujoco.MjModel.from_xml_path(b.mjcf); m.opt.timestep = dt; d = mujoco.MjData(m)
root = X.nid(m, "BODY", b.root_body); att = X.nid(m, "BODY", b.attitude_body); st = set(X.subtree(m, root)) | {root}
if b.keyframe: mujoco.mj_resetDataKeyframe(m, d, int(b.keyframe[1:]) if b.keyframe.startswith("#") else X.nid(m, "KEY", b.keyframe))
mujoco.mj_forward(m, d)
placed = None
if not b.keyframe: placed = SM.place_on_floor(m, d, root, st, SM._floor(m, b)); mujoco.mj_forward(m, d)
feet = [(X.nid(m, "BODY", fb), -1) for fb in b.foot_bodies]
H = (C.HoldV3 if "v3" in sys.argv else C.HoldV2)(m, d, b.root_body, feet=feet, floor_geom=SM._floor(m, b))
lim = np.array([X.force_limit(m, a)[0] or np.nan for a in range(m.nu)])
print("keyframe", b.keyframe, "placed", placed, "nu", m.nu, "acts", len(H.acts), "joints", [X.nm(m, "JOINT", j) for j in range(m.njnt)][:30])
rows = []
for k in range(int(5.0/dt)):
    d.ctrl[:] = H(m, d); mujoco.mj_step(m, d)
    if k % 100 == 0:
        fc = [np.array(c.pos) for c in d.contact[:d.ncon] if (int(m.geom_bodyid[c.geom1]) in H.foot_bodies) != (int(m.geom_bodyid[c.geom2]) in H.foot_bodies)]
        com = d.subtree_com[root]; R = d.xmat[att].reshape(3, 3)
        sat = [X.nm(m, "ACTUATOR", a) for a in range(m.nu) if np.isfinite(lim[a]) and abs(d.actuator_force[a]) >= 0.99*lim[a]]
        P = np.array(fc)[:, :2] if fc else None
        rows.append(dict(t=round(k*dt, 2), up=round(float(R[2, 2]), 4), tilt_xy=[round(float(R[0, 2]), 4), round(float(R[1, 2]), 4)], com_xy=[round(float(x), 4) for x in com[:2]],
                         sup_x=None if P is None else [round(float(P[:, 0].min()), 4), round(float(P[:, 0].max()), 4)], sup_y=None if P is None else [round(float(P[:, 1].min()), 4), round(float(P[:, 1].max()), 4)],
                         n_foot_contacts=len(fc), residual=round(H.last_residual or 0, 3), saturated=sat[:6]))
for r in rows[::3]: print(r)
json.dump(rows, open(f"tests/bodies/diag/{bid}_holdv2_trace.json", "w"), indent=1)
