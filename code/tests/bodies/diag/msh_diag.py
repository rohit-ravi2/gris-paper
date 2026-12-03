"""ms_human_700_locomotion HoldM fall trace (2026-11-23, engineering)."""
import sys, json; sys.path.insert(0, "src")
import numpy as np, mujoco
from bodyspec.adapters import spec as S, control as C, mjcf as X
b = S.get("ms_human_700_locomotion"); m = mujoco.MjModel.from_xml_path(b.mjcf); m.opt.timestep = 1e-3; d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
pel = m.body("pelvis").id; feet = [(m.body(n).id, -1) for n in b.raw["support"]["foot_bodies"]]
fg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in {f for f, _ in feet}]
print("start: pelvis xmat z-col", d.xmat[pel].reshape(3, 3)[:, 2].round(3), "foot geom min z", min(d.geom_xpos[g][2] - (m.geom_rbound[g]) for g in fg) if fg else None,
      "foot geoms", [X.nm(m, "GEOM", g) for g in fg][:8], "subtree com", d.subtree_com[pel].round(3))
H = C.HoldM(m, d, "pelvis", feet=feet, floor_geom=X.nid(m, "GEOM", "floor"))
rows = []
NSTEP = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
for k in range(NSTEP):
    d.ctrl[:] = H(m, d); mujoco.mj_step(m, d)
    if k % 50 == 0:
        nf = sum(1 for c in d.contact[:d.ncon] if int(m.geom_bodyid[c.geom1]) in H.foot_bodies or int(m.geom_bodyid[c.geom2]) in H.foot_bodies)
        u = d.ctrl[H.mus]; act = d.act[:len(H.mus)] if m.na else []
        row = dict(t=round(d.time, 3), z=round(float(d.xpos[pel][2]), 3), ncon=int(d.ncon), nfoot=nf, rel=round(getattr(H, "last_rel", -1), 3),
                   sat1=int(np.sum(u > 0.99)), sat0=int(np.sum(u < 0.01)), umean=round(float(np.mean(u)), 3),
                   act_mean=round(float(np.mean(act)), 3) if len(act) else None,
                   vmax_dof=X.nm(m, "JOINT", int(m.dof_jntid[int(np.argmax(np.abs(d.qvel)))])), vmax=round(float(np.max(np.abs(d.qvel))), 2),
                   npred=getattr(H, "last_npred", None), act_minus_ctrl=round(float(np.max(np.abs(d.act - d.ctrl))), 3) if m.na else None,
                   q_knee=[round(float(d.qpos[m.jnt_qposadr[m.joint(n).id]]), 3) for n in ("knee_angle_r", "knee_angle_l", "hip_flexion_r", "ankle_angle_r")])
        rows.append(row); print(json.dumps(row)); sys.stdout.flush()
json.dump(rows, open(sys.argv[1], "w"), indent=1)
