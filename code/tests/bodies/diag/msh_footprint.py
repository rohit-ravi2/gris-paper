"""ms_human_700_locomotion: keyframe 'init' COM vs the whole foot footprint (2026-11-23, engineering)."""
import sys; sys.path.insert(0, "src")
import numpy as np, mujoco
from bodyspec.adapters import spec as S, mjcf as X
b = S.get("ms_human_700_locomotion"); m = mujoco.MjModel.from_xml_path(b.mjcf); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
fb = set()
for n in b.raw["support"]["foot_bodies"]: fb |= set(X.subtree(m, m.body(n).id)) | {m.body(n).id}
P = []
for g in range(m.ngeom):
    if int(m.geom_bodyid[g]) in fb and m.geom_contype[g] | m.geom_conaffinity[g]:
        c = d.geom_xpos[g]; r = m.geom_rbound[g]; P.append(c); print(f"{X.nm(m,'GEOM',g):18s} type {int(m.geom_type[g])} centre {np.round(c,4)} rbound {r:.4f} lowest z~ {c[2]-m.geom_size[g][0]:.4f}")
P = np.array(P); com = d.subtree_com[m.body('pelvis').id]
print("COM", np.round(com, 4), "foot geom centre x range", P[:, 0].min().round(4), P[:, 0].max().round(4))
print("ankle x", [np.round(d.xpos[m.body(n).id], 4) for n in ("talus_r", "calcn_r", "toes_r")])
