"""Per-dof residual of the HoldM static solve on ms_human_700_locomotion (2026-11-23, engineering)."""
import sys; sys.path.insert(0, "src")
import numpy as np, mujoco
from bodyspec.adapters import spec as S, control as C, mjcf as X
b = S.get("ms_human_700_locomotion"); m = mujoco.MjModel.from_xml_path(b.mjcf); m.opt.timestep = 1e-3; d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
feet = [(m.body(n).id, -1) for n in b.raw["support"]["foot_bodies"]]
H = C.HoldM(m, d, "pelvis", feet=feet, floor_geom=X.nid(m, "GEOM", "floor"))
for k in range(60): d.ctrl[:] = H(m, d); mujoco.mj_step(m, d)
mujoco.mj_forward(m, d)
# rebuild the solve, gravity only (a_ref = 0) and with a_ref
import types
for label, zero_ref in (("bias only", True), ("bias + a_ref", False)):
    q0 = H.q0.copy()
    if zero_ref: H.q0 = d.qpos.copy(); qv = d.qvel.copy(); d.qvel[:] = 0; mujoco.mj_forward(m, d)
    F = H.static(m, d)
    print(label, "rel", round(H.last_rel, 4), "ncon", d.ncon, "ncols", H.last_ncols)
    rv = H.last_resvec; top = np.argsort(-np.abs(rv))[:8]
    print("  top residual dofs", [(X.nm(m, "JOINT", int(m.dof_jntid[v])), round(float(rv[v]), 3)) for v in top])
    nm_, na_, ne_, nc_ = H.last_ncols; xm = H.last_x[:nm_]; xe = H.last_x[nm_ + na_:nm_ + na_ + ne_]; xc = H.last_x[nm_ + na_ + ne_:]
    print("  act max", round(float(xm.max()), 3), "n>0.99", int(np.sum(xm > 0.99)), "eq |lam| max", round(float(np.abs(xe).max()), 2), "contact sum", round(float(xc.sum()), 2))
    # recompute residual vector
    M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, M, d.qM)
    if zero_ref: H.q0 = q0; d.qvel[:] = qv; mujoco.mj_forward(m, d)
# dof-wise muscle coverage: max |moment| of any muscle per dof
cov = np.zeros(m.nv)
for a in H.mus: cov = np.maximum(cov, np.abs(C._actuator_moment_dense(m, d, a)))
for v in range(m.nv):
    j = int(m.dof_jntid[v]); print(f"{X.nm(m,'JOINT',j):34s} bias {d.qfrc_bias[v]:9.3f}  max|moment| {cov[v]:.4f}  passive {d.qfrc_passive[v]:8.3f}")
print("COM xy", d.subtree_com[H.root][:2].round(4))
for c in d.contact[:d.ncon]:
    print("  contact", X.nm(m, "GEOM", int(c.geom1)), X.nm(m, "GEOM", int(c.geom2)), np.round(c.pos, 4), "dist", round(float(c.dist), 5))
print("vm cols", len(H._contacts(m, d)), "npred", H.last_npred, "v3 contact cols", len(C.HoldV3._contacts(H, m, d)))
