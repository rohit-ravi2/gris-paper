"""ToddlerBot BADQACC diagnosis (engineering, ungraded): when the warning fires and on which dof."""
import sys, numpy as np, mujoco
sys.path.insert(0, "src")
from bodyspec.adapters import spec as S, smoke as SM, control as C, mjcf as X
b = S.get("toddlerbot_2xc"); W = int(mujoco.mjtWarning.mjWARN_BADQACC)
for hold, dt in (("v3", 0.0005), ("v3", 0.001), ("v1", 0.0005)):
    m = mujoco.MjModel.from_xml_path(b.mjcf); m.opt.timestep = dt; d = mujoco.MjData(m)
    root = X.nid(m, "BODY", b.root_body); st = set(X.subtree(m, root)) | {root}
    if b.keyframe: mujoco.mj_resetDataKeyframe(m, d, int(b.keyframe[1:]) if b.keyframe.startswith("#") else X.nid(m, "KEY", b.keyframe))
    mujoco.mj_forward(m, d)
    if not b.keyframe: SM.place_on_floor(m, d, root, st, SM._floor(m, b)); mujoco.mj_forward(m, d)
    feet = [(X.nid(m, "BODY", fb), -1) for fb in b.foot_bodies]
    H = {"v3": C.HoldV3, "v1": C.Hold}[hold](m, d, b.root_body, feet=feet, **({"floor_geom": SM._floor(m, b)} if hold == "v3" else {}))
    n0 = 0; ev = []; qmax = 0
    for k in range(int(1.0/dt)):
        d.ctrl[:] = H(m, d); mujoco.mj_step(m, d)
        qmax = max(qmax, float(np.max(np.abs(d.qacc))))
        if d.warning[W].number > n0:
            n0 = d.warning[W].number; dof = int(d.warning[W].lastinfo); j = int(m.dof_jntid[dof]) if 0 <= dof < m.nv else -1
            ev.append((round(k*dt, 4), dof, X.nm(m, "JOINT", j) if j >= 0 else None))
    print(hold, dt, "keyframe", b.keyframe, "nv", m.nv, "neq", m.neq, "BADQACC events", ev[:5], "max|qacc|", round(qmax, 1),
          "ctrl clipped", int(np.sum(np.isclose(np.abs(d.ctrl), np.abs(m.actuator_ctrlrange[:, 1])) & m.actuator_ctrllimited.astype(bool))), "of", m.nu)
print("unlimited motors:", sum(1 for a in range(m.nu) if not m.actuator_ctrllimited[a] and not m.actuator_forcelimited[a]), "opt", m.opt.integrator, m.opt.solver, m.opt.iterations, "eq solref", m.eq_solref[:2].tolist())
