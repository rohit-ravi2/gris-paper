"""Foot reach from the leg's own kinematics (U3 prerequisite).

Law v1's reach set for G1 is 13 samples, all forward (x from −0.026 to +0.186 m from the hip): no backward step is
representable. Here the reach set is every grid offset (±0.35 m, 2.5 cm) around the stance-time foot position where
damped-least-squares IK on that leg's joints (joint limits respected, pelvis fixed at its settled pose) puts the foot
body origin at the offset, at its settled height, with the sole flat and the settled yaw (errors < 5 mm, < ROT_TOL = 0.1 rad: a sole within ~6° lands and flattens; bodies without an ankle roll joint cannot hold it exactly level off-axis).
Offsets are relative to the foot's settled position (not the hip), so they can be applied to the current foot.
"""
import numpy as np
import mujoco

ROT_TOL = 0.1


def leg_joints(m, foot_body):
    js = []
    b = foot_body
    while b > 0:
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                js.append(j)
        b = m.body_parentid[b]
        if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
            break
    return js


def reach_set(S, foot_body, q0, span=0.35, step=0.025, iters=60):
    m = S["m"]
    d = mujoco.MjData(m)
    js = leg_joints(m, foot_body)
    qa = np.array([m.jnt_qposadr[j] for j in js])
    da = np.array([m.jnt_dofadr[j] for j in js])
    lo = np.array([m.jnt_range[j][0] for j in js])
    hi = np.array([m.jnt_range[j][1] for j in js])
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    p0 = d.xpos[foot_body].copy()
    R0 = d.xmat[foot_body].reshape(3, 3).copy()
    out = []
    grid = np.arange(-span, span + 1e-9, step)
    for dx in grid:
        for dy in grid:
            tgt = p0 + np.array([dx, dy, 0.0])
            q = q0.copy()
            for _ in range(iters):
                d.qpos[:] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                R = d.xmat[foot_body].reshape(3, 3)
                ep = tgt - d.xpos[foot_body]
                er = 0.5 * sum(np.cross(R[:, i], R0[:, i]) for i in range(3))
                if np.linalg.norm(ep) < 0.005 and np.linalg.norm(er) < ROT_TOL:
                    break
                jp = np.zeros((3, m.nv))
                jr = np.zeros((3, m.nv))
                mujoco.mj_jacBody(m, d, jp, jr, foot_body)
                # orientation rows weighted 0.3: a 5-joint leg (no ankle roll) cannot meet all 6 rows, and an
                # unweighted solve trades position for unreachable roll; acceptance still uses both tolerances
                J = np.vstack([jp[:, da], 0.3 * jr[:, da]])
                e = np.concatenate([ep, 0.3 * er])
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
                q[qa] = np.clip(q[qa] + np.clip(dq, -0.2, 0.2), lo, hi)
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            R = d.xmat[foot_body].reshape(3, 3)
            er = 0.5 * sum(np.cross(R[:, i], R0[:, i]) for i in range(3))
            if np.linalg.norm(tgt - d.xpos[foot_body]) < 0.005 and np.linalg.norm(er) < ROT_TOL:
                out.append((dx, dy))
    return np.array(out)
