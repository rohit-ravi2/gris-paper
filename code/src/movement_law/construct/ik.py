"""Damped-least-squares IK over a derived chain: effector point to a target position, optionally one body axis aligned
with a world direction (e.g. a gripper's approach axis pointing down). Works on a scratch MjData; joint limits respected."""
import numpy as np


def _mj():
    import mujoco
    return mujoco


def solve(m, q0, joint_ids, point, target, axis=None, axis_target=None, iters=300, damping=1e-2, tol=1e-4, w_axis=0.3,
          axis2=None, axis2_target=None, w_axis2=0.3, axis2_sym=True):
    """point = ("site", id) | ("body", id) | ("bodypoint", id, local_xyz). axis = local axis (3,) of the point's frame. Returns (q, err_pos, err_axis).
    axis2 / axis2_target: an optional second local axis aligned with a world direction (jaw rotation: e.g. a parallel jaw's
    closing axis turned about the approach axis). axis2_sym: the axis is direction-free (a symmetric gripper), so +-target are equal
    goals and the nearer one is used each iteration. err_axis is then the larger of the two misalignments. Without axis2 the
    iteration is exactly the single-axis one."""
    mj = _mj(); d = mj.MjData(m); d.qpos[:] = q0
    dofs = [int(m.jnt_dofadr[j]) for j in joint_ids]; qadr = [int(m.jnt_qposadr[j]) for j in joint_ids]
    lo = np.array([m.jnt_range[j][0] if m.jnt_limited[j] else -np.inf for j in joint_ids])
    hi = np.array([m.jnt_range[j][1] if m.jnt_limited[j] else np.inf for j in joint_ids])
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); target = np.asarray(target, float)
    ea = 0.0; t2 = None; ea2 = None
    for _ in range(iters):
        mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
        if point[0] == "site":
            p = d.site_xpos[point[1]]; R = d.site_xmat[point[1]].reshape(3, 3); mj.mj_jacSite(m, d, jp, jr, point[1])
        elif point[0] == "bodypoint":
            R = d.xmat[point[1]].reshape(3, 3); p = d.xpos[point[1]] + R @ np.asarray(point[2], float); mj.mj_jac(m, d, jp, jr, p, point[1])
        else:
            p = d.xpos[point[1]]; R = d.xmat[point[1]].reshape(3, 3); mj.mj_jacBody(m, d, jp, jr, point[1])
        e = target - p; J = jp[:, dofs]; err = e
        if axis is not None:
            a = R @ np.asarray(axis, float); at = np.asarray(axis_target, float) / np.linalg.norm(axis_target)
            ea = np.cross(a, at)                                   # rotation that aligns a with at
            J = np.vstack([J, w_axis * jr[:, dofs]]); err = np.concatenate([e, w_axis * ea])
        if axis2 is not None:
            a2 = R @ np.asarray(axis2, float)
            if t2 is None:                                         # sign of a direction-free axis fixed once, from the start pose
                t2 = np.asarray(axis2_target, float) / np.linalg.norm(axis2_target)
                if axis2_sym and np.dot(a2, t2) < 0: t2 = -t2
            ea2 = np.cross(a2, t2); J = np.vstack([J, w_axis2 * jr[:, dofs]]); err = np.concatenate([err, w_axis2 * ea2])
        if np.linalg.norm(e) < tol and (axis is None or np.linalg.norm(ea) < 1e-3) and (axis2 is None or np.linalg.norm(ea2) < 1e-3): break
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(J.shape[0]), err)
        dq = np.clip(dq, -0.2, 0.2)
        for i, a_ in enumerate(qadr): d.qpos[a_] = float(np.clip(d.qpos[a_] + dq[i], lo[i], hi[i]))
    mj.mj_kinematics(m, d)
    p = d.site_xpos[point[1]] if point[0] == "site" else d.xpos[point[1]]
    if point[0] == "bodypoint": p = d.xpos[point[1]] + d.xmat[point[1]].reshape(3, 3) @ np.asarray(point[2], float)
    if axis2 is not None:
        R = d.site_xmat[point[1]].reshape(3, 3) if point[0] == "site" else d.xmat[point[1]].reshape(3, 3)
        if axis is not None: ea = np.cross(R @ np.asarray(axis, float), np.asarray(axis_target, float) / np.linalg.norm(axis_target))
        a2 = R @ np.asarray(axis2, float); t2 = np.asarray(axis2_target, float) / np.linalg.norm(axis2_target)
        if axis2_sym and np.dot(a2, t2) < 0: t2 = -t2
        e2 = float(np.linalg.norm(np.cross(a2, t2)))
        return np.array([d.qpos[a] for a in qadr]), float(np.linalg.norm(target - p)), max(float(np.linalg.norm(ea)) if axis is not None else 0.0, e2)
    return np.array([d.qpos[a] for a in qadr]), float(np.linalg.norm(target - p)), float(np.linalg.norm(ea)) if axis is not None else 0.0


def point_of(body, m, effector=None):
    mj = _mj(); e = body.effector(effector)
    if e.get("site"):
        s = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, e["site"])
        if s >= 0: return ("site", s)
    b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, e["body"]); off = body.derived_point_offset(m, e["name"]) if hasattr(body, "derived_point_offset") else None
    return ("bodypoint", b, [float(x) for x in off]) if off is not None else ("body", b)


def reach_envelope(body, m, effector=None, n=400, seed=0):
    """Sampled forward kinematics of the effector point over the chain's joint ranges: (points (n,3), q samples)."""
    mj = _mj(); rng = np.random.default_rng(seed); js = body.chain_joint_ids(effector, m); pt = point_of(body, m, effector)
    d = mj.MjData(m); q0 = body.initial_qpos(m); pts = []; qs = []
    for _ in range(n):
        d.qpos[:] = q0
        for j in js:
            lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)); d.qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
        mj.mj_kinematics(m, d)
        pts.append(np.array(d.site_xpos[pt[1]] if pt[0] == "site" else d.xpos[pt[1]])); qs.append(np.array([d.qpos[m.jnt_qposadr[j]] for j in js]))
    return np.array(pts), np.array(qs)
