"""Kinematic chains derived from the compiled model (root body -> tip body), so specs name only end points."""


def chain_joints(m, tip_body, root_body=None):
    """Joint names on the path from root_body (exclusive; None = world) to tip_body (inclusive), root first.
    Free joints are skipped (they are the base, not a chain joint)."""
    import mujoco
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, tip_body)
    if tid < 0: raise KeyError(tip_body)
    rid = 0 if root_body is None else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root_body)
    out = []; b = tid
    while b > 0 and b != rid:
        js = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == b and int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE)]
        out = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in js] + out
        b = int(m.body_parentid[b])
    if root_body is not None and b != rid: raise ValueError(f"{root_body} is not an ancestor of {tip_body}")
    return out


def subtree_bodies(m, root_body):
    import mujoco
    r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root_body); out = set()
    for b in range(m.nbody):
        x = b
        while x > 0 and x != r: x = int(m.body_parentid[x])
        if x == r: out.add(b)
    return out
