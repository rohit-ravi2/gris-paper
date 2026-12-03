"""LEAP right hand, palm mounted over a table on a force-limited gantry.

The gantry is a stand-in for the arm. Its payload limit is
ARM_PAYLOAD_N above the hand weight. Finger torque is TAU_MAX_NM.
"""

import numpy as np
import mujoco

from handlaw.constants import (
    ARM_JOINTS,
    ARM_KP,
    ARM_KV,
    ARM_PAYLOAD_N,
    FINGER_JOINTS,
    FLEXION_JOINTS,
    LEAP_RIGHT,
    TAU_MAX_NM,
    TIP_GEOMS,
)


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * az + ax * by - ay * bx + az * bw,
    ])


def _normalize(q):
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def friction_rule() -> str:
    """How MuJoCo combines two geom sliding coefficients. Measured, not assumed."""
    xml = """
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <body pos="0 0 0.90"><freejoint/>
          <geom name="a" type="sphere" size="0.10" friction="0.20 0.005 0.0001"/>
        </body>
        <body pos="0 0 1.09"><freejoint/>
          <geom name="b" type="sphere" size="0.10" friction="0.80 0.005 0.0001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    d.qpos[10] = 1.0
    d.qpos[2] = 0.90
    d.qpos[9] = 1.09
    mujoco.mj_forward(m, d)
    if d.ncon < 1:
        raise RuntimeError("friction probe made no contact")
    mu = float(d.contact.friction[0, 0])
    if abs(mu - 0.80) < 1e-6:
        return "max"
    if abs(mu - 0.20) < 1e-6:
        return "min"
    if abs(mu - 0.50) < 1e-3:
        return "mean"
    if abs(mu - 0.16) < 1e-3:
        return "product"
    return f"unknown:{mu:.4f}"


def combine_mu(rule: str, a: float, b: float) -> float:
    if rule == "max":
        return max(a, b)
    if rule == "min":
        return min(a, b)
    if rule == "mean":
        return 0.5 * (a + b)
    if rule == "product":
        return a * b
    raise ValueError(rule)


def mount_quat() -> np.ndarray:
    """Palm orientation whose positive flexion moves the fingertips downward.

    Chosen from a fixed set of rotations of the Menagerie mount. The winner
    is the rotation with the most negative fingertip Δz under a unit flexion.
    """
    m = mujoco.MjModel.from_xml_path(LEAP_RIGHT)
    d = mujoco.MjData(m)
    palm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "palm")
    authored = m.body_quat[palm].copy()
    tips = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in TIP_GEOMS]
    flex = [(n, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)) for n in FLEXION_JOINTS]
    cands = {
        "authored": authored,
        "identity": np.array([1.0, 0.0, 0.0, 0.0]),
        "Ry180": qmul(np.array([0.0, 0.0, 1.0, 0.0]), authored),
        "Rz180": qmul(np.array([0.0, 0.0, 0.0, 1.0]), authored),
    }
    best_name, best_q, best_dz = None, None, 1e9
    scores = {}
    for name, q in cands.items():
        m.body_quat[palm] = _normalize(q)
        d.qpos[:] = 0.0
        mujoco.mj_forward(m, d)
        z0 = np.mean([d.geom_xpos[g, 2] for g in tips])
        for n, j in flex:
            adr = m.jnt_qposadr[j]
            lo, hi = m.jnt_range[j]
            d.qpos[adr] = float(np.clip(1.0, lo, hi))
        mujoco.mj_forward(m, d)
        z1 = np.mean([d.geom_xpos[g, 2] for g in tips])
        dz = float(z1 - z0)
        scores[name] = dz
        if dz < best_dz:
            best_dz, best_name, best_q = dz, name, _normalize(q)
    best_q = np.asarray(best_q, dtype=float)
    best_q.flags.writeable = False
    mount_quat.scores = scores
    mount_quat.name = best_name
    return best_q


def _position_actuator(spec, name, joint, kp, kv, forcerange, ctrlrange):
    act = spec.add_actuator(name=name)
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.target = joint
    act.dyntype = mujoco.mjtDyn.mjDYN_NONE
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = kp
    act.biasprm[0] = 0.0
    act.biasprm[1] = -kp
    act.biasprm[2] = -kv
    act.gear[0] = 1.0
    act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    act.forcerange[:] = forcerange
    act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    act.ctrlrange[:] = ctrlrange
    return act


def build(obj: dict, quat: np.ndarray, dt: float = 0.001):
    """obj keys: shape, size, mass, mu, xy. size is a float or a triple of half-extents.

    Returns (model, data, info).
    """
    spec = mujoco.MjSpec.from_file(LEAP_RIGHT)
    spec.option.timestep = dt
    palm = spec.find_body("palm")
    palm.quat[:] = np.asarray(quat, dtype=float)

    ranges = {"arm_x": (-0.25, 0.25), "arm_y": (-0.25, 0.25), "arm_z": (-0.20, 0.40)}
    axes = {"arm_x": (1, 0, 0), "arm_y": (0, 1, 0), "arm_z": (0, 0, 1)}
    for name in ARM_JOINTS:
        j = palm.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE)
        j.axis[:3] = axes[name]
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        j.range[:] = ranges[name]
        j.actgravcomp = 1
    # Slides stay in world axes. Yaw is the last joint, so it rotates the hand
    # about vertical without rotating the slide axes.
    yaw_j = palm.add_joint(name="arm_yaw", type=mujoco.mjtJoint.mjJNT_HINGE)
    yaw_j.axis[:3] = (0.0, 0.0, 1.0)
    yaw_j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    yaw_j.range[:] = (-np.pi, np.pi)
    yaw_j.actgravcomp = 1

    for act in spec.actuators:
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange[:] = (-TAU_MAX_NM, TAU_MAX_NM)

    # Payload limit is filled after compile, once the hand mass is known.
    # A placeholder force range is overwritten on the compiled model.
    for name in ARM_JOINTS:
        lo, hi = ranges[name]
        _position_actuator(spec, name + "_act", name, ARM_KP, ARM_KV,
                           (-ARM_PAYLOAD_N, ARM_PAYLOAD_N), (lo, hi))
    _position_actuator(spec, "arm_yaw_act", "arm_yaw", ARM_KP, ARM_KV,
                       (-ARM_PAYLOAD_N, ARM_PAYLOAD_N), (-np.pi, np.pi))

    table = spec.worldbody.add_body(name="table")
    table.pos[:] = (0.0, 0.0, -0.02)
    tg = table.add_geom(name="table_geom", type=mujoco.mjtGeom.mjGEOM_BOX)
    tg.size[:] = (0.30, 0.30, 0.02)
    tg.friction[0] = 0.8
    tg.friction[1] = 0.005
    tg.friction[2] = 0.0001

    half = _half_extents(obj)
    # Top of the table is z = 0. Sit the object 0.5 mm above it.
    z = float(half[2]) + 0.0005
    body = spec.worldbody.add_body(name="object")
    body.pos[:] = (float(obj["xy"][0]), float(obj["xy"][1]), z)
    body.add_freejoint(name="object_free")
    og = body.add_geom(name="object_geom", type=_geom_type(obj["shape"]))
    og.size[:] = half
    og.mass = float(obj["mass"])
    og.density = 0.0
    og.friction[0] = float(obj["mu"])
    og.friction[1] = 0.005
    og.friction[2] = 0.0001
    if obj["shape"] == "cylinder":
        # MuJoCo cylinder size is (radius, half-height). _half_extents encodes that.
        pass

    model = spec.compile()
    model.opt.timestep = dt
    data = mujoco.MjData(model)

    hand_mass = 0.0
    skip = set()
    for nm in ("object", "table", "world"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm)
        if bid >= 0:
            skip.add(bid)
    for b in range(model.nbody):
        if b not in skip:
            hand_mass += float(model.body_mass[b])
    arm_force = hand_mass * 9.81 + ARM_PAYLOAD_N
    for name in ARM_JOINTS:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name + "_act")
        model.actuator_forcerange[aid] = (-arm_force, arm_force)
    # Yaw limit is that same push, times the hand's measured horizontal reach.
    # A vertical hinge does not hold the hand's weight.
    mujoco.mj_forward(model, data)
    palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm")
    origin = data.xpos[palm_id]
    reach = 0.0
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) == 0:
            continue
        if int(model.geom_bodyid[g]) in skip:
            continue
        reach = max(reach, float(np.hypot(
            data.geom_xpos[g, 0] - origin[0], data.geom_xpos[g, 1] - origin[1])))
    yaw_tau = arm_force * max(reach, 1e-3)
    yaw_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "arm_yaw_act")
    model.actuator_forcerange[yaw_id] = (-yaw_tau, yaw_tau)

    info = {
        "hand_mass": hand_mass,
        "arm_force": arm_force,
        "yaw_reach_m": reach,
        "yaw_tau": yaw_tau,
        "object_z": z,
        "half": half.tolist(),
        "dt": dt,
        "quat_name": getattr(mount_quat, "name", None),
        "quat": np.asarray(quat, dtype=float).tolist(),
        "solref_geom": model.geom_solref[0].tolist() if model.ngeom else None,
        "integrator": int(model.opt.integrator),
        "cone": int(model.opt.cone),
        "impratio": float(model.opt.impratio),
    }
    return model, data, info


def _geom_type(shape: str):
    return {
        "cube": mujoco.mjtGeom.mjGEOM_BOX,
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    }[shape]


def _half_extents(obj: dict) -> np.ndarray:
    shape = obj["shape"]
    size = obj["size"]
    if shape in ("cube", "box"):
        if np.isscalar(size):
            return np.array([float(size), float(size), float(size)])
        return np.array([float(x) for x in size], dtype=float)
    if shape == "sphere":
        r = float(size)
        return np.array([r, 0.0, 0.0])
    if shape == "cylinder":
        # size = (radius, half-height) or a single number meaning both.
        if np.isscalar(size):
            return np.array([float(size), float(size), 0.0])
        return np.array([float(size[0]), float(size[1]), 0.0])
    raise ValueError(shape)


def bounding_radius(obj: dict) -> float:
    shape = obj["shape"]
    size = obj["size"]
    if shape in ("cube", "box"):
        h = _half_extents(obj)
        return float(np.linalg.norm(h))
    if shape == "sphere":
        return float(size)
    if shape == "cylinder":
        h = _half_extents(obj)
        return float(np.hypot(h[0], h[1]))
    raise ValueError(shape)


def index_maps(m):
    qadr = {}
    dof = {}
    for n in list(FINGER_JOINTS) + list(ARM_JOINTS) + ["arm_yaw"]:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        qadr[n] = int(m.jnt_qposadr[j])
        dof[n] = int(m.jnt_dofadr[j])
    act = {}
    for i in range(m.nu):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        act[name] = i
    obj_j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_free")
    return {
        "qadr": qadr,
        "dof": dof,
        "act": act,
        "object_qadr": int(m.jnt_qposadr[obj_j]),
        "object_body": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")),
        "object_geom": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object_geom")),
        "table_geom": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_geom")),
        "tips": [int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)) for n in TIP_GEOMS],
    }
