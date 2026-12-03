"""Execute the solved synergy command. The same ctrl timeline at both timesteps."""

import numpy as np
import mujoco

from handlaw.constants import (
    APPROACH_CLEARANCE,
    ARM_JOINTS,
    FINGER_JOINTS,
    LIFT_HEIGHT,
    PASS_DZ,
    PASS_RADIUS,
)
from handlaw.plant import index_maps
from handlaw.solve import _apply


def _smooth(t):
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _table_normal(m, d, maps) -> float:
    buf = np.zeros(6)
    total = 0.0
    table = maps["table_geom"]
    obj = maps["object_geom"]
    for i in range(d.ncon):
        g1 = int(d.contact.geom1[i])
        g2 = int(d.contact.geom2[i])
        if table in (g1, g2) and obj in (g1, g2):
            mujoco.mj_contactForce(m, d, i, buf)
            total += float(buf[0])
    return total


def _hand_contacts(d, maps) -> int:
    obj = maps["object_geom"]
    table = maps["table_geom"]
    n = 0
    for i in range(d.ncon):
        g1 = int(d.contact.geom1[i])
        g2 = int(d.contact.geom2[i])
        other = g2 if g1 == obj else g1 if g2 == obj else -1
        if other >= 0 and other != table:
            n += 1
    return n


def _ctrl_from(m, maps, arm, finger, yaw: float = 0.0):
    ctrl = np.zeros(m.nu)
    for i, n in enumerate(FINGER_JOINTS):
        ctrl[maps["act"][n + "_act"]] = finger[i]
    for i, n in enumerate(ARM_JOINTS):
        ctrl[maps["act"][n + "_act"]] = arm[i]
    if "arm_yaw_act" in maps["act"]:
        ctrl[maps["act"]["arm_yaw_act"]] = float(yaw)
    return ctrl


def rollout(m, d, syn, obj, plan: dict) -> dict:
    maps = index_maps(m)
    chosen = plan["chosen"]
    if chosen is None:
        arm = np.array(plan["frame"]["arm_nom"], dtype=float)
        q_touch = syn["q_open"].copy()
        q_cmd = q_touch.copy()
    else:
        arm = np.array(chosen["arm"], dtype=float)
        q_touch = np.array(chosen["q"], dtype=float)
        q_cmd = np.array(chosen["q_cmd"], dtype=float)
    close_dir = np.array(plan["frame"]["close_dir"], dtype=float)
    hover = arm - APPROACH_CLEARANCE * close_dir
    obj_pos = np.array(plan["frame"]["obj_pos"], dtype=float)

    # The finger actuators saturate at TAU_MAX, so a large close does not
    # finish in a fixed 0.8 s. Ramp the command, then wait until two digits
    # are on the object (or the wait expires) before the arm lifts.
    T_settle, T_app, T_ramp, T_wait, T_lift, T_hold = 0.40, 0.60, 0.80, 2.50, 0.80, 0.60
    t_app0 = T_settle
    t_ramp0 = t_app0 + T_app
    t_ramp1 = t_ramp0 + T_ramp

    mujoco.mj_resetData(m, d)
    _apply(m, d, maps, syn, hover, syn["q_open"], obj_pos)
    d.ctrl[:] = _ctrl_from(m, maps, hover, syn["q_open"])
    dt = float(m.opt.timestep)
    t = 0.0
    t_end_cap = t_ramp1 + T_wait + T_lift + T_hold + 0.1
    z_rest = None
    trace_t = []
    trace_z = []
    next_sample = 0.0
    exploded = False
    z_max = -1e9
    xy_rest = None
    lift_t0 = None
    grasp_time = 0.0
    while t < t_end_cap:
        if t < t_app0:
            arm_t = hover
            q_t = syn["q_open"]
        elif t < t_ramp0:
            a = _smooth((t - t_app0) / T_app)
            arm_t = (1 - a) * hover + a * arm
            q_t = syn["q_open"]
        elif lift_t0 is None:
            a = _smooth(min(1.0, (t - t_ramp0) / T_ramp))
            arm_t = arm
            q_t = (1 - a) * syn["q_open"] + a * q_cmd
            if a >= 1.0 and _hand_contacts(d, maps) >= 2:
                grasp_time += dt
            else:
                grasp_time = 0.0
            if grasp_time >= 0.15 or t >= t_ramp1 + T_wait:
                lift_t0 = t
        else:
            elapsed = t - lift_t0
            if elapsed < T_lift:
                a = _smooth(elapsed / T_lift)
                arm_t = arm.copy()
                arm_t[2] = arm[2] + a * LIFT_HEIGHT
                q_t = q_cmd
            elif elapsed < T_lift + T_hold:
                arm_t = arm.copy()
                arm_t[2] = arm[2] + LIFT_HEIGHT
                q_t = q_cmd
            else:
                break
        d.ctrl[:] = _ctrl_from(m, maps, arm_t, q_t)
        mujoco.mj_step(m, d)
        t += dt
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            exploded = True
            break
        z = float(d.xpos[maps["object_body"], 2])
        z_max = max(z_max, z)
        if z_rest is None and t >= t_app0:
            z_rest = z
            xy_rest = d.xpos[maps["object_body"], :2].copy()
        if t >= next_sample:
            trace_t.append(t)
            trace_z.append(z)
            next_sample += 0.05

    z_end = float(d.xpos[maps["object_body"], 2]) if not exploded else float("nan")
    xy_end = d.xpos[maps["object_body"], :2].copy() if not exploded else np.zeros(2)
    table_f = 0.0 if exploded else _table_normal(m, d, maps)
    n_hand = 0 if exploded else _hand_contacts(d, maps)
    dz = (z_end - z_rest) if z_rest is not None and not exploded else float("nan")
    drift = float(np.linalg.norm(xy_end - xy_rest)) if xy_rest is not None and not exploded else float("nan")
    passed = bool(
        (not exploded)
        and np.isfinite(dz)
        and dz >= PASS_DZ
        and table_f < 0.30
        and drift <= PASS_RADIUS
        and n_hand >= 1
    )
    return {
        "dt": dt,
        "exploded": exploded,
        "z_rest": z_rest,
        "z_end": z_end,
        "z_max": z_max,
        "dz": dz,
        "drift": drift,
        "table_normal": table_f,
        "hand_contacts": n_hand,
        "pass": passed,
        "trace_t": trace_t[::2],
        "trace_z": trace_z[::2],
        "qpos_end_finite": bool(np.isfinite(d.qpos).all()),
        "lift_t0": lift_t0,
        "waited_for_grasp": bool(lift_t0 is not None and lift_t0 < t_ramp1 + T_wait - 1e-6),
    }
