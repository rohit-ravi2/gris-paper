"""Two executions of one certified grasp. The wrench plan is not changed.

v0.4 lockstep: only the planned digit that is furthest from the object
advances. A faster digit waits at its measured joints, so the thumb cannot
arrive and shove the object while the middle is still closing.

v0.5 preshape: the same finger motion runs at a raised arm height where the
whole close stays outside the contact gap, then the arm translates down.
The height is the smallest clearance that clears the object. The object
shape is an input; the rule is the same for every object.

Neither law retunes a gain to the dev cube. The contact gap, the torque
band, and the confirm window are the constants already fixed in the law.

v0.14 sync closes at the certified arm and advances only the furthest
planned digit. v0.15 meter uses that same rule, and the command creeps
at DESCEND_SPEED instead of stepping to the final target. A step to the
target saturates the finger torque and the first contact shoves the object.

v0.17 load keeps that creep until both planned digits have a solver
contact, then holds the wrench torque. A position actuator makes
tau = kp * (q_des - q). A fixed q_cmd unloads once the joint arrives.
The offset stored in q_cmd - q_touch is the planned tau/kp, and it is
reapplied from the measured angle. The offset is not increased.

v0.18 pace uses that torque hold, and the arm's lift does not get more
than one contact window ahead of the measured object. v0.18 carry uses
the same hold and adds the object's yaw change to the wrist, so the
planned relative yaw is kept. Neither one raises the planned torque.

v0.19 wrap uses the meter creep until both planned digits touch, then
commands the certified pose and leaves it there through the lift. A
torque chase has an equilibrium at every blocked angle. The certified
pose has one.

v0.20 live keeps that creep, and once both digits are on the object it
re-solves the lift wrench on the solver contacts. The lift waits until
that wrench passes the same slack, margin, and support gates. The
command is that solution's torque. A failed solve does not raise it.
"""

import numpy as np
import mujoco

from handlaw.constants import (
    APPROACH_CLEARANCE,
    ARM_JOINTS,
    CONTACT_GAP,
    FINGER_JOINTS,
    FINGER_KP,
    FORCE_SLACK_FLOOR_N,
    FORCE_SLACK_FRAC,
    LIFT_HEIGHT,
    MARGIN_MIN,
    PASS_DZ,
    PASS_RADIUS,
    TAU_MAX_NM,
    TORQUE_SLACK_MAX_NM,
)
from handlaw.plant import combine_mu, friction_rule
from handlaw.rollout import _ctrl_from, _hand_contacts, _smooth, _table_normal
from handlaw.solve import _apply, _hand_geoms, _orthonormal, _table_penetrating, requested_wrench
from handlaw.wrench import solve_wrench

DIGITS = ("if", "mf", "rf", "th")
SLICES = {
    "if": slice(0, 4),
    "mf": slice(4, 8),
    "rf": slice(8, 12),
    "th": slice(12, 16),
}

# Abort caps, not close-time gains. Lift is gated by two contacts.
# A cap that fires is reported and is not raised inside the same version.
EQUALIZE_CAP_S = 5.0
TRACK_CAP_S = 6.0
CONFIRM_S = 0.15
# One contact-gap per confirm window. Same gap the wrench law calls a contact.
DESCEND_SPEED = CONTACT_GAP / CONFIRM_S
# Position-actuator steady state under the torque clamp: tau = kp * error.
TRACK_BAND = TAU_MAX_NM / FINGER_KP
CLEARANCE_MAX = 0.18
# Executions that hold the wrench torque instead of a fixed finger pose.
TORQUE_ARRIVALS = ("load", "pace", "carry")


def lockstep_targets(q_open, q_cmd, q_meas, gaps, digits) -> np.ndarray:
    """Command the furthest planned digits toward q_cmd. Hold the others.

    Unplanned digits stay at the open posture. A digit that has already
    penetrated is held even if a numerical tie would chase it deeper.
    """
    q = np.array(q_open, dtype=float).copy()
    if not digits:
        return q
    gmax = max(float(gaps[d]) for d in digits)
    for d in digits:
        gap = float(gaps[d])
        chase = gap >= gmax - 1e-9 and gap >= -0.002
        q[SLICES[d]] = np.array(q_cmd, dtype=float)[SLICES[d]] if chase else np.array(q_meas, dtype=float)[SLICES[d]]
    return q


def _finger_q(d, maps) -> np.ndarray:
    return np.array([float(d.qpos[maps["qadr"][n]]) for n in FINGER_JOINTS])


def _digit_box_gaps(m, d, maps, digits) -> dict:
    """How far each planned digit is from the object.

    A geomDistance query with a 1 m cap reports boxes tens of millimetres
    inside the cube when the contact solver has no contact there. Readings
    deeper than the 4 mm spear depth are kept only when the solver lists
    that geom. Outside the contact window the gap is the window itself, so
    two digits that have not arrived yet stay tied. Tip meshes are included
    because they are what the solver hits first.
    """
    obj = maps["object_geom"]
    solver = {}
    for i in range(d.ncon):
        g1 = int(d.contact.geom1[i])
        g2 = int(d.contact.geom2[i])
        if obj not in (g1, g2):
            continue
        other = g2 if g1 == obj else g1
        dist = float(d.contact.dist[i])
        if other not in solver or dist < solver[other]:
            solver[other] = dist
    tips = {int(g) for g in maps.get("tips", [])}
    fromto = np.zeros(6)
    mesh = int(mujoco.mjtGeom.mjGEOM_MESH)
    out = {}
    for dig in digits:
        best = CONTACT_GAP
        prefix = dig + "_"
        for g in range(m.ngeom):
            if int(m.geom_contype[g]) == 0:
                continue
            if int(m.geom_type[g]) == mesh and g not in tips:
                continue
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
            if name != dig and not name.startswith(prefix):
                continue
            if g in solver:
                best = min(best, solver[g])
                continue
            dist = float(mujoco.mj_geomDistance(m, d, g, obj, CONTACT_GAP, fromto))
            if dist <= -0.004 or dist >= CONTACT_GAP - 1e-9:
                continue
            best = min(best, dist)
        out[dig] = best
    return out


def _blend_close(q_open, q_cmd, alphas, digits) -> np.ndarray:
    """Open hand, with each planned digit blended toward its command."""
    q = np.array(q_open, dtype=float).copy()
    q_cmd = np.array(q_cmd, dtype=float)
    q_open = np.array(q_open, dtype=float)
    for dgt in digits:
        a = float(alphas.get(dgt, 0.0))
        sl = SLICES[dgt]
        q[sl] = (1.0 - a) * q_open[sl] + a * q_cmd[sl]
    return q


def _closing_rates(m, d, maps, syn, arm, q_open, q_cmd, obj_pos, yaw, digits) -> dict:
    """Alpha rate (1/s) so the fingertip approaches at DESCEND_SPEED.

    The lever is the distance from the digit's root joint to its tip,
    measured on the open hand. The same arm speed, not a per-object gain.
    """
    q_open = np.array(q_open, dtype=float)
    q_cmd = np.array(q_cmd, dtype=float)
    _apply(m, d, maps, syn, arm, q_open, obj_pos, yaw=yaw)
    roots = {"if": "if_mcp", "mf": "mf_mcp", "rf": "rf_mcp", "th": "th_cmc"}
    rates = {}
    for dgt in digits:
        sl = SLICES[dgt]
        delta = float(np.linalg.norm(q_cmd[sl] - q_open[sl]))
        if delta < 1e-4:
            rates[dgt] = 1.0
            continue
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, roots[dgt])
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, dgt + "_tip")
        lever = float(np.linalg.norm(d.geom_xpos[gid] - d.xanchor[jid]))
        rates[dgt] = float((DESCEND_SPEED / max(lever, 1e-3)) / delta)
    return rates


def _finger_limits(m) -> tuple:
    lo = np.zeros(len(FINGER_JOINTS))
    hi = np.zeros(len(FINGER_JOINTS))
    for i, name in enumerate(FINGER_JOINTS):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo[i] = float(m.jnt_range[jid, 0])
        hi[i] = float(m.jnt_range[jid, 1])
    return lo, hi


def _planned_preload(q_touch, q_cmd, digits) -> np.ndarray:
    """Joint offset whose steady torque is the wrench solution.

    q_cmd was stored as q_touch + tau/kp, clipped to the joint range.
    Clip again at the actuator band so a bad plan cannot ask for more
    than TAU_MAX. Joints outside the planned digits stay at zero.
    """
    pre = np.zeros(len(q_cmd), dtype=float)
    q_touch = np.asarray(q_touch, dtype=float)
    q_cmd = np.asarray(q_cmd, dtype=float)
    for dgt in digits:
        sl = SLICES[dgt]
        pre[sl] = np.clip(q_cmd[sl] - q_touch[sl], -TRACK_BAND, TRACK_BAND)
    return pre


def _torque_command(q_open, q_meas, preload, digits, qlim) -> np.ndarray:
    """Position target that keeps the planned torque as the joint moves."""
    q = np.array(q_open, dtype=float).copy()
    q_meas = np.asarray(q_meas, dtype=float)
    lo, hi = qlim
    for dgt in digits:
        sl = SLICES[dgt]
        q[sl] = np.clip(q_meas[sl] + preload[sl], lo[sl], hi[sl])
    return q


def _digit_bodies(m, d, maps, digits) -> set:
    """Hand bodies of the planned digits that have a contact inside the window."""
    obj = maps["object_geom"]
    table = maps["table_geom"]
    hit = set()
    want = list(digits)
    for i in range(d.ncon):
        g1 = int(d.contact.geom1[i])
        g2 = int(d.contact.geom2[i])
        if obj not in (g1, g2):
            continue
        if float(d.contact.dist[i]) > CONTACT_GAP:
            continue
        other = g2 if g1 == obj else g1
        if other == table:
            continue
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[other])) or ""
        for dgt in want:
            if body == dgt or body.startswith(dgt + "_"):
                hit.add(body)
                break
    return hit


def _digits_touching(m, d, maps, digits) -> set:
    """Planned digits that have a solver contact inside the contact window."""
    obj = maps["object_geom"]
    hit = set()
    want = list(digits)
    for i in range(d.ncon):
        g1 = int(d.contact.geom1[i])
        g2 = int(d.contact.geom2[i])
        if obj not in (g1, g2):
            continue
        if float(d.contact.dist[i]) > CONTACT_GAP:
            continue
        other = g2 if g1 == obj else g1
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[other])) or ""
        for dgt in want:
            if body == dgt or body.startswith(dgt + "_"):
                hit.add(dgt)
    return hit


def _object_yaw(data, maps) -> float:
    """Yaw of the object about world Z, from its quaternion."""
    q = data.xquat[maps["object_body"]]
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _paced_z(z0, elapsed, data, maps, state) -> float:
    """Lift the arm, but do not outrun the object by more than the contact window."""
    obj_z = float(data.xpos[maps["object_body"]][2])
    if state.get("z_obj0") is None:
        state["z_obj0"] = obj_z
    rise = max(0.0, obj_z - state["z_obj0"])
    if elapsed < 0.80:
        sched = _smooth(elapsed / 0.80) * LIFT_HEIGHT
    else:
        sched = LIFT_HEIGHT
    return float(z0 + min(sched, rise + CONTACT_GAP))


def _actuator_limits(m, maps) -> np.ndarray:
    limits = np.full(m.nv, np.inf)
    for name in FINGER_JOINTS:
        limits[maps["dof"][name]] = TAU_MAX_NM
    for name in ("arm_x", "arm_y", "arm_z", "arm_yaw"):
        if name not in maps["dof"] or name + "_act" not in maps["act"]:
            continue
        aid = maps["act"][name + "_act"]
        limits[maps["dof"][name]] = float(m.actuator_forcerange[aid, 1])
    return limits


def _solver_wrench_contacts(m, d, maps, rule: str, obj_mu: float) -> list:
    """One solver contact per hand body. geomDistance is not used.

    The normal is the direction the hand pushes the object.
    """
    obj = maps["object_geom"]
    table = maps["table_geom"]
    com = d.xipos[maps["object_body"]].copy()
    best = {}
    for i in range(d.ncon):
        g1 = int(d.contact.geom1[i])
        g2 = int(d.contact.geom2[i])
        if obj not in (g1, g2):
            continue
        other = g2 if g1 == obj else g1
        if other == table:
            continue
        dist = float(d.contact.dist[i])
        if dist > CONTACT_GAP:
            continue
        body = int(m.geom_bodyid[other])
        if body in best and best[body]["dist"] <= dist:
            continue
        nrm = np.array(d.contact.frame[i][:3], dtype=float)
        onto = nrm if g1 != obj else -nrm
        nrm_n = float(np.linalg.norm(onto))
        if nrm_n < 1e-8:
            continue
        onto = onto / nrm_n
        pos = np.array(d.contact.pos[i], dtype=float)
        jacp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, None, pos, body)
        n, t1, t2 = _orthonormal(onto)
        best[body] = {
            "dist": dist,
            "n": n,
            "t1": t1,
            "t2": t2,
            "r": pos - com,
            "jac": jacp,
            "mu": combine_mu(rule, float(m.geom_friction[other, 0]), obj_mu),
            "digit": _digit_name(m, body),
            "geom": other,
        }
    return list(best.values())


def _digit_name(m, bodyid: int) -> str:
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bodyid) or ""
    for dgt in DIGITS:
        if name == dgt or name.startswith(dgt + "_"):
            return dgt
    return name


def _live_preload(m, d, maps, obj, limits, rule: str):
    """Finger-joint offset for the wrench of the contacts that exist now.

    Returns (preload, summary) when the existing gates pass, else (None, summary).
    The offset is clipped to the actuator band. It is not raised past that.
    """
    w = requested_wrench(float(obj["mass"]), "lift", mu_table=float(obj.get("mu_table", 0.8)))
    cts = _solver_wrench_contacts(m, d, maps, rule, float(obj["mu"]))
    summary = {"n": len(cts), "ok": False}
    if len(cts) < 2:
        return None, summary
    sol = solve_wrench(cts, w, limits)
    force_tol = FORCE_SLACK_FRAC * float(np.linalg.norm(w[:3])) + FORCE_SLACK_FLOOR_N
    digits = {cts[i]["digit"] for i in range(len(cts)) if i < len(sol.fn) and sol.fn[i] > 0.05}
    ok = bool(
        sol.success
        and sol.force_slack <= force_tol
        and sol.torque_slack <= TORQUE_SLACK_MAX_NM
        and len(digits) >= 2
        and sol.margin + 1e-6 >= MARGIN_MIN
    )
    summary.update({
        "ok": ok,
        "margin": float(sol.margin),
        "force_slack": float(sol.force_slack),
        "torque_slack": float(sol.torque_slack),
        "digits": sorted(digits),
    })
    if not ok:
        return None, summary
    pre = np.zeros(len(FINGER_JOINTS))
    for i, name in enumerate(FINGER_JOINTS):
        pre[i] = float(np.clip(sol.tau[maps["dof"][name]] / FINGER_KP, -TRACK_BAND, TRACK_BAND))
    return pre, summary


def _live_targets(q_meas, preload, qlim) -> np.ndarray:
    lo, hi = qlim
    return np.clip(np.asarray(q_meas, dtype=float) + np.asarray(preload, dtype=float), lo, hi)


def _digit_geoms(m) -> dict:
    groups = {p: [] for p in DIGITS}
    for g in range(m.ngeom):
        if int(m.geom_contype[g]) == 0:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        for p in DIGITS:
            if name.startswith(p + "_") or name == p:
                groups[p].append(g)
                break
    return groups


def _gaps(m, d, maps, groups, digits) -> dict:
    obj = maps["object_geom"]
    fromto = np.zeros(6)
    out = {}
    for dig in digits:
        geoms = groups.get(dig) or []
        if not geoms:
            out[dig] = 1.0
            continue
        dists = [
            float(mujoco.mj_geomDistance(m, d, g, obj, 1.0, fromto))
            for g in geoms
        ]
        out[dig] = float(min(dists))
    return out


def _tip_dists(m, d, maps) -> list:
    obj = maps["object_geom"]
    fromto = np.zeros(6)
    return [
        float(mujoco.mj_geomDistance(m, d, g, obj, 1.0, fromto))
        for g in maps["tips"]
    ]


def _min_hand_dist(m, d, maps, geoms) -> float:
    obj = maps["object_geom"]
    fromto = np.zeros(6)
    return float(min(
        mujoco.mj_geomDistance(m, d, g, obj, 1.0, fromto) for g in geoms
    ))


def find_clearance(m, d, maps, syn, plan) -> dict:
    """Smallest arm-z raise at which the close never enters the contact gap.

    Samples the straight command from q_open to q_cmd. Returns the smallest
    h that stays outside CONTACT_GAP and off the table. If none exists, h is
    the raise with the largest minimum distance and found is false.
    """
    chosen = plan["chosen"]
    if chosen is None:
        return {"h": 0.0, "found": False, "worst": None}
    arm = np.array(chosen["arm"], dtype=float)
    yaw = float(chosen.get("yaw") or 0.0)
    q_open = syn["q_open"]
    q_cmd = np.array(chosen["q_cmd"], dtype=float)
    obj_pos = np.array(plan["frame"]["obj_pos"], dtype=float)
    geoms = _hand_geoms(m, maps)
    best_effort = {"h": 0.0, "worst": -1e9}
    for h in np.linspace(0.0, CLEARANCE_MAX, 37):
        if arm[2] + h > 0.39:
            break
        arm_h = arm.copy()
        arm_h[2] = arm[2] + float(h)
        worst = 1e9
        clear = True
        for a in np.linspace(0.0, 1.0, 11):
            q = (1.0 - a) * q_open + a * q_cmd
            _apply(m, d, maps, syn, arm_h, q, obj_pos, yaw=yaw)
            if _table_penetrating(m, d, maps, geoms):
                clear = False
                worst = -1.0
                break
            md = _min_hand_dist(m, d, maps, geoms)
            worst = min(worst, md)
            if md <= CONTACT_GAP:
                clear = False
                break
        if worst > best_effort["worst"]:
            best_effort = {"h": float(h), "worst": float(worst)}
        if clear:
            return {"h": float(h), "found": True, "worst": float(worst)}
    return {"h": float(best_effort["h"]), "found": False, "worst": float(best_effort["worst"])}


def _tracked(q_meas, q_open, q_cmd) -> bool:
    move = np.abs(q_cmd - q_open) > TRACK_BAND
    if not np.any(move):
        return True
    return bool(np.all(np.abs(q_meas - q_cmd)[move] <= TRACK_BAND))


def _empty_trace():
    return {"t": [], "phase": [], "z": [], "x": [], "y": [], "n": [], "tips": [], "arm": []}


def _sample(trace, t, phase, d, maps, m, next_sample):
    if t < next_sample[0]:
        return
    pos = d.xpos[maps["object_body"]]
    trace["t"].append(float(t))
    trace["phase"].append(phase)
    trace["z"].append(float(pos[2]))
    trace["x"].append(float(pos[0]))
    trace["y"].append(float(pos[1]))
    trace["n"].append(int(_hand_contacts(d, maps)))
    trace["tips"].append(_tip_dists(m, d, maps))
    trace["arm"].append([float(d.qpos[maps["qadr"][n]]) for n in ARM_JOINTS])
    next_sample[0] += 0.10


def _score(exploded, z_rest, z_end, xy_end, xy_rest, table_f, n_hand) -> dict:
    dz = (z_end - z_rest) if z_rest is not None and not exploded else float("nan")
    drift = (
        float(np.linalg.norm(xy_end - xy_rest))
        if xy_rest is not None and not exploded
        else float("nan")
    )
    passed = bool(
        (not exploded)
        and np.isfinite(dz)
        and dz >= PASS_DZ
        and table_f < 0.30
        and drift <= PASS_RADIUS
        and n_hand >= 1
    )
    return {"dz": dz, "drift": drift, "pass": passed, "table_normal": table_f,
            "hand_contacts": n_hand, "z_end": z_end}


def _zoh(replay, t):
    """Last command whose timestamp is <= t."""
    arm, q, phase = replay[0][1], replay[0][2], replay[0][3]
    for row in replay:
        if row[0] > t + 1e-12:
            break
        arm, q, phase = row[1], row[2], row[3]
    return arm, q, phase


def _run_loop(m, d, maps, syn, obj_pos, arm_fn, q_fn, t_cap, z_rest_after, yaw: float = 0.0,
              record=None, replay=None):
    """Shared integrator. arm_fn/q_fn return (arm, q, phase, done_flag dict).

    record, when a list, receives the command issued at each step.
    replay, when a list of (t, arm, q, phase), is that command held across
    a finer step. The 0.5 ms run then sees the 1 ms command, not a second
    feedback loop.
    """
    mujoco.mj_resetData(m, d)
    if replay is None:
        arm0, q0, _, _ = arm_fn(0.0, d, None)
    else:
        arm0, q0 = replay[0][1], replay[0][2]
    _apply(m, d, maps, syn, arm0, q0, obj_pos, yaw=yaw)
    d.ctrl[:] = _ctrl_from(m, maps, arm0, q0, yaw=yaw)
    dt = float(m.opt.timestep)
    t = 0.0
    trace = _empty_trace()
    next_sample = [0.0]
    exploded = False
    z_rest = None
    xy_rest = None
    z_max = -1e9
    first_motion_t = None
    info = {}
    while t < t_cap:
        if replay is None:
            arm_t, q_t, phase, step_info = arm_fn(t, d, info)
            info = step_info
            if record is not None:
                record.append((
                    float(t),
                    np.array(arm_t, dtype=float).copy(),
                    np.array(q_t, dtype=float).copy(),
                    phase,
                ))
            if info.get("stop"):
                break
        else:
            if t > replay[-1][0] + 1e-12:
                break
            arm_t, q_t, phase = _zoh(replay, t)
            step_info = info
        use_yaw = float(info.get("yaw_cmd", yaw)) if info else float(yaw)
        d.ctrl[:] = _ctrl_from(m, maps, arm_t, q_t, yaw=use_yaw)
        mujoco.mj_step(m, d)
        t += dt
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            exploded = True
            break
        pos = d.xpos[maps["object_body"]]
        z_max = max(z_max, float(pos[2]))
        if z_rest is None and t >= z_rest_after:
            z_rest = float(pos[2])
            xy_rest = pos[:2].copy()
        if (
            first_motion_t is None
            and xy_rest is not None
            and float(np.linalg.norm(pos[:2] - xy_rest)) > 0.01
        ):
            first_motion_t = float(t)
        _sample(trace, t, phase, d, maps, m, next_sample)
    z_end = float(d.xpos[maps["object_body"], 2]) if not exploded else float("nan")
    xy_end = d.xpos[maps["object_body"], :2].copy() if not exploded else np.zeros(2)
    table_f = 0.0 if exploded else _table_normal(m, d, maps)
    n_hand = 0 if exploded else _hand_contacts(d, maps)
    scored = _score(exploded, z_rest, z_end, xy_end, xy_rest, table_f, n_hand)
    scored.update({
        "dt": dt,
        "exploded": exploded,
        "z_rest": z_rest,
        "z_max": z_max,
        "qpos_end_finite": bool(np.isfinite(d.qpos).all()),
        "first_motion_t": first_motion_t,
        "trace": trace,
    })
    scored.update({k: info.get(k) for k in (
        "lift_t0", "cap_fired", "tracked", "clearance_h", "clearance_found",
        "z_at_grasp", "arm_err", "z_meas", "loaded", "load_t",
        "live_hits", "live_tries",
    ) if k in info or True})
    # Keep explicit fields even when the loop broke before they were set.
    for k, default in (("lift_t0", info.get("lift_t0")), ("cap_fired", info.get("cap_fired", False)),
                       ("tracked", info.get("tracked")), ("clearance_h", info.get("clearance_h")),
                       ("clearance_found", info.get("clearance_found")),
                       ("z_at_grasp", info.get("z_at_grasp")),
                       ("arm_err", info.get("arm_err")),
                       ("z_meas", info.get("z_meas")),
                       ("loaded", info.get("loaded", False)),
                       ("load_t", info.get("load_t")),
                       ("live_hits", info.get("live_hits", 0)),
                       ("live_tries", info.get("live_tries", 0))):
        scored[k] = info.get(k, default)
    return scored


def rollout_equalize(m, d, syn, obj, plan: dict) -> dict:
    maps = index_from_plan(m, plan)
    chosen = plan["chosen"]
    groups = _digit_geoms(m)
    if chosen is None:
        arm = np.array(plan["frame"]["arm_nom"], dtype=float)
        q_cmd = syn["q_open"].copy()
        digits = []
    else:
        arm = np.array(chosen["arm"], dtype=float)
        q_cmd = np.array(chosen["q_cmd"], dtype=float)
        digits = list(chosen.get("digits") or [])
    close_dir = np.array(plan["frame"]["close_dir"], dtype=float)
    hover = arm - APPROACH_CLEARANCE * close_dir
    obj_pos = np.array(plan["frame"]["obj_pos"], dtype=float)
    q_open = syn["q_open"]
    t_app0 = 0.40
    t_convoy0 = t_app0 + 0.60
    t_convoy1 = t_convoy0 + EQUALIZE_CAP_S
    t_cap = t_convoy1 + 0.80 + 0.60 + 0.1

    state = {"lift_t0": None, "grasp_time": 0.0, "cap_fired": False}

    def arm_fn(t, data, info):
        if t < t_app0:
            return hover, q_open, "settle", {**state, "phase": "settle"}
        if t < t_convoy0:
            a = _smooth((t - t_app0) / 0.60)
            return (1 - a) * hover + a * arm, q_open, "approach", state
        if state["lift_t0"] is None:
            gaps = _gaps(m, data, maps, groups, digits) if digits else {}
            q_meas = _finger_q(data, maps)
            q_t = lockstep_targets(q_open, q_cmd, q_meas, gaps, digits)
            n_hand = _hand_contacts(data, maps)
            in_window = bool(digits) and all(gaps[d] <= CONTACT_GAP for d in digits)
            if in_window and n_hand >= 2:
                state["grasp_time"] += float(m.opt.timestep)
            else:
                state["grasp_time"] = 0.0
            if state["grasp_time"] >= CONFIRM_S or t >= t_convoy1:
                state["lift_t0"] = float(t)
                state["cap_fired"] = bool(t >= t_convoy1 and state["grasp_time"] < CONFIRM_S)
            return arm, q_t, "convoy", state
        elapsed = t - state["lift_t0"]
        arm_t = arm.copy()
        if elapsed < 0.80:
            arm_t[2] = arm[2] + _smooth(elapsed / 0.80) * LIFT_HEIGHT
            return arm_t, q_cmd, "lift", state
        if elapsed < 0.80 + 0.60:
            arm_t[2] = arm[2] + LIFT_HEIGHT
            return arm_t, q_cmd, "hold", state
        state["stop"] = True
        return arm, q_cmd, "hold", state

    out = _run_loop(m, d, maps, syn, obj_pos, arm_fn, None, t_cap, z_rest_after=t_app0)
    out["digits"] = digits
    out["law_exec"] = "equalize"
    return out


def rollout_preshape(m, d, syn, obj, plan: dict) -> dict:
    maps = index_from_plan(m, plan)
    chosen = plan["chosen"]
    clearance = plan.get("clearance") or {"h": 0.0, "found": False}
    h = float(clearance.get("h") or 0.0)
    if chosen is None:
        arm = np.array(plan["frame"]["arm_nom"], dtype=float)
        q_cmd = syn["q_open"].copy()
    else:
        arm = np.array(chosen["arm"], dtype=float)
        q_cmd = np.array(chosen["q_cmd"], dtype=float)
    q_open = syn["q_open"]
    raised = arm.copy()
    raised[2] = arm[2] + h
    obj_pos = np.array(plan["frame"]["obj_pos"], dtype=float)
    t_close0 = 0.40
    t_close1 = t_close0 + TRACK_CAP_S
    # Descend from h at DESCEND_SPEED, plus confirm, lift, hold, and a margin.
    t_descend = h / DESCEND_SPEED + 1.0
    t_cap = t_close1 + 0.20 + t_descend + 0.80 + 0.60 + 0.2

    state = {
        "lift_t0": None,
        "grasp_time": 0.0,
        "cap_fired": False,
        "tracked": False,
        "track_t": None,
        "descend_t0": None,
        "clearance_h": h,
        "clearance_found": bool(clearance.get("found")),
        "z_at_grasp": None,
    }

    def arm_fn(t, data, info):
        if t < t_close0:
            return raised, q_open, "settle", state
        if state["descend_t0"] is None:
            q_meas = _finger_q(data, maps)
            state["tracked"] = _tracked(q_meas, q_open, q_cmd)
            if state["tracked"] and state["track_t"] is None:
                state["track_t"] = float(t)
            # Hold the tracked posture for 0.20 s so the close velocity dies.
            ready = state["track_t"] is not None and t >= state["track_t"] + 0.20
            if ready or t >= t_close1:
                state["descend_t0"] = float(t)
                state["cap_fired"] = not bool(state["tracked"])
            return raised, q_cmd, "close_air", state
        if state["lift_t0"] is None:
            elapsed = t - state["descend_t0"]
            # Stop at the certified height. Do not crush past it.
            z = max(arm[2], raised[2] - DESCEND_SPEED * elapsed)
            arm_t = arm.copy()
            arm_t[2] = z
            n_hand = _hand_contacts(data, maps)
            if n_hand >= 2:
                state["grasp_time"] += float(m.opt.timestep)
            else:
                state["grasp_time"] = 0.0
            seated = state["grasp_time"] >= CONFIRM_S
            arrived = z <= arm[2] + 1e-6 and elapsed > 0.3
            if seated or (arrived and elapsed > 0.3 + 0.80):
                state["lift_t0"] = float(t)
                state["z_at_grasp"] = float(z)
                if not seated:
                    state["cap_fired"] = True
            return arm_t, q_cmd, "descend", state
        z0 = state["z_at_grasp"] if state["z_at_grasp"] is not None else arm[2]
        elapsed = t - state["lift_t0"]
        arm_t = arm.copy()
        if elapsed < 0.80:
            arm_t[2] = z0 + _smooth(elapsed / 0.80) * LIFT_HEIGHT
            return arm_t, q_cmd, "lift", state
        if elapsed < 0.80 + 0.60:
            arm_t[2] = z0 + LIFT_HEIGHT
            return arm_t, q_cmd, "hold", state
        state["stop"] = True
        return arm, q_cmd, "hold", state

    out = _run_loop(m, d, maps, syn, obj_pos, arm_fn, None, t_cap, z_rest_after=0.20)
    out["law_exec"] = "preshape"
    out["clearance_h"] = h
    out["clearance_found"] = bool(clearance.get("found"))
    return out


TIP_INDEX = {"if": 0, "mf": 1, "rf": 2, "th": 3}


def transport_velocity(J, gaps) -> np.ndarray:
    """Arm velocity that brings the planned tips to the object together.

    While the tip gaps differ by more than the contact gap, move so the
    furthest tip closes and the closest tip does not. Once the gaps match,
    close them together. Speed is capped at twice the quasi-static descent
    rate from the contact gap and the confirm window.
    """
    gaps = np.asarray(gaps, dtype=float)
    J = np.asarray(J, dtype=float)
    cap = 2.0 * DESCEND_SPEED
    if gaps.size == 0:
        return np.zeros(J.shape[1] if J.ndim == 2 else 3)
    spread = float(gaps.max() - gaps.min())
    if spread > CONTACT_GAP and gaps.size >= 2:
        i_f = int(np.argmax(gaps))
        i_c = int(np.argmin(gaps))
        u = -J[i_f].astype(float)
        if float(J[i_c] @ u) < 0.0:
            gc = J[i_c].astype(float)
            denom = float(gc @ gc)
            if denom > 1e-12:
                u = u - ((float(gc @ u) / denom) * gc)
        if float(J[i_f] @ u) >= -1e-6:
            target = np.zeros(gaps.size)
            target[i_f] = -float(gaps[i_f])
            target[i_c] = float(max(spread, CONTACT_GAP))
            u, *_ = np.linalg.lstsq(J, target, rcond=None)
    else:
        u, *_ = np.linalg.lstsq(J, -gaps, rcond=None)
    u = np.asarray(u, dtype=float).reshape(-1)
    speed = float(np.linalg.norm(u))
    if speed > cap:
        u = u * (cap / speed)
    if speed < 1e-8:
        return np.zeros_like(u)
    return u


def approach_step(arm_des, arm_star, J, gaps, dt: float):
    """Equalize the tip gaps, then walk toward the certified arm.

    A straight step is used only when the gaps already match and that step
    does not increase either gap. Otherwise the equal-gap velocity is used.
    Returns the new arm command and the speed.
    """
    cap = 2.0 * DESCEND_SPEED
    gaps = np.asarray(gaps, dtype=float)
    arm_des = np.asarray(arm_des, dtype=float)
    remaining = np.asarray(arm_star, dtype=float) - arm_des
    dist = float(np.linalg.norm(remaining))
    spread = float(gaps.max() - gaps.min()) if gaps.size else 0.0
    if gaps.size >= 2 and spread <= CONTACT_GAP and dist > 1e-4:
        direction = remaining / dist
        pred = np.asarray(J, dtype=float) @ direction
        if np.all(pred <= 1e-3):
            step = min(cap * dt, dist)
            return arm_des + direction * step, step / max(dt, 1e-9)
    vel = transport_velocity(J, gaps)
    return arm_des + vel * dt, float(np.linalg.norm(vel))


def _planned_tip_gaps(m, d, maps, digits) -> np.ndarray:
    dists = _tip_dists(m, d, maps)
    return np.array([dists[TIP_INDEX[dig]] for dig in digits], dtype=float)


def _gap_jacobian(m, d, maps, digits):
    qpos = d.qpos.copy()
    qvel = d.qvel.copy()
    base = _planned_tip_gaps(m, d, maps, digits)
    J = np.zeros((len(digits), 3))
    eps = 1e-3
    for k, name in enumerate(ARM_JOINTS):
        d.qpos[maps["qadr"][name]] = qpos[maps["qadr"][name]] + eps
        mujoco.mj_forward(m, d)
        J[:, k] = (_planned_tip_gaps(m, d, maps, digits) - base) / eps
        d.qpos[:] = qpos
    d.qvel[:] = qvel
    mujoco.mj_forward(m, d)
    return J, base


def find_transport_clearance(m, d, maps, syn, plan) -> dict:
    """Clear height whose closed tips are the most evenly far from the object.

    The sweep must stay outside the contact gap, same rule as the plain
    clearance search. Among those heights, the smallest tip-gap spread wins,
    and a lower height breaks a tie.
    """
    chosen = plan["chosen"]
    if chosen is None:
        return {"h": 0.0, "found": False, "worst": None, "spread": None}
    digits = list(chosen.get("digits") or [])
    arm = np.array(chosen["arm"], dtype=float)
    yaw = float(chosen.get("yaw") or 0.0)
    q_open = syn["q_open"]
    q_cmd = np.array(chosen["q_cmd"], dtype=float)
    obj_pos = np.array(plan["frame"]["obj_pos"], dtype=float)
    geoms = _hand_geoms(m, maps)
    best = None
    best_effort = {"h": 0.0, "worst": -1e9, "spread": 1e9}
    for h in np.linspace(0.0, CLEARANCE_MAX, 37):
        if arm[2] + float(h) > 0.39:
            break
        arm_h = arm.copy()
        arm_h[2] = arm[2] + float(h)
        worst = 1e9
        clear = True
        for a in np.linspace(0.0, 1.0, 11):
            q = (1.0 - a) * q_open + a * q_cmd
            _apply(m, d, maps, syn, arm_h, q, obj_pos, yaw=yaw)
            if _table_penetrating(m, d, maps, geoms):
                clear = False
                worst = -1.0
                break
            md = _min_hand_dist(m, d, maps, geoms)
            worst = min(worst, md)
            if md <= CONTACT_GAP:
                clear = False
                break
        _apply(m, d, maps, syn, arm_h, q_cmd, obj_pos, yaw=yaw)
        if digits:
            tips = _planned_tip_gaps(m, d, maps, digits)
            spread = float(tips.max() - tips.min())
        else:
            spread = 0.0
        if worst > best_effort["worst"]:
            best_effort = {"h": float(h), "worst": float(worst), "spread": spread}
        if not clear:
            continue
        cand = {"h": float(h), "found": True, "worst": float(worst), "spread": spread}
        if best is None or (spread, cand["h"]) < (best["spread"], best["h"]):
            best = cand
    if best is not None:
        return best
    return {
        "h": float(best_effort["h"]),
        "found": False,
        "worst": float(best_effort["worst"]),
        "spread": float(best_effort["spread"]),
    }


def rollout_transport(m, d, syn, obj, plan: dict) -> dict:
    """Close in free space, then translate so the planned tips meet together."""
    maps = index_from_plan(m, plan)
    chosen = plan["chosen"]
    clearance = plan.get("clearance") or {"h": 0.0, "found": False}
    h = float(clearance.get("h") or 0.0)
    if chosen is None:
        arm = np.array(plan["frame"]["arm_nom"], dtype=float)
        q_cmd = syn["q_open"].copy()
        digits = []
        yaw = 0.0
    else:
        arm = np.array(chosen["arm"], dtype=float)
        q_cmd = np.array(chosen["q_cmd"], dtype=float)
        digits = list(chosen.get("approach_digits") or chosen.get("digits") or [])
        yaw = float(chosen.get("yaw") or 0.0)
    q_open = syn["q_open"]
    raised = arm.copy()
    raised[2] = min(0.39, arm[2] + h)
    obj_pos = np.array(plan["frame"]["obj_pos"], dtype=float)
    ranges = []
    for name in ARM_JOINTS:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        ranges.append((float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])))
    t_close0 = 0.40
    transport_cap = 8.0
    hold_s = float(plan.get("hold_s") or 0.60)
    t_cap = t_close0 + TRACK_CAP_S + transport_cap + 0.80 + hold_s + 0.3

    state = {
        "lift_t0": None,
        "dwell": 0.0,
        "cap_fired": False,
        "tracked": False,
        "track_t": None,
        "transport_t0": None,
        "clearance_h": h,
        "clearance_found": bool(clearance.get("found")),
        "z_at_grasp": None,
        "arm_des": raised.copy(),
        "stuck": 0.0,
        "digits": digits,
        "alphas": {dgt: 0.0 for dgt in digits},
        "rates": {dgt: DESCEND_SPEED / CONTACT_GAP for dgt in digits},
        "loaded": False,
        "load_t": None,
        "preload": np.zeros(len(q_open), dtype=float),
        "qlim": _finger_limits(m),
        "limits": _actuator_limits(m, maps),
        "rule": friction_rule(),
        "live_ok": False,
        "live_seen": False,
        "live_next": None,
        "live_hits": 0,
        "live_tries": 0,
        # Joint target frozen at the last feasible live solve. Unused unless
        # the plan asks for it. A failed solve otherwise keeps the old torque.
        "q_hold": None,
        "braced": False,
    }
    if plan.get("arrive") in ("meter", "wrap", "live") + TORQUE_ARRIVALS and digits:
        state["rates"] = _closing_rates(
            m, d, maps, syn, arm, q_open, q_cmd, obj_pos, yaw, digits)
    if plan.get("arrive") in TORQUE_ARRIVALS and chosen is not None and digits:
        state["preload"] = _planned_preload(chosen["q"], q_cmd, digits)

    def _clip_arm(a):
        out = np.array(a, dtype=float).copy()
        for i, (lo, hi) in enumerate(ranges):
            out[i] = float(np.clip(out[i], lo + 1e-4, hi - 1e-4))
        return out

    def _finger_target(data):
        # Fixed q_cmd unloads when the joint arrives. Once the planned
        # digits are both on the object, chase the wrench torque instead.
        if plan.get("arrive") in TORQUE_ARRIVALS and state.get("loaded") and digits:
            q_meas = _finger_q(data, maps)
            return _torque_command(
                q_open, q_meas, state["preload"], digits, state["qlim"])
        if plan.get("arrive") == "live" and state.get("live_seen"):
            # A failed re-solve used to keep commanding the last torque,
            # which keeps shearing after the contacts have moved.
            if state.get("q_hold") is not None:
                return np.array(state["q_hold"], dtype=float)
            q_meas = _finger_q(data, maps)
            return _live_targets(q_meas, state["preload"], state["qlim"])
        return q_cmd

    def _refresh_live(t, data):
        if plan.get("arrive") != "live" or not state.get("loaded"):
            return
        nxt = state.get("live_next")
        if nxt is not None and t < nxt:
            return
        state["live_next"] = float(t) + 0.01
        state["live_tries"] = int(state.get("live_tries") or 0) + 1
        pre, summary = _live_preload(
            m, data, maps, obj, state["limits"], state["rule"])
        was = bool(state.get("live_ok"))
        if pre is None:
            state["live_ok"] = False
            if (
                plan.get("freeze_fail")
                and state.get("live_seen")
                and state.get("q_hold") is None
            ):
                q_meas = _finger_q(data, maps)
                state["q_hold"] = _live_targets(
                    q_meas, state["preload"], state["qlim"])
        else:
            state["preload"] = pre
            state["live_ok"] = True
            state["live_seen"] = True
            state["q_hold"] = None
            state["live_hits"] = int(state.get("live_hits") or 0) + 1
        if bool(state["live_ok"]) != was:
            flips = int(state.get("live_flips") or 0) + 1
            state["live_flips"] = flips
            if flips <= 12:
                print(
                    f"live t={t:.3f} ok={state['live_ok']} n={summary.get('n')} "
                    f"margin={summary.get('margin')} slack={summary.get('force_slack')} "
                    f"digits={summary.get('digits')}",
                    flush=True,
                )

    def arm_fn(t, data, info):
        if data is not None:
            _refresh_live(t, data)
        if t < t_close0:
            return raised, q_open, "settle", state
        if state["transport_t0"] is None:
            arrive_now = plan.get("arrive", "gap")
            if arrive_now in ("seat", "sync", "meter", "seal", "wrap", "live") + TORQUE_ARRIVALS:
                # Close at the certified arm. An in-air close meets the object
                # on the way down to a side grasp.
                if t >= t_close0 + 0.20:
                    state["transport_t0"] = float(t)
                    state["arm_des"] = _clip_arm(raised)
                    state["tracked"] = False
                return raised, q_open, "open_air", state
            q_meas = _finger_q(data, maps)
            state["tracked"] = _tracked(q_meas, q_open, q_cmd)
            if state["tracked"] and state["track_t"] is None:
                state["track_t"] = float(t)
            ready = state["track_t"] is not None and t >= state["track_t"] + 0.20
            if ready or t >= t_close0 + TRACK_CAP_S:
                state["transport_t0"] = float(t)
                state["cap_fired"] = not bool(state["tracked"])
                state["arm_des"] = _clip_arm(raised)
            return raised, q_cmd, "close_air", state
        if state["lift_t0"] is None:
            gaps = _planned_tip_gaps(m, data, maps, digits) if digits else np.zeros(0)
            dt = float(m.opt.timestep)
            arrive = plan.get("arrive", "gap")
            q_out = q_cmd
            phase = "transport"

            def _drive():
                remaining = arm - state["arm_des"]
                dist = float(np.linalg.norm(remaining))
                if dist <= 0.002:
                    return dist, 0.0
                step = min(2.0 * DESCEND_SPEED * dt, dist)
                prev = state["arm_des"].copy()
                state["arm_des"] = _clip_arm(prev + remaining / dist * step)
                speed = float(np.linalg.norm(state["arm_des"] - prev)) / max(dt, 1e-9)
                return dist, speed

            if arrive == "pose":
                # Tip-mesh distance goes negative above this pose with no
                # contact force. Arrival is the arm the placer solved.
                dist, speed = _drive()
                touching = dist <= 0.002
                if touching:
                    state["dwell"] += dt
                    state["stuck"] = 0.0
                else:
                    state["dwell"] = 0.0
                    state["stuck"] = state["stuck"] + dt if speed < 1e-4 else 0.0
            elif arrive in ("seat", "sync", "meter", "seal", "wrap", "live") + TORQUE_ARRIVALS:
                dist, speed = _drive()
                if dist > 0.002:
                    q_out = q_open
                    touching = False
                    state["dwell"] = 0.0
                    state["stuck"] = state["stuck"] + dt if speed < 1e-4 else 0.0
                elif arrive == "meter" and digits:
                    # Servo until a digit enters the contact window. The
                    # remaining curl is about 20 cm, and creeping that far
                    # at DESCEND_SPEED exceeds the transport cap. Inside
                    # the window only the furthest gap advances, at the
                    # fingertip speed the arm already uses.
                    gaps = _digit_box_gaps(m, data, maps, digits)
                    q_meas = _finger_q(data, maps)
                    in_window = any(
                        float(gaps[dgt]) < CONTACT_GAP - 1e-9 for dgt in digits)
                    if not in_window:
                        q_out = q_cmd
                        for dgt in digits:
                            sl = SLICES[dgt]
                            span = float(np.linalg.norm(q_cmd[sl] - q_open[sl]))
                            moved = float(np.linalg.norm(q_meas[sl] - q_open[sl]))
                            state["alphas"][dgt] = 1.0 if span < 1e-4 else min(1.0, moved / span)
                    else:
                        gmax = max(float(gaps[dgt]) for dgt in digits)
                        for dgt in digits:
                            if float(gaps[dgt]) >= gmax - 1e-9:
                                state["alphas"][dgt] = min(
                                    1.0, state["alphas"][dgt] + state["rates"][dgt] * dt)
                        q_out = _blend_close(q_open, q_cmd, state["alphas"], digits)
                    state["tracked"] = _tracked(q_meas, q_open, q_cmd)
                    commanded = all(
                        state["alphas"][dgt] >= 1.0 - 1e-9 for dgt in digits)
                    n_hand = _hand_contacts(data, maps)
                    touching = n_hand >= 2 and commanded
                    phase = "close_meter"
                    if touching:
                        state["dwell"] += dt
                        state["stuck"] = 0.0
                    else:
                        state["dwell"] = max(0.0, state["dwell"] - dt)
                        state["stuck"] = state["stuck"] + dt if commanded else 0.0
                elif arrive in TORQUE_ARRIVALS and digits:
                    # Same creep as meter until both planned digits are on
                    # the object. Lift waits for that pair. The torque
                    # command then keeps the planned preload, including
                    # while the arm rises.
                    q_meas = _finger_q(data, maps)
                    if not state["loaded"]:
                        gaps = _digit_box_gaps(m, data, maps, digits)
                        in_window = any(
                            float(gaps[dgt]) < CONTACT_GAP - 1e-9 for dgt in digits)
                        if not in_window:
                            q_out = q_cmd
                            for dgt in digits:
                                sl = SLICES[dgt]
                                span = float(np.linalg.norm(q_cmd[sl] - q_open[sl]))
                                moved = float(np.linalg.norm(q_meas[sl] - q_open[sl]))
                                state["alphas"][dgt] = (
                                    1.0 if span < 1e-4 else min(1.0, moved / span))
                        else:
                            gmax = max(float(gaps[dgt]) for dgt in digits)
                            for dgt in digits:
                                if float(gaps[dgt]) >= gmax - 1e-9:
                                    state["alphas"][dgt] = min(
                                        1.0, state["alphas"][dgt] + state["rates"][dgt] * dt)
                            q_out = _blend_close(q_open, q_cmd, state["alphas"], digits)
                        hit = _digits_touching(m, data, maps, digits)
                        if all(dgt in hit for dgt in digits):
                            state["loaded"] = True
                            state["load_t"] = float(t)
                    if state["loaded"]:
                        q_meas = _finger_q(data, maps)
                        q_out = _torque_command(
                            q_open, q_meas, state["preload"], digits, state["qlim"])
                        hit = _digits_touching(m, data, maps, digits)
                        touching = all(dgt in hit for dgt in digits)
                        phase = "close_" + arrive
                        if touching:
                            state["dwell"] += dt
                            state["stuck"] = 0.0
                        else:
                            state["dwell"] = max(0.0, state["dwell"] - dt)
                            state["stuck"] = state["stuck"] + dt
                    else:
                        touching = False
                        phase = "close_" + arrive
                        state["dwell"] = 0.0
                        state["stuck"] = 0.0
                elif arrive == "wrap" and digits:
                    # Creep until both digits are on the object, then hold
                    # the certified pose. Lifting a chase-equilibrium with
                    # only two contacts spins the cube once the table is gone.
                    q_meas = _finger_q(data, maps)
                    if not state["loaded"]:
                        gaps = _digit_box_gaps(m, data, maps, digits)
                        in_window = any(
                            float(gaps[dgt]) < CONTACT_GAP - 1e-9 for dgt in digits)
                        if not in_window:
                            q_out = q_cmd
                            for dgt in digits:
                                sl = SLICES[dgt]
                                span = float(np.linalg.norm(q_cmd[sl] - q_open[sl]))
                                moved = float(np.linalg.norm(q_meas[sl] - q_open[sl]))
                                state["alphas"][dgt] = (
                                    1.0 if span < 1e-4 else min(1.0, moved / span))
                        else:
                            gmax = max(float(gaps[dgt]) for dgt in digits)
                            for dgt in digits:
                                if float(gaps[dgt]) >= gmax - 1e-9:
                                    state["alphas"][dgt] = min(
                                        1.0, state["alphas"][dgt] + state["rates"][dgt] * dt)
                            q_out = _blend_close(q_open, q_cmd, state["alphas"], digits)
                        hit = _digits_touching(m, data, maps, digits)
                        if all(dgt in hit for dgt in digits):
                            state["loaded"] = True
                            state["load_t"] = float(t)
                    if state["loaded"]:
                        q_out = q_cmd
                        hit = _digits_touching(m, data, maps, digits)
                        touching = all(dgt in hit for dgt in digits)
                        phase = "close_wrap"
                        if touching:
                            state["dwell"] += dt
                            state["stuck"] = 0.0
                        else:
                            state["dwell"] = max(0.0, state["dwell"] - dt)
                            state["stuck"] = state["stuck"] + dt
                    else:
                        touching = False
                        phase = "close_wrap"
                        state["dwell"] = 0.0
                        state["stuck"] = 0.0
                elif arrive == "live" and digits:
                    # Creep until the contacts that exist can carry the lift
                    # wrench. Then hold that torque. Do not step to q_cmd.
                    q_meas = _finger_q(data, maps)
                    gaps = _digit_box_gaps(m, data, maps, digits)
                    in_window = any(
                        float(gaps[dgt]) < CONTACT_GAP - 1e-9 for dgt in digits)
                    need = int(chosen.get("n_contacts") or 2) if chosen else 2
                    bodies = _digit_bodies(m, data, maps, digits) if plan.get("seat_bodies") else set()
                    braced = (not plan.get("seat_bodies")) or len(bodies) >= need
                    if plan.get("seat_bodies") and braced and not state.get("braced"):
                        print(
                            f"brace t={t:.3f} bodies={sorted(bodies)}",
                            flush=True,
                        )
                    state["braced"] = braced
                    # Torque on two bodies digs the tip in and leaves the
                    # planned third body behind. Keep creeping until it seats.
                    if not state["live_ok"] or not braced:
                        if not in_window:
                            q_out = q_cmd
                            for dgt in digits:
                                sl = SLICES[dgt]
                                span = float(np.linalg.norm(q_cmd[sl] - q_open[sl]))
                                moved = float(np.linalg.norm(q_meas[sl] - q_open[sl]))
                                state["alphas"][dgt] = (
                                    1.0 if span < 1e-4 else min(1.0, moved / span))
                        else:
                            gmax = max(float(gaps[dgt]) for dgt in digits)
                            for dgt in digits:
                                if float(gaps[dgt]) >= gmax - 1e-9:
                                    state["alphas"][dgt] = min(
                                        1.0, state["alphas"][dgt] + state["rates"][dgt] * dt)
                            q_out = _blend_close(q_open, q_cmd, state["alphas"], digits)
                    hit = _digits_touching(m, data, maps, digits)
                    if all(dgt in hit for dgt in digits) and not state["loaded"]:
                        state["loaded"] = True
                        state["load_t"] = float(t)
                    if state["live_ok"] and braced:
                        q_meas = _finger_q(data, maps)
                        q_out = _live_targets(q_meas, state["preload"], state["qlim"])
                        touching = all(dgt in hit for dgt in digits)
                        phase = "close_live"
                        if touching:
                            state["dwell"] += dt
                            state["stuck"] = 0.0
                        else:
                            state["dwell"] = max(0.0, state["dwell"] - dt)
                            state["stuck"] = state["stuck"] + dt
                    else:
                        touching = False
                        phase = "close_live"
                        state["dwell"] = 0.0
                        state["stuck"] = 0.0
                else:
                    # Contact stops a finger short of the free-space target.
                    q_meas = _finger_q(data, maps)
                    if arrive in ("sync", "seal") and digits:
                        # The nearer digit waits. Arriving together is what
                        # keeps an antipodal pair from shoving the object.
                        gaps = _digit_box_gaps(m, data, maps, digits)
                        if arrive == "seal" and all(float(gaps[dgt]) <= 0.0 for dgt in digits):
                            # Both digits have reached the object. A lockstep
                            # toggle after that chatters the contact at 0.5 ms.
                            q_out = q_cmd
                        else:
                            q_out = lockstep_targets(q_open, q_cmd, q_meas, gaps, digits)
                    state["tracked"] = _tracked(q_meas, q_open, q_cmd)
                    n_hand = _hand_contacts(data, maps)
                    touching = n_hand >= 2
                    phase = {"sync": "close_sync", "seal": "close_seal"}.get(arrive, "close_seat")
                    if touching:
                        state["dwell"] += dt
                        state["stuck"] = 0.0
                    else:
                        state["dwell"] = max(0.0, state["dwell"] - dt)
                        state["stuck"] = state["stuck"] + dt if state["tracked"] else 0.0
            elif arrive == "touch":
                n_hand = _hand_contacts(data, maps)
                touching = bool(digits) and (bool(np.all(gaps <= 0.0)) or n_hand >= 2)
            else:
                touching = bool(digits) and bool(np.all(gaps <= CONTACT_GAP))
            if arrive not in ("pose", "seat", "sync", "meter", "seal", "wrap", "live") + TORQUE_ARRIVALS:
                if touching:
                    state["dwell"] += dt
                    state["stuck"] = 0.0
                else:
                    # A one-step contact dropout does not wipe the confirm.
                    state["dwell"] = max(0.0, state["dwell"] - dt) if arrive == "touch" else 0.0
                    J, _ = _gap_jacobian(m, data, maps, digits) if digits else (np.zeros((0, 3)), None)
                    if arrive == "touch" and digits:
                        state["arm_des"], speed = approach_step(
                            state["arm_des"], arm, J, gaps, dt)
                        state["arm_des"] = _clip_arm(state["arm_des"])
                    else:
                        vel = transport_velocity(J, gaps) if digits else np.zeros(3)
                        speed = float(np.linalg.norm(vel))
                        state["arm_des"] = _clip_arm(state["arm_des"] + vel * dt)
                    if speed < 1e-4:
                        state["stuck"] += dt
                    else:
                        state["stuck"] = 0.0
            elapsed = t - state["transport_t0"]
            if state["dwell"] >= CONFIRM_S or elapsed >= transport_cap or state["stuck"] >= 0.50:
                if plan.get("seat_bodies") and not state.get("braced"):
                    # The planned contact count never seated. Lifting the
                    # two-contact pinch is the grasp that cocks and drops.
                    state["cap_fired"] = True
                    state["stop"] = True
                    return state["arm_des"], q_out, phase, state
                state["lift_t0"] = float(t)
                state["z_at_grasp"] = float(state["arm_des"][2])
                state["z_meas"] = float(data.qpos[maps["qadr"]["arm_z"]])
                state["arm_err"] = float(np.linalg.norm(np.asarray(state["arm_des"]) - arm))
                if state["dwell"] < CONFIRM_S:
                    state["cap_fired"] = True
            return state["arm_des"], q_out, phase, state
        z0 = state["z_at_grasp"] if state["z_at_grasp"] is not None else float(state["arm_des"][2])
        elapsed = t - state["lift_t0"]
        arm_t = np.array(state["arm_des"], dtype=float).copy()
        if plan.get("arrive") == "carry":
            yz = _object_yaw(data, maps)
            if state.get("yaw_lock") is None:
                state["yaw_lock"] = yz
            delta = float(yz - state["yaw_lock"])
            delta = float((delta + np.pi) % (2.0 * np.pi) - np.pi)
            state["yaw_cmd"] = float(yaw) + delta
        if elapsed < 0.80:
            if plan.get("arrive") == "pace":
                arm_t[2] = _paced_z(z0, elapsed, data, maps, state)
            else:
                arm_t[2] = z0 + _smooth(elapsed / 0.80) * LIFT_HEIGHT
            return _clip_arm(arm_t), _finger_target(data), "lift", state
        if elapsed < 0.80 + hold_s:
            if plan.get("arrive") == "pace":
                arm_t[2] = _paced_z(z0, elapsed, data, maps, state)
            else:
                arm_t[2] = z0 + LIFT_HEIGHT
            return _clip_arm(arm_t), _finger_target(data), "hold", state
        state["stop"] = True
        return state["arm_des"], _finger_target(data), "hold", state

    out = _run_loop(
        m, d, maps, syn, obj_pos, arm_fn, None, t_cap, z_rest_after=0.20, yaw=yaw,
        record=plan.get("ctrl_record"), replay=plan.get("ctrl_replay"),
    )
    out["law_exec"] = "transport"
    out["digits"] = digits
    out["clearance_h"] = h
    out["clearance_found"] = bool(clearance.get("found"))
    out["clearance_spread"] = clearance.get("spread")
    return out


def index_from_plan(m, plan):
    """Rollouts build their own model, so the plan's map is not reused."""
    from handlaw.plant import index_maps
    return index_maps(m)
