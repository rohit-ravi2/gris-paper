"""Full-hand approach check. Geometry in, no object names in the search.

The destination orientation is the planned grasp orientation. It is not a
search dimension. A blocked destination at that orientation does not prove
that every orientation collides. Retreat uses the existing 4 mm grid and the
40 mm cap. The horizontal insertion is part of the path. Intended fingertip
geoms may enter the 4 mm acquisition band down to 1 mm of penetration. Every
other hand geom keeps 3 mm, including at the destination.

Dynamics are not run here. A caller that rolls a path must do it only after
this function returns ``VALID_APPROACH``.
"""

CLEARANCE_M = 0.003
CONTACT_ALLOW_M = 0.001
ACQUISITION_M = 0.004
MAX_RETREAT_M = 0.040
RETREAT_STEP_M = 0.004
MAX_STEP_M = 0.002
MAX_SAMPLES = 80
BUDGET = 64
IK_ERR_M = 0.005
INTENDED_BODIES = (
    "right_hand_thumb_2_link",
    "right_hand_index_1_link",
    "right_hand_middle_1_link",
)
SUITE = ("sphere15", "cube4", "block", "cyl2x8", "plate_slot", "mug")
PRESERVED = ("sphere15", "cube4", "block")
BLOCKED = ("cyl2x8", "plate_slot", "mug")


def _samples(qa, qb, distance_m):
    import numpy as np
    qa = np.asarray(qa, float)
    qb = np.asarray(qb, float)
    n = 1 if distance_m <= 1e-9 else min(MAX_SAMPLES, max(1, int(__import__("math").ceil(distance_m / MAX_STEP_M))))
    return [(1.0 - i / n) * qa + (i / n) * qb for i in range(n + 1)]


def inspect_qpos_path(model, samples, moving, obstacles, intended, dest_xpos, segment):
    """Minimum geom gap along joint samples. The first limit breach is kept."""
    import mujoco
    import numpy as np
    data = mujoco.MjData(model)
    ft = np.zeros(6)
    worst = 1e9
    hit = None
    for s, q in enumerate(samples):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        for g in moving:
            here = np.asarray(data.geom_xpos[g], float)
            travel = float(np.linalg.norm(here - dest_xpos[g]))
            limit = -CONTACT_ALLOW_M if g in intended and travel <= ACQUISITION_M else CLEARANCE_M
            for og in obstacles:
                gap = float(mujoco.mj_geomDistance(model, data, int(g), int(og), 0.05, ft))
                if gap < worst:
                    worst = gap
                if gap < limit and hit is None:
                    hit = dict(
                        gap_m=gap, segment=segment, sample=s,
                        geom=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)),
                        obstacle=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(og)),
                        limit_m=limit,
                    )
    return dict(min_clearance_m=None if worst > 1e8 else worst, violation=hit, clear=hit is None)


def _geom_sets(model, hand_bodies, object_body):
    import mujoco
    moving, intended, obstacles = [], set(), []
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        collides = int(model.geom_contype[g]) or int(model.geom_conaffinity[g])
        if body in hand_bodies and collides:
            moving.append(g)
            if name.replace("left_", "right_", 1) in INTENDED_BODIES:      # either hand side (PINCH_SIDE)
                intended.add(g)
        elif body == int(object_body) or gname == "table_top" or gname.startswith("fixture_"):
            if collides or gname.startswith("fixture_") or gname == "table_top" or body == int(object_body):
                obstacles.append(g)
    return moving, intended, obstacles


def _dest_xpos(model, qpos, geoms):
    import mujoco
    import numpy as np
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    return {g: np.asarray(data.geom_xpos[g], float).copy() for g in geoms}


def _palm_distance(model, data, hb, c_h, qa, qb, arm_q):
    import mujoco
    import numpy as np
    saved = data.qpos.copy()
    data.qpos[arm_q] = qa
    mujoco.mj_kinematics(model, data)
    r = data.xmat[hb].reshape(3, 3)
    a = np.array(data.xpos[hb] + r @ c_h, float)
    data.qpos[arm_q] = qb
    mujoco.mj_kinematics(model, data)
    r = data.xmat[hb].reshape(3, 3)
    b = data.xpos[hb] + r @ c_h
    data.qpos[:] = saved
    return float(np.linalg.norm(a - b))


def plan_hand(model, data, plan, hb, ob, arm_q, arm_d, lo, hi, c_h, p_c, R_star,
              u_h, down_h, third_h, q_open, q_pre, q_grasp, fq, finger_names,
              arm_ik_fn, hook, hook_numbers):
    """Search the frozen retreat grid. Returns the approach record and the arm targets."""
    import numpy as np
    from engine.approach_geometry import approach_points, horizontal_directions

    import mujoco
    if hook == "hook":
        record = _record("UNSUPPORTED_CONTACT_CLASS", 0, None, hook, hook_numbers, "a hook is not given a pinch path")
        return record, q_pre, None
    hand_bodies = {b for b in range(model.nbody)
                   if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(__import__("engine.precision_pinch", fromlist=["HAND"]).HAND)
                   or b == int(hb)}
    moving, intended, obstacles = _geom_sets(model, hand_bodies, ob)
    if not moving or not obstacles:
        record = _record("INFEASIBLE", 0, None, hook, hook_numbers, "the hand or the object has no collision geom")
        return record, q_pre, None

    def with_fingers(q_arm):
        import mujoco
        q = data.qpos.copy()
        q[arm_q] = np.asarray(q_arm, float)
        for name, adr in zip(finger_names, fq):
            q[adr] = q_open[name]
        return q

    q_dest = with_fingers(q_grasp)
    dest_xpos = _dest_xpos(model, q_dest, moving)
    dest_report = inspect_qpos_path(model, [q_dest], moving, obstacles, intended, dest_xpos, "destination")
    if not dest_report["clear"]:
        record = _record("INFEASIBLE", 0, dest_report, hook, hook_numbers,
                         "the open grasp collides outside the intended allowance")
        record["orientation_searched"] = False
        return record, q_pre, None

    directions = horizontal_directions((
        np.asarray(R_star, float) @ np.asarray(u_h, float),
        np.asarray(R_star, float) @ np.asarray(third_h, float),
        np.asarray(R_star, float) @ np.asarray(down_h, float),
    ))
    retreats = tuple(round(i * RETREAT_STEP_M, 6) for i in range(1, int(round(MAX_RETREAT_M / RETREAT_STEP_M)) + 1))
    evaluated = 0
    last = None

    def consider(kind, segments, retreat, direction, ik_high, ik_level):
        nonlocal evaluated, last
        if evaluated >= BUDGET:
            return "budget"
        evaluated += 1
        reports = []
        clear = True
        for name, qa, qb in segments:
            dist = _palm_distance(model, data, hb, np.asarray(c_h, float), qa, qb, arm_q)
            samples = [with_fingers(q) for q in _samples(qa, qb, dist)]
            report = inspect_qpos_path(model, samples, moving, obstacles, intended, dest_xpos, name)
            reports.append(report)
            if not report["clear"]:
                clear = False
                break
        last = dict(kind=kind, retreat_m=retreat, direction=direction, reports=reports,
                    ik_high_m=ik_high, ik_level_m=ik_level, clear=clear)
        if clear:
            return "valid"
        return "blocked"

    vertical = consider("vertical", [("descent", q_pre, q_grasp)], 0.0, None, None, None)
    if vertical == "valid":
        return _from_last(last, evaluated, hook, hook_numbers, q_pre, None)
    cache = {}
    for direction in directions:
        for retreat in retreats:
            if evaluated >= BUDGET:
                break
            path = approach_points(tuple(float(x) for x in np.asarray(p_c, float)), direction, retreat)
            key_h = tuple(round(float(x), 6) for x in path["points"][0])
            key_l = tuple(round(float(x), 6) for x in path["points"][1])
            if key_h not in cache:
                cache[key_h] = _ik(model, data, arm_ik_fn, arm_q, arm_d, lo, hi, hb, c_h, path["points"][0], R_star, q_pre, finger_names, fq, q_open)
            if key_l not in cache:
                seed = cache[key_h][0] if cache[key_h][0] is not None else q_pre
                cache[key_l] = _ik(model, data, arm_ik_fn, arm_q, arm_d, lo, hi, hb, c_h, path["points"][1], R_star, seed, finger_names, fq, q_open)
            q_high, e_high = cache[key_h]
            q_level, e_level = cache[key_l]
            if q_high is None or q_level is None or e_high > IK_ERR_M or e_level > IK_ERR_M:
                evaluated += 1
                last = dict(kind="side", retreat_m=retreat, direction=direction, reports=[],
                            ik_high_m=e_high, ik_level_m=e_level, clear=False, ik_failed=True)
                continue
            status = consider(
                "side",
                [("descent", q_high, q_level), ("insertion", q_level, q_grasp)],
                retreat, direction, e_high, e_level,
            )
            if status == "valid":
                record, q_out, q_mid = _from_last(last, evaluated, hook, hook_numbers, q_high, q_level)
                return record, q_out, q_mid
        if evaluated >= BUDGET:
            break
    record = _record("NO_PATH_FOUND_WITHIN_BUDGET", evaluated, last, hook, hook_numbers,
                     "the grid ended without a clear full-hand path")
    record["directions_n"] = len(directions)
    return record, q_pre, None


def _ik(model, data, arm_ik_fn, arm_q, arm_d, lo, hi, hb, c_h, point, R_star, seed, finger_names, fq, q_open):
    import mujoco
    import numpy as np
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    for name, adr in zip(finger_names, fq):
        scratch.qpos[adr] = q_open[name]
    scratch.qpos[arm_q] = np.asarray(seed, float)
    err, _rot = arm_ik_fn(model, scratch, arm_q, arm_d, lo, hi, hb, c_h, np.asarray(point, float), R_star)
    return scratch.qpos[arm_q].copy(), float(err)


def _record(status, evaluated, detail, hook, hook_numbers, reason):
    return dict(
        status=status, evaluated=evaluated, budget=BUDGET, detail=detail, hook=hook,
        hook_numbers=hook_numbers, reason=reason, contact_height_changed=False,
        orientation_searched=False,
        orientation_note="the planned palm orientation was not varied; a blockage here does not prove every orientation collides",
        supported=status == "VALID_APPROACH", kind=None, retreat_m=None, direction=None,
        clearance_m=None, max_step_m=MAX_STEP_M, max_samples=MAX_SAMPLES,
    )


def _from_last(last, evaluated, hook, hook_numbers, q_high, q_level):
    gaps = [r["min_clearance_m"] for r in last["reports"] if r["min_clearance_m"] is not None]
    direction = last["direction"]
    record = _record("VALID_APPROACH", evaluated, last, hook, hook_numbers, "the full-hand path stayed inside the declared limits")
    record.update(
        kind=last["kind"], retreat_m=last["retreat_m"],
        direction=None if direction is None else [round(float(x), 6) for x in direction],
        clearance_m=None if not gaps else round(min(gaps), 6),
        supported=True, ik_high_m=last["ik_high_m"], ik_level_m=last["ik_level_m"],
    )
    return record, q_high, q_level


def interpret_swept(rows):
    """Six-object reading. Names the declared suite. The search itself does not."""
    by = {}
    for row in rows:
        by.setdefault(row["obj"], {})[row["dt"]] = row
    survived = []
    notes = []
    if any(r["status"] == "UNSUPPORTED_CONTACT_CLASS" for r in rows):
        survived.append("unsupported_contact_class")
    if any(r["status"] == "INFEASIBLE" for r in rows):
        survived.append("destination_infeasible")
    if any(r["status"] == "NO_PATH_FOUND_WITHIN_BUDGET" for r in rows):
        survived.append("no_path_within_budget")
    sphere = by.get("sphere15", {})
    if sphere and all(sphere.get(dt, {}).get("rolled") and sphere.get(dt, {}).get("ok") for dt in (0.001, 0.0005)):
        survived.append("sphere_regression")
    else:
        notes.append("sphere15 did not pass both timesteps on a rolled valid path")
    split = False
    for name, pair in by.items():
        dts = [pair.get(0.001), pair.get(0.0005)]
        if None in dts:
            continue
        if dts[0]["status"] != dts[1]["status"]:
            split = True
        if dts[0].get("rolled") and dts[1].get("rolled") and bool(dts[0].get("ok")) != bool(dts[1].get("ok")):
            split = True
    if split:
        survived.append("timestep_disagreement")
    recovered = []
    for name in BLOCKED:
        pair = by.get(name, {})
        if all(pair.get(dt, {}).get("rolled") and pair.get(dt, {}).get("ok") for dt in (0.001, 0.0005)):
            recovered.append(name)
    rolled = [r for r in rows if r.get("rolled")]
    if recovered and rolled and all(r.get("ok") for r in rolled):
        survived.append("swept_path_clears")
    elif not recovered:
        notes.append("no previously blocked object passed both timesteps")
    return dict(survived=tuple(survived), notes=tuple(notes), recovered=tuple(recovered))
