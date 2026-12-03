"""Place the hand on the surface, then test the wrench.

The coarse synergy grid steps a fingertip by about 2 cm, five times the
4 mm contact window, so it jumps from "outside" to "speared through."
Bisection on each synergy axis stops just outside the object. The same
rule is used at every arm sample. Arm spacing is an argument, not a value
fit to one cube.

surface="tip" uses the tip meshes. Those meshes report a gap to the object
while the contact solver has them in the table, so surface="box" places the
convex collision boxes instead and rejects a box that enters the table.
"""

import numpy as np
import mujoco

from handlaw.constants import (
    CONTACT_GAP,
    FINGER_JOINTS,
    FINGER_KP,
    FORCE_SLACK_FLOOR_N,
    FORCE_SLACK_FRAC,
    MARGIN_MIN,
    TAU_MAX_NM,
    TORQUE_SLACK_MAX_NM,
)
from handlaw.solve import (
    _apply,
    _contacts_at,
    _hand_geoms,
    _s_maxes,
    _spearing,
    _table_penetrating,
    grasp_frame,
    requested_wrench,
)
from handlaw.plant import index_maps

# Just outside the surface. Inside the contact window, outside the object.
TARGET_GAP = 0.001
DIGITS = ("if", "mf", "rf", "th")


def _digit_groups(m) -> dict:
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


def _digit_spear(m, d, maps, geoms) -> bool:
    obj = maps["object_geom"]
    fromto = np.zeros(6)
    for g in geoms:
        if float(mujoco.mj_geomDistance(m, d, g, obj, 0.01, fromto)) < -0.004:
            return True
    return False


def _axis_owners(m, d, maps, syn, arm, obj_pos) -> list:
    """Which fingertip each synergy axis moves the most, at the open hand."""
    _apply(m, d, maps, syn, arm, syn["q_open"], obj_pos)
    base = np.stack([d.geom_xpos[g].copy() for g in maps["tips"]])
    owners = []
    for i in range(syn["k"]):
        s = np.zeros(syn["k"])
        s[i] = 0.15
        q = np.clip(syn["q_open"] + syn["U"] @ s, syn["lo"], syn["hi"])
        _apply(m, d, maps, syn, arm, q, obj_pos)
        moved = np.linalg.norm(
            np.stack([d.geom_xpos[g] for g in maps["tips"]]) - base, axis=1)
        owners.append(int(np.argmax(moved)))
    return owners


def _tip_dist(m, d, maps, tip_index: int) -> float:
    fromto = np.zeros(6)
    return float(mujoco.mj_geomDistance(
        m, d, maps["tips"][tip_index], maps["object_geom"], 1.0, fromto))


def _is_mesh(m, g: int) -> bool:
    return int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)


def _geom_digit(m, g: int) -> str:
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
    if name in ("table", "object"):
        return "world"
    for p in DIGITS:
        if name.startswith(p + "_") or name == p:
            return p
    return "palm"


def _box_state(m, d, maps, geoms, geom_digit) -> tuple[float, bool]:
    """Min box-to-object distance, and whether this digit cannot go closer.

    Boxes use convex distance. Tip meshes use the contact solver, because
    mesh distance reports a gap to the object while the mesh sits in the table.
    Block on 4 mm into the object, 3 mm into the table, or 4 mm into the palm.
    """
    obj = maps["object_geom"]
    table = maps["table_geom"]
    fromto = np.zeros(6)
    min_obj = 1e9
    blocked = False
    for g in geoms:
        od = float(mujoco.mj_geomDistance(m, d, g, obj, 1.0, fromto))
        if od < min_obj:
            min_obj = od
        if od < -0.004:
            blocked = True
        td = float(mujoco.mj_geomDistance(m, d, g, table, 0.02, fromto))
        if td < -0.003:
            blocked = True
    if not geoms:
        return min_obj, True
    own = geom_digit[geoms[0]]
    gset = set(geoms)
    for i in range(d.ncon):
        g1 = int(d.contact.geom1[i])
        g2 = int(d.contact.geom2[i])
        dist = float(d.contact.dist[i])
        other = g2 if g1 in gset and g2 not in gset else g1 if g2 in gset and g1 not in gset else -1
        if other < 0:
            # A mesh on this digit is not in `geoms`. Match it by body name.
            for hand, partner in ((g1, g2), (g2, g1)):
                if geom_digit.get(hand) != own:
                    continue
                if partner == table and dist < -0.003:
                    blocked = True
                elif partner == obj and dist < -0.004:
                    blocked = True
                elif geom_digit.get(partner) == "palm" and dist < -0.004:
                    blocked = True
            continue
        if dist >= -0.004:
            continue
        if geom_digit.get(other) == "palm" and own != "palm":
            blocked = True
    return min_obj, blocked


def _palm_deep(m, d, geom_digit, limit: float = -0.004) -> bool:
    for i in range(d.ncon):
        g1 = int(d.contact.geom1[i])
        g2 = int(d.contact.geom2[i])
        if float(d.contact.dist[i]) >= limit:
            continue
        d1 = geom_digit.get(g1)
        d2 = geom_digit.get(g2)
        if d1 is None or d2 is None or d1 == d2:
            continue
        if "palm" in (d1, d2):
            return True
    return False


def _rot_z(p, yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    v = np.asarray(p, dtype=float)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def place_tips(m, d, syn, obj: dict, rule: str, arm_span: float, arm_steps: int,
              keep: str = "all", surface: str = "tip", yaw_steps: int = 1,
              record: list | None = None, basis: str = "distance") -> dict:
    maps = index_maps(m)
    geoms = _hand_geoms(m, maps)
    frame = grasp_frame(m, d, maps, syn)
    lo, hi = syn["lo"], syn["hi"]
    obj_body = maps["object_body"]
    obj_pos = np.array([float(obj["xy"][0]), float(obj["xy"][1]), 0.0])
    _apply(m, d, maps, syn, np.zeros(3), syn["q_open"], obj_pos)
    # Match solve(): use the pose the plant actually reached.
    from handlaw.solve import _rest_world
    obj_pos = _rest_world(m, maps, obj)
    _apply(m, d, maps, syn, np.zeros(3), syn["q_open"], obj_pos)
    obj_pos = d.xpos[obj_body].copy()
    com = d.xipos[obj_body].copy()
    arm_nom = com - frame["center"]
    smax = _s_maxes(syn)
    owners = _axis_owners(m, d, maps, syn, arm_nom, obj_pos)
    groups = _digit_groups(m)

    limits = np.full(m.nv, np.inf)
    for n in FINGER_JOINTS:
        limits[maps["dof"][n]] = TAU_MAX_NM
    for n in ("arm_x", "arm_y", "arm_z", "arm_yaw"):
        if n + "_act" not in maps["act"]:
            continue
        aid = maps["act"][n + "_act"]
        limits[maps["dof"][n]] = float(m.actuator_forcerange[aid, 1])
    w = requested_wrench(float(obj["mass"]), "lift", mu_table=float(obj.get("mu_table", 0.8)))

    offsets = np.linspace(-arm_span, arm_span, arm_steps)
    best = None
    nearest = {"dist": 1e9, "n_tips": 0, "arm": None, "s": None}
    n_tested = 0
    n_contact_poses = 0
    n_spear = 0
    n_table = 0
    n_self = 0
    support_hist = {}
    digit_prims = {p: [g for g in groups[p] if not _is_mesh(m, g)] for p in DIGITS}
    all_prims = [g for g in geoms if not _is_mesh(m, g)]
    geom_digit = {}
    for g in range(m.ngeom):
        if int(m.geom_contype[g]) == 0:
            continue
        geom_digit[g] = _geom_digit(m, g)
    touch_geoms = all_prims if surface == "box" else list(maps["tips"])

    def _gather_contacts():
        # Distance contacts can certify a primitive that is still 3 mm off
        # the surface while a tip mesh is already inside the object. The
        # solver basis certifies the contacts MuJoCo will actually push with.
        if basis == "solver":
            from handlaw.execute import _solver_wrench_contacts
            return _solver_wrench_contacts(m, d, maps, rule, float(obj["mu"]))
        com_now = d.xipos[obj_body].copy()
        return _contacts_at(
            m, d, maps, touch_geoms, rule, float(obj["mu"]), com_now)
    gap_target = 0.0 if surface == "box" else TARGET_GAP
    yaw_now = 0.0
    yaws = (
        np.linspace(-np.pi, np.pi, yaw_steps, endpoint=False)
        if yaw_steps > 1 else np.array([0.0])
    )

    def measure(arm, s, tip_index):
        q = np.clip(syn["q_open"] + syn["U"] @ s, lo, hi)
        _apply(m, d, maps, syn, arm, q, obj_pos, yaw=yaw_now)
        if surface == "box":
            return _box_state(m, d, maps, digit_prims[DIGITS[tip_index]], geom_digit)
        spear = _digit_spear(m, d, maps, groups[DIGITS[tip_index]])
        return _tip_dist(m, d, maps, tip_index), spear

    for yaw in yaws:
      yaw_now = float(yaw)
      arm_nom_y = com - _rot_z(frame["center"], yaw_now)
      for dx, dy, dz in ((a, b, c) for a in offsets for b in offsets for c in offsets):
        arm = arm_nom_y + np.array([dx, dy, dz])
        s = np.zeros(syn["k"])
        for _pass in range(2):
            for i in range(syn["k"]):
                if smax[i] < 1e-6:
                    s[i] = 0.0
                    continue
                tip_i = owners[i]
                lo_s, hi_s = 0.0, float(smax[i])
                dist0, spear0 = measure(arm, s, tip_i)
                if spear0:
                    s[i] = 0.0
                    continue
                for _ in range(14):
                    mid = 0.5 * (lo_s + hi_s)
                    trial = s.copy()
                    trial[i] = mid
                    dist, spear = measure(arm, trial, tip_i)
                    if spear or dist < gap_target:
                        hi_s = mid
                    else:
                        lo_s = mid
                s[i] = lo_s
                if surface == "box":
                    # A finger that never reaches the surface stays open.
                    # Closing it anyway drives the tip through the table.
                    dist_f, blocked_f = measure(arm, s, tip_i)
                    if blocked_f or dist_f > CONTACT_GAP:
                        s[i] = 0.0
        q = np.clip(syn["q_open"] + syn["U"] @ s, lo, hi)
        _apply(m, d, maps, syn, arm, q, obj_pos, yaw=yaw_now)
        n_tested += 1
        if n_tested % 25 == 0:
            print(f"place {n_tested} nearest_mm {nearest['dist']*1000:.1f} "
                  f"tips {nearest['n_tips']}", flush=True)
        if surface == "box":
            surf_dists = [
                _box_state(m, d, maps, digit_prims[p], geom_digit)[0] for p in DIGITS
            ]
        else:
            surf_dists = [_tip_dist(m, d, maps, i) for i in range(4)]
        second = float(sorted(surf_dists)[1])
        n_tips = int(sum(-0.002 <= t <= CONTACT_GAP for t in surf_dists))
        if second < nearest["dist"]:
            nearest = {"dist": second, "n_tips": n_tips, "arm": arm.copy(), "s": s.copy(),
                       "tips": surf_dists}
        if surface == "box":
            if _spearing(m, d, maps, all_prims):
                n_spear += 1
                continue
            if _table_penetrating(m, d, maps, all_prims):
                n_table += 1
                continue
            if _palm_deep(m, d, geom_digit):
                n_self += 1
                continue
        elif _spearing(m, d, maps, geoms):
            n_spear += 1
            continue
        cts = _gather_contacts()
        digits = {c["digit"] for c in cts}
        if len(cts) < 2 or len(digits) < 2:
            continue
        n_contact_poses += 1
        from handlaw.wrench import solve_wrench
        sol = solve_wrench(cts, w, limits)
        support = {cts[i]["digit"] for i in range(len(cts)) if sol.fn[i] > 0.05} if sol.success else set()
        if len(support) < 2:
            continue
        support_hist[len(support)] = support_hist.get(len(support), 0) + 1
        s_use, q_use, cts_use, sol_use, support_use = s, q, cts, sol, support
        if keep == "support":
            # An unused finger on the surface arrives early and shoves the object.
            s_use = s.copy()
            for i, own in enumerate(owners):
                if DIGITS[own] not in support:
                    s_use[i] = 0.0
            q_use = np.clip(syn["q_open"] + syn["U"] @ s_use, lo, hi)
            _apply(m, d, maps, syn, arm, q_use, obj_pos, yaw=yaw_now)
            if surface == "box":
                if (
                    _spearing(m, d, maps, all_prims)
                    or _table_penetrating(m, d, maps, all_prims)
                    or _palm_deep(m, d, geom_digit)
                ):
                    continue
            elif _spearing(m, d, maps, geoms):
                continue
            cts_use = _gather_contacts()
            sol_use = solve_wrench(cts_use, w, limits)
            support_use = (
                {cts_use[i]["digit"] for i in range(len(cts_use)) if sol_use.fn[i] > 0.05}
                if sol_use.success else set()
            )
            if len(support_use) < 2:
                continue
        if record is not None:
            record.append({
                "cost": float(sol_use.cost),
                "margin": float(sol_use.margin),
                "force_slack": float(sol_use.force_slack),
                "torque_slack": float(sol_use.torque_slack),
                "success": bool(sol_use.success),
                "digits": sorted(support_use),
                "s": s_use.copy().tolist(),
                "q": q_use.copy().tolist(),
                "arm": arm.copy().tolist(),
                "yaw": float(yaw_now),
                "fn": [float(x) for x in sol_use.fn],
                "dists": [float(c["dist"]) for c in cts_use],
                "normals": [np.asarray(c["n"], dtype=float).tolist() for c in cts_use],
                "cdigits": [c["digit"] for c in cts_use],
                "cgeoms": [
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c["geom"]))
                    for c in cts_use
                ],
            })
        if best is not None and sol_use.cost >= best["sol"].cost:
            continue
        if keep == "near":
            # Re-measure after the last apply, which is still the full pose.
            _apply(m, d, maps, syn, arm, q, obj_pos, yaw=yaw_now)
            near = []
            for i, name in enumerate(DIGITS):
                dist = _tip_dist(m, d, maps, i)
                if -0.004 <= dist <= CONTACT_GAP:
                    near.append(name)
            approach = near
        else:
            approach = sorted(support_use)
        best = {
            "sol": sol_use, "s": s_use.copy(), "arm": arm.copy(), "q": q_use.copy(),
            "n_contacts": len(cts_use), "digits": sorted(support_use),
            "approach_digits": approach,
            "mus": [float(c["mu"]) for c in cts_use],
            "dists": [float(c["dist"]) for c in cts_use],
            "yaw": yaw_now,
        }

    predicted = False
    chosen = best
    if chosen is not None:
        sol = chosen["sol"]
        force_tol = FORCE_SLACK_FRAC * float(np.linalg.norm(w[:3])) + FORCE_SLACK_FLOOR_N
        predicted = bool(
            sol.success
            and sol.force_slack <= force_tol
            and sol.torque_slack <= TORQUE_SLACK_MAX_NM
            and sol.n_support >= 2
            and sol.margin + 1e-6 >= MARGIN_MIN
        )
        q_cmd = chosen["q"].copy()
        for i, n in enumerate(FINGER_JOINTS):
            extra = float(sol.tau[maps["dof"][n]]) / FINGER_KP
            q_cmd[i] = float(np.clip(chosen["q"][i] + extra, lo[i], hi[i]))
        chosen = dict(chosen)
        chosen["q_cmd"] = q_cmd
        chosen["predicted"] = predicted
        chosen["force_tol"] = force_tol
        approach_digits = list(chosen.get("approach_digits") or chosen["digits"])
        yaw_kept = float(chosen.get("yaw") or 0.0)
        from handlaw.solve import _pack
        chosen = _pack(chosen)
        if chosen is not None:
            chosen["approach_digits"] = approach_digits
            chosen["yaw"] = yaw_kept
    return {
        "frame": {
            "center": frame["center"].tolist(),
            "close_dir": frame["close_dir"].tolist(),
            "smax": frame["smax"].tolist(),
            "alpha": frame["alpha"],
            "opposition_sep": frame["opposition_sep"],
            "arm_nom": arm_nom.tolist(),
            "obj_pos": obj_pos.tolist(),
            "tips_open": frame["tips_open"].tolist(),
            "axis_owners": owners,
        },
        "wrench": w.tolist(),
        "predicted": predicted,
        "chosen": chosen,
        "nearest": {
            "dist": nearest["dist"],
            "n_tips": nearest["n_tips"],
            "s": None if nearest["s"] is None else nearest["s"].tolist(),
            "arm": None if nearest["arm"] is None else nearest["arm"].tolist(),
            "tips": None if "tips" not in nearest else nearest["tips"],
        },
        "n_tested": n_tested,
        "n_contact_poses": n_contact_poses,
        "n_spear": n_spear,
        "n_table": n_table,
        "n_self": n_self,
        "support_hist": {str(k): int(v) for k, v in sorted(support_hist.items())},
        "select": "place_tips",
        "contact": surface,
        "maps": maps,
        "arm_span": arm_span,
        "arm_steps": arm_steps,
    }
