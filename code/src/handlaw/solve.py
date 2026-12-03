"""One optimization: synergy coordinates plus arm placement.

The object enters only as mass, friction, pose and shape. The same grid,
the same cone, and the same torque limits are used for every object.
"""

import numpy as np
import mujoco

import itertools

from handlaw.constants import (
    A_LIFT,
    ARM_JOINTS,
    ARM_STEPS,
    ARM_XY,
    ARM_Z,
    FINGER_JOINTS,
    CONTACT_GAP,
    FINGER_KP,
    FORCE_SLACK_FLOOR_N,
    FORCE_SLACK_FRAC,
    G,
    MARGIN_MIN,
    S_STEPS,
    TAU_MAX_NM,
    TORQUE_SLACK_MAX_NM,
)
from handlaw.plant import index_maps
from handlaw.wrench import solve_wrench


def _limits_of(syn) -> tuple[np.ndarray, np.ndarray]:
    return syn["lo"], syn["hi"]


def _s_max(q_open, Ucol, lo, hi) -> float:
    caps = []
    for j in range(len(q_open)):
        u = Ucol[j]
        if abs(u) < 1e-8:
            continue
        if u > 0:
            caps.append((hi[j] - q_open[j]) / u)
        else:
            caps.append((lo[j] - q_open[j]) / u)
    return float(min(caps)) if caps else 0.0


def _clip_q(q, lo, hi):
    return np.clip(q, lo, hi)


def requested_wrench(mass: float, effect: str, mu_table: float = 0.8) -> np.ndarray:
    """Object wrench the hand must apply, at the COM, in the world frame.

    Lift and hold cancel gravity. Lift adds A_LIFT upward. Push asks for
    1.3 times the table's friction force and lets the table carry the weight.
    Pinch is not a separate request: a small object uses the lift wrench.
    """
    w = np.zeros(6)
    if effect in ("lift", "hold", "place"):
        w[2] = mass * G
        if effect == "lift":
            w[2] += mass * A_LIFT
        return w
    if effect == "push":
        # Horizontal force that exceeds table friction by a fixed factor.
        w[0] = 1.3 * mu_table * mass * G
        return w
    raise ValueError(effect)


def _hand_geoms(m, maps):
    skip = {maps["object_geom"], maps["table_geom"]}
    out = []
    for g in range(m.ngeom):
        if g in skip:
            continue
        if int(m.geom_contype[g]) == 0:
            continue
        out.append(g)
    return out


def _orthonormal(n):
    n = n / (np.linalg.norm(n) + 1e-12)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1) + 1e-12
    t2 = np.cross(n, t1)
    return n, t1, t2


_FREE = {}


def world_to_free(m, d, maps, world):
    """Free-joint qpos xyz that puts the object body origin at `world`.

    MuJoCo may or may not add body.pos on top of a free joint. Measure the map.
    """
    key = id(m)
    if key not in _FREE:
        adr = maps["object_qadr"]
        saved = d.qpos.copy()
        d.qpos[:] = 0.0
        d.qpos[adr + 3] = 1.0
        mujoco.mj_forward(m, d)
        base = d.xpos[maps["object_body"]].copy()
        M = np.zeros((3, 3))
        for k in range(3):
            d.qpos[adr:adr + 3] = 0.0
            d.qpos[adr + 3] = 1.0
            d.qpos[adr + k] = 0.02
            mujoco.mj_forward(m, d)
            M[:, k] = (d.xpos[maps["object_body"]] - base) / 0.02
        d.qpos[:] = saved
        _FREE[key] = (base, np.linalg.inv(M))
    base, Minv = _FREE[key]
    return Minv @ (np.asarray(world, dtype=float) - base)


def _apply(m, d, maps, syn, arm_q, finger_q, obj_pos, yaw: float = 0.0):
    d.qpos[:] = 0.0
    d.qvel[:] = 0.0
    for i, n in enumerate(FINGER_JOINTS):
        d.qpos[maps["qadr"][n]] = finger_q[i]
    for i, n in enumerate(ARM_JOINTS):
        d.qpos[maps["qadr"][n]] = arm_q[i]
    if "arm_yaw" in maps["qadr"]:
        d.qpos[maps["qadr"]["arm_yaw"]] = float(yaw)
    adr = maps["object_qadr"]
    d.qpos[adr:adr + 3] = world_to_free(m, d, maps, obj_pos)
    d.qpos[adr + 3] = 1.0
    mujoco.mj_forward(m, d)


def _s_maxes(syn) -> np.ndarray:
    lo, hi = syn["lo"], syn["hi"]
    return np.array([
        _s_max(syn["q_open"], syn["U"][:, i], lo, hi) for i in range(syn["k"])
    ])


def _fill_col(col, maps, syn, s_dir):
    col[:] = 0.0
    for i, n in enumerate(FINGER_JOINTS):
        col[maps["dof"][n]] = float(np.dot(syn["U"][i, :], s_dir))
    return col


def grasp_frame(m, d, maps, syn) -> dict:
    """Opposition posture: the coordinated close that brings the thumb toward the fingers.

    The cage center is that posture's fingertip centroid, in the arm-zero frame.
    It does not depend on the object.
    """
    lo, hi = _limits_of(syn)
    smax = _s_maxes(syn)
    _apply(m, d, maps, syn, np.zeros(3), syn["q_open"], np.zeros(3))
    tips0 = np.stack([d.geom_xpos[g].copy() for g in maps["tips"]])
    best = None
    for alpha in np.linspace(0.0, 1.0, 21):
        q = _clip_q(syn["q_open"] + syn["U"] @ (alpha * smax), lo, hi)
        _apply(m, d, maps, syn, np.zeros(3), q, np.zeros(3))
        tips = np.stack([d.geom_xpos[g].copy() for g in maps["tips"]])
        sep = float(np.linalg.norm(tips[3] - tips[:3].mean(axis=0)))
        if best is None or sep < best["sep"]:
            best = {"sep": sep, "alpha": float(alpha), "center": tips.mean(axis=0),
                    "tips": tips, "q": q.copy()}
    travel = best["center"] - tips0.mean(axis=0)
    nrm = np.linalg.norm(travel)
    close_dir = travel / nrm if nrm > 1e-8 else np.array([0.0, 0.0, -1.0])
    return {
        "center": best["center"],
        "close_dir": close_dir,
        "smax": smax,
        "alpha": best["alpha"],
        "opposition_sep": best["sep"],
        "tips_open": tips0,
        "tips_ref": best["tips"],
    }


def _digit(m, bodyid: int) -> str:
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bodyid) or ""
    for prefix in ("if", "mf", "rf", "th"):
        if name.startswith(prefix + "_") or name == prefix:
            return prefix
    return "palm"


def _contacts_at(m, d, maps, geoms, rule, obj_mu, com):
    """One contact per body. Only geoms already within CONTACT_GAP of the surface."""
    from handlaw.plant import combine_mu
    obj = maps["object_geom"]
    best = {}
    fromto = np.zeros(6)
    for g in geoms:
        dist = float(mujoco.mj_geomDistance(m, d, g, obj, CONTACT_GAP + 0.002, fromto))
        if dist > CONTACT_GAP or dist < -0.004:
            continue
        p_hand = fromto[:3].copy()
        p_obj = fromto[3:].copy()
        direction = p_obj - p_hand
        nd = np.linalg.norm(direction)
        if nd < 1e-6:
            # Penetrating: push toward the COM.
            nvec = com - p_obj
            if np.linalg.norm(nvec) < 1e-8:
                continue
            nvec = nvec / np.linalg.norm(nvec)
        else:
            nvec = direction / nd
            if np.dot(nvec, com - p_obj) < 0.0:
                nvec = -nvec
        body = int(m.geom_bodyid[g])
        if body in best and best[body]["dist"] <= dist:
            continue
        jacp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, None, p_hand if nd >= 1e-6 else p_obj, body)
        n, t1, t2 = _orthonormal(nvec)
        mu = combine_mu(rule, float(m.geom_friction[g, 0]), obj_mu)
        best[body] = {
            "dist": dist,
            "n": n,
            "t1": t1,
            "t2": t2,
            "r": p_obj - com,
            "jac": jacp,
            "mu": mu,
            "geom": g,
            "digit": _digit(m, body),
            "point": p_obj.copy(),
        }
    return list(best.values())


def _table_penetrating(m, d, maps, geoms) -> bool:
    table = maps["table_geom"]
    fromto = np.zeros(6)
    for g in geoms:
        dist = float(mujoco.mj_geomDistance(m, d, g, table, 0.02, fromto))
        if dist < -0.003:
            return True
    return False


def _spearing(m, d, maps, geoms, limit: float = -0.004) -> bool:
    """True when any hand geom is deeper in the object than the contact window.

    A proximal mesh on the surface does not make a pose legal if the fingertip
    has already passed through the object. The same 4 mm window as CONTACT_GAP.
    """
    obj = maps["object_geom"]
    fromto = np.zeros(6)
    for g in geoms:
        dist = float(mujoco.mj_geomDistance(m, d, g, obj, 0.01, fromto))
        if dist < limit:
            return True
    return False


def solve(m, d, syn, obj: dict, effect: str, rule: str, select: str = "min_cost",
          contact: str = "any") -> dict:
    maps = index_maps(m)
    geoms = _hand_geoms(m, maps)
    frame = grasp_frame(m, d, maps, syn)
    lo, hi = syn["lo"], syn["hi"]
    obj_body = maps["object_body"]
    obj_pos = _rest_world(m, maps, obj)
    _apply(m, d, maps, syn, np.zeros(3), syn["q_open"], obj_pos)
    # Use the position the plant actually reached, so the search and the
    # rollout share one number.
    obj_pos = d.xpos[obj_body].copy()
    com = d.xipos[obj_body].copy()

    # Put the opposition cage on the object. The synergy grid opens and
    # closes around that cage.
    center = frame["center"]
    arm_nom = com - center
    w = requested_wrench(float(obj["mass"]), effect, mu_table=float(obj.get("mu_table", 0.8)))

    limits = np.full(m.nv, np.inf)
    for n in FINGER_JOINTS:
        limits[maps["dof"][n]] = TAU_MAX_NM
    for n in ARM_JOINTS:
        limits[maps["dof"][n]] = float("nan")  # filled from actuator forcerange
    for n in ARM_JOINTS:
        aid = maps["act"][n + "_act"]
        limits[maps["dof"][n]] = float(m.actuator_forcerange[aid, 1])

    smax = frame["smax"]
    xs = np.linspace(-ARM_XY, ARM_XY, ARM_STEPS)
    zs = np.linspace(-ARM_Z, ARM_Z, ARM_STEPS)
    axes = [np.linspace(0.0, float(smax[i]), S_STEPS) for i in range(syn["k"])]

    best = None
    nearest = {"dist": 1e9}
    n_tested = 0
    n_contact_poses = 0
    n_spear = 0
    support_hist = {}
    for dx, dy, dz in itertools.product(xs, xs, zs):
        arm = arm_nom + np.array([dx, dy, dz])
        for s in itertools.product(*axes):
            s = np.asarray(s, dtype=float)
            q = syn["q_open"] + syn["U"] @ s
            q_clip = _clip_q(q, lo, hi)
            if float(np.max(np.abs(q_clip - q))) > 0.08:
                continue
            _apply(m, d, maps, syn, arm, q_clip, obj_pos)
            n_tested += 1
            if n_tested % 1000 == 0:
                print(f"search {n_tested} nearest_mm {nearest['dist']*1000:.1f}", flush=True)
            if _table_penetrating(m, d, maps, geoms):
                continue
            fromto = np.zeros(6)
            for g in maps["tips"]:
                dist = float(mujoco.mj_geomDistance(
                    m, d, g, maps["object_geom"], 0.5, fromto))
                if dist < nearest["dist"]:
                    nearest = {"dist": dist, "s": s.copy(),
                               "arm": arm.copy(), "q": q_clip.copy()}
            touch_geoms = maps["tips"] if contact == "tip" else geoms
            cts = _contacts_at(m, d, maps, touch_geoms, rule, float(obj["mu"]),
                               d.xipos[obj_body])
            digits = {c["digit"] for c in cts}
            if len(cts) < 2 or len(digits) < 2:
                continue
            if _spearing(m, d, maps, geoms):
                n_spear += 1
                continue
            n_contact_poses += 1
            sol = solve_wrench(cts, w, limits)
            # Supporting force has to come from two digits, not two links of one.
            support_digits = {cts[i]["digit"] for i in range(len(cts)) if sol.fn[i] > 0.05} if sol.success else set()
            if len(support_digits) < 2:
                continue
            n_sup = len(support_digits)
            support_hist[n_sup] = support_hist.get(n_sup, 0) + 1
            if best is None:
                take = True
            elif select == "max_support" and n_sup > len(best["digits"]):
                take = True
            elif select == "max_support" and n_sup < len(best["digits"]):
                take = False
            else:
                take = sol.cost < best["sol"].cost
            if take:
                best = {
                    "sol": sol,
                    "s": s.copy(),
                    "arm": arm.copy(),
                    "q": q_clip.copy(),
                    "n_contacts": len(cts),
                    "digits": sorted(support_digits),
                    "mus": [float(c["mu"]) for c in cts],
                    "dists": [float(c["dist"]) for c in cts],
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
        tau = sol.tau
        for i, n in enumerate(FINGER_JOINTS):
            extra = float(tau[maps["dof"][n]]) / FINGER_KP
            q_cmd[i] = float(np.clip(chosen["q"][i] + extra, lo[i], hi[i]))
        chosen = dict(chosen)
        chosen["q_cmd"] = q_cmd
        chosen["predicted"] = predicted
        chosen["force_tol"] = force_tol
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
        },
        "wrench": w.tolist(),
        "predicted": predicted,
        "chosen": _pack(chosen),
        "nearest": {
            "dist": nearest["dist"],
            "s": None if "s" not in nearest else nearest["s"].tolist(),
            "arm": None if "arm" not in nearest else nearest["arm"].tolist(),
        },
        "n_tested": n_tested,
        "n_contact_poses": n_contact_poses,
        "n_spear": n_spear,
        "support_hist": {str(k): int(v) for k, v in sorted(support_hist.items())},
        "select": select,
        "contact": contact,
        "maps": maps,
    }


def _rest_world(m, maps, obj) -> np.ndarray:
    g = maps["object_geom"]
    shape = obj["shape"]
    if shape == "sphere":
        hz = float(m.geom_size[g, 0])
    elif shape == "cylinder":
        hz = float(m.geom_size[g, 1])
    else:
        hz = float(m.geom_size[g, 2])
    return np.array([float(obj["xy"][0]), float(obj["xy"][1]), hz + 0.0005])


def _pack(chosen):
    if chosen is None:
        return None
    sol = chosen["sol"]
    return {
        "predicted": chosen["predicted"],
        "s": chosen["s"].tolist(),
        "arm": chosen["arm"].tolist(),
        "q": chosen["q"].tolist(),
        "q_cmd": chosen["q_cmd"].tolist(),
        "n_contacts": chosen["n_contacts"],
        "digits": chosen.get("digits"),
        "mus": chosen["mus"],
        "dists": chosen["dists"],
        "force_slack": sol.force_slack,
        "torque_slack": sol.torque_slack,
        "margin": sol.margin,
        "n_support": sol.n_support,
        "cost": sol.cost,
        "fn": sol.fn.tolist(),
        "tau_finger": None,
    }
