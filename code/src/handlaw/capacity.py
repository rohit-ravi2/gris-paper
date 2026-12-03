"""Static force ceiling of one posture.

The linear program matches scripts/force_max.py solve_force: wrench about the
mean contact point, 4-sided friction pyramid with coefficient mu/sqrt(2),
HiGHS, force bounds ±200 N. A regression on the logged 8.297 N pad pinch
depends on that match. mu_scale, joint-stop flags, and the pull-out mode are
the only additions. Defaults leave the logged pinch unchanged.

passive[d] is 0 (both torque sides), +1 (upper stop supplies extra negative
torque: drop tau >= -cap), or -1 (lower stop supplies extra positive torque:
drop tau <= +cap).

Pull mode: the wrench the hand applies to the object equals t * direction.
The external wrench this resists is -t * direction.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import linprog

from handlaw.constants import FINGER_JOINTS, TAU_MAX_NM

SATURATION = 0.95
_BOUND = 200.0


def check_finger_forcerange(model, tol=1e-9):
    """Every finger actuator must be clamped to ±TAU_MAX_NM. Menagerie is not."""
    wanted = {}
    for n in FINGER_JOINTS:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j < 0:
            return False, f"missing joint {n}"
        wanted[int(j)] = n
    seen = set()
    for i in range(model.nu):
        j = int(model.actuator_trnid[i, 0])
        if j not in wanted:
            continue
        lo, hi = model.actuator_forcerange[i]
        if abs(float(lo) + TAU_MAX_NM) > tol or abs(float(hi) - TAU_MAX_NM) > tol:
            return False, f"{wanted[j]} forcerange ({lo}, {hi}) != ±{TAU_MAX_NM}"
        seen.add(j)
    missing = [wanted[j] for j in wanted if j not in seen]
    if missing:
        return False, "no actuator for " + ", ".join(missing)
    return True, f"{len(seen)} finger actuators at ±{TAU_MAX_NM:.5f} N·m"


def participation_ratio(utilization):
    """1/sum(w^2) on shares of positive finite utilization. Idle joints drop out."""
    u = np.asarray(utilization, dtype=float)
    u = u[np.isfinite(u) & (u > 0.0)]
    if u.size == 0:
        return 0.0
    w = u / np.sum(u)
    return float(1.0 / np.sum(w * w))


def _direction(direction):
    d = np.asarray(direction, dtype=float).reshape(-1)
    if d.size == 3:
        d = np.concatenate([d, np.zeros(3)])
    if d.size != 6:
        raise ValueError("direction must have length 3 or 6")
    return d


def max_force(rows, lim, mode="pinch", groups=None, mu_scale=1.0, passive=None,
              direction=None, palm_passive=False, finger_dofs=None, dof_names=None):
    """Max pinch t, grip sum of normals, or pull-out wrench along direction.

    rows: name, n, t1, t2, pos, jac (3, nv), mu. lim: length nv, inf = free.
    dof_names: optional map of dof index -> joint name, used for saturated_names.
    """
    lim = np.asarray(lim, dtype=float)
    nv = int(lim.shape[0])
    nC = len(rows)
    empty = {
        "ok": False, "t": 0.0, "sum": 0.0, "fn": np.zeros(0), "ft": np.zeros((0, 2)),
        "tau": np.zeros(nv), "utilization": np.full(nv, np.nan),
        "moment_arm": np.zeros(nv), "single_cap": np.full(nv, np.inf),
        "saturated": [], "saturated_names": [], "binding": [],
        "participation": 0.0, "friction_ratio": np.zeros(0),
        "friction_ratio_max": 0.0, "groups": {}, "rows": rows,
    }
    if nC == 0:
        return empty
    if mode not in ("pinch", "grip", "pull"):
        raise ValueError(mode)
    if mode == "pull":
        if direction is None:
            raise ValueError("pull mode requires a direction")
        direction = _direction(direction)
    if passive is None:
        passive = np.zeros(nv, dtype=int)
    else:
        passive = np.asarray(passive, dtype=int)
        if passive.shape != (nv,):
            raise ValueError("passive must have length nv")
    use_t = mode in ("pinch", "pull")
    nvar = 3 * nC + (1 if use_t else 0)
    c = np.zeros(nvar)
    if use_t:
        c[-1] = -1.0
    else:
        for i in range(nC):
            c[3 * i] = -1.0

    com = np.mean([np.asarray(r["pos"], dtype=float) for r in rows], axis=0)
    Aeq = np.zeros((6, nvar))
    jt = []
    arms = np.zeros(nv)
    finger_dofs = [] if finger_dofs is None else list(finger_dofs)
    for i, r in enumerate(rows):
        jac = np.array(r["jac"], dtype=float, copy=True)
        if palm_passive and str(r.get("name", "")).startswith("palm") and finger_dofs:
            jac[:, finger_dofs] = 0.0
        n = np.asarray(r["n"], dtype=float)
        t1 = np.asarray(r["t1"], dtype=float)
        t2 = np.asarray(r["t2"], dtype=float)
        rr = np.asarray(r["pos"], dtype=float) - com
        for k, b in enumerate((n, t1, t2)):
            col = np.zeros(6)
            col[:3] = b
            col[3:] = np.cross(rr, b)
            Aeq[:, 3 * i + k] = col
        jt.append(tuple(jac.T @ b for b in (n, t1, t2)))
        arms = np.maximum(arms, np.abs(jac.T @ n))
    if mode == "pull":
        Aeq[:, -1] = -direction

    rows_ub = []
    rhs = []
    scale = float(mu_scale)
    for i, r in enumerate(rows):
        mu = float(r["mu"]) * scale / np.sqrt(2.0)
        for tang in (1, 2):
            for s in (1.0, -1.0):
                row = np.zeros(nvar)
                row[3 * i] = -mu
                row[3 * i + tang] = s
                rows_ub.append(row)
                rhs.append(0.0)
    finite = np.isfinite(lim)
    for d in np.flatnonzero(finite):
        cap = float(lim[d])
        flag = int(passive[d])
        if flag == 1:
            sides = (1.0,)
        elif flag == -1:
            sides = (-1.0,)
        elif flag == 0:
            sides = (1.0, -1.0)
        else:
            raise ValueError(f"passive[{d}] must be -1, 0, or +1")
        for s in sides:
            row = np.zeros(nvar)
            for i in range(nC):
                for k in range(3):
                    row[3 * i + k] = s * jt[i][k][d]
            rows_ub.append(row)
            rhs.append(cap)
    if mode == "pinch":
        if not groups or "a" not in groups or "b" not in groups:
            raise ValueError("pinch mode requires groups a and b")
        for key in ("a", "b"):
            idxs = [i for i, r in enumerate(rows) if r["name"] in groups[key]]
            if not idxs:
                return empty
            row = np.zeros(nvar)
            for i in idxs:
                row[3 * i] = -1.0
            row[-1] = 1.0
            rows_ub.append(row)
            rhs.append(0.0)

    bounds = [(0.0, _BOUND), (-_BOUND, _BOUND), (-_BOUND, _BOUND)] * nC
    if use_t:
        bounds.append((0.0, _BOUND))
    res = linprog(
        c, A_ub=np.asarray(rows_ub), b_ub=np.asarray(rhs),
        A_eq=Aeq, b_eq=np.zeros(6), bounds=bounds, method="highs",
    )
    if not res.success:
        return empty

    x = res.x
    fn = np.array([x[3 * i] for i in range(nC)])
    ft = np.array([[x[3 * i + 1], x[3 * i + 2]] for i in range(nC)])
    tau = np.zeros(nv)
    for i in range(nC):
        for k, comp in enumerate((fn[i], ft[i, 0], ft[i, 1])):
            tau += comp * jt[i][k]
    t = float(x[-1]) if use_t else float(np.sum(fn))
    gsum = {}
    if groups:
        for key, names in groups.items():
            gsum[key] = float(sum(fn[i] for i, r in enumerate(rows) if r["name"] in names))

    util = np.full(nv, np.nan)
    single = np.full(nv, np.inf)
    for d in np.flatnonzero(finite):
        cap = float(lim[d])
        util[d] = abs(float(tau[d])) / cap if cap > 0.0 else np.inf
        if arms[d] > 1e-5:
            single[d] = cap / arms[d]
    saturated = [int(d) for d in np.flatnonzero(np.nan_to_num(util, nan=0.0) >= SATURATION)]
    names = {} if dof_names is None else dof_names
    sat_names = [names[d] for d in saturated if d in names]
    fr = np.zeros(nC)
    for i, r in enumerate(rows):
        if fn[i] < 1e-4:
            continue
        mu = float(r["mu"]) * scale
        fr[i] = float(np.linalg.norm(ft[i])) / max(mu * fn[i], 1e-9)
    return {
        "ok": True, "t": t, "sum": float(np.sum(fn)), "fn": fn, "ft": ft, "tau": tau,
        "utilization": util, "moment_arm": arms, "single_cap": single,
        "saturated": saturated, "saturated_names": sat_names, "binding": list(saturated),
        "participation": participation_ratio(util), "friction_ratio": fr,
        "friction_ratio_max": float(np.max(fr)) if nC else 0.0,
        "groups": gsum, "rows": rows,
    }
