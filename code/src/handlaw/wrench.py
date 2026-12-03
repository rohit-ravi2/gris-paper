"""Wrench closure as a linear program.

Contact forces lie in linearized friction cones. Joint torques are
J^T f and must sit inside the actuator limits. Slacks make the wrench
equality always numerically solvable; a large slack is an infeasible grasp.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from handlaw.constants import MARGIN_MIN

@dataclass
class WrenchSol:
    success: bool
    force_slack: float
    torque_slack: float
    margin: float
    n_support: int
    fn: np.ndarray
    tau: np.ndarray
    cost: float


def _empty(nv: int) -> WrenchSol:
    return WrenchSol(False, np.inf, np.inf, 0.0, 0, np.zeros(0), np.zeros(nv), np.inf)


def solve_wrench(contacts: list, w: np.ndarray, limits: np.ndarray) -> WrenchSol:
    """contacts: n, t1, t2, point, jac (3, nv), mu. w is the object wrench at the COM.

    `limits[d]` is the absolute torque (or force) the actuator on dof d can
    produce. Non-finite entries are unactuated dofs and are not constrained.
    """
    nv = int(limits.shape[0])
    nC = len(contacts)
    if nC == 0:
        return _empty(nv)

    # vars: 3 per contact (fn, ft1, ft2), then 12 slacks (6 positive, 6 negative)
    nF = 3 * nC
    nS = 12
    n = nF + nS
    c = np.zeros(n)
    c[nF:nF + 3] = 1.0
    c[nF + 6:nF + 9] = 1.0
    c[nF + 3:nF + 6] = 20.0
    c[nF + 9:nF + 12] = 20.0
    for i in range(nC):
        c[3 * i] = 1e-4

    # Map contact force to wrench: [f; (p - com) x f], but `point` is already
    # the contact point and the caller stores r = point - com on the contact.
    Aeq = np.zeros((6, n))
    Aeq[:, nF:nF + 6] = np.eye(6)
    Aeq[:, nF + 6:nF + 12] = -np.eye(6)
    torque_cols = []  # list of (3-vectors of world force basis, start index)
    for i, ct in enumerate(contacts):
        r = ct["r"]
        bases = (ct["n"], ct["t1"], ct["t2"])
        for k, b in enumerate(bases):
            col = np.zeros(6)
            col[:3] = b
            col[3:] = np.cross(r, b)
            Aeq[:, 3 * i + k] = col
        torque_cols.append(bases)

    # Cone and actuator inequalities.
    rows = []
    rhs = []
    # Inscribed pyramid of the cone shrunk by MARGIN_MIN. A 4-sided pyramid
    # sticks out of a circle at the corners by sqrt(2), so divide by that.
    # The reported margin still uses the true mu.
    shrink = (1.0 - MARGIN_MIN) / np.sqrt(2.0)
    for i, ct in enumerate(contacts):
        mu = float(ct["mu"]) * shrink
        for tang in (1, 2):
            for sign in (1.0, -1.0):
                row = np.zeros(n)
                row[3 * i] = -mu
                row[3 * i + tang] = sign
                rows.append(row)
                rhs.append(0.0)

    finite = np.isfinite(limits)
    # tau = sum_i J_i^T (fn n + ft1 t1 + ft2 t2)
    # Precompute, per contact and per force component, the nv-vector J^T basis.
    jt_basis = []
    for ct in contacts:
        jac = ct["jac"]  # (3, nv)
        jt_basis.append(tuple(jac.T @ b for b in (ct["n"], ct["t1"], ct["t2"])))

    for d in np.flatnonzero(finite):
        lim = float(limits[d])
        for sign in (1.0, -1.0):
            row = np.zeros(n)
            for i in range(nC):
                for k in range(3):
                    row[3 * i + k] = sign * jt_basis[i][k][d]
            rows.append(row)
            rhs.append(lim)

    Aub = np.asarray(rows) if rows else None
    bub = np.asarray(rhs) if rows else None
    bounds = [(0.0, 80.0), (-80.0, 80.0), (-80.0, 80.0)] * nC + [(0.0, None)] * nS
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=np.asarray(w, dtype=float),
                  bounds=bounds, method="highs")
    if not res.success:
        return _empty(nv)

    x = res.x
    force_slack = float(np.sum(x[nF:nF + 3]) + np.sum(x[nF + 6:nF + 9]))
    torque_slack = float(np.sum(x[nF + 3:nF + 6]) + np.sum(x[nF + 9:nF + 12]))
    fn = np.array([x[3 * i] for i in range(nC)])
    tau = np.zeros(nv)
    margins = []
    n_support = 0
    for i, ct in enumerate(contacts):
        f = fn[i] * ct["n"] + x[3 * i + 1] * ct["t1"] + x[3 * i + 2] * ct["t2"]
        for k in range(3):
            tau += x[3 * i + k] * jt_basis[i][k]
        if fn[i] > 0.05:
            n_support += 1
            slip = float(np.hypot(x[3 * i + 1], x[3 * i + 2]))
            mu = float(ct["mu"])
            margins.append((mu * fn[i] - slip) / (mu * fn[i] + 1e-12))
    margin = float(min(margins)) if margins else 0.0
    cost = force_slack + 20.0 * torque_slack + 1e-4 * float(np.sum(fn)) - 0.05 * margin
    return WrenchSol(True, force_slack, torque_slack, margin, n_support, fn, tau, cost)
