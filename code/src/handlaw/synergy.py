"""Postural synergies from the hand's own fingertip mobility.

G = mean(J^T J) over joint-limit samples. J is the stacked fingertip
position Jacobian. The eigenvectors are the directions in which the
fingertips move the most per unit joint motion. No human postures.
"""

import numpy as np
import mujoco

from handlaw.constants import (
    FINGER_JOINTS,
    FLEXION_JOINTS,
    LEAP_RIGHT,
    SYNERGY_MAX,
    SYNERGY_SAMPLES,
    SYNERGY_SEED,
    SYNERGY_VAR,
    TIP_GEOMS,
)


def _ids(m):
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in FINGER_JOINTS]
    gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in TIP_GEOMS]
    qadr = np.array([m.jnt_qposadr[j] for j in jid], dtype=int)
    return qadr, gid


def _set(m, d, qadr, q):
    d.qpos[:] = 0.0
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)


def _tips(m, d, gid):
    return np.stack([d.geom_xpos[g].copy() for g in gid])


def _pairwise(tips):
    s = 0.0
    for i in range(len(tips)):
        for j in range(i):
            s += float(np.linalg.norm(tips[i] - tips[j]))
    return s


def _jac(m, d, gid):
    rows = []
    for g in gid:
        jacp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, None, d.geom_xpos[g], int(m.geom_bodyid[g]))
        rows.append(jacp)
    return np.vstack(rows)


def derive(path: str = LEAP_RIGHT) -> dict:
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    qadr, gid = _ids(m)
    lo = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n), 0]
                   for n in FINGER_JOINTS])
    hi = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n), 1]
                   for n in FINGER_JOINTS])
    flex = np.array([FINGER_JOINTS.index(n) for n in FLEXION_JOINTS])

    candidates = [np.zeros(len(FINGER_JOINTS)), 0.5 * (lo + hi), hi.copy(), lo.copy()]
    # Flexion-only extremes, abduction left at 0 (inside every LEAP range).
    flex_hi = np.zeros(len(FINGER_JOINTS))
    flex_lo = np.zeros(len(FINGER_JOINTS))
    flex_hi[flex] = hi[flex]
    flex_lo[flex] = lo[flex]
    candidates.extend([flex_hi, flex_lo])
    spreads = []
    for q in candidates:
        _set(m, d, qadr, q)
        spreads.append(_pairwise(_tips(m, d, gid)))
    q_open = candidates[int(np.argmax(spreads))].copy()

    rng = np.random.default_rng(SYNERGY_SEED)
    G = np.zeros((len(FINGER_JOINTS), len(FINGER_JOINTS)))
    # Column map: fingertip jac columns follow dof order, which on this model
    # is the finger-joint order. Check it.
    dof = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                    for n in FINGER_JOINTS])
    for _ in range(SYNERGY_SAMPLES):
        q = rng.uniform(lo, hi)
        _set(m, d, qadr, q)
        Jfull = _jac(m, d, gid)
        J = Jfull[:, dof]
        G += J.T @ J
    G /= SYNERGY_SAMPLES
    eig, vec = np.linalg.eigh(G)
    order = np.argsort(eig)[::-1]
    eig = eig[order]
    vec = vec[:, order]
    total = float(np.sum(eig))
    frac = np.cumsum(eig) / total
    k = int(np.searchsorted(frac, SYNERGY_VAR) + 1)
    k = max(2, min(SYNERGY_MAX, k))
    U = vec[:, :k].copy()
    # Each axis points toward flexion. On this hand the leading axes are one
    # digit each; the sign from eigh is arbitrary.
    flex_sign = np.zeros(len(FINGER_JOINTS))
    flex_sign[flex] = 1.0
    for i in range(k):
        if float(np.dot(U[:, i], flex_sign)) < 0.0:
            U[:, i] *= -1.0
    return {
        "joint_names": list(FINGER_JOINTS),
        "q_open": q_open,
        "lo": lo,
        "hi": hi,
        "U": U,
        "eig": eig[:k],
        "var_frac": frac[:k],
        "k": k,
        "open_spread": float(max(spreads)),
        "spreads": spreads,
    }
