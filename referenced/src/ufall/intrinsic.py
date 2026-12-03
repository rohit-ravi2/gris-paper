"""Intrinsic fall properties of the body, derived from the stock model alone (no tuning, no weights).

1. Load capacity (structural fragility) of each contact-capable link, root-free. A contact force f at point c makes
   the generalized force J_cᵀ f. If the joints hold (the body responds as one rigid body), the floating base takes
   the acceleration a_b = M_bb⁻¹ (J_cᵀ f)_b, and each actuated joint must supply the internal torque
       τ_int = (J_cᵀ f)_a − M_ab M_bb⁻¹ (J_cᵀ f)_b
   (the load needed to make the masses on both sides of the joint move together). Capacity along direction n:
       C_i(n) = min_j τ_rated_j / |τ_int,j(n)|  over all actuated joints j.
   This is the whole-body kinetic chain: a hit on the heavy trunk loads the joints little (most mass is on the hit
   side), a hit on a light distal link loads every joint between it and the mass. Capacities in body weights
   (BW = m g). The old fixed-pelvis chain version is kept as `capacity_pelvis_bw` for comparison.
2. Effective mass at the contact along n: m_eff = 1 / (nᵀ J_c M⁻¹ J_cᵀ n). The impact impulse of a contact arriving
   with normal speed v_n is about m_eff · v_n (rigid limit). It is small for a light distal link and large for the
   trunk.
3. Impact load ratio for a given touchdown speed v: (m_eff v / Δt) / C. With the contact time Δt held fixed, the ratio
   m_eff / C ranks which parts can take a hit. Its inverse is the speed a part can absorb per unit contact time.
Usage: PYTHONPATH=src python -m ufall.intrinsic
"""
import json

import numpy as np
import mujoco

from movement_law.paths import RESULTS

DIRS = {"down(-z)": [0, 0, -1], "fwd(+x)": [1, 0, 0], "back(-x)": [-1, 0, 0], "left(+y)": [0, 1, 0],
        "right(-y)": [0, -1, 0]}


def contact_links(m):
    """Bodies with a contact pair against the world, and the representative geom (largest) of each."""
    out = {}
    for i in range(m.npair):
        for a, b in ((m.pair_geom1[i], m.pair_geom2[i]), (m.pair_geom2[i], m.pair_geom1[i])):
            if m.geom_bodyid[b] == 0 and m.geom_bodyid[a] != 0:
                bid = int(m.geom_bodyid[a])
                g = int(a)
                if bid not in out or m.geom_rbound[g] > m.geom_rbound[out[bid]]:
                    out[bid] = g
    return out


def chain_dofs(m, bid, root):
    """Actuated hinge dofs between body bid and the root body (exclusive of the free joint)."""
    dofs = []
    b = bid
    while b != root and b != 0:
        for j in range(m.body_jntnum[b]):
            jid = m.body_jntadr[b] + j
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
                dofs.append(int(m.jnt_dofadr[jid]))
        b = int(m.body_parentid[b])
    return dofs


def analyse(S, R, q, label):
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, M, d.qM)
    Minv = np.linalg.inv(M)
    BW = float(m.body_subtreemass[0]) * abs(m.opt.gravity[2])
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    tau_of = {int(dof): float(t) for dof, t in zip(R["dof"], R["tau"])}
    rows = []
    for bid, g in sorted(contact_links(m).items()):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)
        p = d.geom_xpos[g].copy()
        Jp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, Jp, None, p, bid)
        chain = [x for x in chain_dofs(m, bid, root) if x in tau_of]
        cap, meff, capw = {}, {}, {}
        nb = 6
        act = np.array(R["dof"])
        Mbb_inv = np.linalg.inv(M[:nb, :nb])
        Mab = M[act][:, :nb]
        for dn, n in DIRS.items():
            n = np.asarray(n, float)
            if chain:
                lev = np.abs(Jp[:, chain].T @ n)
                c = min(tau_of[j] / l for j, l in zip(chain, lev) if l > 1e-6) if np.any(lev > 1e-6) else np.inf
                weak = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.dof_jntid[chain[int(np.argmax(lev / np.array([tau_of[j] for j in chain])))]]))
            else:
                c, weak = np.inf, None
            cap[dn] = (round(c / BW, 3) if np.isfinite(c) else None, weak)
            gf = Jp.T @ n
            ti = gf[act] - Mab @ (Mbb_inv @ gf[:nb])
            rat = np.abs(ti) / np.array(R["tau"])
            k = int(np.argmax(rat))
            capw[dn] = (round(1.0 / rat[k] / BW, 3) if rat[k] > 1e-9 else None,
                        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.dof_jntid[act[k]])))
            meff[dn] = round(1.0 / float(n @ Jp @ Minv @ Jp.T @ n), 2)
        rows.append(dict(body=name, geom=g, r=round(float(m.geom_rbound[g]), 3), chain_len=len(chain),
                         capacity_bw={k: v[0] for k, v in capw.items()}, weakest_joint={k: v[1] for k, v in capw.items()},
                         capacity_pelvis_bw={k: v[0] for k, v in cap.items()},
                         m_eff_kg=meff))
    return dict(posture=label, BW_N=round(BW, 1), links=rows)


def main():
    from wbc.model import build
    S, f, R = build("G1", 1e-3)
    res = [analyse(S, R, S["q_settled"], "stand (settled)")]
    out = RESULTS / "unified" / "fall" / "intrinsic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for r in res[0]["links"]:
        cmin = min((v for v in r["capacity_bw"].values() if v is not None), default=None)
        cd = r["capacity_bw"]
        print(f'{r["body"]:26s} cap(BW) down={cd["down(-z)"]} fwd={cd["fwd(+x)"]} back={cd["back(-x)"]} '
              f'side={cd["left(+y)"]} | min={cmin} | meff down/fwd={r["m_eff_kg"]["down(-z)"]}/{r["m_eff_kg"]["fwd(+x)"]}kg '
              f'| weak(down)={r["weakest_joint"]["down(-z)"]}')


if __name__ == "__main__":
    main()
