"""Live capacity: utilisation scored on the actual contact forces, in the actual configuration, of the trial's own model.

The table in intrinsic.json (capacity straight down, standing, stock mass) was a first reading. What the joints must
hold during a fall is the full contact wrench, at the posture of the moment, with the mass the trial carries. So the
score is computed directly, every step, with no table:

    G(t)      = Σ_i J_i(q)ᵀ f_i(t)                      every world contact, normal AND tangential components
    τ_int(t)  = G_a − M_ab(q) M_bb(q)⁻¹ G_b               internal torque to hold the body together under G
    util(t)   = max_j |τ_int,j(t)| / τ_rated,j

This is the same τ_int as intrinsic.py, now evaluated on the measured force vector instead of a unit direction, so a
scraping wrist is charged for its shear, a crouched hip for its actual lever arms, and a payload row for its mass.
Each contact's own τ_int (its force alone) attributes the load to a body part for reporting. τ_int is evaluated on
every actuated joint: a joint off the contact's chain is loaded inertially (it must decelerate the segment it carries
with the rest of the body, the whiplash of a light arm when the trunk stops), one on the chain structurally (the
external force passes through it). Both are demands on the gearbox against the same rating, so both count; the
chain-only number is recorded alongside (chain_util) so the two can be told apart. Joint speed is scored
the same way as force: instantaneous peak and a 10 ms mean, both recorded (the 10 ms mean is the contact-model
sensitivity check: a spike the actuator could not see is a solver artefact, a sustained load is not).
"""
import numpy as np
import mujoco

from ufall.harness import group_of, GROUPS

WIN = 0.010


class Scorer:
    def __init__(self, m, R, floor_like, hg):
        self.m, self.R = m, R
        self.floor_like, self.hg = floor_like, hg
        self.act = np.asarray(R["dof"], int)
        self.tau = np.asarray(R["tau"], float)
        self.om = np.asarray(R["om"], float)
        self.nb = 6
        self.M = np.zeros((m.nv, m.nv))
        self.Jp = np.zeros((3, m.nv))
        self.f6 = np.zeros(6)
        self.BW = float(m.body_subtreemass[0]) * abs(m.opt.gravity[2])
        self.nwin = max(1, int(round(WIN / float(m.opt.timestep))))
        self.hist_tau, self.hist_qd = [], []
        self.util_peak = self.util_win = 0.0
        self.qd_peak = self.qd_win = 0.0
        self.part_peak = {g: 0.0 for g in GROUPS}       # own-contact utilisation per body part (all joints)
        self.chain_peak = {g: 0.0 for g in GROUPS}      # same, restricted to the joints between contact and pelvis
        from ufall.intrinsic import chain_dofs
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        pos = {int(dof): i for i, dof in enumerate(self.act)}
        self.chain = {b: np.array([pos[x] for x in chain_dofs(m, b, root) if x in pos], int) for b in range(m.nbody)}
        self.normal_peak = {g: 0.0 for g in GROUPS}     # normal force per part, BW (the old record, for comparison)
        self.first = {}
        self.worst_joint = None
        # realised demand (full dynamics, from the simulator): the torque transmitted across each actuated joint is
        # actuator + passive + joint-limit (hard stop) torque, i.e. (M q̈ + h − J_cᵀλ)_a with the actual q̈.
        # The actuator part is clipped to rating by construction, so an overload can only appear as hard-stop torque.
        self.real_peak = self.limit_peak = 0.0
        self.limit_joint = None
        self.efc_vec = None
        # three constraint families, kept apart (2026-11-03 review): actuator (motor torque/speed against the vendor
        # rating), joint mechanics (hard-stop reaction torque and impulse: the ratio to the motor rating is a
        # diagnostic, not a structural bound), body contact (per-link peak normal force and impulse: links are unrated).
        self.act_peak = 0.0
        self.limit_nm = np.zeros(len(self.act))          # peak hard-stop reaction per actuated joint, N·m
        self.limit_imp = np.zeros(len(self.act))         # ∫|hard-stop torque| dt per joint, N·m·s
        self.contact_imp = {g: 0.0 for g in GROUPS}      # ∫ normal force dt per part, N·s
        self.contact_n = {g: 0.0 for g in GROUPS}        # peak normal force per part, N
        self.dt = float(m.opt.timestep)

    def step(self, d, t_rel):
        """Score the current state. Returns True if a non-foot part is in contact."""
        m = self.m
        mujoco.mj_fullM(m, self.M, d.qM)
        Mbb_inv = np.linalg.inv(self.M[:self.nb, :self.nb])
        Mab = self.M[self.act][:, :self.nb]
        G = np.zeros(m.nv)
        nonfoot = False
        normal = {g: 0.0 for g in GROUPS}
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.floor_like:
                rg, sgn = g2, 1.0
            elif g2 in self.floor_like:
                rg, sgn = g1, -1.0
            else:
                continue
            grp = group_of(m, rg, self.hg)
            if grp not in normal:
                continue
            mujoco.mj_contactForce(m, d, i, self.f6)
            # contact frame rows: normal (from geom1 to geom2), tangent 1, tangent 2; the force on geom2 is +f
            fw = sgn * (c.frame.reshape(3, 3).T @ self.f6[:3])
            mujoco.mj_jac(m, d, self.Jp, None, c.pos, int(m.geom_bodyid[rg]))
            g = self.Jp.T @ fw
            G += g
            own = np.abs(g[self.act] - Mab @ (Mbb_inv @ g[:self.nb])) / self.tau
            self.part_peak[grp] = max(self.part_peak[grp], float(own.max()))
            ch = self.chain[int(m.geom_bodyid[rg])]
            if len(ch):
                self.chain_peak[grp] = max(self.chain_peak[grp], float(own[ch].max()))
            normal[grp] += abs(self.f6[0]) / self.BW
            self.contact_imp[grp] += abs(self.f6[0]) * self.dt
            if grp != "foot":
                nonfoot = True
                self.first.setdefault(grp, round(t_rel, 3))
        for g, v in normal.items():
            self.normal_peak[g] = max(self.normal_peak[g], v)
            self.contact_n[g] = max(self.contact_n[g], v * self.BW)
        tau_int = np.abs(G[self.act] - Mab @ (Mbb_inv @ G[:self.nb])) / self.tau
        k = int(np.argmax(tau_int))
        if tau_int[k] > self.util_peak:
            self.util_peak = float(tau_int[k])
            self.worst_joint = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.dof_jntid[self.act[k]]))
        # realised demand
        vec = d.efc_force.copy()
        vec[d.efc_type != mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT] = 0.0
        qlim = np.zeros(m.nv)
        mujoco.mj_mulJacTVec(m, d, qlim, vec)
        across = np.abs(d.qfrc_actuator[self.act] + d.qfrc_passive[self.act] + qlim[self.act]) / self.tau
        self.real_peak = max(self.real_peak, float(across.max()))
        self.act_peak = max(self.act_peak, float((np.abs(d.qfrc_actuator[self.act]) / self.tau).max()))
        ql = np.abs(qlim[self.act])
        self.limit_nm = np.maximum(self.limit_nm, ql)
        self.limit_imp += ql * self.dt
        lim = ql / self.tau
        kl = int(np.argmax(lim))
        if lim[kl] > self.limit_peak:
            self.limit_peak = float(lim[kl])
            self.limit_joint = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.dof_jntid[self.act[kl]]))
        qd = np.abs(d.qvel[self.act]) / self.om
        self.qd_peak = max(self.qd_peak, float(qd.max()))
        for hist, v in ((self.hist_tau, tau_int), (self.hist_qd, qd)):
            hist.append(v)
            if len(hist) > self.nwin:
                hist.pop(0)
        if len(self.hist_tau) == self.nwin:
            self.util_win = max(self.util_win, float(np.mean(self.hist_tau, axis=0).max()))
            self.qd_win = max(self.qd_win, float(np.mean(self.hist_qd, axis=0).max()))
        return nonfoot

    def families(self):
        """The three constraint families with their physical units, no shared normalisation."""
        m = self.m
        jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.dof_jntid[a])) for a in self.act]
        top = np.argsort(-self.limit_nm)[:3]
        return dict(
            actuator=dict(torque_util=round(self.act_peak, 3), speed_util=round(self.qd_peak, 3),
                          note="motor torque and speed against the vendor rating; torque is clipped to rating in the plant"),
            joint=dict(stop_peak_nm={jn[k]: round(float(self.limit_nm[k]), 1) for k in top if self.limit_nm[k] > 0},
                       stop_impulse_nms={jn[k]: round(float(self.limit_imp[k]), 3) for k in top if self.limit_imp[k] > 0},
                       stop_over_rating=round(self.limit_peak, 3),
                       note="hard-stop reaction; the ratio to the motor rating is a diagnostic, not a structural bound"),
            contact=dict(peak_n={g: round(v, 0) for g, v in self.contact_n.items() if v > 0},
                         impulse_ns={g: round(v, 2) for g, v in self.contact_imp.items() if v > 0},
                         note="per-link normal force; links are unrated (no survivable-load data)"))

    def record(self):
        parts = {g: round(v, 2) for g, v in self.part_peak.items() if v > 0}
        return dict(families=self.families(),util_force=round(self.util_peak, 3), util_force_10ms=round(self.util_win, 3),
                    util_speed=round(self.qd_peak, 3), util_speed_10ms=round(self.qd_win, 3),
                    worst_joint=self.worst_joint, part_util=parts,
                    util_real=round(self.real_peak, 3), util_limit=round(self.limit_peak, 3),
                    limit_joint=self.limit_joint,
                    chain_util={g: round(v, 2) for g, v in self.chain_peak.items() if v > 0},
                    worst_part=max(parts, key=parts.get) if parts else None,
                    normal_peak_bw={g: round(v, 2) for g, v in self.normal_peak.items() if v > 0},
                    head_peak_bw=round(self.normal_peak["head"], 2), first_contact=self.first)
