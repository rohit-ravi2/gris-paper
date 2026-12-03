"""Aerial bodies: thrust allocation derived from the actuator geometry, and a geometric position/attitude controller.

Allocation: each thrust/moment actuator acts through a site fixed on the root body with gear [f; tau]. In the root frame its
unit command produces force f_b = R_b^T R_s f and torque R_b^T R_s tau + r x f_b (r from the COM to the site). Stacking the
collective-thrust and three torque rows gives B (4 x nu); commands are u = pinv(B) [T, tau] clipped to the control range.
The controller is Lee et al. (2010) on SE(3) with gains from declared natural frequencies and the body's own mass/inertia."""
import numpy as np


def _mj():
    import mujoco
    return mujoco


def _vee(S): return np.array([S[2, 1], S[0, 2], S[1, 0]])


class Allocation:
    def __init__(self, body, m, d):
        mj = _mj(); self.rows = [r for r in body.actuators(m) if r.type in ("thrust", "moment")]
        self.root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body)
        mj.mj_forward(m, d)
        Rb = d.xmat[self.root].reshape(3, 3); com = d.subtree_com[self.root]
        A = np.zeros((6, m.nu))
        for r in self.rows:
            s = int(m.actuator_trnid[r.index][0]); Rs = d.site_xmat[s].reshape(3, 3); g = np.asarray(m.actuator_gear[r.index], float)
            f_b = Rb.T @ Rs @ g[:3]; t_b = Rb.T @ Rs @ g[3:] + np.cross(Rb.T @ (d.site_xpos[s] - com), f_b)
            A[:3, r.index] = f_b; A[3:, r.index] = t_b
        self.A = A; self.B = A[[2, 3, 4, 5], :]
        self.Bp = np.linalg.pinv(self.B)
        self.lo = np.array([m.actuator_ctrlrange[i][0] if m.actuator_ctrllimited[i] else -np.inf for i in range(m.nu)])
        self.hi = np.array([m.actuator_ctrlrange[i][1] if m.actuator_ctrllimited[i] else np.inf for i in range(m.nu)])
        self.idx = np.array([r.index for r in self.rows], int)
        self.max_thrust = float(sum(A[2, r.index] * (self.hi[r.index] if np.isfinite(self.hi[r.index]) else 0) for r in self.rows))

    def command(self, d, T, tau):
        u = self.Bp @ np.concatenate([[T], tau])
        for i in self.idx: d.ctrl[i] = float(np.clip(u[i], self.lo[i], self.hi[i]))


class AerialController:
    """Track a position (and yaw) target; target may be a callable t -> (p, v)."""
    def __init__(self, body, m, d, target, yaw=0.0, pos_hz=0.6, att_hz=4.0, zeta=1.0):
        mj = _mj(); self.al = Allocation(body, m, d); self.root = self.al.root
        sub = [b for b in range(m.nbody) if self._in(m, b, self.root)]
        self.mass = float(sum(m.body_mass[b] for b in sub)); self.g = -np.asarray(m.opt.gravity, float)
        self.J = np.asarray(m.body_inertia[self.root], float)
        # bandwidth from authority: the attitude loop may not ask for more torque than the actuators can give at e_ref rad of
        # error (per axis, from the allocation and the control ranges); the position loop stays >= 5x slower than attitude.
        e_ref = 0.2; umax = np.array([max(abs(self.al.lo[i]), abs(self.al.hi[i])) if np.isfinite(self.al.hi[i]) else 1.0 for i in range(m.nu)])
        tau_max = np.array([float(np.sum(np.abs(self.al.B[1 + k, :]) * umax)) for k in range(3)])
        wa_auth = np.sqrt(np.maximum(tau_max, 1e-12) / (np.maximum(self.J, 1e-12) * e_ref))
        wa = np.full(3, 2 * np.pi * att_hz)                  # attitude gains as declared (small errors stay inside the authority)
        wp = min(2 * np.pi * pos_hz, float(np.min(np.minimum(wa, wa_auth))) / 5.0)   # lateral demands sized to what attitude can deliver
        wz = 2 * np.pi * pos_hz                               # vertical: collective thrust, not limited by attitude authority
        self.kp = np.array([wp ** 2, wp ** 2, wz ** 2]); self.kd = np.array([2 * zeta * wp, 2 * zeta * wp, 2 * zeta * wz])
        self.kR, self.kw = wa ** 2, 2 * zeta * wa
        self.bandwidth = dict(att_hz=(wa / (2 * np.pi)).round(3).tolist(), pos_hz_xy=round(wp / (2 * np.pi), 3), pos_hz_z=round(pos_hz, 3), authority_limited=bool(np.any(wa_auth < wa)))
        self.max_tilt = 0.35
        self.target = target; self.yaw = yaw
        j = [k for k in range(m.njnt) if int(m.jnt_bodyid[k]) == self.root and int(m.jnt_type[k]) == int(mj.mjtJoint.mjJNT_FREE)][0]
        self.qv = int(m.jnt_dofadr[j])
        if self.al.max_thrust < self.mass * np.linalg.norm(self.g): raise ValueError("thrust limits cannot lift the body")

    @staticmethod
    def _in(m, b, r):
        while b > 0 and b != r: b = int(m.body_parentid[b])
        return b == r

    def __call__(self, m, d):
        tgt = self.target(d.time) if callable(self.target) else (np.asarray(self.target, float), np.zeros(3))
        p_t, v_t = tgt[0], tgt[1]
        p = d.subtree_com[self.root]; v = d.qvel[self.qv:self.qv + 3]; w = d.qvel[self.qv + 3:self.qv + 6]
        R = d.xmat[self.root].reshape(3, 3)
        a = self.kp * (p_t - p) + self.kd * (v_t - v)
        if len(tgt) > 2: a = a + np.asarray(tgt[2], float)   # opt-in acceleration feed-forward (targets returning (p, v) are unchanged)
        a = np.clip(a, -4.0, 4.0)
        ah = np.linalg.norm(a[:2]); amax = np.tan(self.max_tilt) * (self.g[2] + a[2])
        if ah > amax > 0: a[:2] *= amax / ah                 # tilt limit: never trade altitude for lateral acceleration
        F = self.mass * (a + self.g)
        b3d = F / np.linalg.norm(F); T = float(F @ R[:, 2])
        yaw = float(self.yaw(d.time)) if callable(self.yaw) else self.yaw
        b1c = np.array([np.cos(yaw), np.sin(yaw), 0.0]); b2d = np.cross(b3d, b1c); b2d /= np.linalg.norm(b2d)
        Rd = np.column_stack([np.cross(b2d, b3d), b2d, b3d])
        eR = 0.5 * _vee(Rd.T @ R - R.T @ Rd)
        tau = self.J * (-self.kR * eR - self.kw * w) + np.cross(w, self.J * w)
        self.al.command(d, max(T, 0.0), tau)
