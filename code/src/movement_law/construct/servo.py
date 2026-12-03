"""JointServo: joint-space targets -> actuator commands for any actuator type, with gains derived from the body.

  position actuator   ctrl = q_des (+ feed-forward torque / kp, so gravity is compensated without extra stiffness)
  torque actuator     u = M_ii (w^2 (q_des - q) + 2 zeta w (qd_des - qd)) + bias_i        (bias = gravity + Coriolis, qfrc_bias)
  velocity actuator   ctrl = qd_des + w (q_des - q)
M_ii is the joint-space inertia (mass matrix diagonal) at the start pose: a property of the body, not a tuned number.
Bodies with MuJoCo gravity compensation (body gravcomp) already get that share of gravity as a passive force, so the feed-forward
is qfrc_bias - qfrc_gravcomp (identical to qfrc_bias when the model has no gravcomp bodies)."""
import numpy as np


def _mj():
    import mujoco
    return mujoco


def static_bias(m, d):
    """Generalized force the actuators must supply against gravity + Coriolis: qfrc_bias minus what MuJoCo's body gravcomp already
    applies passively (models without gravcomp: exactly qfrc_bias)."""
    return np.array(d.qfrc_bias) - np.array(d.qfrc_gravcomp) if m.ngravcomp > 0 else d.qfrc_bias


class JointServo:
    def __init__(self, body, m, d, omega_hz=4.0, zeta=1.0, gravity_ff=True, rows=None, vel_ff=False):
        mj = _mj()
        self.rows = [r for r in (rows if rows is not None else body.actuators(m)) if r.transmission == "joint" and r.type in ("position", "torque", "velocity")]
        M = np.zeros((m.nv, m.nv)); mj.mj_fullM(m, M, d.qM)
        self.w = 2 * np.pi * omega_hz; self.zeta = zeta; self.gravity_ff = gravity_ff
        self.idx = np.array([r.index for r in self.rows], int); self.dof = np.array([r.dof for r in self.rows], int)
        self.qadr = np.array([m.jnt_qposadr[r.joint_id] for r in self.rows], int)
        self.Mii = np.array([M[r.dof, r.dof] for r in self.rows]); self.gear = np.array([r.gear if r.gear else 1.0 for r in self.rows])
        self.type = [r.type for r in self.rows]; self.kp = np.array([r.kp for r in self.rows])
        lo = np.array([r.ctrlrange[0] if r.ctrlrange else -np.inf for r in self.rows]); hi = np.array([r.ctrlrange[1] if r.ctrlrange else np.inf for r in self.rows])
        self.lo, self.hi = lo, hi
        self.joint_ids = [r.joint_id for r in self.rows]
        # opt-in velocity feed-forward for position actuators (default off: commands unchanged). A position actuator applies
        # kp (ctrl - q) - kv qd: its damping acts on the absolute joint velocity, so a moving target is followed with a lag of
        # kv / kp seconds. ctrl += (kv / kp) qd_des makes the damping act on (qd - qd_des) instead. kv is the actuator's own
        # damping gain read from the model (-biasprm[2]); nothing is tuned.
        self.vel_ff = bool(vel_ff); self.kv = np.array([-float(m.actuator_biasprm[r.index, 2]) if r.type == "position" else 0.0 for r in self.rows])
        # the joint's own passive damping (dof_damping, read from the model) resists a moving target the same way: vel_ff cancels it too
        self.bd = np.array([float(m.dof_damping[r.dof]) if r.type == "position" else 0.0 for r in self.rows])
        # realism (2026-11-27): a robot with a published joint-speed spec (movement_law.realism.specs) gets the same joint rate
        # limiter its real controller applies (cf. libfranka limitRate): the commanded target moves at most rated_speed * dt per
        # step and the velocity feed-forward is clipped to the rated speed. Bodies without a spec (toys, G1): no limiter (unchanged).
        from movement_law.realism.specs import joint_speed_limits
        mj_ = _mj(); names = [mj_.mj_id2name(m, mj_.mjtObj.mjOBJ_JOINT, j) for j in self.joint_ids]
        # commanded at 0.9x rated: position tracking overshoots a rate-limited target by a few percent
        self.rate = np.array([np.inf if v is None else 0.9 * float(v) for v in joint_speed_limits(getattr(body, "name", None), names)])
        self.rate_on = bool(np.any(np.isfinite(self.rate))); self._qc = None; self._tc = None

    def q(self, d): return np.array(d.qpos[self.qadr])

    def command(self, m, d, q_des, qd_des=None, tau_ff=None):
        q = d.qpos[self.qadr]; qd = d.qvel[self.dof]
        qd_des = np.zeros(len(self.rows)) if qd_des is None else qd_des
        if self.rate_on:
            t = float(d.time)
            if self._qc is None or t < self._tc: self._qc = np.array(q, float); self._tc = t
            step = self.rate * (t - self._tc); q_des = self._qc + np.clip(np.asarray(q_des, float) - self._qc, -step, step)
            qd_des = np.clip(np.asarray(qd_des, float), -self.rate, self.rate); self._qc = q_des; self._tc = t
        bias = static_bias(m, d)[self.dof] if self.gravity_ff else 0.0
        ff = (tau_ff if tau_ff is not None else 0.0) + bias
        for i, (a, t) in enumerate(zip(self.idx, self.type)):
            if t == "position":
                c = q_des[i] + (ff[i] if np.ndim(ff) else ff) / self.kp[i] if self.kp[i] > 0 else q_des[i]
                if self.vel_ff and self.kp[i] > 0: c = c + (self.kv[i] + self.bd[i]) / self.kp[i] * qd_des[i]
            elif t == "torque":
                u = self.Mii[i] * (self.w ** 2 * (q_des[i] - q[i]) + 2 * self.zeta * self.w * (qd_des[i] - qd[i])) + (ff[i] if np.ndim(ff) else ff)
                c = u / self.gear[i]
            else:   # velocity
                c = qd_des[i] + self.w * (q_des[i] - q[i])
            d.ctrl[a] = min(max(c, self.lo[i]), self.hi[i])
