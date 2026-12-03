"""v5: balance as margin ascent (docs/UNIVERSAL_BALANCE.md; factor + synergy analysis, 2026-11-02).

One continuous quantity decides everything: the capture margin, the signed distance (m) of the DCM inside the
support that would hold it (positive = inside = recoverable from here).
  hold      M_hold = sd(ξ_δ, current support), ξ_δ = DCM propagated over the sensing delay
  step      M(foot, target) = sd(ξ_T, hull(stance foot ∪ placed foot)), ξ_T = p + (ξ − p) e^{ω T},
            p = the stance ankle's realisable CoP point nearest ξ, T = the body's own swing time
Decision every 20 ms while both feet are down: hold if M_hold ≥ 0, otherwise take the action with the largest
margin (a step whenever it beats holding, even if still negative: best effort, no separate fallback rule).
During a swing the target is re-aimed only if the margin improves by more than HYST. Multi-step recovery is the
same rule applied again after touchdown. Footholds come from the leg's kinematic reach, on a support surface, no
crossing. Posture: the WBC's posture task is shaped by the shared recovery synergies (cheap along them, costly
across them: the quiet-trunk finding), see wbc.qp syn_V.
"""
import os

import numpy as np
import mujoco

from balance_law import geom as G
from balance_law.law import _step_time
from ubal.plan import stance_region, ankle_boxes, regions_from, on_one_region, poly, NO_CROSS
from ubal.stepper import UStepper, _rot, _yaw

HYST = 0.01
DECIDE = 0.02
# borrow: when holding is losing and no step helps (e.g. front-back on a beam), borrow angular momentum. A pitch/roll
# L̇ pulse moves the CMP beyond the CoP edge by L̇/(mg); the WBC's L damping (k_L, L_ref = 0) repays it afterwards.
# Limits are the measured executor capacity (capacity probe: 25 N·m pulses of 0.2 s stand, |L| about 3 kg m²/s).
BORROW = os.environ.get("UBAL_BORROW", "0") == "1"
BORROW_SIGN = float(os.environ.get("UBAL_BORROW_SIGN", "1"))
LD_CAP = 25.0       # N·m
BORROW_T = 0.30     # s of total pulse per trial
BORROW_GAIN = 3.0   # CMP offset per metre of (future-scored) deficit
BORROW_WL = float(os.environ.get("UBAL_BORROW_WL", "10"))
BORROW_ORI = float(os.environ.get("UBAL_BORROW_ORI", "3"))
# mode "joint": the hip strategy in joint space (symmetric waist pitch + both hip pitches, a posture-reference
# offset), with the COM task relaxed while it runs, instead of a centroidal L̇ target
BORROW_MODE = os.environ.get("UBAL_BORROW_MODE", "L")
HIP_AMP = float(os.environ.get("UBAL_HIP_AMP", "0.35"))      # rad cap
HIP_GAIN = float(os.environ.get("UBAL_HIP_GAIN", "8.0"))     # rad per metre of deficit
COM_W = float(os.environ.get("UBAL_BORROW_COMW", "10"))


def sd(h, x):
    """Signed distance of x inside convex hull h (positive inside)."""
    if h is None:
        return -1.0
    if G.inside(h, x):
        return G.inradius(h, x)
    return -float(np.linalg.norm(G.closest(h, x) - x))


class MarginPolicy(UStepper):
    def __init__(self, ctl, S, facts, situation, **kw):
        super().__init__(ctl, S, facts, situation, **kw)
        self.boxes = ankle_boxes(self.facts)
        self.regions = regions_from(self.facts)
        self.cur_margin = None
        self.cur_target = None
        self.margins = []
        self.best_margin = None   # best margin over all available actions at the latest decision (< 0: lost)
        self.predlog = []    # (t, xi_true, w, p_model): the margin model's one-decision-ahead prediction inputs
        self._t_log = 0.0
        self.borrow_used = 0.0
        self.borrowing = False

    def _land(self, d, t, why):
        self.cur_margin = None
        self.cur_target = None
        super()._land(d, t, why)

    # ------------------------------------------------------------------ the margin
    def _state(self, d, t):
        com, comv, _ = self.ctl.com_state(d)
        if self.delay > 0 and self.buf:
            target = t - self.delay
            old = self.buf[0]
            for item in self.buf:
                if item[0] <= target:
                    old = item
                else:
                    break
            com, comv = old[1], old[2]
        stance_z = np.mean([self._foot_center(d, b)[2] for b in self.ctl.stance])
        h = max(float(com[2]) - stance_z, 0.2)
        w = np.sqrt(self.gz / h)
        return com, comv, w

    def _feet(self, d):
        return {b: np.array([(d.xpos[bb] + d.xmat[bb].reshape(3, 3) @ p)[:2] for (bb, p) in self.ctl.points if bb == b])
                for b in self.ctl.feet}

    def margin_of(self, d, t, stance_bodies, swing=None, T=None, ctr=None):
        """Hold margin (swing None) or the best foothold for `swing` with T left: returns (margin, target).
        With `ctr` given, the margin of that one foothold (the current target, re-scored now)."""
        com, comv, w = self._state(d, t)
        shift = self.gxy / w**2
        xi = com[:2] + comv[:2] / w + shift
        feet = self._feet(d)
        sup = poly(np.vstack([feet[b] for b in stance_bodies]))
        if self.delay > 0:
            p = G.closest(sup, xi)
            xi = p + (xi - p) * np.exp(w * self.delay)
        if swing is None:
            # hold, scored at the same future time as a step (like-for-like): CoP at the support's nearest point,
            # ξ grows for T; T = the body's swing time for this excursion (or the given horizon)
            if T is None:
                T = float(np.clip(_step_time(self.facts, float(np.linalg.norm(xi - sup["pts"].mean(0))))["total"], 0.25, 0.7))
            p = G.closest(sup, xi)
            return sd(sup, p + (xi - p) * np.exp(w * T)), None
        stance = [b for b in stance_bodies if b != swing][0]
        pb = stance_region(feet[stance], self.boxes.get(stance))
        p = G.closest(pb, xi)
        if T is None:
            T = float(np.clip(_step_time(self.facts, float(np.linalg.norm(xi - feet[swing].mean(0))))["total"], 0.25, 0.7))
        xi_T = p + (xi - p) * np.exp(w * T)
        Rp = _rot(_yaw(d.xmat[self.pelvis].reshape(3, 3)))
        anchor = d.xpos[self.pelvis][:2] + Rp @ self.home[swing]
        lat = Rp @ np.array([0.0, 1.0])
        side = np.sign(np.dot(self.home[swing] - self.home[stance], np.array([0.0, 1.0]))) or 1.0
        cb = feet[stance].mean(0)
        loc = feet[swing] - feet[swing].mean(0)
        if ctr is not None:
            return sd(poly(np.vstack([feet[stance], loc + np.asarray(ctr)[:2]])), xi_T), ctr, T
        best = (-np.inf, None, T)
        for o in self.reach[swing] @ Rp.T:
            ctr = anchor + o
            if side * np.dot(ctr - cb, lat) < NO_CROSS or not on_one_region(loc + ctr, self.regions):
                continue
            m = sd(poly(np.vstack([feet[stance], loc + ctr])), xi_T)
            if m > best[0]:
                best = (m, ctr, T)
        return best

    # ------------------------------------------------------------------ decisions
    def _log_pred(self, d, t):
        """True (undelayed) DCM and the CoP point the margin model assumes now; offline the prediction
        ξ(t+Δ) = p + (ξ − p) e^{ωΔ} is compared with the observed ξ(t+Δ) (prediction error = adaptation signal)."""
        com, comv, _ = self.ctl.com_state(d)
        stance = list(self.ctl.stance)
        if not stance:
            return
        stance_z = np.mean([self._foot_center(d, b)[2] for b in stance])
        w = np.sqrt(self.gz / max(float(com[2]) - stance_z, 0.2))
        xi = com[:2] + comv[:2] / w + self.gxy / w**2
        feet = self._feet(d)
        if len(stance) == 2:
            sup = poly(np.vstack([feet[b] for b in stance]))
        else:
            sup = stance_region(feet[stance[0]], self.boxes.get(stance[0]))
        pm = G.closest(sup, xi) if sup is not None else xi
        self.predlog.append((float(t), xi.tolist(), float(w), np.asarray(pm, float).tolist(), len(stance)))

    def update(self, d, t):
        if t >= self._t_log:
            self._t_log = t + DECIDE
            self._log_pred(d, t)
        if not self._ga_done and self.ctl.com_ref is not None:
            self._galign(d)
            self._ga_done = True
        if self.step is not None:
            if t >= self._t_adj:
                self._t_adj = t + DECIDE
                self._reaim(d, t)
            return super(UStepper, self).update(d, t)   # LawStepper: touchdown detection
        if len(self.ctl.stance) < 2 or t < self.t_next:
            return
        self.t_next = t + DECIDE
        stance = list(self.ctl.stance)
        m_hold, _ = self.margin_of(d, t, stance)
        self.margins.append((round(t, 3), round(float(m_hold), 4)))
        self.best_margin = float(m_hold)
        if m_hold >= 0:
            self.kinds["hold"] = self.kinds.get("hold", 0) + 1
            self._borrow_off()
            return
        if self.n_steps >= self.max_steps:
            return
        best = None
        for swing in stance:
            m, tgt, T = self.margin_of(d, t, stance, swing=swing)
            if tgt is not None and (best is None or m > best[0]):
                best = (m, swing, tgt, T)
        if best is not None:
            self.best_margin = max(self.best_margin, float(best[0]))
        if best is None or best[0] <= m_hold:
            self.kinds["hold_best"] = self.kinds.get("hold_best", 0) + 1
            if BORROW:
                self._borrow(d, t, stance, m_hold)
            return
        self._borrow_off()
        m, swing, tgt, T = best
        self.kinds["step"] = self.kinds.get("step", 0) + 1
        self.events.append(dict(t=round(t, 4), ev="trigger", by="margin", m_hold=round(float(m_hold), 4),
                                m_step=round(float(m), 4)))
        self.cur_margin = m
        self.cur_target = np.asarray(tgt)[:2].copy()
        self._start_step(d, t, swing, tgt, T, 0.05)

    def _borrow(self, d, t, stance, m_hold):
        if self.borrow_used >= BORROW_T:
            self._borrow_off()
            return
        com, comv, w = self._state(d, t)
        xi = com[:2] + comv[:2] / w + self.gxy / w**2
        feet = self._feet(d)
        sup = poly(np.vstack([feet[b] for b in stance]))
        e = xi - G.closest(sup, xi)
        if np.linalg.norm(e) < 1e-6:
            return
        e = e / np.linalg.norm(e)
        if BORROW_MODE == "joint":
            return self._hip(d, t, e, m_hold)
        mg = self.ctl.mass * self.gz
        s_off = min(BORROW_GAIN * (-m_hold), LD_CAP / mg)
        Ld = BORROW_SIGN * mg * s_off * np.array([-e[1], e[0]])
        if not self.borrowing:
            self.borrowing = True
            self._ori0 = self.ctl.w["ori"]
            self.ctl.w_L = max(self.ctl.w_L, BORROW_WL)
            self.ctl.w["ori"] = min(self.ctl.w["ori"], BORROW_ORI)
            self.events.append(dict(t=round(float(t), 4), ev="borrow", m_hold=round(float(m_hold), 4)))
        self.ctl.Ldot_ff_plan = np.array([Ld[0], Ld[1], 0.0])
        self.borrow_used += DECIDE
        self.kinds["borrow"] = self.kinds.get("borrow", 0) + 1

    def _hip(self, d, t, e, m_hold):
        ctl = self.ctl
        if not hasattr(self, "_hipv"):
            names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ctl.R["jnt"]]
            v = np.zeros(len(names))
            for i, n in enumerate(names):
                if n in ("waist_pitch_joint",):
                    v[i] = 1.0
                elif n in ("left_hip_pitch_joint", "right_hip_pitch_joint"):
                    v[i] = 1.0
            self._hipv = v
        fwd = _rot(_yaw(d.xmat[self.pelvis].reshape(3, 3))) @ np.array([1.0, 0.0])
        a = BORROW_SIGN * np.sign(np.dot(e, fwd)) * min(HIP_GAIN * (-m_hold), HIP_AMP)
        if not self.borrowing:
            self.borrowing = True
            self._qref0 = ctl.q_ref.copy()
            self._comw0 = ctl.w["com"]
            ctl.w["com"] = min(ctl.w["com"], COM_W)
            self.events.append(dict(t=round(float(t), 4), ev="hip", m_hold=round(float(m_hold), 4)))
        ctl.q_ref = self._qref0 + a * self._hipv
        self.borrow_used += DECIDE
        self.kinds["hip"] = self.kinds.get("hip", 0) + 1

    def _borrow_off(self):
        if self.borrowing:
            self.borrowing = False
            if BORROW_MODE == "joint":
                self.ctl.q_ref = self._qref0
                self.ctl.w["com"] = self._comw0
                return
            self.ctl.Ldot_ff_plan = np.zeros(3)
            self.ctl.w["ori"] = self._ori0

    def _reaim(self, d, t):
        st = self.step
        T_rem = st["t0"] + st["T"] - t
        if T_rem < 0.06 or len(self.ctl.stance) != 1:
            return
        swing = st["body"]
        stance_bodies = [next(iter(self.ctl.stance)), swing]
        m, tgt, _ = self.margin_of(d, t, stance_bodies, swing=swing, T=T_rem)
        if tgt is not None:
            self.best_margin = float(m)
        if tgt is None:
            return
        if self.cur_target is not None:
            # like-for-like: the current target re-scored from the state now, not its stale lift-off prediction
            m_cur, _, _ = self.margin_of(d, t, stance_bodies, swing=swing, T=T_rem, ctr=self.cur_target)
            if m <= m_cur + HYST:
                return
        self.cur_target = np.asarray(tgt)[:2].copy()
        self.cur_margin = m
        self._retarget(d, t, swing, tgt, T_rem)
        self.events.append(dict(t=round(float(t), 4), ev="adjust", target=[round(float(x), 4) for x in tgt],
                                margin=round(float(m), 4), T_rem=round(T_rem, 3)))

    def _retarget(self, d, t, swing, ctr_xy, T_rem):
        """Quintic xy from the swing foot's current state to the new foothold; the lift profile is kept."""
        feet = self._feet(d)
        off = d.xpos[swing][:2] - feet[swing].mean(0)
        new_xy = ctr_xy + off
        old_ref = self.ctl.swing["ref"]
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, swing, vel, 0)
        p0, v0, t0, T = d.xpos[swing][:2].copy(), vel[3:5].copy(), float(t), float(T_rem)
        dp = new_xy - p0
        c3 = (10 * dp - 6 * v0 * T) / T**3
        c4 = (-15 * dp + 8 * v0 * T) / T**4
        c5 = (6 * dp - 3 * v0 * T) / T**5

        def ref(tt, old_ref=old_ref):
            tau = min(max(tt - t0, 0.0), T)
            pz, vz, az = old_ref(tt)
            xy = p0 + v0 * tau + c3 * tau**3 + c4 * tau**4 + c5 * tau**5
            vxy = v0 + 3 * c3 * tau**2 + 4 * c4 * tau**3 + 5 * c5 * tau**4
            axy = 6 * c3 * tau + 12 * c4 * tau**2 + 20 * c5 * tau**3
            if tt - t0 >= T:
                vxy, axy = np.zeros(2), np.zeros(2)
            return np.array([xy[0], xy[1], pz[2]]), np.array([vxy[0], vxy[1], vz[2]]), np.array([axy[0], axy[1], az[2]])

        self.ctl.swing["ref"] = ref
