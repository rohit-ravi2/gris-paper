"""MarginV6: v5.1's margin policy with three corrections, each physically derived and separately switchable
(forensics of 2026-11-03, Pleft120/Pback160):

  fast   swing time from the ratings alone (lift + rest-to-rest swing + lower), no 1/ω weight-shift constant; the
         executor's own floor (0.25 s) applies. v5.1 added 1/ω = 0.26 s, so every candidate step landed after the
         capture point had left its reach.
  anchor candidate footholds anchored at the pelvis predicted at landing (LIP from the stance CoP), not the pelvis
         now; during a fall the pelvis moves ~0.2 m in one swing, which is the "missing" lateral reach.
  gate   step whenever the best step margin beats the hold margin by HYST, not only once the hold margin is < 0.

  pos    (added after the backward ablation) never prefer a step whose own margin is negative over holding.
  dyn    (added after D044) hold margin with the CoP fixed under the COM: the no-ankle-authority bound (rejected: invalid on slopes).
  amom   capture point augmented with the trunk's angular momentum, ξ + (ẑ×L)/(m h ω); 'amomneg' = opposite sign.

v5.1 itself is untouched (it is the baseline). Select with UBAL_V6="fast,anchor,gate[,pos]" (any subset)."""
import os

import numpy as np

import ubal.margin_policy as MP
from ubal.margin_policy import MarginPolicy, sd, DECIDE
from ubal.stepper import _rot, _yaw
from wbc.step import LawStepper as _LS
LawStepperUpdate = _LS.update
from ubal.plan import stance_region, on_one_region
from balance_law import geom as G
from balance_law.law import _step_time
from ubal.plan import NO_CROSS

HYST = 0.03


def _poly(pts):
    return MP.poly(pts)


AMOM_K = float(os.environ.get("AMOM_K", "2.0"))

class MarginV6(MarginPolicy):
    def __init__(self, ctl, S, facts, situation, flags=None, **kw):
        super().__init__(ctl, S, facts, situation, **kw)
        f = flags if flags is not None else os.environ.get("UBAL_V6", "fast,anchor,gate")
        self.flags = set(x for x in f.split(",") if x)

    def _T(self, dist, extra=0.0):
        st = _step_time(self.facts, dist)
        T = st["total"] - (st["shift"] if "fast" in self.flags else 0.0)
        return float(np.clip(T + extra, 0.25, 0.45 if "tdir" in self.flags else 0.7))

    def _ankle_time(self, sup, xi, w):
        """tdir: the time the ankle can hold the capture point before it leaves the hull — its distance to the hull
        edge over its LIP speed w|xi - p|; long along the foot, near zero across it. Derived, no constant."""
        p = G.closest(sup, xi)
        rate = w * float(np.linalg.norm(xi - p))
        d = float(sd(sup, xi))
        return 0.0 if d <= 0 or rate < 1e-3 else d / rate

    def _xi_L(self, d, com, w):
        """Angular-momentum term of the capture point: the CoP shift that removes the centroidal angular momentum L
        over one natural period, (z x L)/(m h w); 'amomneg' tests the opposite sign. Zero at rest."""
        import mujoco
        mujoco.mj_subtreeVel(self.m, d)
        L = d.subtree_angmom[0]
        h = max(float(com[2]) - min(self._foot_center(d, b)[2] for b in self.ctl.feet), 0.2)
        k = next((float(f[3:]) for f in self.flags if f.startswith("tau")), 1.0)   # tau = k / omega (measured k)
        dp = np.array([-L[1], L[0]]) / (float(self.ctl.mass) * h * w * k)
        return -dp if "amomneg" in self.flags else dp

    def _start_step(self, d, t, body, target_xy, T, lift):
        # bar: the stepper's ground-only gate requires the whole sole on one region; on a 9 cm bar a lengthwise foot
        # never passes, so the gate refused every decided step (H003: 93 decisions, 0 steps). With the target centre
        # projected onto the bar, start the step directly.
        if "bar" in self.flags and self.facts.get("bar_rect") is not None:
            return super(MP.UStepper, self)._start_step(d, t, body, target_xy, T, lift)
        return super()._start_step(d, t, body, target_xy, T, lift)

    def _law(self, com, w):
        """L4 steady-state law: travel direction u and CoP-to-capture-point offset b = vT/(e^{wT}-1); v fades linearly
        inside 0.5 m and is zero inside the arrival radius. Returns (u, b, v) or (None, 0, 0)."""
        g = getattr(self, "goal", None)
        if g is None: return None, 0.0, 0.0
        to = np.asarray(g["xy"], float) - com[:2]; dist = float(np.linalg.norm(to))
        if dist <= g.get("radius", 0.15): return None, 0.0, 0.0
        u = to / dist; v = g.get("v", 0.3) * min(1.0, dist / 0.5); Tn = self._T(v / w); self._w_cache = w
        return u, v * Tn / (np.exp(w * Tn) - 1.0), v

    def _ready(self, feet, com, xi, u, b, only=None):
        """LIP lateral gait geometry. With W the hip width and d = W/(e^{wT}+1), a step starts with the capture point d
        INSIDE the stance foot centre (toward the midline) and lands the swing foot d outside the landing capture point;
        the old stance foot then has the capture point d*e^{wT} away. Ready for stance f when the capture point has
        crossed to within d of c_f AND the COM is on f's side of the feet midpoint (the stance hip carries the body).
        Returns (stance_body, ready, xi_target) with xi_target = c_f - s_f d n + b u, the LIP step-start point."""
        nrm = np.array([-u[1], u[0]])
        fl = list(self.ctl.feet); best = None
        cand = [only] if only in fl else fl      # gait structure: the foot that just landed is the next stance
        mid = np.mean([np.asarray(feet[f].mean(0), float)[:2] for f in fl], 0)
        for f in cand:
            other = [g for g in fl if g != f][0]
            s_f = np.sign(float(np.dot(self.home[f] - self.home[other], np.array([0.0, 1.0])))) or 1.0
            W = abs(float(np.dot(self.home[f] - self.home[other], np.array([0.0, 1.0]))))
            c = np.asarray(feet[f].mean(0), float)[:2]
            T = self._T(float(np.linalg.norm(xi - c)))
            dlt = W / (np.exp(self._w_cache * T) + 1.0)
            score = s_f * float(np.dot(xi - c, nrm)) + dlt
            weight_ok = s_f * float(np.dot(com - mid, nrm)) >= 0.0
            if best is None or score > best[1]:
                best = (f, score, bool(weight_ok), c - s_f * dlt * nrm + b * u)
        return best[0], best[1] >= 0.0 and best[2], best[3]

    def margin_of(self, d, t, stance_bodies, swing=None, T=None, ctr=None):
        com, comv, w = self._state(d, t)
        shift = self.gxy / w**2
        xi = com[:2] + comv[:2] / w + shift
        if ("amom" in self.flags or "amomneg" in self.flags) and not ("amomstep" in self.flags and swing is None):
            # Coefficient AMOM_K on the docs/AMOM.md shift. Every evaluation of record (2026-11-04..09) ran this block
            # TWICE by a duplication defect (found 2026-11-09), i.e. coefficient 2; AMOM_K=2 preserves the evaluated
            # controller exactly. AMOM_K=1 is the derivation's value (equivalent to the tau1.85 test: dev 45 vs 46).
            xi = xi + AMOM_K * self._xi_L(d, com, w)
        u, b, v_law = self._law(com, w)
        if u is not None and swing is None:
            xi = xi + (v_law / w) * u      # hold decision sees the capture point of the intended motion
        feet = self._feet(d)
        sup = _poly(np.vstack([feet[b] for b in stance_bodies]))
        if self.delay > 0:
            p = G.closest(sup, xi)
            xi = p + (xi - p) * np.exp(w * self.delay)
        if u is not None:
            st_b, ready, _ = self._ready(feet, com[:2], com[:2] + comv[:2] / w, u, b, only=getattr(self, "_landed", None))
            if swing is None and not ready:
                return 1.0, None                      # weight transfer in progress: hold
            if swing is not None and swing == st_b:
                return -np.inf, None, T if T is not None else self._T(v_law / w)   # only the ready stance may stay
        if swing is None:
            if T is None:
                T = self._T(float(np.linalg.norm(xi - sup["pts"].mean(0))))
            if "dyn" in self.flags or u is not None:   # goal: the intended motion is real, propagate from the CoP under the COM
                # hold margin with the CoP fixed under the COM (no ankle authority): the capture point diverges from
                # the COM as e^{wT}. At rest xi = c and nothing grows (no step at rest, D044); under velocity the
                # margin goes negative while a fast step can still land (Pleft120). v5.1 lets the CoP sit anywhere
                # in the hull, so an inside capture point never diverges, whatever the velocity.
                c = com[:2] + shift
                return sd(sup, c + (xi - c) * np.exp(w * T)), None
            p = G.closest(sup, xi)
            return sd(sup, p + (xi - p) * np.exp(w * T)), None
        stance = [b for b in stance_bodies if b != swing][0]
        pb = stance_region(feet[stance], self.boxes.get(stance))
        p = np.asarray(feet[stance].mean(0), float)[:2] if u is not None else G.closest(pb, xi)   # goal: LIP from the stance foot centre
        if T is None:
            T = self._T(float(np.linalg.norm(xi - feet[swing].mean(0))), self._ankle_time(sup, xi, w) if "tdir" in self.flags else 0.0)
        xi_T = p + (xi - p) * np.exp(w * T)
        Rp = _rot(_yaw(d.xmat[self.pelvis].reshape(3, 3)))
        pel = d.xpos[self.pelvis][:2]
        if "anchor" in self.flags:
            # where the pelvis will be at landing: LIP about the stance CoP p over T (gravity shift included via xi)
            c = com[:2] + shift
            v = comv[:2]
            c_T = p + (c - p) * np.cosh(w * T) + (v / w) * np.sinh(w * T)
            pel = pel + (c_T - c)
        anchor = pel + Rp @ self.home[swing]
        self._dbg = dict(xi=xi.tolist(), xi_T=xi_T.tolist(), p=np.asarray(p).tolist(), pel_now=d.xpos[self.pelvis][:2].tolist(),
                         pel_T=np.asarray(pel).tolist(), anchor=np.asarray(anchor).tolist(), T=float(T), w=float(w),
                         stance=[round(float(x), 3) for x in feet[stance].mean(0)], swing_now=[round(float(x), 3) for x in feet[swing].mean(0)])
        lat = Rp @ np.array([0.0, 1.0])
        side = np.sign(np.dot(self.home[swing] - self.home[stance], np.array([0.0, 1.0]))) or 1.0
        cb = feet[stance].mean(0)
        loc = feet[swing] - feet[swing].mean(0)
        if ctr is not None:
            return sd(_poly(np.vstack([feet[stance], loc + np.asarray(ctr)[:2]])), xi_T), ctr, T
        if u is not None:
            # L4 law, both axes: forward b = vT/(e^{wT}-1) behind the landing capture point; lateral W/(e^{wT}+1) to the
            # swing foot's own side, W = the model's hip width (home foot separation). No tuned constant.
            W = abs(float(np.dot(self.home[swing] - self.home[stance], np.array([0.0, 1.0]))))
            nrm = np.array([-u[1], u[0]])
            Tn = self._T(v_law / w)
            xi_T = xi_T - b * u + side * (W / (np.exp(w * Tn) + 1.0)) * nrm   # delta with the law's step time, not the remaining swing time
        best = (-np.inf, None, T)
        mu_lim = c_land = None
        if "mustep" in self.flags:
            c0 = com[:2] + shift; v0 = comv[:2]
            c_land = p + (c0 - p) * np.cosh(w * T) + (v0 / w) * np.sinh(w * T)
            mu_lim = float(self.ctl.mu) * (1.0 - float(getattr(self.ctl, "margin", 0.2))) * 9.81 / w**2
        bar = self.facts.get("bar_rect") if "bar" in self.flags else None
        for o in self.reach[swing] @ Rp.T:
            ctr = anchor + o
            if bar is not None:
                # bar-only reachability: a foothold on a narrow support can only sit on the bar's centre line; the
                # candidate keeps its position along the bar and is projected onto it across (x0,x1,y0,y1 = bar_rect)
                ctr = np.array([0.5 * (bar[0] + bar[1]), float(np.clip(ctr[1], bar[2] + 0.05, bar[3] - 0.05))]) if (bar[1] - bar[0]) < (bar[3] - bar[2]) else \
                      np.array([float(np.clip(ctr[0], bar[0] + 0.05, bar[1] - 0.05)), 0.5 * (bar[2] + bar[3])])
            along = (np.array([0.0, 1.0]) if (bar[1] - bar[0]) < (bar[3] - bar[2]) else np.array([1.0, 0.0])) if bar is not None else None
            inline = bar is not None and abs(float(np.dot(ctr - cb, along))) >= 0.20   # feet in line along the bar, a foot length apart
            # on a bar the sole overhangs the bar lengthwise (18 cm foot, 9 cm bar): the foot is admissible when its
            # centre is on the bar (projected above); the support is the sole-bar intersection. Elsewhere the whole
            # sole must lie on one region.
            if (side * np.dot(ctr - cb, lat) < NO_CROSS and not inline) or (bar is None and not on_one_region(loc + ctr, self.regions)):
                continue
            m = -float(np.linalg.norm(ctr - xi_T)) if u is not None else sd(_poly(np.vstack([feet[stance], loc + ctr])), xi_T)   # goal: foot centre AT the law's point
            if "mustep" in self.flags and mu_lim is not None:
                # friction-feasible capture (2026-11-17): after landing, the LIP needs a horizontal force m w^2 |c_T - p|; the
                # friction cone allows mu_eff m g, so the foot must land within mu_eff g / w^2 = mu_eff z of the landing COM.
                # A candidate's margin is capped by how far inside that radius it lands: a step that would slip is not chosen
                # over a shorter feasible one (which leaves more steps to the stepper). mu_eff = the WBC's own mu (1 - margin).
                m = min(m, mu_lim - float(np.linalg.norm(ctr - c_land)))
            if m > best[0]:
                best = (m, ctr, T)
        return best

    def _learned_pick(self, d, t, stance, m_hold, cands):
        """cands: {swing_body: (m, tgt, T)}. Returns (swing, tgt, T) or None for hold, by the learned selector."""
        import mujoco
        from ubal.learned_select import choose
        from wbc.run import _up
        feet = {f["body"]: f["side"] for f in self.facts["feet"]}
        by_side = {feet[b]: (mm, tg, T) for b, (mm, tg, T) in cands.items() if tg is not None}
        ml = by_side.get("left", (-1.0,))[0]; mr = by_side.get("right", (-1.0,))[0]
        com, comv, _ = self.ctl.com_state(d)
        v = float(np.linalg.norm(comv[:2]))
        mujoco.mj_subtreeVel(self.m, d)
        L = float(np.linalg.norm(d.subtree_angmom[0]))
        up = float(_up(d, self.facts["torso"])); pz = float(d.xpos[self.pelvis][2])
        action, side, T, p = choose(float(m_hold), float(ml), float(mr), v, L, up, pz)
        self.events.append(dict(t=round(float(t), 4), ev="learned", action=action, side=side, T=T, p=round(p, 3), ml=round(ml, 4), mr=round(mr, 4), m_hold=round(float(m_hold), 4)))
        if action == "hold" or side not in by_side:
            return None
        mm, tg, _ = by_side[side]
        return next(b for b, sd_ in feet.items() if sd_ == side), tg, float(T)

    # ---- L4 quasi-static gait ('qs'): the executor's measured walking envelope (positive control 2026-11-09,
    # results/unified/cycle3/gaitpc*.log): 10 cm steps, 0.35 s swing, COM held over the stance foot during the swing,
    # weight transfer to the LIP step-start point by the rate-w mirror-CoP law. 0.25/0.5 s and 15 cm steps tip.
    QS_L, QS_T = 0.10, 0.35

    def _transfer_ref(self, com, v, w, hull_pts, target):
        """Drive the capture point to target at rate w: CoP at the mirror point 2 xi - target clipped to the support
        hull, realized through the executor's COM PD (ref = com + (w^2 (com - p) + kd v)/kp)."""
        xi = com[:2] + v[:2] / w
        p = np.asarray(G.closest(G.hull(np.asarray(hull_pts)), 2 * xi - np.asarray(target)), float)
        kp, kd = float(self.ctl.k["kp_com"]), float(self.ctl.k["kd_com"])
        return com[:2] + (w * w * (com[:2] - p) + kd * v[:2]) / kp

    def _qs_update(self, d, t):
        if self.ctl.com_ref is None:
            return                                                   # executor initialises com_ref on its first tick
        g = self.goal; com, comv, w = self._state(d, t); xi = com[:2] + comv[:2] / w
        feet = self._feet(d); fl = list(self.ctl.feet)
        to = np.asarray(g["xy"], float) - com[:2]; dist = float(np.linalg.norm(to))
        st = getattr(self, "_qs", None)
        if st is None:
            st = self._qs = dict(phase="transfer", stance=fl[0], t0=t, arrived=False)
        if self.step is not None:                                   # swing: COM over the stance centre
            LawStepperUpdate(self, d, t)
            self.ctl.com_ref[:2] = np.asarray(feet[st["stance"]].mean(0), float)[:2]     # COM over the stance centre (the passing scripted variant)
            if self.step is None:                                   # landed: the landed foot is the next stance
                st["stance"] = [b for b in fl if b != st["stance"]][0]; st["phase"] = "transfer"; st["t0"] = t
            return
        if dist <= g.get("radius", 0.15) or st["arrived"]:
            st["arrived"] = True
            self.ctl.com_ref[:2] = np.mean([feet[b].mean(0) for b in fl], 0)[:2]
            return
        u = to / dist; n = np.array([-u[1], u[0]]); c = np.asarray(feet[st["stance"]].mean(0), float)[:2]
        other = [b for b in fl if b != st["stance"]][0]
        s_st = np.sign(float(np.dot(self.home[st["stance"]] - self.home[other], np.array([0.0, 1.0])))) or 1.0
        W = abs(float(np.dot(self.home[st["stance"]] - self.home[other], np.array([0.0, 1.0]))))
        delta = W / (np.exp(w * self.QS_T) + 1.0)
        hull = np.vstack([feet[b] for b in fl])
        # Transfer: the executor is a kinematic velocity source (probe 2026-11-09: constant ref offset -> constant COM
        # velocity (kp/kd)(ref - com), CoP under the COM), so the plain reference at the LIP step-start point moves the
        # COM there with time constant kd/kp = 0.2 s; the mirror-CoP law stalls 3.6 cm short on it. Readiness: BOTH the
        # capture point and the COM within delta of the stance centre (a moving COM is excluded without a constant),
        # and the COM on the stance side. No timeout fallback.
        # The COM settles 1-2 cm short of any reference, so aim at the stance centre and declare readiness when BOTH the
        # COM and the capture point lie inside the stance foot region (weight over the foot, at rest; no constant).
        self.ctl.com_ref[:2] = c      # plain reference: the law approach stalls ~6 cm short and never becomes ready
        reg = stance_region(feet[st["stance"]], self.boxes.get(st["stance"]))
        mid = np.mean([feet[b].mean(0) for b in fl], 0)[:2]
        lat = lambda x: float(sd(reg, x))
        ready = lat(xi) >= 0 and lat(com[:2]) >= 0
        if ready and t - st["t0"] > 0.1:
            L = min(self.QS_L, dist)
            target = c + L * u + (-s_st) * W * n
            self._start_step(d, t, other, target, self.QS_T, 0.05); st["phase"] = "swing"
            self.events.append(dict(t=round(t, 4), ev="trigger", by="qs", T=self.QS_T, ready=bool(ready), stance=int(st["stance"]), lat_xi=round(lat(xi), 3), lat_com2=round(lat(com[:2]), 3), lat_com=round(s_st * float(np.dot(com[:2] - mid, n)), 3), wait=round(t - st["t0"], 2)))

    def update(self, d, t):
        if getattr(self, "goal", None) is not None and "qs" in self.flags:
            return self._qs_update(d, t)
        if getattr(self, "goal", None) is not None:
            # L4: the executor's DCM law otherwise regulates the capture point toward the START com_ref and brakes
            # (measured 2026-11-09: xi-CoP ~0 vs the law's +b). Hold the CMP at the closest support point to xi - b u:
            # lateral regulated, forward divergence exactly b; at the goal (b = 0) hand back to the balance law.
            com, comv, w = self._state(d, t); xi = com[:2] + comv[:2] / w
            u, b, v = self._law(com, w)
            if self.step is not None:
                self._swinging = self.step["body"]
            elif getattr(self, "_swinging", None) is not None:
                self._landed = self._swinging; self._swinging = None
            if u is None:
                if self.ctl.cmp_ref is not None and self.ctl.com_ref is not None:
                    self.ctl.com_ref[:2] = com[:2]
                self.ctl.cmp_ref = None
            else:
                feet = self._feet(d)
                st_b, ready, xi_star = self._ready(feet, com[:2], xi, u, b, only=getattr(self, "_landed", None))
                if self.step is None and not ready:
                    # weight transfer: the executor's own DCM tracking law drives xi to xi* (its capture-point reference
                    # is com_ref); a unit-gain mirror CMP command stalled at half the transfer against the posture task
                    tgt = xi_star
                else:
                    # step (or ready): CoP at the stance foot centre c, the LIP the plan assumed. The executor's CMP
                    # reference branch launches the body (A/B 2026-11-09: 109/434 ticks airborne, 4 kN peaks, vs 1 and 0
                    # for the recovery steps); its DCM branch is off, so the horizontal COM is a PD on com_ref:
                    # a = kp (ref - com) - kd v. LIP a = w^2 (com - p) with p = c  <=>  ref = com + (w^2 (com - c) + kd v)/kp.
                    # No new constant: kp, kd are the executor's own gains.
                    st = [st_b] if self.step is None else [bb for bb in self.ctl.feet if bb != self.step["body"]]
                    c = np.asarray(feet[st[0]].mean(0), float)[:2]
                    kp, kd = float(self.ctl.k["kp_com"]), float(self.ctl.k["kd_com"])
                    tgt = com[:2] + (w * w * (com[:2] - c) + kd * comv[:2]) / kp
                if self.ctl.com_ref is not None:
                    self.ctl.com_ref[:2] = tgt
                self.ctl.cmp_ref = None
        if "learned" in self.flags and "gate" not in self.flags:
            # v5.1's rule (step only once the hold margin is < 0), with the action chosen by the learned selector
            if t >= self._t_log:
                self._t_log = t + DECIDE
                self._log_pred(d, t)
            if not self._ga_done and self.ctl.com_ref is not None:
                self._galign(d); self._ga_done = True
            if self.step is not None:
                if t >= self._t_adj:
                    self._t_adj = t + DECIDE
                    self._reaim(d, t)
                return super(MP.UStepper, self).update(d, t)
            if len(self.ctl.stance) < 2 or t < self.t_next:
                return
            self.t_next = t + DECIDE
            stance = list(self.ctl.stance)
            m_hold, _ = self.margin_of(d, t, stance)
            self.margins.append((round(t, 3), round(float(m_hold), 4)))
            self.best_margin = float(m_hold)
            if m_hold >= 0 or self.n_steps >= self.max_steps:
                self.kinds["hold"] = self.kinds.get("hold", 0) + 1
                return
            cands = {sw: self.margin_of(d, t, stance, swing=sw) for sw in stance}
            for sw, (mm, tg, T) in cands.items():
                if tg is not None:
                    self.best_margin = max(self.best_margin, float(mm))
            pick = self._learned_pick(d, t, stance, m_hold, cands)
            if pick is None:
                self.kinds["hold_best"] = self.kinds.get("hold_best", 0) + 1
                return
            swing, tgt, T = pick
            self.kinds["step"] = self.kinds.get("step", 0) + 1
            self.events.append(dict(t=round(t, 4), ev="trigger", by="learned", m_hold=round(float(m_hold), 4), T=round(T, 3)))
            self.cur_margin = cands[swing][0]
            self.cur_target = np.asarray(tgt)[:2].copy()
            self._start_step(d, t, swing, tgt, T, 0.05)
            return
        if "pos2" in self.flags and "gate" not in self.flags:
            # v5.1's rule, except that a step whose own margin is negative is never preferred over holding
            if t >= self._t_log:
                self._t_log = t + DECIDE
                self._log_pred(d, t)
            if not self._ga_done and self.ctl.com_ref is not None:
                self._galign(d); self._ga_done = True
            if self.step is not None:
                if t >= self._t_adj:
                    self._t_adj = t + DECIDE
                    self._reaim(d, t)
                return super(MP.UStepper, self).update(d, t)
            if len(self.ctl.stance) < 2 or t < self.t_next:
                return
            self.t_next = t + DECIDE
            stance = list(self.ctl.stance)
            m_hold, _ = self.margin_of(d, t, stance)
            self.margins.append((round(t, 3), round(float(m_hold), 4)))
            self.best_margin = float(m_hold)
            if m_hold >= 0 or self.n_steps >= self.max_steps:
                self.kinds["hold"] = self.kinds.get("hold", 0) + 1
                return
            best = None
            for sw in stance:
                mm, tg, T = self.margin_of(d, t, stance, swing=sw)
                if tg is not None and (best is None or mm > best[0]):
                    best = (mm, sw, tg, T)
            if best is not None:
                self.best_margin = max(self.best_margin, float(best[0]))
            if best is None or best[0] <= m_hold or best[0] < 0.0:
                self.kinds["hold_best"] = self.kinds.get("hold_best", 0) + 1
                return
            mm, sw, tg, T = best
            self.kinds["step"] = self.kinds.get("step", 0) + 1
            self.events.append(dict(t=round(t, 4), ev="trigger", by="pos2", m_hold=round(float(m_hold), 4), m_step=round(float(mm), 4), T=round(float(T), 3)))
            self.cur_margin = mm
            self.cur_target = np.asarray(tg)[:2].copy()
            self._start_step(d, t, sw, tg, T, 0.05)
            return
        if "gate" not in self.flags:
            return super().update(d, t)
        # same as MarginPolicy.update, with the hold-if-m_hold>=0 gate replaced by a margin comparison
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
            return super(MP.UStepper, self).update(d, t)
        if len(self.ctl.stance) < 2 or t < self.t_next:
            return
        self.t_next = t + DECIDE
        stance = list(self.ctl.stance)
        m_hold, _ = self.margin_of(d, t, stance)
        self.margins.append((round(t, 3), round(float(m_hold), 4)))
        self.best_margin = float(m_hold)
        if self.n_steps >= self.max_steps:
            if m_hold >= 0:
                self.kinds["hold"] = self.kinds.get("hold", 0) + 1
            return
        best = None
        for swing in stance:
            m, tgt, T = self.margin_of(d, t, stance, swing=swing)
            if tgt is not None and (best is None or m > best[0]):
                best = (m, swing, tgt, T)
        if best is not None:
            self.best_margin = max(self.best_margin, float(best[0]))
        # pos: a step that does not itself capture (margin < 0) is never preferred over holding — in a stagger stance
        # the LIP projection of a single-support swing predicts a wild excursion and the "best" step is a fall
        if best is None or best[0] <= m_hold + HYST or ("pos" in self.flags and best[0] < 0.0):
            self.kinds["hold" if m_hold >= 0 else "hold_best"] = self.kinds.get("hold" if m_hold >= 0 else "hold_best", 0) + 1
            self._borrow_off()
            return
        self._borrow_off()
        m, swing, tgt, T = best
        self.kinds["step"] = self.kinds.get("step", 0) + 1
        self.events.append(dict(t=round(t, 4), ev="trigger", by="margin_v6", m_hold=round(float(m_hold), 4),
                                m_step=round(float(m), 4), T=round(float(T), 3), target=[round(float(x), 3) for x in tgt[:2]],
                                dbg=getattr(self, "_dbg", None)))
        self.cur_margin = m
        self.cur_target = np.asarray(tgt)[:2].copy()
        self._start_step(d, t, swing, tgt, T, 0.05)
