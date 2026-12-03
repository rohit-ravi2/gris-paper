"""J2: the balance law v1 selector drives the WBC (ankle / hip / step), with a capture-point step executor.

Every 10 ms the law evaluates the SENSED state (COM and velocity delayed by the situation's sensing delay) and
picks the cheapest feasible effect (balance_law.law.evaluate/select, unchanged):
  ankle            WBC as is: the COM task with unilateral feet is the ankle strategy
  hip, hip_arm     the pelvis-orientation weight drops for 0.5 s, so the QP may lean the trunk (angular momentum)
  step             the law's own target foothold, swing side and phase times; the WBC lifts that foot out of the
                   stance set and tracks a min-jerk swing to the target; touchdown re-enters the stance set
  grab             recorded; not executable on the J2 WBC (hand contact arrives with J4) -> ankle meanwhile
Executor feasibility (`cp_fallback=True`): whenever the sensed DCM leaves the actual stance polygon (shrunk by
dcm_margin), the executor takes a width-keeping capture step, whatever the law chose. Each step logs who triggered it.
"""
import numpy as np
import mujoco

from balance_law.law import evaluate, select
from wbc.model import foot_load
from balance_law import geom as G


def _minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5, (30 * s**2 - 60 * s**3 + 30 * s**4), (60 * s - 180 * s**2 + 120 * s**3)


class LawStepper:
    def __init__(self, ctl, S, facts, situation, every=0.01, cp_fallback=True, max_steps=4, dcm_margin=0.01,
                 max_reach=0.45):
        self.ctl, self.S, self.facts, self.sit = ctl, S, facts, dict(situation or {})
        self.m = S["m"]
        self.every = every
        self.cp_fallback = cp_fallback
        self.max_steps = max_steps
        self.dcm_margin, self.max_reach = float(dcm_margin), float(max_reach)
        self.w_nom = None
        self.last_swing = None
        self.delay = float(self.sit.get("delay_s") or 0.0)
        self.buf = []
        self.t_next = 0.0
        self.step = None
        self.n_steps = 0
        self.kinds = {}
        self.decision = None
        self.events = []
        self.w_ori0 = ctl.w["ori"]
        self.relax_until = -1.0
        self.side_body = {}
        for f in facts["feet"]:
            self.side_body[f["side"]] = int(f["body"])
        ctl.com_obs = self._sensed

    # sensing delay applies to the COM state the controller and the law see
    def _sensed(self, d, com, comv):
        t = self.ctl.t
        self.buf.append((t, com.copy(), comv.copy()))
        if self.delay <= 0:
            return com, comv
        target = t - self.delay
        old = self.buf[0]
        for item in self.buf:
            if item[0] <= target:
                old = item
            else:
                break
        while len(self.buf) > 2 and self.buf[1][0] <= target:
            self.buf.pop(0)
        return old[1], old[2]

    def _foot_center(self, d, body):
        pts = [d.xpos[b] + d.xmat[b].reshape(3, 3) @ p for (b, p) in self.ctl.points if b == body]
        return np.mean(pts, axis=0)

    def _support_center(self, d):
        pts = [d.xpos[b] + d.xmat[b].reshape(3, 3) @ p for (b, p) in self.ctl.points if b in self.ctl.stance]
        return np.mean(pts, axis=0)

    def _start_step(self, d, t, body, target_xy, T, lift):
        ctr = self._foot_center(d, body)
        off = d.xpos[body] - ctr  # body origin relative to its sole centre (world)
        p0 = d.xpos[body].copy()
        z_ground = ctr[2]
        z_goal = z_ground
        sr = self.facts.get("stair_rect")
        if sr is not None and sr[0] <= target_xy[0] <= sr[1] and sr[2] <= target_xy[1] <= sr[3]:
            z_goal = sr[4]
        pT = np.array([target_xy[0], target_xy[1], z_goal]) + off
        pT[2] -= 0.004  # aim slightly into the surface so touchdown is detected, not hovered
        h = max(float(lift), 0.04) + max(0.0, z_goal - z_ground)
        t0 = float(t)
        T = float(np.clip(T, 0.25, 0.7))

        def ref(tt):
            s = (tt - t0) / T
            a, ad, add = _minjerk(s)
            p = p0 + (pT - p0) * a
            v = (pT - p0) * ad / T
            acc = (pT - p0) * add / T**2
            sc = np.clip(s, 0, 1)
            p[2] += h * np.sin(np.pi * sc)
            v[2] += h * np.pi / T * np.cos(np.pi * sc) * (0 < s < 1)
            acc[2] += -h * (np.pi / T) ** 2 * np.sin(np.pi * sc) * (0 < s < 1)
            return p, v, acc

        self.ctl.stance.discard(body)
        self.ctl.swing = dict(body=body, ref=ref, quat=d.xquat[body].copy())
        self.step = dict(body=body, t0=t0, T=T, target=pT.tolist())
        self.n_steps += 1
        self.events.append(dict(t=round(t0, 4), ev="liftoff", body=body, target=[round(x, 4) for x in pT], T=round(T, 3)))

    def _land(self, d, t, why):
        b = self.step["body"]
        self.ctl.stance.add(b)
        self.ctl.swing = None
        c = self._support_center(d)
        self.ctl.com_ref = np.array([c[0], c[1], self.ctl.com_ref[2]])
        self.events.append(dict(t=round(float(t), 4), ev="touchdown", body=b, why=why,
                                foot=[round(x, 4) for x in d.xpos[b]]))
        self.step = None
        self.t_next = t + 0.05

    def update(self, d, t):
        """Call once per control tick, before ctl.tick(d, t)."""
        if self.step is not None:
            st = self.step
            s = (t - st["t0"]) / st["T"]
            if s > 0.5 and foot_load(self.m, d, st["body"]) > 0.05 * self.ctl.mass * 9.81:
                self._land(d, t, "contact")
            elif s >= 1.25:
                self._land(d, t, "timeout")
            return
        if t > self.relax_until:
            self.ctl.w["ori"] = self.w_ori0
        if t < self.t_next:
            return
        self.t_next = t + self.every
        com, comv, _ = self.ctl.com_state(d)
        if self.delay > 0 and self.buf:
            # read-only lookup in the controller's delay buffer (the controller's tick is the only writer)
            target = t - self.delay
            old = self.buf[0]
            for item in self.buf:
                if item[0] <= target:
                    old = item
                else:
                    break
            com, comv = old[1], old[2]
        results, stt, sets = evaluate(self.facts, com, comv, self.sit)
        choice = select(results)
        kind = None if choice is None else choice.kind
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        if kind not in (None, "ankle") and self.decision is None:
            self.decision = kind
        if kind in ("hip", "hip_arm", "arm"):
            self.ctl.w["ori"] = 0.3 * self.w_ori0
            self.relax_until = t + 0.5
        if self.n_steps >= self.max_steps:
            return
        if kind == "step":
            det = choice.facts
            body = self.side_body[det["swing"]]
            T = det["t_lift"] + det["t_swing"] + det["t_lower"]
            self.events.append(dict(t=round(t, 4), ev="trigger", by="law"))
            self._start_step(d, t, body, np.array([det["target_x"], det["target_y"]]), T, det["lift_m"])
            return
        # executor feasibility: the measured (sensed) DCM against the ACTUAL stance polygon, shrunk by margin.
        # The law's sets are known to be too generous (v1 called all 51 held-out trials recoverable); the
        # executor steps when its own support cannot hold the DCM, whatever the law chose.
        if not self.cp_fallback or len(self.ctl.stance) < 2:
            return
        omega = np.sqrt(9.81 / max(com[2], 0.2))
        xi = com[:2] + comv[:2] / omega
        poly = self._stance_poly(d)
        inside = G.inside(poly, xi)
        if inside and G.inradius(poly, xi) >= self.dcm_margin:
            return
        if inside:
            # within the margin band: step only if the DCM is moving outward
            c = poly["pts"].mean(axis=0)
            if np.dot(comv[:2], xi - c) <= 0:
                return
        self.events.append(dict(t=round(t, 4), ev="trigger", by="dcm", law=kind, xi=[round(float(x), 4) for x in xi]))
        self._dcm_step(d, t, com, comv, xi, omega)

    def _stance_poly(self, d):
        pts = [(d.xpos[b] + d.xmat[b].reshape(3, 3) @ p)[:2] for (b, p) in self.ctl.points if b in self.ctl.stance]
        return G.hull(np.array(pts))

    def _foot_poly(self, d, body):
        pts = [(d.xpos[b] + d.xmat[b].reshape(3, 3) @ p)[:2] for (b, p) in self.ctl.points if b == body]
        return G.hull(np.array(pts))

    def _dcm_step(self, d, t, com, comv, xi, omega, T=0.30):
        """Width-keeping capture step.

        Swing foot: the one on the side the DCM leaves toward, but never the foot that just landed (alternation).
        Stance CoP: the stance-foot point nearest the DCM. DCM at touchdown: ξ_T = p + (ξ − p)·e^{ωT}.
        Target: ξ_T plus dcm_margin further along the motion, with the lateral offset from the stance foot clamped
        to [0.6, 2.5] × the nominal stance width (no crossing) and the reach to max_reach."""
        feet = [b for b in self.ctl.feet if b in self.ctl.stance]
        ctr = {b: self._foot_center(d, b)[:2] for b in feet}
        if self.w_nom is None:
            self.w_nom = float(np.linalg.norm(ctr[feet[0]] - ctr[feet[1]]))
        mid = np.mean(list(ctr.values()), axis=0)
        lat = ctr[feet[0]] - ctr[feet[1]]
        lat = lat / max(np.linalg.norm(lat), 1e-9)
        dev = float(np.dot(xi - mid, lat))
        if abs(dev) > 1e-3:
            body = feet[0] if dev > 0 else feet[1]
        else:
            body = min(feet, key=lambda b: foot_load(self.m, d, b))
        if body == self.last_swing:
            body = [b for b in feet if b != body][0]
        stance = [b for b in feet if b != body][0]
        poly = self._foot_poly(d, stance)
        p_st = G.closest(poly, xi) if poly is not None and not G.inside(poly, xi) else xi.copy()
        xi_T = p_st + (xi - p_st) * np.exp(omega * T)
        motion = xi_T - ctr[stance]
        u = motion / max(np.linalg.norm(motion), 1e-9)
        tgt = xi_T + self.dcm_margin * u
        side = np.sign(np.dot(ctr[body] - ctr[stance], lat)) or 1.0
        rel = tgt - ctr[stance]
        a_lat = side * float(np.clip(side * np.dot(rel, lat), 0.6 * self.w_nom, 2.5 * self.w_nom))
        fwd = np.array([-lat[1], lat[0]])
        a_fwd = float(np.clip(np.dot(rel, fwd), -self.max_reach, self.max_reach))
        tgt = ctr[stance] + a_lat * lat + a_fwd * fwd
        self.last_swing = body
        self._start_step(d, t, body, tgt, T, 0.05)
