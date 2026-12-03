"""U6: the WBC executes the recoverability program's own plan (docs/UNIVERSAL_BALANCE.md §3).

Every 10 ms while both feet are down, on the SENSED state (delay-buffered COM, as the controller sees it):
  ξ_eff = c + ċ/ω + g_xy/ω²  (tilted gravity), propagated over the sensing delay with the CoP at the support's
  nearest point. If ξ_eff is inside the current support polygon and the CoP's demanded acceleration is within
  μ|g_z|: 0-step, no action (the WBC's COM task is the ankle strategy).
  Otherwise 1-step: for each foot as swing, stance CoP at the stance-foot point nearest ξ, swing time from the
  body's leg torque–speed limits, footholds = the leg-kinematic reach set (ubal.reach) placed relative to the
  current pelvis pose, no crossing; execute the foothold with the largest capture margin.
  If no 1-step capture exists, 2-step plans (ubal.plan, U3); the first step is executed and the plan is redone at
  touchdown (receding horizon). If nothing is feasible: the J2 width-keeping DCM step, labelled `fallback`.
Every trigger logs `by` = R0 / R1 / fallback.
"""
import numpy as np
import mujoco

from balance_law import geom as G
from balance_law.law import _step_time
from wbc.step import LawStepper
from ubal.reach import reach_set
from ubal.plan import plan, plan_n, brake_ok, stance_region, ankle_boxes, regions_from, on_one_region

_REACH = {}


def _poly(pts):
    h = G.hull(pts)
    if h is None:
        c = pts.mean(axis=0)
        h = G.hull(np.vstack([pts, pts + 0.005, pts - 0.005, c + [0.005, -0.005], c + [-0.005, 0.005]]))
    return h


def _yaw(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


class UStepper(LawStepper):
    def _start_step(self, d, t, body, target_xy, T, lift):
        """Never step where there is no ground: a foothold must lie on one support surface (any trigger, including
        the fallback)."""
        if self.ground_only:
            pts = np.array([(d.xpos[b] + d.xmat[b].reshape(3, 3) @ q)[:2] for (b, q) in self.ctl.points if b == body])
            placed = pts - pts.mean(axis=0) + np.asarray(target_xy)[:2]
            if not on_one_region(placed, regions_from(self.facts)):
                self.events.append(dict(t=round(float(t), 4), ev="no_ground", target=[round(float(x), 4) for x in target_xy[:2]]))
                self.t_next = t + self.every
                return
        super()._start_step(d, t, body, target_xy, T, lift)

    def _land(self, d, t, why):
        self.ctl.cmp_ref = None
        if getattr(self, "_pending", None) is not None:
            com, comv, _ = self.ctl.com_state(d)
            w = self._pending["w"]
            xi = com[:2] + comv[:2] / w + self.gxy / w**2
            self.events.append(dict(t=round(float(t), 4), ev="plan_check", xi_pred=[round(float(x), 4) for x in self._pending["xi_T"]],
                                    xi_act=[round(float(x), 4) for x in xi], T_plan=round(self._pending["T"], 3),
                                    T_act=round(float(t) - self._pending["t0"], 3),
                                    foot_plan=[round(float(x), 4) for x in self._pending["target"]],
                                    cop_plan=[round(float(x), 4) for x in self._pending["cop"]],
                                    cop_mean=None if not [c for c in self._pending.get("cops", []) if c] else
                                    [round(float(x), 4) for x in np.mean([c for c in self._pending["cops"] if c], axis=0)],
                                    fz_mean=round(float(np.mean(self._pending.get("fz", [0]))), 1),
                                    stance_tilt_max_deg=round(self._pending.get("tilt_max", 0.0), 1),
                                    stance_slip_m=round(self._pending.get("slip", 0.0), 4)))
            self._pending = None
        super()._land(d, t, why)
        self._galign(d)

    def _galign(self, d):
        """Gravity-aligned equilibrium: add −g_xy/ω² (lean into a slope) to the current COM reference.
        Zero on flat ground, so flat-ground references are unchanged."""
        if not self.galign or self.ctl.com_ref is None or np.linalg.norm(self.gxy) < 1e-9:
            return
        c = self._support_center(d)
        h = max(float(self.ctl.com_ref[2]) - float(c[2]), 0.2)
        w2 = self.gz / h
        self.ctl.com_ref = np.array([self.ctl.com_ref[0] - self.gxy[0] / w2, self.ctl.com_ref[1] - self.gxy[1] / w2,
                                     self.ctl.com_ref[2]])

    def __init__(self, ctl, S, facts, situation, two_step=True, track_plan=False, core=None, **kw):
        super().__init__(ctl, S, facts, situation, **kw)
        import os
        self.core = core or os.environ.get("UBAL_CORE", "v4")
        self.w_post0 = ctl.w["post"]
        self.lean_until = -1.0
        self.lean = None
        if os.environ.get("UBAL_LEAN", "0") == "1":
            from balance_law.law import predict as _lp
            sh = _lp(facts, situation or {}, [0, 0.1, [1, 0, 0]])["shift"]
            lx, ly = abs(sh[0]) + abs(sh[2]), abs(sh[1]) + abs(sh[3])
            self.lean = (lx, ly) if lx + ly > 1e-4 else None
        self.two_step = two_step
        self.track_plan = track_plan
        m = S["m"]
        d = mujoco.MjData(m)
        d.qpos[:] = S["q_settled"]
        mujoco.mj_forward(m, d)
        self.pelvis = 1
        self.pel0 = d.xpos[1][:2].copy()
        self.yaw0 = _yaw(d.xmat[1].reshape(3, 3))
        self.reach = {}
        self.home = {}
        # cache key carries the settled posture and the scene (ngeom): the reach set depends on the situation's settle
        # (slope, stair), and a key on (robot, dt) alone let pool workers reuse the first row's set (found 2026-11-09)
        key = (S.get("robot"), round(float(m.opt.timestep), 6), int(m.ngeom),
               tuple(np.round(np.asarray(S["q_settled"], float), 4)))
        for b in ctl.feet:
            ck = (key, b)
            if ck not in _REACH:
                _REACH[ck] = reach_set(S, b, S["q_settled"])
            self.reach[b] = _REACH[ck]
            self.home[b] = _rot(-self.yaw0) @ (self._foot_center(d, b)[:2] - self.pel0)  # pelvis frame
        g = np.asarray(m.opt.gravity, float)
        self.gz = abs(g[2])
        self.gxy = g[:2]
        self.mu = ctl.mu
        self.galign = os.environ.get("UBAL_GALIGN", "1") == "1"
        self.adjust = os.environ.get("UBAL_ADJUST", "1") == "1"
        self.adjust_best_effort = os.environ.get("UBAL_ADJUST_BE", "1") == "1"
        self.keep_capturing = os.environ.get("UBAL_KEEP", "0") == "1"
        self.ground_only = os.environ.get("UBAL_GROUND", "1") == "1"   # tested 2026-11-02: 7/10 vs v4's 8/10, off
        self._ga_done = False
        self._t_adj = 0.0

    def _stance_cop(self, d, foot):
        m = self.m
        tot, mom = 0.0, np.zeros(2)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if foot not in (b1, b2) or 0 not in (b1, b2):
                continue
            fv = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, fv)
            tot += abs(fv[0])
            mom += abs(fv[0]) * np.asarray(c.pos[:2])
        return (mom / tot if tot > 1e-6 else None), tot

    def _adjust_swing(self, d, t):
        """Re-solve the foothold during the swing with the remaining time (step adjustment)."""
        st = self.step
        T_rem = st["t0"] + st["T"] - t
        if T_rem < 0.06 or len(self.ctl.stance) != 1:
            return
        stance = next(iter(self.ctl.stance))
        swing = st["body"]
        com, comv, _ = self.ctl.com_state(d)
        h = max(float(com[2]) - self._foot_center(d, stance)[2], 0.2)
        w = np.sqrt(self.gz / h)
        xi = com[:2] + comv[:2] / w + self.gxy / w**2
        stp = np.array([(d.xpos[b] + d.xmat[b].reshape(3, 3) @ q)[:2] for (b, q) in self.ctl.points if b == stance])
        swp = np.array([(d.xpos[b] + d.xmat[b].reshape(3, 3) @ q)[:2] for (b, q) in self.ctl.points if b == swing])
        pb = stance_region(stp, ankle_boxes(self.facts).get(stance))
        p = G.closest(pb, xi)
        xi_T = p + (xi - p) * np.exp(w * T_rem)
        Rp = _rot(_yaw(d.xmat[self.pelvis].reshape(3, 3)))
        anchor = d.xpos[self.pelvis][:2] + Rp @ self.home[swing]
        lat = Rp @ np.array([0.0, 1.0])
        loc = swp - swp.mean(axis=0)
        cb = stp.mean(axis=0)
        side = np.sign(np.dot(self.home[swing] - self.home[stance], np.array([0.0, 1.0]))) or 1.0
        regions = regions_from(self.facts)
        # keep a plan that still captures: re-target only when the current target no longer covers ξ_T
        cur = np.asarray(self.ctl.swing["ref"](st["t0"] + st["T"])[0][:2]) - (d.xpos[swing][:2] - swp.mean(axis=0))
        if self.keep_capturing and G.inside(_poly(np.vstack([stp, (swp - swp.mean(axis=0)) + cur])), xi_T):
            return
        best = None
        for o in self.reach[swing] @ Rp.T:
            ctr = anchor + o
            if side * np.dot(ctr - cb, lat) < 0.06 or not on_one_region(loc + ctr, regions):
                continue
            hull = _poly(np.vstack([stp, loc + ctr]))
            if G.inside(hull, xi_T):
                mg = G.inradius(hull, xi_T)
                if best is None or mg > best[0]:
                    best = (mg, ctr)
        if best is None and not self.adjust_best_effort:
            return   # capture-only adjustment: keep the liftoff target when nothing captures
        if best is None:
            # no capturing foothold: aim at the reachable foothold nearest ξ_T (best effort, logged)
            cands = [anchor + o for o in self.reach[swing] @ Rp.T
                     if side * np.dot(anchor + o - cb, lat) >= 0.06 and on_one_region(loc + anchor + o, regions)]
            if not cands:
                return
            best = (None, min(cands, key=lambda c: np.linalg.norm(c - xi_T)))
        ctr_now = swp.mean(axis=0)
        off = d.xpos[swing][:2] - ctr_now
        new_xy = best[1] + off
        old_ref = self.ctl.swing["ref"]
        p_old_T = np.asarray(old_ref(st["t0"] + st["T"])[0][:2])
        if np.linalg.norm(new_xy - p_old_T) < 0.01:
            return
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, swing, vel, 0)
        p0, v0, t0, T = d.xpos[swing][:2].copy(), vel[3:5].copy(), float(t), float(T_rem)
        # quintic in xy: p(0)=p0, v(0)=v0, a(0)=0, p(T)=new, v(T)=a(T)=0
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
        self.events.append(dict(t=round(float(t), 4), ev="adjust", target=[round(float(x), 4) for x in best[1]],
                                captured=best[0] is not None, T_rem=round(T_rem, 3)))

    def update(self, d, t):
        if not self._ga_done and self.ctl.com_ref is not None:
            self._galign(d)
            self._ga_done = True
        if self.step is not None and self.adjust and t >= self._t_adj:
            self._t_adj = t + self.every
            self._adjust_swing(d, t)
        if self.step is not None and getattr(self, "_pending", None) is not None:
            stance = [b for b in self.ctl.stance][0] if len(self.ctl.stance) == 1 else None
            if stance is not None:
                cop, fz = self._stance_cop(d, stance)
                R = d.xmat[stance].reshape(3, 3)
                pend = self._pending
                pend.setdefault("cops", []).append(None if cop is None else cop.tolist())
                pend.setdefault("fz", []).append(fz)
                pend["tilt_max"] = max(pend.get("tilt_max", 0.0), float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
                pend["slip"] = float(np.linalg.norm(d.xpos[stance][:2] - pend.setdefault("st0", d.xpos[stance][:2].copy())))
        if self.step is not None or len(self.ctl.stance) < 2 or t < self.t_next:
            return super().update(d, t) if self.step is not None else None
        self.t_next = t + self.every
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
        h = max(float(com[2]) - self._support_center(d)[2], 0.2)
        w = np.sqrt(self.gz / h)
        shift = self.gxy / w**2
        xi = com[:2] + comv[:2] / w + shift
        c_eff = com[:2] + shift
        feet = {b: np.array([(d.xpos[bb] + d.xmat[bb].reshape(3, 3) @ p)[:2] for (bb, p) in self.ctl.points if bb == b])
                for b in self.ctl.stance}
        support = _poly(np.vstack(list(feet.values())))
        c, vv = com[:2].copy(), comv[:2].copy()
        if self.core == "v4":
            if self.delay > 0:   # propagate the full COM state over the delay (LIPM + gravity tilt)
                for _ in range(int(round(self.delay / 1e-3))):
                    pp = G.closest(support, c + vv / w)
                    vv = vv + (w**2 * (c - pp) + self.gxy) * 1e-3
                    c = c + vv * 1e-3
            xi = c + vv / w + shift
            c_eff = c + shift
        elif self.delay > 0:
            p = G.closest(support, xi)
            xi = p + (xi - p) * np.exp(w * self.delay)

        def fric(p):
            return w**2 * float(np.linalg.norm(c_eff - p)) <= self.mu * self.gz

        zero = brake_ok(support, c, vv, w, self.gz, self.mu, self.gxy) if self.core == "v4" else \
            (G.inside(support, xi) and fric(xi))
        if zero:
            self.kinds["R0"] = self.kinds.get("R0", 0) + 1
            return
        if self.core == "v4" and self.lean is not None and t >= self.lean_until:
            # lean (hip/arm angular momentum): braking holds on the support dilated by the body's own holdable
            # hip+arm gravity-line shift -> let the QP rotate the trunk (CMP leaves the CoP) instead of stepping
            if brake_ok(G.dilate(support, *self.lean), c, vv, w, self.gz, self.mu, self.gxy):
                self.kinds["lean"] = self.kinds.get("lean", 0) + 1
                self.events.append(dict(t=round(t, 4), ev="trigger", by="lean"))
                self.ctl.w["ori"] = 0.1 * self.w_ori0
                self.ctl.w["post"] = 0.2 * self.w_post0
                self.lean_until = t + 0.6
                return
        if t < self.lean_until:
            return
        if self.lean_until > 0:
            self.ctl.w["ori"], self.ctl.w["post"] = self.w_ori0, self.w_post0
        if self.n_steps >= self.max_steps:
            return
        Rp = _rot(_yaw(d.xmat[self.pelvis].reshape(3, 3)))
        pel = d.xpos[self.pelvis][:2]
        anchors = {b: pel + Rp @ self.home[b] for b in feet}
        reach = {b: self.reach[b] @ Rp.T for b in feet}
        lat = Rp @ np.array([0.0, 1.0])
        if self.core == "v4":
            best = plan_n(feet, xi, w, self.facts, anchors, reach, lat, fric=fric, n_max=4)
        else:
            best = plan(feet, xi, w, self.facts, anchors, reach, lat, fric=fric, two_step=self.two_step)
        if best is not None and best.get("n", 0) >= 1:
            tag = f"R{best['n']}"
            self.kinds[tag] = self.kinds.get(tag, 0) + 1
            self.events.append(dict(t=round(t, 4), ev="trigger", by=tag, xi=[round(float(x), 4) for x in xi],
                                    margin=round(best["margin"], 4)))
            self.last_swing = best["swing"]
            self._pending = dict(xi_T=best["xi_T"], w=w, T=best["T"], t0=t, target=best["target"], cop=best["cop"])
            self._start_step(d, t, best["swing"], best["target"], best["T"], 0.05)
            if self.track_plan:
                gz = self._foot_center(d, [b for b in feet if b != best["swing"]][0])[2]
                self.ctl.cmp_ref = np.array([best["cop"][0], best["cop"][1], gz])
            return
        self.kinds["fallback"] = self.kinds.get("fallback", 0) + 1
        from ubal.plan import STATS as _ST
        self.events.append(dict(t=round(t, 4), ev="trigger", by="fallback", xi=[round(float(x), 4) for x in xi],
                                plan_stats={k: (round(v, 4) if isinstance(v, float) else v) for k, v in _ST.items()},
                                stance_xy={str(b): [round(float(x), 3) for x in feet[b].mean(axis=0)] for b in feet},
                                com=[round(float(x), 3) for x in c], vel=[round(float(x), 3) for x in vv]))
        self._dcm_step(d, t, com, comv, xi, w)
