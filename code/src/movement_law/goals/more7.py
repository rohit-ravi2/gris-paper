"""Effect goals, seventh set (step 5, widened forms). New path."""
import numpy as np
from .base import Goal, contacts_between
from .more6 import _r, _geoms_of


class CapRemoved(Goal):
    """separate:unscrew: the cap has turned past the thread's run-out (theta_end, more than the body's roll-joint range) and ends
    >= lift above its seated height (only possible once the thread has run out: while engaged the slide is pitch-locked to the
    hinge, a few mm per turn), held there touching only the robot for the last hold_s. A do-nothing never turns it; a single
    uninterrupted turn stops at the roll joint's limit short of theta_end, the thread never runs out, and the cap cannot rise."""
    effect = "separate:unscrew"

    def reset(self): self.ob = None; self.since = None; self.th_max = 0.0; self.last = 0.0; self.regrips = 0; self.held = False; self.t_rob = -1.0

    def monitor(self, m, d):
        c = self.ctx; mj = __import__("mujoco"); n = self.params["obj"]
        if self.ob is None:
            self.ob, self.og = _geoms_of(m, n)
            self.qs = int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{n}_slide")]); self.qh = int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{n}_hinge")])
        s = float(d.qpos[self.qs]); th = float(d.qpos[self.qh]); self.th_max = max(self.th_max, th); self.last = s
        _, n_rob = contacts_between(m, d, c.robot_geoms, self.og); _, n_all = contacts_between(m, d, set(range(m.ngeom)) - c.robot_geoms - self.og, self.og)
        if n_rob and not self.held: self.regrips += 1
        self.held = bool(n_rob)
        if n_rob: self.t_rob = float(d.time)
        # in the hand: touched by the robot within the last gap_s (a 1 ms contact flicker in a light pinch is not a drop; a dropped
        # cap 3 cm up with the thread run out leaves the lift band in ~80 ms) and touching nothing else
        if s >= self.params["lift"] and float(d.time) - self.t_rob <= self.params.get("gap_s", 0.05) and not n_all:
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        why = []; h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.since) if self.since is not None else 0.0
        if self.th_max < self.params["theta_end"]: why.append(f"cap turned {self.th_max:.3f} rad, short of the thread run-out {self.params['theta_end']:.3f}")
        if cur < h: why.append(f"cap held {cur:.2f} s >= {self.params['lift']} m off its seat, in the hand only (need {h}; rise {self.last:.4f})")
        return not why, dict(turned_rad=_r(self.th_max, 3), rise_m=_r(self.last), held_s=_r(cur, 3), grips=self.regrips), why


class ArticulationControlled(Goal):
    """Guard for articulated-object goals (drawer, door): the hand, not the arm or body, moves the part, and the part does not first
    run the wrong way. Fails if a robot geom outside the hands (wrist, forearm, torso, hips) presses on the object's geoms above
    f_tol, or if the joint travels against `sense` by more than back_tol from its start. Added 2026-11-30 after a trace showed
    drawer close "passing" with the drawer pushed 12 cm further OPEN by wrist/torso/hip contacts and shutting only on release."""
    effect = "guard:articulation"
    HANDS = ("right_hand", "left_hand")

    def _hand_geoms(self, m):
        """The hands = each hand effector's body and its subtree, from the body spec (on the G1 Dex3 the palm IS the wrist-yaw link;
        a name match counted palm contact as a non-hand press: corrected 2026-11-30 after a g1-night report)."""
        from movement_law.spec.derive import subtree, body_id
        out = set()
        for h in self.params.get("hands", self.HANDS):
            try: eb = body_id(m, self.ctx.body.effector(h)["body"])
            except KeyError: continue
            out |= {g for g in self.ctx.robot_geoms if int(m.geom_bodyid[g]) in subtree(m, eb)}
        if not out: raise RuntimeError("ArticulationControlled: no hand effector found on this body")
        return out

    def reset(self): self.q0 = None; self.back = 0.0; self.f_max = 0.0; self.who = {}

    def monitor(self, m, d):
        mj = __import__("mujoco")
        if self.q0 is None:
            j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, self.params["joint"]); self.qa = int(m.jnt_qposadr[j])
            self.q0 = float(d.qpos[self.qa]); _, self.og = _geoms_of(m, self.params["obj"])
            self.body_geoms = set(self.ctx.robot_geoms) - self._hand_geoms(m)
        q = float(d.qpos[self.qa]); self.back = max(self.back, (self.q0 - q) * self.params.get("sense", 1))
        if d.ncon:
            f = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
                r = g1 if (g1 in self.body_geoms and g2 in self.og) else g2 if (g2 in self.body_geoms and g1 in self.og) else None
                if r is None: continue
                mj.mj_contactForce(m, d, i, f)
                if abs(f[0]) > self.params.get("f_tol", 5.0):
                    fn = abs(float(f[0])); self.f_max = max(self.f_max, fn); k = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[r])); self.who[k] = max(self.who.get(k, 0.0), fn)

    def evaluate(self, m, d, trace):
        why = []
        if self.back > self.params.get("back_tol", 0.02): why.append(f"part first moved {self.back:.3f} the wrong way")
        if self.who: why.append("non-hand robot links pressed the part (" + ", ".join(f"{k} {v:.0f} N" for k, v in sorted(self.who.items(), key=lambda x: -x[1])[:4]) + ")")
        return not why, dict(wrong_way=_r(self.back), body_push_n=_r(self.f_max, 1), body_push_links=len(self.who), body_push_by_link={k: _r(v, 1) for k, v in self.who.items()}), why
