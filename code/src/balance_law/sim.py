"""Three controllers on one plant, and the pass rule.

The stepper and the servos are shared. What differs is the decision:
  pd   — ankle and hip proportional to pose error, no velocity, no step
  cp   — textbook capture point ξ = x + v/ω, step when it leaves the geometric sole
  law  — the derived set chooses ankle, hip, arm, step or grab
Sensing delay delays the COM state every method sees. Only the derived law inflates the
capture point by the delay, and that inflation lives in the set, not in a separate controller.
"""
import numpy as np
import mujoco

import branch_i as BI
import plant as P
import balance as B
from balance_law import geom as G
from balance_law.law import build_sets, capture_state, evaluate, select

CTRL_DT = 0.01
STIFF = 250.0  # fixed for every method; not part of the tuning budget


def _tilt(d, body):
    R = d.xmat[body].reshape(3, 3)
    z = R[:, 2]
    return np.array([np.arctan2(z[0], z[2]), -np.arctan2(z[1], z[2])])


def _up(d, body, gvec):
    z = d.xmat[body].reshape(3, 3)[:, 2]
    up = -np.asarray(gvec, float)
    up = up / max(np.linalg.norm(up), 1e-9)
    return float(np.dot(z, up))


def _gain(maps, joints, key, axis):
    s = 0.0
    n = 0
    for j in joints:
        if j in maps:
            s += float(maps[j][key][axis])
            n += 1
    if n == 0 or abs(s) < 1e-6:
        return None
    return 1.0 / s


class Trial:
    def __init__(self, S, facts, situation, method, k, margin=0.0):
        self.S = S
        self.m = S["m"]
        self.facts = facts
        self.situation = situation
        self.method = method
        self.k = float(k)
        self.margin = float(margin)
        self.q_stand = facts["q_stand"].copy()
        self.delay = float(situation.get("delay_s") or 0.0)
        fp = B.foot_points(S)
        maps = B.constrained_maps(self.m, self.q_stand, fp)
        ap = [f["ankle_pitch"] for f in facts["feet"] if f["ankle_pitch"] is not None]
        ar = [f["ankle_roll"] for f in facts["feet"] if f["ankle_roll"] is not None]
        hp = [f["hip_pitch"] for f in facts["feet"] if f["hip_pitch"] is not None]
        hr = [f["hip_roll"] for f in facts["feet"] if f["hip_roll"] is not None]
        self.g_ap = _gain(maps, ap, "com", 0)
        self.g_ar = _gain(maps, ar, "com", 1)
        self.g_hp = _gain(maps, hp, "trunk", 0)
        self.g_hr = _gain(maps, hr, "trunk", 1)
        self._wy = {}
        self._wx = {}
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.q_stand
        for j in hp + [a["shoulder_pitch"] for a in facts["arms"]]:
            self._wy[j] = self._rate(d, j, 1)
        for j in hr + [a["shoulder_roll"] for a in facts["arms"] if a["shoulder_roll"] is not None]:
            self._wx[j] = self._rate(d, j, 0)
        d.qpos[:] = self.q_stand
        d.qvel[:] = 0
        mujoco.mj_forward(self.m, d)
        self.tilt0 = _tilt(d, facts["torso"])
        self.com0 = np.array(d.subtree_com[0], float).copy()
        self.h0 = float(self.com0[2])
        self.p0 = self._p0(d)
        st0 = capture_state(facts, self.com0, np.zeros(3), 0.0)
        sets0 = build_sets(facts, st0, float(situation.get("friction") or 1.0))
        self.d_hip = sets0["d_hip"]
        self.d_arm = sets0["d_arm"]
        self.buf = []
        self.decision_kind = None
        self.t_push = 0.5
        self.step = None
        self.n_steps = 0
        self.grab = None
        self.kind_now = "ankle"
        self.hist = []
        self.landings = []

    def _rate(self, d, j, axis):
        if j is None or j not in self.facts["ratings"]:
            return 1.0
        d.qpos[:] = self.q_stand
        d.qvel[:] = 0
        d.qvel[self.facts["ratings"][j]["dof"]] = 1.0
        mujoco.mj_forward(self.m, d)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.facts["torso"], vel, 0)
        return float(vel[axis]) if abs(vel[axis]) > 1e-6 else 1.0

    def _p0(self, d):
        gvec = self.facts["gvec"]
        com = np.asarray(d.subtree_com[0], float)
        t = -com[2] / gvec[2]
        return com[:2] + gvec[:2] * t

    def _obs(self, d):
        com = np.array(d.subtree_com[0], float)
        v = np.asarray(P.com_velocity(self.m, d), float)
        tilt = _tilt(d, self.facts["torso"])
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.facts["torso"], vel, 0)
        return dict(com=com, v=v, tilt=tilt, w=float(np.linalg.norm(vel[:3])), t=None)

    def _delayed(self, obs, t):
        obs = dict(obs, t=t)
        self.buf.append(obs)
        if self.delay <= 0 or len(self.buf) == 1:
            return obs
        target = t - self.delay
        old = self.buf[0]
        for item in self.buf:
            if item["t"] <= target:
                old = item
            else:
                break
        # drop history that can no longer be the delayed sample
        while len(self.buf) > 2 and self.buf[1]["t"] <= target:
            self.buf.pop(0)
        return old

    def _add(self, q, joints, delta):
        for j in joints:
            if j is None or j not in self.facts["ratings"]:
                continue
            q[self.facts["ratings"][j]["qadr"]] += delta

    def _ankle(self, q, e, scale=1.0):
        if self.g_ap is not None:
            self._add(q, [f["ankle_pitch"] for f in self.facts["feet"]], -self.k * scale * self.g_ap * e[0])
        if self.g_ar is not None:
            self._add(q, [f["ankle_roll"] for f in self.facts["feet"]], -self.k * scale * self.g_ar * e[1])

    def _trunk(self, q, tilt, scale=1.0):
        e = tilt - self.tilt0
        if self.g_hp is not None:
            self._add(q, [f["hip_pitch"] for f in self.facts["feet"]], -self.k * scale * self.g_hp * e[0])
        if self.g_hr is not None:
            self._add(q, [f["hip_roll"] for f in self.facts["feet"]], -self.k * scale * self.g_hr * e[1])

    def _flywheel(self, q, joints, rate_sign, error, room, authority):
        if abs(error) < 1e-4 or not joints:
            return
        # rate_sign is the trunk rate produced by +1 rad/s of these joints.
        # A positive capture error needs a negative trunk rate about that axis (see law.py).
        direction = -np.sign(rate_sign) * np.sign(error)
        amp = self.k * room * float(np.clip(abs(error) / max(authority, 0.02), 0.0, 1.0))
        self._add(q, joints, direction * amp)

    def _foot_body_pos(self, d, foot):
        return np.asarray(d.xpos[foot["body"]], float).copy()

    def _ik(self, d, q, foot, target, dofs_j):
        dofs = [self.facts["ratings"][j]["dof"] for j in dofs_j if j in self.facts["ratings"]]
        jids = [j for j in dofs_j if j in self.facts["ratings"]]
        if not dofs:
            return
        point = self._foot_body_pos(d, foot)
        Jp = np.zeros((3, self.m.nv))
        Jr = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, Jp, Jr, point, foot["body"])
        J = Jp[:, dofs]
        err = np.asarray(target, float) - point
        A = J @ J.T + (0.02 ** 2) * np.eye(3)
        try:
            dq = J.T @ np.linalg.solve(A, err)
        except np.linalg.LinAlgError:
            return
        if not hasattr(self, "_qik"):
            self._qik = {}
        for j, delta in zip(jids, dq):
            w = self.facts["ratings"][j]["omega"]
            step = float(np.clip(delta, -w * CTRL_DT, w * CTRL_DT))
            qa = self.facts["ratings"][j]["qadr"]
            base = self._qik.get(j, float(self.q_stand[qa]))
            lo, hi = (self.m.jnt_range[j] if self.m.jnt_limited[j] else (-2.0, 2.0))
            self._qik[j] = float(np.clip(base + step, lo + 0.02, hi - 0.02))
            q[qa] = self._qik[j]

    def _swing_joints(self, foot):
        return [foot["hip_pitch"], foot["hip_roll"], foot["hip_yaw"], foot["knee"], foot["ankle_pitch"], foot["ankle_roll"]]

    def _preview_placement(self, d, foot, target):
        """Ankle pitch that puts this foot on the computed placement.

        Solved on a copy of the settled pose before the swing starts. The live step
        still tracks the foot position. The number is only compared with the ankle
        at the end of the swing.
        """
        ankle = foot.get("ankle_pitch")
        if ankle is None or ankle not in self.facts["ratings"]:
            return None
        m = self.m
        scratch = mujoco.MjData(m)
        q = self.q_stand.copy()
        dofs_j = self._swing_joints(foot)
        jids = [j for j in dofs_j if j in self.facts["ratings"]]
        dofs = [self.facts["ratings"][j]["dof"] for j in jids]
        if not dofs:
            return None
        for _ in range(25):
            scratch.qpos[:] = q
            scratch.qvel[:] = 0
            mujoco.mj_forward(m, scratch)
            point = np.asarray(scratch.xpos[foot["body"]], float)
            err = np.asarray(target, float) - point
            if float(np.linalg.norm(err)) < 0.005:
                break
            Jp = np.zeros((3, m.nv))
            Jr = np.zeros((3, m.nv))
            mujoco.mj_jac(m, scratch, Jp, Jr, point, foot["body"])
            J = Jp[:, dofs]
            A = J @ J.T + (0.02 ** 2) * np.eye(3)
            try:
                dq = J.T @ np.linalg.solve(A, err)
            except np.linalg.LinAlgError:
                break
            for j, delta in zip(jids, dq):
                qa = self.facts["ratings"][j]["qadr"]
                lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (-2.0, 2.0))
                q[qa] = float(np.clip(q[qa] + delta, lo + 0.02, hi - 0.02))
        return float(q[self.facts["ratings"][ankle]["qadr"]])

    def _start_step(self, d, target_xy, swing, times):
        foot = next(f for f in self.facts["feet"] if f["side"] == swing)
        stance = next(f for f in self.facts["feet"] if f["side"] != swing)
        p0 = self._foot_body_pos(d, foot)
        z_land = p0[2]
        stair = self.facts.get("stair_rect")
        if stair is not None:
            x0, x1, y0, y1, h = stair
            if x0 <= target_xy[0] <= x1 and y0 <= target_xy[1] <= y1:
                z_land = p0[2] + h
        target = np.array([target_xy[0], target_xy[1], z_land], float)
        derived = self._preview_placement(d, foot, target)
        self.step = dict(foot=foot, stance=stance, p0=p0, target=target,
                         times=times, t0=None, lift=times["lift_m"], ankle_derived=derived)
        self.n_steps += 1
        self._qik = {}

    def _track_step(self, q, d, t):
        st = self.step
        if st["t0"] is None:
            st["t0"] = t
        tau = t - st["t0"]
        tm = st["times"]
        p0 = st["p0"]
        tgt = st["target"]
        lift = max(st["lift"], tgt[2] - p0[2] + st["lift"])
        t1 = tm["shift"]
        t2 = t1 + tm["lift"]
        t3 = t2 + tm["swing"]
        t4 = t3 + tm["lower"]
        if tau < t1:
            des = p0.copy()
        elif tau < t2:
            s = (tau - t1) / max(tm["lift"], 1e-3)
            des = p0.copy()
            des[2] = p0[2] + s * lift
        elif tau < t3:
            s = (tau - t2) / max(tm["swing"], 1e-3)
            s = s * s * (3 - 2 * s)
            des = (1 - s) * p0 + s * tgt
            des[2] = p0[2] + lift
        elif tau < t4:
            s = (tau - t3) / max(tm["lower"], 1e-3)
            des = tgt.copy()
            des[2] = p0[2] + lift + s * (tgt[2] - (p0[2] + lift))
        else:
            actual = self._foot_body_pos(d, st["foot"])
            ankle = st["foot"].get("ankle_pitch")
            measured = None
            if ankle is not None and ankle in self.facts["ratings"]:
                measured = float(d.qpos[self.facts["ratings"][ankle]["qadr"]])
            derived = st.get("ankle_derived")
            self.landings.append(dict(
                target=[float(st["target"][0]), float(st["target"][1])],
                actual=[float(actual[0]), float(actual[1])],
                err=float(np.linalg.norm(actual[:2] - st["target"][:2])),
                ankle_derived=None if derived is None else float(derived),
                ankle_measured=measured,
                ankle_err=None if derived is None or measured is None else float(measured - derived)))
            self.step = None
            return
        # stance ankle keeps the capture point over the stance foot; swing joints track the foot
        self._ik(d, q, st["foot"], des, self._swing_joints(st["foot"]))

    def _targets(self, t, d):
        raw = self._obs(d)
        obs = self._delayed(raw, t)
        q = self.q_stand.copy()
        kind = "ankle"
        e_xi = self._law_error(obs)
        if self.method == "pd":
            e = obs["com"][:2] - self.com0[:2]
            self._ankle(q, e)
            self._trunk(q, obs["tilt"])
            kind = "pd"
        elif self.method == "cp":
            kind = self._cp(q, d, obs, t)
        else:
            kind = self._law(q, d, obs, t, e_xi)
        if self.step is not None:
            self._track_step(q, d, t)
            kind = "step" if self.method != "pd" else kind
        self.kind_now = kind
        self.hist.append(kind)
        if self.decision_kind is None and t >= self.t_push + self.delay:
            self.decision_kind = kind
        tgt = np.zeros(self.m.nu)
        for a in range(self.m.nu):
            jid = int(self.m.actuator_trnid[a][0])
            qa = int(self.m.jnt_qposadr[jid])
            lo, hi = self.m.jnt_range[jid] if self.m.jnt_limited[jid] else (-np.pi, np.pi)
            tgt[a] = float(np.clip(q[qa], lo, hi))
        return tgt

    def _law_error(self, obs):
        gvec = self.facts["gvec"]
        com, v = obs["com"], obs["v"]
        h = max(float(com[2]), 0.05)
        omega = np.sqrt(max(-gvec[2], 1e-3) / h)
        tt = -com[2] / gvec[2]
        xg = com[:2] + gvec[:2] * tt
        vg = v[:2] + gvec[:2] * (-v[2] / gvec[2])
        xi = xg + vg / omega
        if self.delay > 0:
            xi = self.p0 + (xi - self.p0) * np.exp(omega * self.delay)
        return xi - self.p0

    def _cp(self, q, d, obs, t):
        g = float(np.linalg.norm(self.facts["gvec"]))
        h = max(float(obs["com"][2]), 0.05)
        xi = obs["com"][:2] + obs["v"][:2] / np.sqrt(g / h)
        hull = self.facts["sole"]
        if self.margin > 0:
            hull = G.dilate(hull, self.margin, self.margin)
        e = xi - self.com0[:2]
        self._ankle(q, e)
        self._trunk(q, obs["tilt"], scale=0.5)
        if self.step is None and self.n_steps < 2 and hull is not None and not G.inside(hull, xi):
            stance = min(self.facts["feet"], key=lambda f: np.linalg.norm(f["center"] - xi))
            # swing the other foot toward the textbook capture point, clamped to that foot's reach
            swing = next(f for f in self.facts["feet"] if f["side"] != stance["side"])
            if len(swing["reach"]):
                world = swing["reach"] + swing["hip_xy"]
                placement = world[int(np.argmin(np.linalg.norm(world - xi, axis=1)))]
                dist = float(np.linalg.norm(placement - swing["center"]))
                from balance_law.law import _step_time
                self._start_step(d, placement, swing["side"], _step_time(self.facts, dist))
                return "step"
        return "cp"

    def _set_offset(self, q, joints, offset):
        """Settled pose plus one shared offset.

        The gravity-line shift was measured with every other joint at the settled pose.
        Adding the offset on top of a tilt correction would command a different pose,
        including angles the hold test already failed.
        """
        for j in joints:
            if j is None or j not in self.facts["ratings"]:
                continue
            qa = self.facts["ratings"][j]["qadr"]
            q[qa] = float(self.q_stand[qa] + offset)

    def _leans(self, q, leans, e_xi):
        """Ramp to the held pose the set measured, and replace the tilt command there.

        The rate is k times |theta| / T, the rest-to-rest average of that pose. The ramp
        starts from the tilt hold already written on the first tick, so the joint does not
        jump, and then the lean is the only offset on those joints.
        """
        if not hasattr(self, "_lean_q"):
            self._lean_q = {}
        active = set()
        for lean in leans:
            key = tuple(lean["joints"])
            active.add(key)
            if lean["theta"] <= 1e-4 or abs(float(lean.get("scale", 0.0))) < 1e-4:
                continue
            amp = float(lean["scale"]) * float(lean["theta"])
            T = max(float(lean.get("T", 0.0)), 1e-3)
            rate = abs(float(lean["theta"])) / T
            if key in self._lean_q:
                cur = self._lean_q[key]
            else:
                cur = 0.0
                for j in lean["joints"]:
                    if j is not None and j in self.facts["ratings"]:
                        qa = self.facts["ratings"][j]["qadr"]
                        cur = float(q[qa] - self.q_stand[qa])
                        break
            nxt = cur + float(np.clip(amp - cur, -self.k * rate * CTRL_DT, self.k * rate * CTRL_DT))
            self._lean_q[key] = nxt
            self._set_offset(q, lean["joints"], nxt)
        for key in list(self._lean_q):
            if key not in active:
                del self._lean_q[key]

    def _law(self, q, d, obs, t, e_xi):
        self._ankle(q, e_xi)
        if self.step is not None or self.grab is not None:
            self._trunk(q, obs["tilt"], scale=0.5)
            if self.grab is not None:
                self._track_grab(q, d)
            return self.kind_now if self.step is None else "step"
        results, st, sets = evaluate(self.facts, obs["com"], obs["v"], self.situation)
        choice = select(results)
        if choice is not None and choice.kind in ("hip", "hip_arm"):
            # The tilt hold writes first. On joints the lean drives, that write is replaced
            # by the offset the set measured.
            self._trunk(q, obs["tilt"], scale=0.5)
            self._leans(q, sets.get("leans") or [], e_xi)
            return choice.kind
        if choice is None:
            # The capture point is outside every set, so the prediction is not recoverable.
            # The same holdable pose still runs, saturated, and it replaces the tilt hold
            # on the joints it drives.
            self._trunk(q, obs["tilt"], scale=0.5)
            self._leans(q, sets.get("leans") or [], e_xi)
            return "none"
        if choice.kind == "step" and self.n_steps < 2:
            self._trunk(q, obs["tilt"], scale=0.5)
            self._start_step(d, np.array([choice.facts["target_x"], choice.facts["target_y"]]), choice.facts["swing"],
                             dict(shift=choice.facts["t_shift"], lift=choice.facts["t_lift"], swing=choice.facts["t_swing"],
                                  lower=choice.facts["t_lower"], lift_m=choice.facts["lift_m"]))
            return "step"
        if choice.kind == "grab" and self.facts.get("rail_pos") is not None:
            self._trunk(q, obs["tilt"], scale=0.5)
            side = choice.facts.get("side")
            arm = next((a for a in self.facts["arms"] if a["side"] == side), self.facts["arms"][0])
            self.grab = dict(arm=arm, target=np.asarray(self.facts["rail_pos"], float))
            self._qik = {}
            return "grab"
        self._trunk(q, obs["tilt"], scale=0.5)
        return choice.kind

    def _track_grab(self, q, d):
        arm = self.grab["arm"]
        self._ik(d, q, dict(body=arm["leaf"]), self.grab["target"], arm["joints"])

    def run(self, push, horizon=2.5, t_push=0.5, thresholds=None, record_q=False):
        th = thresholds or {}
        m = self.m
        d = mujoco.MjData(m)
        d.qpos[:] = self.S["q_settled"]
        d.qvel[:] = self.S["v_settled"]
        mujoco.mj_forward(m, d)
        up0 = _up(d, self.facts["torso"], self.facts["gvec"])
        if up0 < 0.85 or float(d.subtree_com[0][2]) < 0.45:
            return dict(ok=False, reason="SETTLE_LOST", up0=up0, method=self.method, k=self.k,
                        margin=self.margin, end_v=None, kinds={}, n_steps=0, decision=None)
        restore = B.all_servos(self.S, STIFF)
        self.t_push = float(t_push)
        force, dur, direction = push
        direction = np.asarray(direction, float)
        nrm = float(np.linalg.norm(direction))
        fvec = np.zeros(3) if nrm == 0 or not force else float(force) * direction / nrm
        forbid_f = float(th.get("contact_n", 5.0))
        quiet = float(th.get("quiet_s", 0.4))
        v_max = float(th.get("v_max", 0.20))
        w_max = float(th.get("w_max", 0.6))
        up_min = float(th.get("up_end", 0.90))
        h_min = float(th.get("h_frac", 0.75))
        h_fall = float(th.get("h_fall", 0.55))
        reason = None
        trace = []
        window = []
        qtrace = []
        dt = m.opt.timestep
        n = int(round(horizon / dt))
        kc = None
        stride = max(1, int(round((1.0 / 30.0) / dt)))
        fall_t = None
        try:
            for s in range(n):
                t = s * dt
                self._contacts(d, forbid_f)
                if reason is None and self._bad:
                    reason = "FORBIDDEN_CONTACT"
                z = float(d.subtree_com[0][2])
                up = _up(d, self.facts["torso"], self.facts["gvec"])
                if reason is None and z < h_fall * self.h0:
                    reason = "COLLAPSED"
                if reason is None and up < 0.5:
                    reason = "TIPPED"
                if reason in ("FORBIDDEN_CONTACT", "COLLAPSED", "TIPPED"):
                    if fall_t is None:
                        fall_t = t
                    # the scored path stops at the failure. A render keeps a short tail so the fall is visible.
                    if not record_q or t > fall_t + 0.45:
                        break
                d.xfrc_applied[:] = 0
                if force and t_push <= t < t_push + float(dur):
                    d.xfrc_applied[self.facts["torso"], :3] = fvec
                k_c = int(round(t / CTRL_DT, 6))
                if k_c != kc:
                    kc = k_c
                    d.ctrl[:] = self._targets(t, d)
                BI.backemf_brake(m, d, self.S)
                mujoco.mj_step(m, d)
                if t >= horizon - quiet:
                    v = np.asarray(P.com_velocity(m, d), float)
                    vel = np.zeros(6)
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.facts["torso"], vel, 0)
                    window.append((float(np.linalg.norm(v)), float(np.linalg.norm(vel[:3])), up, z))
                if s % 8 == 0:
                    trace.append((t, z, up))
                if record_q and s % stride == 0:
                    qtrace.append(d.qpos.copy())
        finally:
            restore()
        if reason is None:
            if not window:
                reason = "NOT_QUIET"
            else:
                v_m = float(np.mean([w[0] for w in window]))
                w_m = float(np.mean([w[1] for w in window]))
                up_m = float(np.mean([w[2] for w in window]))
                z_m = float(np.mean([w[3] for w in window]))
                if v_m >= v_max or w_m >= w_max or up_m < up_min or z_m < h_min * self.h0:
                    reason = "NOT_QUIET"
        from collections import Counter
        hist = Counter(self.hist)
        end_v = float(window[-1][0]) if window else None
        out = dict(ok=reason is None, reason=reason, method=self.method, k=self.k, margin=self.margin,
                   up0=up0, end_v=end_v, kinds=dict(hist), n_steps=self.n_steps,
                   decision=self.decision_kind, landings=list(self.landings))
        if record_q:
            out["q"] = np.asarray(qtrace) if qtrace else np.zeros((0, m.nq))
            out["dt_q"] = stride * dt
        return out

    def _contacts(self, d, forbid_f):
        self._bad = False
        m = self.m
        world_ok = {self.facts["floor"]}
        for key in ("bar", "stair"):
            if self.facts.get(key, -1) >= 0:
                world_ok.add(self.facts[key])
        rail = self.facts.get("rail", -1)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if b1 > 0 and b2 > 0:
                continue
            if b1 == 0 and b2 == 0:
                continue
            rg, wg = (g1, g2) if b2 == 0 else (g2, g1)
            if wg == rail and rg in self.facts["hand_geoms"]:
                continue
            if wg in world_ok and rg in self.facts["foot_geoms"]:
                continue
            if wg == rail:
                continue
            fv = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, fv)
            if abs(fv[0]) > forbid_f:
                self._bad = True
                return
