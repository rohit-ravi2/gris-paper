"""Fall harness (G1, stock model, stock contact pairs). A trial runs the balance policy (v5.1 MarginPolicy) until the
fall is committed, then hands the body to a fall mode for FALL_T seconds and measures the impact.

Commit points:  "late" = the moment today's trial is graded failed (TIPPED / COLLAPSED / FORBIDDEN_CONTACT).
Fall modes (baselines, no fall skill yet):
  rigid  stiff joint PD on the pose at commit (kp = τ_rated / 0.05 rad): a statue falling
  soft   compliant joint PD on the pose at commit (kp = τ_rated / 0.5 rad)
  limp   zero torque (back-EMF braking still applies)
Torques are clipped to vendor ratings (R["tau"]) and pass through the same back-EMF rule as the balance trials.

Impact metrics, per body group (head = the torso's head sphere geom, torso = other torso geoms, pelvis, hip, knee,
shoulder, elbow, wrist, foot):
  peak normal force (body weights, BW = m g), impulse (BW·s), speed of the body into the ground at its first contact
  (m/s). Whole body: peak COM downward speed before the first non-foot contact, peak |q̇|/rated speed, kinetic energy at
  the end, final torso up-vector z and COM height (lying / sitting / kneeling).
"""
import os
import numpy as np
import mujoco

from wbc.run import make, _bad_contact, _up, TH, CTRL_DT
from wbc.model import backemf_all

FALL_T = 2.5
# FALL_GATE_DT (2026-11-18): evaluate the commit gate on a fixed sim-time grid (seconds) instead of every 20 sim steps, which is
# 20 ms at dt 1 ms but 10 ms at 0.5 ms (the library entries were optimised at 1 ms on the 20 ms grid; at 0.5 ms the fall committed
# up to 10 ms early from states the entries never saw). Default 0.02 since 2026-11-18: identical at 1 ms (48/48 commit times equal);
# fall bench fresh seeds 51+52 paired 42/48 vs 41/48, no losses; seeds 46+47 47/48 vs 42/48, no losses. FALL_GATE_DT=0 = the old gate.
FALL_GATE_DT = float(os.environ.get("FALL_GATE_DT", "0.02") or 0)
GROUPS = ["head", "torso", "pelvis", "hip", "knee", "shoulder", "elbow", "wrist", "foot"]


def group_of(m, g, head_geom):
    if g == head_geom:
        return "head"
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
    for key, grp in (("torso", "torso"), ("waist", "torso"), ("pelvis", "pelvis"), ("hip", "hip"), ("knee", "knee"),
                     ("shoulder", "shoulder"), ("elbow", "elbow"), ("wrist", "wrist"), ("ankle", "foot")):
        if key in n:
            return grp
    return "other"


def head_geom(m):
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    cands = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tb and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    return max(cands, key=lambda g: m.geom_pos[g][2]) if cands else -1


def tuck_q(R):
    import json
    from movement_law.paths import RESULTS
    import os
    shape = os.environ.get("FALL_SHAPE", "roll_shape_pitch.json")
    qt = np.asarray(json.loads((RESULTS / "unified" / "fall" / shape).read_text())["q"])
    return qt[R["qad"]]


def reach_time(S, R, frac=0.9):
    """Identified, not assumed: time for the fall controller (airborne gains) to bring the body from the settled
    stance to `frac` of the way to the tuck, with gravity and contacts off (the body in the air). Cached."""
    import json
    from movement_law.paths import RESULTS
    import os
    shape = os.environ.get("FALL_SHAPE", "roll_shape_pitch.json")
    path = RESULTS / "unified" / "fall" / ("reach_time.json" if shape == "roll_shape_pitch.json" else f"reach_time_{shape}")
    if path.exists():
        return json.loads(path.read_text())["t_reach"]
    m = S["m"]
    g0, dis0 = m.opt.gravity.copy(), m.opt.disableflags
    m.opt.gravity[:] = 0
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    try:
        d = mujoco.MjData(m)
        d.qpos[:] = S["q_settled"]
        mujoco.mj_forward(m, d)
        fm = FallMode("tuck", R, d.qpos[R["qad"]])
        q_start = d.qpos[R["qad"]].copy()
        dist0 = np.abs(fm.q0 - q_start)
        t, dt = 0.0, float(m.opt.timestep)
        while t < 2.0:
            d.ctrl[R["aid"]] = np.clip(fm.torque(d, t), -R["tau"], R["tau"])
            backemf_all(m, d, R)
            mujoco.mj_step(m, d)
            t += dt
            prog = 1 - np.abs(fm.q0 - d.qpos[R["qad"]]) / np.maximum(dist0, 1e-6)
            if np.all(prog[dist0 > 0.05] >= frac):
                break
    finally:
        m.opt.gravity[:] = g0
        m.opt.disableflags = dis0
    path.write_text(json.dumps(dict(t_reach=round(t, 4), frac=frac, note="airborne gains tau/0.1 rad, from settled stance")))
    return t


def reach_time_q(S, R, q_target_a, frac=0.9, t_max=1.0):
    """Uncached reach time to an arbitrary actuated-joint target (same probe as reach_time)."""
    m = S["m"]
    g0, dis0 = m.opt.gravity.copy(), m.opt.disableflags
    m.opt.gravity[:] = 0
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    try:
        d = mujoco.MjData(m)
        d.qpos[:] = S["q_settled"]
        mujoco.mj_forward(m, d)
        tau = R["tau"]
        kp, kd = tau / 0.1, tau / 0.1 * 0.05
        q_start = d.qpos[R["qad"]].copy()
        dist0 = np.abs(q_target_a - q_start)
        mask = dist0 > 0.05
        t, dt = 0.0, float(m.opt.timestep)
        while t < t_max:
            q, qd = d.qpos[R["qad"]], d.qvel[R["dof"]]
            d.ctrl[R["aid"]] = np.clip(kp * (q_target_a - q) - kd * qd, -tau, tau)
            backemf_all(m, d, R)
            mujoco.mj_step(m, d)
            t += dt
            if int(round(t / dt)) % 5 == 0:
                prog = 1 - np.abs(q_target_a - d.qpos[R["qad"]]) / np.maximum(dist0, 1e-6)
                if not mask.any() or np.all(prog[mask] >= frac):
                    break
    finally:
        m.opt.gravity[:] = g0
        m.opt.disableflags = dis0
    return t


def time_to_impact(m, d, hg, a_meas):
    """Earliest time the head can reach the ground: z + v t + ½ a t² = 0 with a = min(measured a_z, −g)."""
    z = float(d.geom_xpos[hg][2]) - float(m.geom_size[hg][0])
    v = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, hg, v, 0)
    vz = float(v[5])
    a = min(float(a_meas), -abs(m.opt.gravity[2]))
    if z <= 0:
        return 0.0, vz
    disc = vz * vz - 2 * a * z
    return float((-vz - np.sqrt(disc)) / a), vz


class FallMode:
    def __init__(self, kind, R, q0):
        self.kind, self.R, self.q0 = kind, R, q0.copy()
        tau = R["tau"]
        if kind in ("tuck", "tuck_early"):
            # the derived roll shape (ufall.roll_shape): stiff while airborne (nothing to absorb, reach it fast),
            # compliant from the first non-foot contact (the joints yield and do negative work)
            self.q0 = tuck_q(R)
            self.kp_air, self.kd_air = tau / 0.1, tau / 0.1 * 0.05
            th_soft = float(os.environ.get("FALL_SOFT_RAD", "0.5"))   # deflection at rated torque after first contact
            self.kp_soft, self.kd_soft = tau / th_soft, tau / th_soft * 0.05
            self.kp, self.kd = self.kp_air, self.kd_air
        elif kind == "rigid":
            self.kp, self.kd = tau / 0.05, tau / 0.05 * 0.05
        elif kind == "soft":
            self.kp, self.kd = tau / 0.5, tau / 0.5 * 0.05
        else:
            self.kp, self.kd = np.zeros_like(tau), np.zeros_like(tau)

    def touched(self):
        if hasattr(self, "kp_soft"):
            self.kp, self.kd = self.kp_soft, self.kd_soft

    def torque(self, d, t):
        q, qd = d.qpos[self.R["qad"]], d.qvel[self.R["dof"]]
        return self.kp * (self.q0 - q) - self.kd * qd


def fall_trial(row, sit, dt, mode="limp", policy=None, fall_factory=None, P=None):
    """Returns (record). policy = fn(ctl, S, facts) balance stepper; fall_factory = fn(R, d, t, ctx) -> object with
    torque(d, t) (default FallMode(mode))."""
    S, facts, R, ctl = make("G1", dt, sit)
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]
    d.qvel[:] = S["v_settled"]
    mujoco.mj_forward(m, d)
    stp = policy(ctl, S, facts) if policy else None
    torso = facts["torso"]
    h0 = float(d.subtree_com[0][2])
    dt_s = float(m.opt.timestep)
    every = max(1, int(round(CTRL_DT / dt_s)))
    horizon = P["horizon_s"] if P else 2.5
    t_push = P["t_push_s"] if P else 0.5
    force, dur, direction = row["push"]
    fvec = float(force) * np.asarray(direction, float) / max(np.linalg.norm(direction), 1e-12)
    floor_like = {facts["floor"]} | {facts[k] for k in ("bar", "stair") if facts.get(k, -1) >= 0}
    hg = head_geom(m)
    BW = float(m.body_subtreemass[0]) * abs(m.opt.gravity[2])
    peak = {g: 0.0 for g in GROUPS}
    imp = {g: 0.0 for g in GROUPS}
    first_v = {}
    reason, t_commit, fm = None, None, None
    early = mode == "tuck_early" or mode.startswith("lib:")
    if mode.startswith("lib:") and fall_factory is None:
        # library fall (ufall.libfall) under the same time-budget commit as the tuck (t_reach of the derived shape is
        # the declared budget; the library movement is a motion, not a posture to reach)
        from ufall.libfall import factory as _lib_factory
        fall_factory = _lib_factory(mode[4:])
    t_reach = reach_time(S, R) if early else None
    if t_reach is not None:      # FALL_REACH_SCALE (default 1): commit earlier by budgeting more time for the protective shape
        t_reach *= float(os.environ.get("FALL_REACH_SCALE", "1.0"))
    vz_prev, a_head, commit_info = None, 0.0, None
    last_bin = None
    vz_peak, qd_peak = 0.0, 0.0
    f6 = np.zeros(6)
    n_total = int(round((horizon + FALL_T) / dt_s))
    s = 0
    for s in range(n_total):
        t = s * dt_s
        if fm is None:
            if s % every == 0:
                if stp is not None:
                    mujoco.mj_forward(m, d)
                    stp.update(d, t)
                ctl.tick(d, t)
        else:
            if s % every == 0:
                tau = fm.torque(d, t)
                d.ctrl[R["aid"]] = np.clip(tau, -R["tau"], R["tau"])
        backemf_all(m, d, R)
        d.xfrc_applied[:] = 0
        if t_push <= t < t_push + float(dur):
            d.xfrc_applied[torso, :3] = fvec
        mujoco.mj_step(m, d)
        if fm is None:
            z = float(d.subtree_com[0][2])
            if reason is None and _bad_contact(m, d, facts, TH["contact_n"]):
                reason = "FORBIDDEN_CONTACT"
            if reason is None and z < TH["h_fall"] * h0:
                reason = "COLLAPSED"
            if reason is None and _up(d, torso) < 0.5:
                reason = "TIPPED"
            gate_bin = int(round(t / FALL_GATE_DT, 6)) if FALL_GATE_DT > 0 else None
            gate_now = (s % 20 == 0) if FALL_GATE_DT <= 0 else (gate_bin != last_bin)
            if FALL_GATE_DT > 0: last_bin = gate_bin
            if early and reason is None and gate_now and t >= t_push:      # never commit before the push (a scaled budget can exceed the standing tti ~0.49 s)
                # time budget: commit when the push is lost and the head could reach the ground no later than the
                # body can reach the protective shape
                tti, vz = time_to_impact(m, d, hg, a_head)
                if vz_prev is not None:
                    a_head = (vz - vz_prev) / ((20 * dt_s) if FALL_GATE_DT <= 0 else FALL_GATE_DT)
                vz_prev = vz
                lost = stp is not None and getattr(stp, "best_margin", None) is not None and stp.best_margin < 0
                # FALL_COMMIT=time: the time budget alone decides (no recovery step can land inside tti < t_reach either);
                # default keeps the original rule (lost AND tti <= t_reach)
                if (tti <= t_reach) if os.environ.get("FALL_COMMIT") == "time" else (lost and tti <= t_reach):
                    reason = "COMMIT"
                    commit_info = dict(tti=round(tti, 3), t_reach=round(t_reach, 3), best_margin=round(stp.best_margin, 4),
                                       head_z=round(float(d.geom_xpos[hg][2]), 3), up=round(float(_up(d, torso)), 3))
            if reason is not None:
                t_commit = t
                fm = fall_factory(R, d, t, dict(S=S, facts=facts, ctl=ctl, row=row)) if fall_factory \
                    else FallMode(mode, R, d.qpos[R["qad"]])
                t_end = t + FALL_T
            elif t >= horizon:
                break
            continue
        # ---- falling: measure
        if t >= t_end:
            break
        J = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, J, 0)
        vcom = J @ d.qvel
        nonfoot = False
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in floor_like:
                rg = g2
            elif g2 in floor_like:
                rg = g1
            else:
                continue
            grp = group_of(m, rg, hg)
            if grp not in peak:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fn = abs(f6[0]) / BW
            peak[grp] = max(peak[grp], fn)
            imp[grp] += fn * dt_s
            if grp not in first_v:
                v = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[rg]), v, 0)
                first_v[grp] = round(float(np.linalg.norm(v[3:])), 3)
            nonfoot |= grp != "foot"
            if grp != "foot" and hasattr(fm, "touched"):
                fm.touched()
        if not nonfoot and not any(g != "foot" for g in first_v):
            vz_peak = max(vz_peak, float(-vcom[2]))
        qd_peak = max(qd_peak, float(np.max(np.abs(d.qvel[R["dof"]]) / R["om"])))
    rec = dict(id=row["id"], kind=row["kind"], mode=mode, fell=fm is not None, reason=reason,
               t_commit=None if t_commit is None else round(t_commit, 4), commit=commit_info)
    if fm is not None:
        ke = 0.5 * float(d.qvel @ (lambda M: (mujoco.mj_fullM(m, M, d.qM), M)[1])(np.zeros((m.nv, m.nv))) @ d.qvel)
        rec.update(peak_bw={g: round(v, 2) for g, v in peak.items()}, impulse_bws={g: round(v, 3) for g, v in imp.items()},
                   first_contact_speed=first_v, com_vz_before_impact=round(vz_peak, 3), qd_peak_rated=round(qd_peak, 2),
                   ke_end=round(ke, 2), up_end=round(float(_up(d, torso)), 3),
                   com_z_end=round(float(d.subtree_com[0][2]), 3), head_hit=bool(peak["head"] > 0),
                   worst_bw=round(max(peak.values()), 2))
    return rec
