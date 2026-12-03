"""L3 get-up on the whole-body QP (wbc.qp.WBC) with floor contacts other than the feet.

Specification = the human CONTACT SEQUENCE (Rohit 2026-11-11); derivation = the QP: contact forces inside friction
cones on whatever is touching, the COM and the trunk orientation as tasks, the kneel keyframe only as a low-weight
posture. Every reference moves quasi-statically from the present state to its goal (T_RAMP), and the contact set is
indexed by what the body touches (toes join the support when they land; the hands leave it when the COM is over the
knee–toe strip).

Stage test: RQH073 (verified all-fours, both dt) → the held kneel RKNEEL (knees and toes, COM 0.62 h0, trunk up).
  phase 0 sit back: stance = knees + hands; COM → the knee–toe strip at the sit height (0.3 h0); trunk → the kneel's
  phase 1 rise:     stance = knees + toes (hands released); COM → (strip, 0.62 h0); posture → the kneel.
Usage: PYTHONPATH=src python -m ufall.getup_wbc rise [dt]       REC_NPZ=<path> records a clip."""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from ufall.oracle import load, SNAP  # noqa: E402
from ufall.getup_com import bodies, knee_toe_strip, support_polygon  # noqa: E402
from wbc.qp import WBC  # noqa: E402
from wbc.model import backemf_all, contact_points, mu_floor, _support_contacts  # noqa: E402
from wbc.run import _up, CTRL_DT  # noqa: E402

T_RAMP = 1.0
Z_SIT, Z_KNEEL = 0.30, 0.62
V_COM, W_TRUNK, V_LIMB = 0.10, 0.5, 0.3   # m/s, rad/s, m/s: the quasi-static pace of the references (COM, trunk, a reaching limb)
KP_ORI, KP_COM = 50.0, 100.0      # task stiffness for slow, large rotations (the walking values, 200/100, drag the body)


def local_points(m, d, body_ids):
    """(body, local point) for every current floor contact of the bodies; a body without contact gets its lowest geom point."""
    pts = []
    for (i, b, _g) in _support_contacts(m, d, set(body_ids)):
        Rm = d.xmat[b].reshape(3, 3); pts.append((b, Rm.T @ (np.asarray(d.contact[i].pos) - d.xpos[b])))
    have = {b for b, _ in pts}
    pair = set(int(x) for x in m.pair_geom1) | set(int(x) for x in m.pair_geom2)
    for b in body_ids:
        if b in have:
            continue
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g] or g in pair)]
        if gs:
            g = min(gs, key=lambda g: d.geom_xpos[g][2]); Rm = d.xmat[b].reshape(3, 3)
            p = d.geom_xpos[g].copy(); p[2] -= m.geom_rbound[g]
            pts.append((b, Rm.T @ (p - d.xpos[b])))
    return pts


def slerp(q0, q1, a):
    out = np.zeros(4)
    if float(np.dot(q0, q1)) < 0:
        q1 = -q1
    v = np.zeros(3); qi = np.zeros(4); qe = np.zeros(4)
    mujoco.mju_negQuat(qi, q0); mujoco.mju_mulQuat(qe, q1, qi); mujoco.mju_quat2Vel(v, qe, 1.0)
    dq = np.zeros(4); mujoco.mju_axisAngle2Quat(dq, v / max(np.linalg.norm(v), 1e-9), a * float(np.linalg.norm(v)))
    mujoco.mju_mulQuat(out, dq, q0); return out


def quadruped_posture(m, R, q_settled):
    """The derived all-fours (ufall.getup_seq): hips -90°, knees 90°, ankles plantar, shoulders -90° (arms straight down
    from a horizontal trunk), elbows 0, a little shoulder abduction; written on the settled stand."""
    q = np.asarray(q_settled, float).copy()
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    def setj(nm, v):
        j = names.index(nm); lo, hi = m.jnt_range[j]; q[m.jnt_qposadr[j]] = float(np.clip(v, lo, hi))
    for sd, sg in (("left", 1.0), ("right", -1.0)):
        setj(f"{sd}_hip_pitch_joint", -1.57); setj(f"{sd}_knee_joint", 1.57); setj(f"{sd}_ankle_pitch_joint", 0.4)
        setj(f"{sd}_shoulder_pitch_joint", -1.57); setj(f"{sd}_elbow_joint", 0.0); setj(f"{sd}_shoulder_roll_joint", 0.3 * sg)
        setj(f"{sd}_hip_roll_joint", 0.0)
    for nm in ("waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint"):
        if nm in names: setj(nm, 0.0)
    return q[R["qad"]]


def yaw_quat(quat):
    Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, quat); Rm = Rm.reshape(3, 3)
    yaw = float(np.arctan2(Rm[1, 0], Rm[0, 0])); out = np.zeros(4)
    mujoco.mju_axisAngle2Quat(out, np.array([0.0, 0.0, 1.0]), yaw); return out


def pitched(quat_yaw, pitch):
    """Rotate a yaw-only quaternion by `pitch` about the body's y axis (robot faces +x: +pi/2 points the chest at the floor)."""
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array([0.0, 1.0, 0.0]), pitch)
    out = np.zeros(4); mujoco.mju_mulQuat(out, quat_yaw, q); return out


def rise(dt=1e-3, record=None, hold_points=True, start="RQH073"):
    L = load(start, dt); S, R, facts = L["S"], L["R"], L["facts"]; m = S["m"]; torso = facts["torso"]
    floor = {facts["floor"]} | {facts[k] for k in ("bar", "stair") if facts.get(k, -1) >= 0}
    d = mujoco.MjData(m); d.qpos[:] = L["snap"]["qpos"]; d.qvel[:] = L["snap"]["qvel"]; mujoco.mj_forward(m, d)
    h0 = float(L["snap"]["h0"]); zk = np.load(SNAP / "RKNEEL_0.001.npz"); qk = zk["qpos"][R["qad"]]
    dk = mujoco.MjData(m); dk.qpos[:] = zk["qpos"]; mujoco.mj_forward(m, dk); quat_kneel = dk.xquat[torso].copy()
    qq = quadruped_posture(m, R, S["q_settled"])
    knees, hands, toes = bodies(m, ["knee"]), bodies(m, ["hand"]), bodies(m, ["toe"])
    hip_b = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{sd}_hip_pitch_link") for sd in ("left", "right")]
    shank = float(np.linalg.norm(d.xpos[toes[0]] - d.xpos[knees[0]]))
    thigh = float(np.linalg.norm(d.xpos[knees[0]] - d.xpos[hip_b[0]]))      # pelvis height of the 90° quadruped
    pts = local_points(m, d, knees + hands)
    stand_pts, _ = contact_points(S, S["q_settled"])
    for b in toes:
        cand = [pl for (bb, pl) in stand_pts if bb == b]
        if cand:
            pts.append((b, max(cand, key=lambda p: p[0])))
    mu = mu_floor(S, S["q_settled"])
    ctl = WBC(S, R, pts, knees + hands + toes, mu, pelvis=torso, hold="soft", hold_points=hold_points,
              q_ref=d.qpos[R["qad"]].copy(), com_ref=np.array(d.subtree_com[0], float))
    yq = yaw_quat(d.xquat[torso]); quat_quad = pitched(yq, np.pi / 2)
    quat_kneel = pitched(yq, 0.0) if False else quat_kneel

    def touching(bs):
        return {b for (_, b, _) in _support_contacts(m, d, set(bs))}

    # the sequence: (name, stance rule, COM goal, trunk goal, limb shape, done test)
    def poly_xy(bs):
        P = support_polygon(m, d, floor, bs); return P.mean(axis=0)
    phases = [
        dict(name="square", stance=lambda: set(knees) | touching(hands),
             com=lambda: np.array([*poly_xy(list(knees) + list(touching(hands) or hands)), thigh]), quat=quat_quad, q=qq,
             done=lambda err, vc: len(touching(hands)) == 2 and err < 0.02 and vc < 0.1, timeout=2.5),
        dict(name="sitback", stance=lambda: set(knees) | touching(hands) | touching(toes),
             com=lambda: np.array([*knee_toe_strip(m, d, floor, knees, toes, shank).mean(axis=0), Z_SIT * h0]), quat=quat_kneel, q=qk,
             done=lambda err, vc: err < 0.02 and vc < 0.1, timeout=2.0),
        dict(name="rise", stance=lambda: set(knees) | set(toes),
             com=lambda: np.array([*knee_toe_strip(m, d, floor, knees, toes, shank).mean(axis=0), Z_KNEEL * h0]), quat=quat_kneel, q=qk,
             done=lambda err, vc: False, timeout=2.0),
    ]
    rec = None
    if record:
        from ubal.rec import Recorder
        rec = Recorder(dt, dict(kind="getup_wbc_rise", start=start))
    every = max(1, int(round(CTRL_DT / dt))); k, t_phase, tr = 0, 0.0, []
    q_start, c_start, quat_start = d.qpos[R["qad"]].copy(), d.subtree_com[0].copy(), d.xquat[torso].copy()
    ctl.stance = phases[0]["stance"](); ctl.quat_ref = quat_start.copy()
    Jc = np.zeros((3, m.nv)); T_END = sum(p["timeout"] for p in phases) + 1.0
    for s in range(int(T_END / dt)):
        t = s * dt
        if s % every == 0:
            mujoco.mj_forward(m, d); ph = phases[k]
            c_goal = ph["com"](); a = min(1.0, (t - t_phase) / T_RAMP)
            ctl.com_ref = c_start + a * (c_goal - c_start)
            ctl.q_ref = q_start + a * (ph["q"] - q_start)
            ctl.quat_ref = slerp(quat_start, ph["quat"], a)
            ctl.stance = ph["stance"]()
            mujoco.mj_jacSubtreeCom(m, d, Jc, 0); vc = float(np.linalg.norm((Jc @ d.qvel)[:2]))
            err = float(np.linalg.norm(d.subtree_com[0][:2] - c_goal[:2]))
            if k < len(phases) - 1 and ((ph["done"](err, vc) and t - t_phase > T_RAMP) or t - t_phase > ph["timeout"]):
                k += 1; t_phase = t; q_start, c_start, quat_start = d.qpos[R["qad"]].copy(), d.subtree_com[0].copy(), d.xquat[torso].copy()
                tr.append(("->" + phases[k]["name"], round(t, 2), round(err, 3)))
            ctl.tick(d, t)
        backemf_all(m, d, R); mujoco.mj_step(m, d)
        if rec: rec.step(d, s, t)
        if s % int(0.5 / dt) == 0:
            parts = sorted((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").replace("_link", "").replace("left_", "L").replace("right_", "R")
                           for b in {int(m.geom_bodyid[int(d.contact[i].geom1 if int(d.contact[i].geom2) in floor else d.contact[i].geom2)])
                                     for i in range(d.ncon) if int(d.contact[i].geom1) in floor or int(d.contact[i].geom2) in floor})
            tr.append((round(t, 1), phases[k]["name"], round(float(d.subtree_com[0][2]) / h0, 2), round(_up(d, torso), 2), round(err, 3), ctl.stats["fail"], "+".join(parts)))
    mujoco.mj_jacSubtreeCom(m, d, Jc, 0); v = float(np.linalg.norm(Jc @ d.qvel))
    z = float(d.subtree_com[0][2]) / h0; up = float(_up(d, torso))
    out = dict(start=start, dt=dt, hold_points=hold_points, z_frac=round(z, 3), up=round(up, 3), v=round(v, 3), qp_fail=ctl.stats["fail"], ticks=ctl.stats["ticks"],
               kneel=bool(z >= 0.6 and up >= 0.85 and v < 0.2), trace=tr)
    if rec: rec.save(record, **{k_: out[k_] for k_ in ("kneel", "z_frac", "up")})
    print("GETUP_WBC", json.dumps(out), flush=True)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# The get-up as a sequence of two primitives on the QP (the human sequence, with every movement derived):
#   shift(support, com goal, trunk goal, limb shape): the COM moves quasi-statically over the named support set
#   place(limb, target): the limb leaves the support, swings to the target (a step with a hand or a foot), the COM is
#       held over what remains; the limb rejoins the support when it touches
def swing_ref(p0, p1, T, lift):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)

    def ref(t):
        tau = min(max(t / T, 0.0), 1.0)
        s_, ds, dds = 3 * tau**2 - 2 * tau**3, (6 * tau - 6 * tau**2) / T, (6 - 12 * tau) / T**2
        z, dz, ddz = np.sin(np.pi * tau)**2, np.pi * np.sin(2 * np.pi * tau) / T, 2 * np.pi**2 * np.cos(2 * np.pi * tau) / T**2   # zero initial lift velocity
        p = p0 + s_ * (p1 - p0); p[2] += lift * z
        v = ds * (p1 - p0); v[2] += lift * dz
        a = dds * (p1 - p0); a[2] += lift * ddz
        if tau >= 1.0:
            v[:] = 0; a[:] = 0
        return p, v, a
    return ref


def sequence(dt=1e-3, record=None, start="RQH073", stages=("square", "sitback", "rise"), horizon=None):
    L = load(start, dt); S, R, facts = L["S"], L["R"], L["facts"]; m = S["m"]; torso = facts["torso"]
    floor = {facts["floor"]} | {facts[k] for k in ("bar", "stair") if facts.get(k, -1) >= 0}
    d = mujoco.MjData(m); d.qpos[:] = L["snap"]["qpos"]; d.qvel[:] = L["snap"]["qvel"]; mujoco.mj_forward(m, d)
    h0 = float(L["snap"]["h0"]); zk = np.load(SNAP / "RKNEEL_0.001.npz"); qk = zk["qpos"][R["qad"]]
    dk = mujoco.MjData(m); dk.qpos[:] = zk["qpos"]; mujoco.mj_forward(m, dk); quat_kneel = dk.xquat[torso].copy()
    qq = quadruped_posture(m, R, S["q_settled"])
    knees, hands, toes = bodies(m, ["knee"]), bodies(m, ["hand"]), bodies(m, ["toe"])
    shoulders = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{sd}_shoulder_pitch_link") for sd in ("left", "right")]
    hip_b = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{sd}_hip_pitch_link") for sd in ("left", "right")]
    shank = float(np.linalg.norm(d.xpos[toes[0]] - d.xpos[knees[0]])); thigh = float(np.linalg.norm(d.xpos[knees[0]] - d.xpos[hip_b[0]]))
    pts = local_points(m, d, knees + hands)
    stand_pts, _ = contact_points(S, S["q_settled"])
    for b in toes:
        cand = [pl for (bb, pl) in stand_pts if bb == b]
        if cand:
            pts.append((b, max(cand, key=lambda p: p[0])))
    ctl = WBC(S, R, pts, knees + hands + toes, mu_floor(S, S["q_settled"]), pelvis=torso, hold_points=True,
              q_ref=d.qpos[R["qad"]].copy(), com_ref=np.array(d.subtree_com[0], float),
              kp_ori=KP_ORI, kd_ori=2.0 * np.sqrt(KP_ORI), kp_com=KP_COM, kd_com=2.0 * np.sqrt(KP_COM),
              w_hold=float(os.environ.get("GETUP_W_HOLD", "1000")), w_post=float(os.environ.get("GETUP_W_POST", "0.05")),
              w_com_z=float(os.environ.get("GETUP_W_COMZ", "1.0")),
              w_ori=float(os.environ.get("GETUP_W_ORI", "30")), hold=os.environ.get("GETUP_HOLD", "soft"))
    quat_quad = pitched(yaw_quat(d.xquat[torso]), np.pi / 2)
    from wbc.qp import _quat_err
    def ramp_time(c0, c1, qu0, qu1):
        """Quasi-static pacing: the COM at most V_COM, the trunk at most W_TRUNK (the references move no faster)."""
        return max(T_RAMP, float(np.linalg.norm(np.asarray(c1)[:2] - np.asarray(c0)[:2])) / V_COM, float(np.linalg.norm(_quat_err(qu1, qu0))) / W_TRUNK)
    touching = lambda bs: {b for (_, b, _) in _support_contacts(m, d, set(bs))}

    def refresh_points():
        """Replace each support body's point with the mean of its ACTUAL floor contacts (local frame) whenever it touches."""
        acc = {}
        for (i, b, _g) in _support_contacts(m, d, set(knees + hands + toes)):
            Rm = d.xmat[b].reshape(3, 3); acc.setdefault(b, []).append(Rm.T @ (np.asarray(d.contact[i].pos) - d.xpos[b]))
        ctl.points = [(b, np.mean(acc[b], axis=0) if b in acc else pl) for (b, pl) in ctl.points]
    refresh_points()
    centroid = lambda bs: support_polygon(m, d, floor, list(bs)).mean(axis=0)
    floor_z = lambda: float(min(d.contact[i].pos[2] for i in range(d.ncon)) if d.ncon else 0.0)

    from balance_law import geom as G
    jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or "" for j in R["jnt"]]
    arm_of = {h: np.array([(sd in n) and any(k in n for k in ("shoulder", "elbow", "wrist")) for n in jn])
              for h, sd in zip(hands, ("left_", "right_"))}

    def inside_target(bs, inset=0.02, goal=None):
        """The point of the current support hull nearest `goal` (default: the present COM), pulled `inset` toward the hull
        centroid: the COM goes as far toward the goal as what is touching the floor can hold, and no further."""
        P = support_polygon(m, d, floor, list(bs)); c = np.asarray(goal if goal is not None else d.subtree_com[0][:2], float)[:2]
        if len(P) < 3:
            return P.mean(axis=0)
        hull = G.hull(P); ctr = P.mean(axis=0)
        q = np.asarray(G.closest(hull, c), float) if hull is not None else ctr
        if np.linalg.norm(q - c) < 1e-6:          # already inside
            q = c
        return q + inset * (ctr - q) / max(np.linalg.norm(ctr - q), 1e-9)

    def under(b_shoulder):
        p = d.xpos[b_shoulder].copy(); p[2] = floor_z(); return p
    q_start, c_start, quat_start = d.qpos[R["qad"]].copy(), d.subtree_com[0].copy(), d.xquat[torso].copy()
    L_trunk = float(np.linalg.norm(d.xpos[shoulders[0]] - d.xpos[hip_b[0]]))   # hip → shoulder: where a hand goes in the 90° quadruped
    def fwd():
        Rm = d.xmat[torso].reshape(3, 3); u = np.array([Rm[0, 0], Rm[1, 0]]) if abs(Rm[2, 0]) < 0.9 else np.array([Rm[0, 2], Rm[1, 2]])
        return u / max(np.linalg.norm(u), 1e-9)
    def hand_target(kb):
        """Under the shoulder of the quadruped to come: the knee contact plus the trunk length forward (derived, not the present shoulder)."""
        p = support_polygon(m, d, floor, [kb]).mean(axis=0); q = np.array([*(p + L_trunk * fwd()), floor_z()]); return q
    strip = lambda: knee_toe_strip(m, d, floor, knees, toes, shank).mean(axis=0)
    # the sequence
    prim = []
    if "hold" in stages:       # diagnostic: hold the start state on its own contacts, no reference moves
        prim.append(dict(kind="shift", support=lambda: set(knees) | touching(toes) | touching(hands), com=lambda: np.array(c_start, float),
                         quat=quat_start, q=q_start, done=lambda err, vc: False, timeout=2.0))
    if "pitch" in stages:      # diagnostic: trunk pitched 45° forward, COM held
        prim.append(dict(kind="shift", support=lambda: set(knees) | touching(toes) | touching(hands), com=lambda: np.array(c_start, float),
                         quat=pitched(yaw_quat(d.xquat[torso]), np.pi / 4), q=q_start, done=lambda err, vc: False, timeout=4.0))
    if "reach" in stages:      # diagnostic: the left hand to its quadruped spot, COM held, trunk free to follow the posture
        prim.append(dict(kind="place", limb=hands[0], target=lambda: hand_target(knees[0]), support=lambda: set(knees) | touching(toes) | touching(hands),
                         com=lambda: np.array(c_start, float), quat=quat_start, q=q_start, T=2.0, lift=0.10))
    if "lower" in stages:      # diagnostic: COM 10 cm lower, same xy, trunk held
        prim.append(dict(kind="shift", support=lambda: set(knees) | touching(toes) | touching(hands), com=lambda: np.array(c_start, float) - np.array([0, 0, 0.10]),
                         quat=quat_start, q=q_start, done=lambda err, vc: False, timeout=3.0))
    if "sit" in stages:        # from the crouch: sit back onto the heels (knees + toes), trunk up — the body's own attractor
        prim.append(dict(kind="shift", support=lambda: set(knees) | touching(toes) | touching(hands), com=lambda: np.array([*strip(), Z_SIT * h0]),
                         quat=quat_kneel, q=qk, done=lambda err, vc: err < 0.02 and vc < 0.1 and len(touching(toes)) == 2, timeout=2.0))
    if "hands" in stages:      # from the sit: each hand to its quadruped spot, the trunk pitching forward as it reaches
        lean = lambda: np.array([*(centroid(list(knees)) + 0.5 * L_trunk * fwd()), thigh])    # a controlled fall toward the hands' spots
        for h, kb in zip(hands, knees):
            prim.append(dict(kind="place", limb=h, target=lambda kb=kb: hand_target(kb), support=lambda h=h: set(knees) | touching(toes) | (touching(hands) - {h}),
                             com=lean, quat=quat_quad, q=qq, T=0.5, lift=0.10))
    if "reachdown" in stages:  # kneel → hands on the floor just ahead of the knees, quasi-static: sit back a little as the trunk comes forward
        near = lambda kb: np.array([*(support_polygon(m, d, floor, [kb]).mean(axis=0) + 0.15 * L_trunk * fwd()), floor_z()])
        prim.append(dict(kind="fall", limbs=list(hands), targets=lambda: [near(kb) for kb in knees], support=lambda: set(knees) | touching(toes) | touching(hands),
                         com=lambda: np.array([*inside_target(set(knees) | touching(toes), goal=centroid(list(knees)) + 0.1 * fwd()), Z_SIT * h0 * 1.15]),
                         quat=pitched(yaw_quat(d.xquat[torso]), 5 * np.pi / 12), q=qq, T=3.0, lift=0.05))
    if "walkhands" in stages:  # hands walked out to their quadruped spots, one placement at a time, the COM following the four-point support
        for step in (0.5, 1.0):
            for h, kb in zip(hands, knees):
                tgt = lambda kb=kb, step=step: np.array([*(support_polygon(m, d, floor, [kb]).mean(axis=0) + (0.15 + step * 0.85) * L_trunk * fwd()), floor_z()])
                prim.append(dict(kind="place", limb=h, target=tgt, support=lambda h=h: set(knees) | touching(toes) | (touching(hands) - {h}),
                                 com=lambda: np.array([*centroid(list(knees) + list(hands)), thigh]), quat=quat_quad, q=qq, T=0.6, lift=0.06))
    if "fall" in stages:       # kneel → all fours is a controlled fall: both hands reach their spots as the body tips over the knees
        prim.append(dict(kind="fall", limbs=list(hands), targets=lambda: [hand_target(kb) for kb in knees], support=lambda: set(knees) | touching(toes) | touching(hands),
                         com=lambda: np.array([*np.mean([support_polygon(m, d, floor, [kb]).mean(axis=0) * 0.5 + hand_target(kb)[:2] * 0.5 for kb in knees], axis=0), thigh]),
                         quat=quat_quad, q=qq, T=0.6, lift=0.05))
    if "square" in stages:     # COM into the four-point support at the quadruped height
        prim.append(dict(kind="shift", support=lambda: set(knees) | touching(hands), com=lambda: np.array([*centroid(list(knees) + list(hands)), thigh]),
                         quat=quat_quad, q=qq, done=lambda err, vc: err < 0.02 and vc < 0.1, timeout=2.0))
    if "sitback" in stages:
        prim.append(dict(kind="shift", support=lambda: set(knees) | touching(hands) | touching(toes),
                         com=lambda: np.array([*knee_toe_strip(m, d, floor, knees, toes, shank).mean(axis=0), Z_SIT * h0]), quat=quat_kneel, q=qk,
                         done=lambda err, vc: err < 0.02 and vc < 0.1, timeout=2.0))
    if "rise" in stages:
        prim.append(dict(kind="shift", support=lambda: set(knees) | set(toes),
                         com=lambda: np.array([*knee_toe_strip(m, d, floor, knees, toes, shank).mean(axis=0), Z_KNEEL * h0]), quat=quat_kneel, q=qk,
                         done=lambda err, vc: False, timeout=2.0))
    rec = None
    if record:
        from ubal.rec import Recorder
        rec = Recorder(dt, dict(kind="getup_wbc_seq", start=start, stages=list(stages)))
    every = max(1, int(round(CTRL_DT / dt))); k, t_phase, tr = 0, 0.0, []
    ctl.stance = set(knees) | touching(hands); ctl.quat_ref = quat_start.copy(); swing_t0 = None
    Jc = np.zeros((3, m.nv)); T_END = horizon or (sum(max(p.get("timeout", 0), (p.get("T") or 0) + 0.5) for p in prim) + 4.0 * len(prim)); T_ph = T_RAMP; T_sw = T_RAMP
    err = 0.0; c_hold = None
    for s in range(int(T_END / dt)):
        t = s * dt
        if s % every == 0:
            mujoco.mj_forward(m, d); ph = prim[k]
            if s == 0 or (t == t_phase):
                T_ph = (ph["T"] or T_RAMP) if ph["kind"] == "fall" else ramp_time(c_start, (ph["com"]() if "com" in ph else c_start), quat_start, ph["quat"])
            a = min(1.0, (t - t_phase) / T_ph)
            ctl.q_ref = q_start + a * (ph["q"] - q_start); ctl.quat_ref = slerp(quat_start, ph["quat"], a)
            sup = ph["support"]()
            if ph["kind"] == "fall":
                ctl.stance = sup
                if swing_t0 is None:          # launch: both hands at once; T None = paced like the lean (quasi-static), else the fall's own time
                    c_goal = ph["com"](); T_fall = ph["T"] or max(T_RAMP, ramp_time(c_start, c_goal, quat_start, ph["quat"]), 
                                                                   max(float(np.linalg.norm(tg - d.xpos[b])) for b, tg in zip(ph["limbs"], ph["targets"]())) / V_LIMB)
                    swing_t0 = t; T_sw = T_fall; T_ph = T_fall
                    ctl.swings = [dict(body=b, ref=(lambda tt, r=swing_ref(d.xpos[b], tg, T_fall, ph["lift"]), t0=t: r(tt - t0)), quat=d.xquat[b].copy())
                                  for b, tg in zip(ph["limbs"], ph["targets"]())]
                    c_goal = ph["com"](); c_hold = c_goal.copy()
                    tr.append(("fall", round(t, 2)))
                ctl.com_ref = c_start + a * (c_hold - c_start)
                down = touching(ph["limbs"])
                ctl.swings = [sw for sw in ctl.swings if sw["body"] not in down]     # a hand that has landed is support, not swing
                done = (len(down) == len(ph["limbs"]) and t - swing_t0 > 0.5 * T_sw) or t - swing_t0 > T_sw + 2.0
                if done and len(down) < len(ph["limbs"]):
                    tr.append(("reach-timeout", round(t, 2), len(down)))
                if done:
                    ctl.swings = []; swing_t0 = None; refresh_points()
            elif ph["kind"] == "shift":
                ctl.swing = None; c_goal = ph["com"]()
                ctl.com_ref = c_start + a * (c_goal - c_start); ctl.stance = sup
                mujoco.mj_jacSubtreeCom(m, d, Jc, 0); vc = float(np.linalg.norm((Jc @ d.qvel)[:2]))
                err = float(np.linalg.norm(d.subtree_com[0][:2] - c_goal[:2]))
                done = (ph["done"](err, vc) and t - t_phase > T_ph) or t - t_phase > max(ph["timeout"], T_ph + 0.5)
            else:
                limb = ph["limb"]; ctl.stance = sup - {limb}
                if swing_t0 is None:
                    g = ph["com"]() if "com" in ph else None
                    c_goal = np.array([*inside_target(sup - {limb}, goal=g), (g[2] if g is not None else float(d.subtree_com[0][2]))])   # toward the goal, as far as the support holds
                    c_hold = c_goal.copy()
                else:
                    c_goal = c_hold
                ctl.com_ref = c_start + a * (c_goal - c_start)
                keep = arm_of.get(next(iter((sup - {limb}) & set(hands)), None))        # the planted arm keeps its joints
                if keep is not None:
                    ctl.q_ref = np.where(keep, q_start, ctl.q_ref)
                if swing_t0 is None and ("com" in ph or float(np.linalg.norm(d.subtree_com[0][:2] - c_goal[:2])) < 0.03 or t - t_phase > 1.0):
                    T_sw = max(ph["T"], T_ph)                     # the limb is paced with the lean it belongs to
                    swing_t0 = t; ref = swing_ref(d.xpos[limb], ph["target"](), T_sw, ph["lift"])
                    ctl.swing = dict(body=limb, ref=lambda tt, ref=ref, t0=t: ref(tt - t0), quat=d.xquat[limb].copy())
                    tr.append(("swing", round(t, 2), (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, limb) or "")))
                landed = swing_t0 is not None and t - swing_t0 > 0.5 * T_sw and limb in touching([limb])
                done = landed or (swing_t0 is not None and t - swing_t0 > T_sw + 0.5) or (t - t_phase > T_ph + 2.0)
                if done:
                    ctl.swing = None; swing_t0 = None; refresh_points()
            if done and k < len(prim) - 1:
                k += 1; t_phase = t; q_start, c_start, quat_start = d.qpos[R["qad"]].copy(), d.subtree_com[0].copy(), d.xquat[torso].copy()
                tr.append(("->" + prim[k]["kind"], round(t, 2), round(err, 3)))
            ctl.tick(d, t)
        backemf_all(m, d, R); mujoco.mj_step(m, d)
        if rec: rec.step(d, s, t)
        if s % int(float(os.environ.get("TRACE_DT", "0.5")) / dt) == 0:
            parts = sorted((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").replace("_link", "").replace("left_", "L").replace("right_", "R")
                           for b in {int(m.geom_bodyid[int(d.contact[i].geom1 if int(d.contact[i].geom2) in floor else d.contact[i].geom2)])
                                     for i in range(d.ncon) if int(d.contact[i].geom1) in floor or int(d.contact[i].geom2) in floor})
            fz = {}
            if getattr(ctl, "x", None) is not None:
                for i, (b, _) in enumerate(ctl.points):
                    nm = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").replace("_link", "").replace("left_", "L").replace("right_", "R")
                    fz[nm] = round(float(ctl.x[m.nv + 3 * i + 2] * ctl.FS), 0)
            hp = d.xpos[hands[0]]
            tr.append((round(t, 2), k, prim[k]["kind"], "z", round(float(d.subtree_com[0][2]) / h0, 2), "up", round(_up(d, torso), 2),
                       "cx", round(float(d.subtree_com[0][0]), 3), "ref", round(float(ctl.com_ref[0]), 3), ctl.stats["fail"], "+".join(parts), fz,
                       "Lhand", (round(float(hp[0]), 2), round(float(hp[2]), 2)), "sat", round(float(np.mean(np.abs(d.ctrl[R["aid"]]) >= 0.98 * R["tau"])), 2)))
    mujoco.mj_jacSubtreeCom(m, d, Jc, 0); v = float(np.linalg.norm(Jc @ d.qvel))
    z = float(d.subtree_com[0][2]) / h0; up = float(_up(d, torso))
    out = dict(start=start, stages=list(stages), dt=dt, z_frac=round(z, 3), up=round(up, 3), v=round(v, 3), qp_fail=ctl.stats["fail"], phase_end=k,
               kneel=bool(z >= 0.6 and up >= 0.85 and v < 0.2), trace=tr)
    if rec: rec.save(record, **{k_: out[k_] for k_ in ("kneel", "z_frac", "up")})
    print("GETUP_SEQ", json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "seq":
        sequence(float(a[1]) if len(a) > 1 else 1e-3, record=os.environ.get("REC_NPZ"), start=os.environ.get("GETUP_START", "RQH073"),
                 stages=tuple(a[2].split(",")) if len(a) > 2 else ("square", "sitback", "rise"))
    elif a[0] == "rise":
        rise(float(a[1]) if len(a) > 1 else 1e-3, record=os.environ.get("REC_NPZ"), hold_points=not (len(a) > 2 and a[2] == "body"),
             start=os.environ.get("GETUP_START", "RQH073"))


