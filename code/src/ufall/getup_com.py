"""L3 executor with the COM as a task (Rohit 2026-11-11: the human get-up is a fixed CONTACT sequence — all fours →
one foot forward → chest off the hands onto that leg → the back leg up → stand — and the movement between those
supports should be derived, not scripted).

What is specified: the support sequence, as sets of body parts; each support polygon is read from the body's own
contact geometry at run time (the floor contacts of those parts). What is derived: the COM path (a virtual force pulls
the COM over the NEXT support's polygon through the COM Jacobian, τ = J_comᵀ F, on top of a joint PD that shapes the
limbs), and the switching (a phase advances when the COM projection is inside the next polygon and the body is quiet).
No joint trajectory is authored; the keyframes only shape the limbs (here: the held kneel, derived in cycle g).

Stage test (first positive control): RQH073 all-fours → held kneel. Phase 0: hold the all-fours posture, pull the COM
over the knee–toe strip. Phase 1: PD toward the held kneel's joints with the COM task still on. The plain PD rise
without the COM task ended sitting low at both dt (cycle3/l3_kneel_rise_pc.py); this is the same rise with the task.
Usage: PYTHONPATH=src python -m ufall.getup_com rise [dt]      REC_NPZ=<path> records a clip."""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from ufall.oracle import load, SNAP  # noqa: E402
from wbc.model import backemf_all  # noqa: E402
from wbc.run import _up  # noqa: E402

PARTS = {"knee": "{s}_knee_link", "toe": "{s}_ankle_roll_link", "hand": "{s}_wrist_yaw_link", "foot": "{s}_ankle_roll_link"}


class ComTask:
    """Virtual force on the COM, realised through the actuated joints: τ = J_com[:, dof]ᵀ F."""

    def __init__(self, m, R, h0):
        self.m, self.R = m, R
        M = float(m.body_subtreemass[0]); g = abs(float(m.opt.gravity[2]))
        self.kp = M * g / 0.05                       # one body weight per 5 cm of COM error (no new constant: BW and the foot scale)
        self.kd = 2.0 * np.sqrt(self.kp * M)
        self.J = np.zeros((3, m.nv))

    def torque(self, d, c_ref):
        """c_ref: (x, y) or (x, y, z); a z component adds a lift force on the COM (the height is the task, not a posture)."""
        mujoco.mj_jacSubtreeCom(self.m, d, self.J, 0)
        k = len(c_ref); c = d.subtree_com[0][:k]; v = (self.J @ d.qvel)[:k]
        F = self.kp * (np.asarray(c_ref) - c) - self.kd * v
        return (self.J[:k][:, self.R["dof"]]).T @ F, float(np.linalg.norm(c[:2] - c_ref[:2])), float(np.linalg.norm(v[:2]))


E_CAP = 0.3      # rad: beyond this the orientation torque saturates at kp·E_CAP instead of growing with the error


class OriTask:
    """Virtual torque on the torso toward a target up-vector (world z), realised through the actuated joints."""

    def __init__(self, m, R, torso, h0):
        self.m, self.R, self.torso = m, R, torso
        M = float(m.body_subtreemass[0]); g = abs(float(m.opt.gravity[2]))
        self.kp = M * g * h0                          # the gravity toppling stiffness of the standing body, per radian
        self.kd = 2.0 * np.sqrt(self.kp * M * h0 * h0 / 3.0)
        self.Jp, self.Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def torque(self, d, up_ref):
        Rm = d.xmat[self.torso].reshape(3, 3); up = Rm[:, 2]
        e = np.cross(up, np.asarray(up_ref, float))     # rotation axis·angle that brings up onto up_ref
        n = float(np.linalg.norm(e))
        if n > E_CAP:                                     # the task is a stiffness near the target, a bounded torque far from it
            e = e * (E_CAP / n)
        mujoco.mj_jacBody(self.m, d, self.Jp, self.Jr, self.torso)
        w = self.Jr @ d.qvel
        T = self.kp * e - self.kd * w
        return (self.Jr[:, self.R["dof"]]).T @ T, float(np.linalg.norm(e))


def bodies(m, parts):
    out = []
    for p in parts:
        for s in ("left", "right"):
            out.append(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, PARTS[p].format(s=s)))
    return out


def support_polygon(m, d, floor, body_ids):
    """Floor-contact points of the given bodies (xy), or each body's lowest collision geom if it is not touching."""
    pts = []
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
        rg = g2 if g1 in floor else (g1 if g2 in floor else None)
        if rg is not None and int(m.geom_bodyid[rg]) in body_ids:
            pts.append(c.pos[:2].copy())
    if not pts:
        for b in body_ids:
            pair = set(int(x) for x in m.pair_geom1) | set(int(x) for x in m.pair_geom2)
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g] or g in pair)]
            if gs:
                g = min(gs, key=lambda g: d.geom_xpos[g][2]); pts.append(d.geom_xpos[g][:2].copy())
    return np.asarray(pts)


T_RAMP = 1.0       # s: a reference moves from the present state to its goal over this time (quasi-static tracking)
Z_KNEEL = 0.62     # the held kneel's COM height fraction (cycle g, l3_kneel_geom3)


def knee_toe_strip(m, d, floor, knees, ankles, shank):
    """The support a kneel rests on, from the body's own geometry: each knee's floor contact (or its lowest point) and
    the toe end of the shin laid flat behind it (shank length along the knee→ankle direction, projected to the floor).
    Attached to the knees in contact, not to the free feet, so the target cannot run away with the legs."""
    pts = []
    toes_down = len(support_polygon(m, d, floor, ankles)) > 0 and any(
        int(m.geom_bodyid[int(d.contact[i].geom1)]) in ankles or int(m.geom_bodyid[int(d.contact[i].geom2)]) in ankles for i in range(d.ncon))
    reach = shank if toes_down else 0.3 * shank     # contact-indexed: the strip grows to the toes once the toes are down
    for kb, ab in zip(knees, ankles):
        kp = support_polygon(m, d, floor, [kb]).mean(axis=0)
        u = (d.xpos[ab][:2] - d.xpos[kb][:2]); n = np.linalg.norm(u)
        u = u / n if n > 1e-6 else np.array([-1.0, 0.0])
        pts.append(kp); pts.append(kp + reach * u)
    return np.asarray(pts)


def rise(dt=1e-3, theta=0.2, record=None, mode="pd", lift=False):
    """mode: pd = one PD on all joints + COM task · soft = legs/trunk at theta 1.0 during the shift · gc = during the
    shift the legs/trunk get gravity compensation + damping only (no posture), arms keep the PD; the COM task on top."""
    L = load("RQH073", dt); S, R, facts = L["S"], L["R"], L["facts"]; m = S["m"]; torso = facts["torso"]
    floor = {facts["floor"]} | {facts[k] for k in ("bar", "stair") if facts.get(k, -1) >= 0}
    d = mujoco.MjData(m); d.qpos[:] = L["snap"]["qpos"]; d.qvel[:] = L["snap"]["qvel"]; mujoco.mj_forward(m, d)
    h0 = float(L["snap"]["h0"]); qk = np.load(SNAP / "RKNEEL_0.001.npz")["qpos"][R["qad"]]
    q0 = d.qpos[R["qad"]].copy(); kp = R["tau"] / theta; task = ComTask(m, R, h0); ori = OriTask(m, R, torso, h0)
    up0 = d.xmat[torso].reshape(3, 3)[:, 2].copy()
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or "" for j in R["jnt"]]
    arm = np.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in names])
    kp_soft = np.where(arm, kp, R["tau"] / 1.0)
    strip = bodies(m, ["knee", "toe"]); knees, ankles = bodies(m, ["knee"]), bodies(m, ["toe"])
    shank = float(np.linalg.norm(d.xpos[ankles[0]] - d.xpos[knees[0]]))
    rec = None
    if record:
        from ubal.rec import Recorder
        rec = Recorder(dt, dict(kind="getup_com_rise"))
    phase, t_phase, tr = 0, 0.0, []
    c_start = d.subtree_com[0].copy(); q_start = q0.copy()
    for s in range(int(4.0 / dt)):
        t = s * dt
        poly = knee_toe_strip(m, d, floor, knees, ankles, shank); c_goal = poly.mean(axis=0)
        if lift and phase == 1:
            c_goal = np.array([c_goal[0], c_goal[1], Z_KNEEL * h0])     # the shift phase leaves the height free (a sit-back lowers the COM)
        # quasi-static references: every target moves from where the body IS at the phase start to the goal over T_RAMP,
        # so the body tracks it statically instead of being flung at the goal (the executor law, not a gain)
        a = min(1.0, (t - t_phase) / T_RAMP) if mode == "task" else 1.0
        c_ref = c_start[:len(c_goal)] + a * (c_goal - c_start[:len(c_goal)])
        qa, qd = d.qpos[R["qad"]], d.qvel[R["dof"]]
        qt = (q_start + a * (qk - q_start)) if mode == "task" else (q0 if phase == 0 else qk)
        tau_c, err, vc = task.torque(d, c_ref)
        if phase == 0 and mode == "soft":
            u = kp_soft * (qt - qa) - 0.05 * kp_soft * qd + tau_c
        elif mode == "task":
            # priorities by construction: COM and torso orientation at task gains; posture only weak (theta 1.0) + damping
            tau_o, e_o = ori.torque(d, np.array([0.0, 0.0, 1.0]))      # the trunk comes up as the body sits back
            u = (R["tau"] / 1.0) * (qt - qa) - 0.05 * kp * qd + d.qfrc_bias[R["dof"]] + tau_c + tau_o
        elif phase == 0 and mode == "gc":
            bias = d.qfrc_bias[R["dof"]]
            u = np.where(arm, kp * (qt - qa) - 0.05 * kp * qd, bias - 0.05 * kp * qd) + tau_c
        else:
            u = kp * (qt - qa) - 0.05 * kp * qd + tau_c
        d.ctrl[R["aid"]] = np.clip(u, -R["tau"], R["tau"])
        if phase == 0 and ((err < 0.02 and vc < 0.1 and t - t_phase > T_RAMP) or t - t_phase > 2.0):
            phase, t_phase = 1, t; c_start = d.subtree_com[0].copy(); q_start = d.qpos[R["qad"]].copy()
            tr.append(("switch", round(t, 2), round(err, 3)))
        backemf_all(m, d, R); mujoco.mj_step(m, d)
        if rec: rec.step(d, s, t)
        if s % int(0.5 / dt) == 0:
            parts = set()
            for i in range(d.ncon):
                c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
                rg = g2 if g1 in floor else (g1 if g2 in floor else None)
                if rg is not None: parts.add((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[rg])) or "").replace("_link", "").replace("left_", "L").replace("right_", "R"))
            sat = float(np.mean(np.abs(d.ctrl[R["aid"]]) >= 0.999 * R["tau"]))
            dx = float(d.subtree_com[0][0] - c_ref[0])          # + = COM in front of the strip centre (robot faces +x)
            tr.append((round(t, 1), round(float(d.subtree_com[0][2]) / h0, 2), round(_up(d, torso), 2), round(dx, 3), round(sat, 2), "+".join(sorted(parts))))
    J = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, d, J, 0); v = float(np.linalg.norm(J @ d.qvel))
    z = float(d.subtree_com[0][2]) / h0; up = float(_up(d, torso))
    out = dict(mode=mode, lift=lift, dt=dt, theta=theta, z_frac=round(z, 3), up=round(up, 3), v=round(v, 3), kneel=bool(z >= 0.6 and up >= 0.85 and v < 0.2), trace=tr)
    if rec: rec.save(record, **{k: out[k] for k in ("kneel", "z_frac", "up")})
    print("GETUP_COM", json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "rise":
        rise(float(a[1]) if len(a) > 1 else 1e-3, record=os.environ.get("REC_NPZ"), mode=a[2] if len(a) > 2 else "pd", lift=len(a) > 3 and a[3] == "lift")
