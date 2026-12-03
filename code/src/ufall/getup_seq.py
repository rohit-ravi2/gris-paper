"""L3, contact-sequenced get-up with derived postures (no search). From a rest state (R* snapshot) the body goes through
support configurations, each a posture written from geometry (right angles put hands and knees under shoulders and
hips), each phase advancing when its support set is in contact and the body is quiet, or after a timeout.
  P0 prone      : roll chest-down and bring hips/knees/arms toward the quadruped posture
  P1 quadruped  : hands and knees under the trunk (hip −90°, knee 90°, shoulder −90°, elbow 0); support = 2 hands + 2 knees
  P2 half-kneel : the near leg swings forward and plants its foot; support = that foot + the far knee (+ hands)
  P3 squat      : the far foot comes under, hands leave the floor; support = both feet
  P4 stand      : the settled standing posture, joint PD, then quiet
G1 signs (checked by forward kinematics 2026-11-09): hip_pitch − = flexion, knee + = flexion, ankle_pitch − = dorsiflexion,
shoulder_pitch − = flexion (arm forward/up), shoulder_roll + = abduction (left), elbow + = flexion, hip_roll + = abduction (left).
Usage: PYTHONPATH=src python -m ufall.getup_seq run <RID> [dt] [montage]"""
import json, os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import mujoco
from movement_law.paths import RESULTS
from ufall.oracle import load

HORIZON = float(os.environ.get("GETUP_HORIZON", "6.0"))
TIMEOUT = float(os.environ.get("GETUP_TIMEOUT", "1.5"))
THETA = float(os.environ.get("GETUP_THETA", "0.3"))      # PD: kp = tau/THETA rad, kd = 0.05 kp
QUIET_V = 0.15

# postures as (near, far) legs/arms; values in rad; 'both' applies to both sides
def postures(q_stand, jn):
    P = {}
    base = {n: 0.0 for n in jn}
    def mk(**kw):
        q = dict(base)
        for k, v in kw.items():
            q[k] = v
        return q
    # P0/P1 quadruped: hip −90°, knee 90°, ankle plantar (toes back), shoulder −90°, elbow 0, wrists 0
    quad = mk(**{f"{s}_hip_pitch_joint": -1.57 for s in ("near", "far")}, **{f"{s}_knee_joint": 1.57 for s in ("near", "far")},
              **{f"{s}_ankle_pitch_joint": 0.4 for s in ("near", "far")}, **{f"{s}_shoulder_pitch_joint": -1.57 for s in ("near", "far")},
              **{f"{s}_elbow_joint": 0.0 for s in ("near", "far")}, **{f"{s}_shoulder_roll_joint": 0.3 for s in ("near", "far")})
    P["prone"] = dict(quad); P["prone"]["near_shoulder_pitch_joint"] = -2.6; P["prone"]["near_hip_roll_joint"] = 0.6   # top arm overhead, top leg over → rolls chest-down
    P["quad"] = quad
    hk = dict(quad); hk["near_hip_pitch_joint"] = -2.0; hk["near_knee_joint"] = 1.6; hk["near_ankle_pitch_joint"] = -0.4; hk["near_hip_roll_joint"] = 0.4
    hk["far_hip_pitch_joint"] = -0.6; hk["far_knee_joint"] = 1.7
    hk["near_shoulder_pitch_joint"] = -1.2; hk["far_shoulder_pitch_joint"] = -1.2
    P["halfkneel"] = hk
    sq = {n: 0.0 for n in jn}
    for s in ("near", "far"):
        sq[f"{s}_hip_pitch_joint"] = -2.0; sq[f"{s}_knee_joint"] = 2.4; sq[f"{s}_ankle_pitch_joint"] = -0.6; sq[f"{s}_shoulder_pitch_joint"] = -0.8; sq[f"{s}_elbow_joint"] = 0.8
    P["squat"] = sq
    P["stand"] = {n: float(v) for n, v in zip(jn, q_stand)}
    return P

PHASES = [("prone", ("hands", 1)), ("quad", ("quad", 0)), ("halfkneel", ("nearfoot", 0)), ("squat", ("feet", 0)), ("stand", None)]


class SeqGetUp:
    def __init__(self, m, d, R, facts, q_stand):
        self.m, self.R, self.facts = m, R, facts
        Rt = d.xmat[facts["torso"]].reshape(3, 3)
        self.s = 1.0 if float(Rt[:, 1][2]) <= 0 else -1.0          # left side down → near = left
        self.near, self.far = ("left", "right") if self.s > 0 else ("right", "left")
        adr2j = {int(m.jnt_qposadr[j]): j for j in range(m.njnt)}
        self.jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, adr2j[a]) for a in R["qad"]]
        self.P = postures(np.asarray(q_stand)[R["qad"]], self.jn)
        self.kp = R["tau"] / THETA
        self.k, self.t_phase = 0, None
        self.log = []
        self.floor = {facts["floor"]} | {facts[kk] for kk in ("bar", "stair") if facts.get(kk, -1) >= 0}
        self.bodies = {b: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in
                       ["left_wrist_yaw_link", "right_wrist_yaw_link", "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link"]}

    def target(self, name):
        P = self.P[name]
        q = np.zeros(len(self.jn))
        for i, n in enumerate(self.jn):
            if name == "stand":
                q[i] = P[n]; continue
            key = n.replace(self.near + "_", "near_").replace(self.far + "_", "far_")
            v = P.get(key, P.get(n, 0.0))
            # roll/yaw joints of the far (right-mirrored) side flip sign; near side as written (left = +abduction)
            if (n.endswith("roll_joint") or n.endswith("yaw_joint")) and n.startswith("right_"):
                v = -v
            if n.startswith("waist_") and n != "waist_pitch_joint":
                v = v * self.s
            lo, hi = self.m.jnt_range[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
            q[i] = float(np.clip(v, lo, hi))
        return q

    def contacts(self, d):
        touching = set()
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
            rg = g2 if g1 in self.floor else (g1 if g2 in self.floor else None)
            if rg is None:
                continue
            b = int(self.m.geom_bodyid[rg])
            nm = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            for key in ("wrist", "knee", "ankle", "elbow", "shoulder", "hip", "torso", "pelvis"):
                if key in nm:
                    touching.add(("left_" if nm.startswith("left") else "right_" if nm.startswith("right") else "") + key)
        return touching

    def satisfied(self, cond, touching):
        kind, _ = cond
        n, f = self.near, self.far
        if kind == "hands":
            return any(f"{s}_wrist" in touching or f"{s}_elbow" in touching for s in (n, f))
        if kind == "quad":
            return sum(f"{s}_wrist" in touching for s in (n, f)) >= 1 and sum(f"{s}_knee" in touching for s in (n, f)) >= 2
        if kind == "nearfoot":
            return f"{n}_ankle" in touching
        if kind == "feet":
            return f"{n}_ankle" in touching and f"{f}_ankle" in touching
        return True

    def torque(self, d, t):
        if self.t_phase is None:
            self.t_phase = t
        name, cond = PHASES[self.k]
        if self.k < len(PHASES) - 1:
            touching = self.contacts(d)
            J = np.zeros((3, self.m.nv)); mujoco.mj_jacSubtreeCom(self.m, d, J, 0); v = float(np.linalg.norm(J @ d.qvel))
            done = self.satisfied(cond, touching) and v < QUIET_V and t - self.t_phase > 0.3
            if done or t - self.t_phase >= TIMEOUT:
                self.log.append(dict(phase=name, t=round(t, 3), by="contact" if done else "timeout", touching=sorted(touching), z=round(float(d.subtree_com[0][2]), 3)))
                self.k += 1; self.t_phase = t
                name, cond = PHASES[self.k]
        q, qd = d.qpos[self.R["qad"]], d.qvel[self.R["dof"]]
        return self.kp * (self.target(name) - q) - 0.05 * self.kp * qd


def run(rid, dt=1e-3, montage=False):
    from wbc.run import _up, _bad_contact, TH
    from wbc.model import backemf_all
    L = load(rid, dt); S, facts, R, sn = L["S"], L["facts"], L["R"], L["snap"]; m = S["m"]
    d = mujoco.MjData(m); d.qpos[:] = sn["qpos"]; d.qvel[:] = sn["qvel"]; mujoco.mj_forward(m, d)
    ctl = SeqGetUp(m, d, R, facts, S["q_settled"]); h0 = float(sn["h0"])
    n = int(round(HORIZON / dt)); qs = []; torso = facts["torso"]
    up_m, z_m, v_m, bad = 1.0, 9.0, 0.0, 0
    Jc = np.zeros((3, m.nv))
    for s in range(n):
        t = s * dt
        d.ctrl[R["aid"]] = np.clip(ctl.torque(d, t), -R["tau"], R["tau"]); backemf_all(m, d, R); mujoco.mj_step(m, d)
        if not np.isfinite(d.qvel).all():
            print("DIVERGED", t); break
        if montage and s % int(round(1 / 30 / dt)) == 0: qs.append(d.qpos.copy())
        if t >= HORIZON - TH["quiet_s"]:
            mujoco.mj_jacSubtreeCom(m, d, Jc, 0); v_m = max(v_m, float(np.linalg.norm(Jc @ d.qvel)))
            up_m = min(up_m, _up(d, torso)); z_m = min(z_m, float(d.subtree_com[0][2])); bad += _bad_contact(m, d, facts, TH["contact_n"])
    ok = bad == 0 and v_m < TH["v_max"] and up_m >= TH["up_end"] and z_m >= TH["h_frac"] * h0
    out = dict(id=rid, dt=dt, ok=bool(ok), phase_end=PHASES[ctl.k][0], up=round(up_m, 3), z_frac=round(z_m / h0, 3), v=round(v_m, 3), bad_steps=int(bad), log=ctl.log, side=ctl.s)
    print("SEQ", json.dumps(out), flush=True)
    if montage:
        from PIL import Image, ImageDraw
        ren = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.distance = 2.6; cam.elevation = -15; cam.azimuth = 120
        ts = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, HORIZON - 0.1]; W, H = 280, 210
        sheet = Image.new("RGB", (W * len(ts), H + 18), "white"); dr = ImageDraw.Draw(sheet)
        for j, tt in enumerate(ts):
            i = min(len(qs) - 1, int(tt * 30)); d.qpos[:] = qs[i]; mujoco.mj_forward(m, d); cam.lookat[:] = d.subtree_com[0]; ren.update_scene(d, cam)
            sheet.paste(Image.fromarray(ren.render()).resize((W, H)), (j * W, 18)); dr.text((j * W + 4, 2), f"t={tt:.1f}s z/h0={float(d.subtree_com[0][2]) / h0:.2f}", fill="black")
        outd = RESULTS / "unified" / "renders" / "l3"; outd.mkdir(parents=True, exist_ok=True)
        p = outd / f"{rid}_seq_{dt:g}.png"; sheet.save(p); print("MONTAGE", p)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        os.environ.setdefault("MUJOCO_GL", "egl")
        run(a[1], float(a[2]) if len(a) > 2 else 1e-3, montage=(len(a) > 3))
