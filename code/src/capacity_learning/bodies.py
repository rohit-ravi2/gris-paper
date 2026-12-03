"""Program A pilot: a family of G1 plants with hidden parameters, and low-energy probes the body runs on itself.

What is what (stated, per the directive):
  known to the simulator  — everything: the stock G1 model and the hidden draws below (the simulator integrates them)
  hidden from the learner — the draws (limb mass scales, floor friction, actuator gain, torso payload); the learner
                            sees only proprioception (qpos, qvel), the commanded torque, and the next state
  randomised              — the same draws, sampled per body from the ranges in draw()
  not hardware knowledge  — all of it; nothing here was measured on a G1

Plants are built by copying the nominal model in memory (deepcopy) and editing masses, inertias and the floor
friction pairs; the actuator gain is a multiplier on the commanded torque before the rating clip. The stock files
are never written.

Probes: a joint PD servo at 1 kHz (part of the plant, known to the learner: kp = rated torque per 0.5 rad, kd =
0.1 kp) tracks a joint target; the action the learner sees is the target q* at 50 Hz (a zero-order hold of the
torque at 50 Hz is unstable for the light wrist joints, so the servo is the actuator and the target is the command).
Probes are the settled pose plus small sinusoidal target offsets, 1 s each. Recorded per control step: x_t = (qpos,
qvel), u_t = q*, and x_{t+1}; the nominal model's one-step prediction from (x_t, u_t) with the same servo is
computed at training time (dynamics.py). The hidden actuator gain multiplies the servo torque before the rating clip.

Usage: PYTHONPATH=src python -m capacity_learning.bodies gen [n_bodies] [seed]
Files: results/unified/learn/bodies/body_<i>.npz (compressed), bodies.json (the draws, kept beside the data — the
learner code never reads them except to score parameter identification).
"""
import copy
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402

OUT = RESULTS / "unified" / "learn" / "bodies"
CTRL_DT = 0.02          # 50 Hz control
PROBE_T = 1.0           # s per probe
GROUPS = {"left_leg": range(2, 8), "right_leg": range(8, 14), "trunk": [1, 14, 15, 16], "left_arm": range(17, 24),
          "right_arm": range(24, 31)}
PARAMS = ["m_left_leg", "m_right_leg", "m_trunk", "m_left_arm", "m_right_arm", "friction", "gain", "payload"]


def draw(rng):
    p = {f"m_{g}": float(rng.uniform(0.8, 1.2)) for g in GROUPS}
    p["friction"] = float(rng.uniform(0.4, 1.0))
    p["gain"] = float(rng.uniform(0.7, 1.0))
    p["payload"] = float(rng.uniform(0.0, 4.0))
    return p


def nominal():
    from wbc.run import make
    S, facts, R, _ = make("G1", 1e-3, {})
    return S, facts, R


def apply(m0, facts, p):
    """A hidden-parameter plant: a deep copy of the nominal model with the draws applied in memory."""
    m = copy.deepcopy(m0)
    for g, bodies in GROUPS.items():
        s = p[f"m_{g}"]
        for b in bodies:
            m.body_mass[b] *= s
            m.body_inertia[b] *= s
    torso = facts["torso"]
    mt = float(m.body_mass[torso])
    m.body_mass[torso] = mt + p["payload"]
    m.body_inertia[torso] *= (mt + p["payload"]) / mt     # payload spread like the torso's own mass (an approximation)
    floor = facts["floor"]
    m.geom_friction[floor, 0] = p["friction"]
    for k in range(m.npair):
        if floor in (int(m.pair_geom1[k]), int(m.pair_geom2[k])):
            m.pair_friction[k, :2] = p["friction"]
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    return m


class PD:
    """Joint PD about the settled pose; a probe adds a target offset. kp: rated torque at 0.5 rad of error."""

    def __init__(self, R, q_hold):
        self.R, self.q_hold = R, q_hold
        self.kp = R["tau"] / 0.5
        self.kd = 0.1 * self.kp

    def u(self, d, offset):
        q, qd = d.qpos[self.R["qad"]], d.qvel[self.R["dof"]]
        return self.kp * (self.q_hold + offset - q) - self.kd * qd


def _jidx(R, m, names):
    jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in R["jnt"]]
    return [jn.index(n) for n in names]


def probes(R, m):
    """name -> offset(t) over the 29 actuated joints (rad)."""
    J = lambda *names: _jidx(R, m, names)  # noqa: E731
    sin = lambda t, f=1.0: np.sin(2 * np.pi * f * t)  # noqa: E731
    half = lambda t: np.sin(np.pi * t)  # noqa: E731

    def mk(spec):
        def f(t):
            o = np.zeros(len(R["jnt"]))
            for idx, amp, wave in spec:
                for i in idx:
                    o[i] += amp * wave(t)
            return o
        return f
    return {
        "hold": mk([]),
        "left_arm_pitch": mk([(J("left_shoulder_pitch_joint"), 0.3, sin)]),
        "right_arm_pitch": mk([(J("right_shoulder_pitch_joint"), 0.3, sin)]),
        "arms_abduct": mk([(J("left_shoulder_roll_joint"), 0.2, half), (J("right_shoulder_roll_joint"), -0.2, half)]),
        "weight_shift": mk([(J("left_ankle_roll_joint", "right_ankle_roll_joint"), 0.04, lambda t: sin(t, 0.5)),
                            (J("left_hip_roll_joint", "right_hip_roll_joint"), -0.04, lambda t: sin(t, 0.5))]),
        "squat": mk([(J("left_hip_pitch_joint", "right_hip_pitch_joint"), -0.12, half),
                     (J("left_knee_joint", "right_knee_joint"), 0.24, half),
                     (J("left_ankle_pitch_joint", "right_ankle_pitch_joint"), -0.12, half)]),
        "trunk_yaw": mk([(J("waist_yaw_joint"), 0.2, sin)]),
        "trunk_pitch": mk([(J("waist_pitch_joint"), 0.1, sin)]),
    }


def probes_v2(R, m):
    """The 8 pilot probes plus 4 designed to separate the confounds (trunk mass vs payload, friction):
    forward_lean — slow ankle-pitch ramp (the whole body leans, torso vs pelvis lever arms differ);
    one_leg_lift — weight to the left foot (ankle/hip roll), then the right leg lifts (hip pitch / knee);
    ankle_roll_slip — both ankles roll the feet onto an edge, loading the tangential direction;
    arms_swing_2hz — both arms at 2 Hz, 0.4 rad: higher energy on the arm inertia and the gain."""
    base = probes(R, m)
    J = lambda *names: _jidx(R, m, names)  # noqa: E731
    half = lambda t: np.sin(np.pi * t)  # noqa: E731
    ramp = lambda t: min(1.0, t / 0.3)  # noqa: E731

    def mk(spec):
        def f(t):
            o = np.zeros(len(R["jnt"]))
            for idx, amp, wave in spec:
                for i in idx:
                    o[i] += amp * wave(t)
            return o
        return f
    base.update({
        "forward_lean": mk([(J("left_ankle_pitch_joint", "right_ankle_pitch_joint"), -0.06, half)]),
        "one_leg_lift": mk([(J("left_ankle_roll_joint", "right_ankle_roll_joint"), 0.06, ramp),
                            (J("left_hip_roll_joint", "right_hip_roll_joint"), -0.06, ramp),
                            (J("right_hip_pitch_joint"), -0.35, lambda t: half(max(0.0, (t - 0.3) / 0.7))),
                            (J("right_knee_joint"), 0.7, lambda t: half(max(0.0, (t - 0.3) / 0.7)))]),
        "ankle_roll_slip": mk([(J("left_ankle_roll_joint", "right_ankle_roll_joint"), 0.15, half)]),
        "arms_swing_2hz": mk([(J("left_shoulder_pitch_joint", "right_shoulder_pitch_joint"), 0.4, lambda t: np.sin(4 * np.pi * t))]),
    })
    return base


def servo_step(m, d, R, pd, target, gain, every):
    """One control step: the 1 kHz PD servo tracks `target` for `every` physics steps; `gain` is the hidden multiplier."""
    from wbc.model import backemf_all
    for _ in range(every):
        d.ctrl[R["aid"]] = np.clip(gain * pd.u(d, target - pd.q_hold), -R["tau"], R["tau"])
        backemf_all(m, d, R)
        mujoco.mj_step(m, d)


def run_probe(m, R, q0, v0, offset_fn, gain, every):
    """Returns X (n+1, nq+nv), U (n, nu) joint targets q*, and whether the body stayed up."""
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    d.qvel[:] = v0
    mujoco.mj_forward(m, d)
    pd = PD(R, q0[R["qad"]])
    n = int(round(PROBE_T / CTRL_DT))
    X, U = [np.concatenate([d.qpos, d.qvel])], []
    for k in range(n):
        target = pd.q_hold + offset_fn(k * CTRL_DT)
        U.append(target.copy())
        servo_step(m, d, R, pd, target, gain, every)
        X.append(np.concatenate([d.qpos, d.qvel]))
    up = float(d.xmat[1].reshape(3, 3)[2, 2]) > 0.9 and d.qpos[2] > 0.5
    return np.array(X), np.array(U), up


def gen(n_bodies=20, seed=0, version=1):
    out = OUT if version == 1 else OUT / f"v{version}"
    out.mkdir(parents=True, exist_ok=True)
    S, facts, R = nominal()
    m0 = S["m"]
    every = int(round(CTRL_DT / float(m0.opt.timestep)))
    rng = np.random.default_rng(seed)
    draws = []
    P = probes(R, m0) if version == 1 else probes_v2(R, m0)
    for i in range(n_bodies):
        p = draw(rng)
        m = apply(m0, facts, p)
        Xs, Us, names, ups = [], [], [], []
        for name, fn in P.items():
            X, U, up = run_probe(m, R, S["q_settled"], S["v_settled"], fn, p["gain"], every)
            Xs.append(X), Us.append(U), names.append(name), ups.append(up)
        np.savez_compressed(out / f"body_{i}.npz", X=np.stack(Xs), U=np.stack(Us), probes=np.array(names), up=np.array(ups))
        draws.append(dict(i=i, up=int(sum(ups)), **p))
        print("BODY", i, {k: round(v, 3) for k, v in p.items()}, "up", sum(ups), "/", len(ups), flush=True)
    (out / "bodies.json").write_text(json.dumps(dict(seed=seed, params=PARAMS, groups={k: list(v) for k, v in GROUPS.items()},
                                                    ctrl_dt=CTRL_DT, probe_t=PROBE_T, bodies=draws), indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "gen":
        gen(int(a[1]) if len(a) > 1 else 20, int(a[2]) if len(a) > 2 else 0, int(a[3]) if len(a) > 3 else 1)
