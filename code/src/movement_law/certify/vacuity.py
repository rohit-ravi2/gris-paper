"""Vacuity test: a skill's goal must FAIL when the skill's own controller is replaced by a null controller.

A goal that a do-nothing controller also satisfies certifies nothing about the skill. Two declared nulls (constants are part of
this module's version, VACUITY_VERSION):
  ctrl0  freeze the controls the initial state carries (keyframe ctrl, else zeros): position servos hold their initial setpoints,
         motors and thrusters stay at their initial command.
  hold   servo every joint-transmission actuator to its joint's initial position (position servos: setpoint = gear * q0; motors:
         PD at q0 with kp = 0.5 * |force limit| / 0.05 rad, kd = 0.1 * kp * 0.1 s), other transmissions as ctrl0.
A skill PASSES the vacuity test (is non-vacuous) when its goal fails under every null on the same body, scene, seed and
perturbation. Software screen only; it changes no certificate, threshold or prereg."""
import numpy as np

VACUITY_VERSION = "1"
NULLS = ("ctrl0", "hold")


def _null_ctrl0(m, d, ep):
    c0 = np.array(d.ctrl, float)
    def ctl(m, d): d.ctrl[:] = c0
    return ctl


def _null_hold(m, d, ep):
    import mujoco as mj
    c0 = np.array(d.ctrl, float); rows = []
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) != int(mj.mjtTrn.mjTRN_JOINT): continue
        j = int(m.actuator_trnid[a, 0]); jt = int(m.jnt_type[j])
        if jt not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)): continue
        qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]); g = float(m.actuator_gear[a, 0]) or 1.0
        servo = abs(float(m.actuator_biasprm[a, 1])) > 0
        if m.actuator_forcelimited[a]: F = float(max(abs(m.actuator_forcerange[a, 0]), abs(m.actuator_forcerange[a, 1])))
        elif m.actuator_ctrllimited[a]: F = float(max(abs(m.actuator_ctrlrange[a, 0]), abs(m.actuator_ctrlrange[a, 1]))) * abs(g) * max(float(m.actuator_gainprm[a, 0]), 1.0)
        else: F = 50.0
        kp = 0.5 * F / 0.05; kd = 0.1 * kp * 0.1
        rows.append((a, qa, va, float(d.qpos[qa]), g, servo, kp, kd))
    def ctl(m, d):
        d.ctrl[:] = c0
        for a, qa, va, q0, g, servo, kp, kd in rows:
            if servo: u = g * q0
            else: u = (kp * (q0 - d.qpos[qa]) - kd * d.qvel[va]) / (g * max(float(m.actuator_gainprm[a, 0]), 1e-9))
            if m.actuator_ctrllimited[a]: u = float(np.clip(u, m.actuator_ctrlrange[a, 0], m.actuator_ctrlrange[a, 1]))
            d.ctrl[a] = u
    return ctl


FACTORIES = {"ctrl0": _null_ctrl0, "hold": _null_hold}


def vacuity(body, skill, params=None, dt=1e-3, seed=0, perturbation="nominal", nulls=NULLS):
    """{'skill': ok under the skill controller, 'nulls': {name: ok}, 'non_vacuous': every null fails, 'verified': skill passes and
    non-vacuous}. Each run is one single episode (a dev screen, not a certification run)."""
    from movement_law.runner import run_episode
    kw = dict(params=params, dt=dt, seed=seed, perturbation=perturbation)
    r = run_episode(body, skill, **kw); r.pop("_trace", None)
    out = dict(body=r["body"], skill=r["skill"], skill_ok=r["ok"], skill_reasons=r["reasons"][:2], nulls={}, null_reasons={}, vacuity_version=VACUITY_VERSION)
    if r.get("backend") == "engine.v1" or r.get("construction_error"):
        out.update(non_vacuous=None, verified=False); return out
    for n in nulls:
        rn = run_episode(body, skill, controller_factory=FACTORIES[n], **kw)
        out["nulls"][n] = bool(rn["ok"]); out["null_reasons"][n] = rn["reasons"][:1]
    out["non_vacuous"] = not any(out["nulls"].values())
    out["verified"] = bool(out["skill_ok"] and out["non_vacuous"])
    return out
