"""DAMAGED-JOINT SPEC (track B, 2026-10-20): a declared joint failure applied to the robot SPEC at load time.

The damage is DATA: a case table below, selected by the environment variable MOVEMENT_DAMAGE=<case>. It is applied in exactly two
places, both spec readers: robot_bound.RobotBody (the MJCF model + spec ratings every plant, settle and body_spec are built from)
and engine.sprint.rating_table (the published-rating table the planner and the plant clamp read). Nothing in the walking
construction is told which case is active; it reads the damaged ranges / ratings / damping like any other spec.

Cases (declared before any run, track B task text):
  knee_lock  : left knee locked at 0.3 rad. Joint range collapsed to [0.3, 0.3] (MuJoCo joint-limit constraint holds it); actuator
               off (rating 0 -> a 1e-3 N m floor so no ratio divides by zero; the plant's commanded torque is clamped to it).
  ankle_dead : left ankle-pitch actuator dead: rating -> 1e-3 N m (off); the joint is passive with DAMPING ONLY,
               damping 2.0 N m s/rad = the stock Menagerie G1 actuator's own velocity term (kv = 2, position-servo class); the stock
               scene_mjx joint damping is 0 and frictionloss 0.1 is kept.
  hip30      : left hip-pitch torque at 30 % of its rating: every rating column x 0.3 (published 88 -> 26.4 N m). Speed rating kept.
"""
import os
OFF = 1e-3
CASES = {
    "knee_lock": {"left_knee_joint": dict(range=(0.3, 0.3), tau_set=OFF)},
    "ankle_dead": {"left_ankle_pitch_joint": dict(tau_set=OFF, damping=2.0)},
    "hip30": {"left_hip_pitch_joint": dict(tau_scale=0.3)},
}
ROBOT = "G1"


def case():
    c = os.environ.get("MOVEMENT_DAMAGE", "")
    if c and c not in CASES: raise KeyError(f"unknown damage case {c!r}")
    return c or None


def _tau(rec_v, d):
    if "tau_set" in d: return d["tau_set"]
    return rec_v*d.get("tau_scale", 1.0)


def apply_robot_body(rb, spec_path):
    """Called in RobotBody.__init__ right after the model and spec load (before rb.J is built from them)."""
    c = case()
    if c is None or os.path.basename(spec_path).lower() != "g1.yaml": return
    import mujoco
    m = rb.m
    for jn, d in CASES[c].items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn); dof = int(m.jnt_dofadr[jid])
        if "range" in d: m.jnt_range[jid] = d["range"]; m.jnt_limited[jid] = 1
        if "damping" in d: m.dof_damping[dof] = d["damping"]
        rec = rb.spec["joints"][jn]
        for k in ("tau_max", "tau_max_peak", "tau_max_continuous"):
            if k in rec: rec[k] = dict(rec[k], value=_tau(float(rec[k]["value"]), d)) if isinstance(rec[k], dict) else _tau(float(rec[k]), d)
        if "range" in d and "range" in rec: rec["range"] = list(d["range"])
        if m.jnt_actfrclimited[jid]: m.jnt_actfrcrange[jid] = [-_tau(float(m.jnt_actfrcrange[jid][1]), d), _tau(float(m.jnt_actfrcrange[jid][1]), d)]
    rb.damage = c


def apply_table(robot, table):
    """Called by engine.sprint.rating_table on the published-rating table."""
    c = case()
    if c is None or robot != ROBOT: return table
    t = dict(table)
    for jn, d in CASES[c].items():
        if jn in t: t[jn] = _tau(t[jn], d)
    return t


def tag():
    c = case(); return f"_dmg-{c}" if c else ""
