"""W4 sim-uncertainty layer (2026-10-21): a hardware proxy that perturbs the TRUE PLANT while every controller keeps its nominal model.

Installed by importing this module BEFORE any module that captures mujoco.mj_step (e.g. engine.verify_h2_physics); it replaces
mujoco.mj_step with a wrapper. Outside an active window (activate()/wrap_active()) the wrapper calls the original step and nothing
else, so nominal runs are bit-identical. Inside the window, for every physics step:
  * mass      every robot body (pelvis and its descendants; payloads and task objects excluded): body_mass and body_inertia x k
  * fric      every geom's friction (sliding, torsional, rolling; and contact pairs) x k   -> floor, feet, finger pads and objects alike
  * solref    every geom's (and pair's) contact time constant set to tc (damping ratio kept; direct-stiffness solrefs left alone)
  * strength  every actuator's force limit (forcerange; all actuators of these plants are forcelimited) x k: a weaker motor
  * noise     (sigma_q, sigma_qd) i.i.d. Gaussian on every robot hinge/slide joint's qpos/qvel as the CONTROLLER reads it between steps;
              the physics always steps from the true state (restored before each step unless the caller overwrote that entry)
The model fields are swapped in for the step and restored right after it, so anything the controller computes from the model
(mj_forward / mj_inverse / mj_fullM / IK / cached scaffolds) uses the NOMINAL model: the controller does not know the perturbation.
Lag is not handled here: each pipeline's plant lag is set through its own PLANT_LAG / lag_plant hook (the controller keeps its
assumed lag). Caveats: body_subtreemass / invweights are not recomputed (only constraint regularisation sees nominal invweights);
gates that read joint qpos/qvel after a step read the noisy value (reported per failure reason)."""
import numpy as np, mujoco

_ORIG = mujoco.mj_step
C = dict(mass=1.0, fric=1.0, solref=None, strength=1.0, noise=None, seed=0)
ACTIVE = [False]
_MI = {}      # id(m) -> (m, info)
_DI = {}      # id(d) -> (d, state)
STATS = dict(steps=0, active_steps=0, models=0, solref_direct=0, robot_bodies=None, nominal_solref=None, nominal_fric=None)


def configure(**kw):
    for k, v in kw.items():
        assert k in C, k
        C[k] = v


def identity():
    return C["mass"] == 1.0 and C["fric"] == 1.0 and C["solref"] is None and C["strength"] == 1.0 and not C["noise"]


def _info(m):
    e = _MI.get(id(m))
    if e is not None and e[0] is m: return e[1]
    pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis"); rb = []
    if pel >= 0:
        for b in range(m.nbody):
            x = b
            while x > 0 and x != pel: x = int(m.body_parentid[x])
            if x == pel: rb.append(b)
    rb = np.array(rb, int); rbs = set(rb.tolist())
    jt = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in rbs and int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]
    I = dict(rb=rb, qad=np.array([int(m.jnt_qposadr[j]) for j in jt], int), dof=np.array([int(m.jnt_dofadr[j]) for j in jt], int))
    _MI[id(m)] = (m, I); STATS["models"] += 1
    STATS["robot_bodies"] = int(len(rb)); STATS["robot_joints"] = int(len(jt))
    STATS["nominal_solref"] = sorted({tuple(np.round(r, 5)) for r in np.asarray(m.geom_solref).tolist()})[:6]
    STATS["nominal_fric"] = sorted({tuple(np.round(r, 4)) for r in np.asarray(m.geom_friction).tolist()})[:6]
    STATS["forcelimited_all"] = bool(np.all(np.asarray(m.actuator_forcelimited) == 1)) if m.nu else None
    return I


def _rng(d):
    e = _DI.get(id(d))
    if e is None or e[0] is not d:
        e = (d, dict(rng=np.random.default_rng([int(C["seed"]), len(_DI) + 1]), true_q=None, true_v=None, noisy_q=None, noisy_v=None)); _DI[id(d)] = e
    return e[1]


def step(m, d, *a):
    STATS["steps"] += 1
    if not ACTIVE[0] or identity(): return _ORIG(m, d, *a)
    STATS["active_steps"] += 1
    I = _info(m); sv = []
    k = C["mass"]
    if k != 1.0 and len(I["rb"]):
        bm = m.body_mass[I["rb"]].copy(); bi = m.body_inertia[I["rb"]].copy(); sv += [("bm", bm), ("bi", bi)]
        m.body_mass[I["rb"]] = bm*k; m.body_inertia[I["rb"]] = bi*k
    if C["fric"] != 1.0:
        gf = m.geom_friction.copy(); sv.append(("gf", gf)); m.geom_friction[:] = gf*C["fric"]
        if m.npair: pf = m.pair_friction.copy(); sv.append(("pf", pf)); m.pair_friction[:] = pf*C["fric"]
    if C["solref"] is not None:
        gs = m.geom_solref.copy(); sv.append(("gs", gs)); pos = gs[:, 0] > 0; m.geom_solref[pos, 0] = C["solref"]; STATS["solref_direct"] = int((~pos).sum())
        if m.npair: ps = m.pair_solref.copy(); sv.append(("ps", ps)); m.pair_solref[ps[:, 0] > 0, 0] = C["solref"]
    if C["strength"] != 1.0:
        fr = m.actuator_forcerange.copy(); sv.append(("fr", fr)); m.actuator_forcerange[:] = fr*C["strength"]
    st = None
    if C["noise"] and len(I["qad"]):
        st = _rng(d); st["qad"], st["dof"] = I["qad"], I["dof"]
        if st["noisy_q"] is not None:          # restore the true state unless the caller overwrote the entry since the last step
            q = d.qpos[I["qad"]]; v = d.qvel[I["dof"]]
            d.qpos[I["qad"]] = np.where(q == st["noisy_q"], st["true_q"], q); d.qvel[I["dof"]] = np.where(v == st["noisy_v"], st["true_v"], v)
    try: _ORIG(m, d, *a)
    finally:
        for nm, x in sv:
            if nm == "bm": m.body_mass[I["rb"]] = x
            elif nm == "bi": m.body_inertia[I["rb"]] = x
            elif nm == "gf": m.geom_friction[:] = x
            elif nm == "pf": m.pair_friction[:] = x
            elif nm == "gs": m.geom_solref[:] = x
            elif nm == "ps": m.pair_solref[:] = x
            elif nm == "fr": m.actuator_forcerange[:] = x
    if st is not None:
        sq, sd = C["noise"]
        st["true_q"] = d.qpos[I["qad"]].copy(); st["true_v"] = d.qvel[I["dof"]].copy()
        st["noisy_q"] = st["true_q"] + sq*st["rng"].standard_normal(len(I["qad"])); st["noisy_v"] = st["true_v"] + sd*st["rng"].standard_normal(len(I["dof"]))
        d.qpos[I["qad"]] = st["noisy_q"]; d.qvel[I["dof"]] = st["noisy_v"]


def truth(d):
    """(qpos, qvel) TRUE state for gates/metrics (copies when noise is on, else d's own arrays): entries still holding the noisy
    reading written after the last step are replaced by the true values."""
    e = _DI.get(id(d))
    if e is None or e[0] is not d or e[1].get("noisy_q") is None: return d.qpos, d.qvel
    st = e[1]; q = d.qpos.copy(); v = d.qvel.copy(); qa, dv = st["qad"], st["dof"]
    q[qa] = np.where(q[qa] == st["noisy_q"], st["true_q"], q[qa]); v[dv] = np.where(v[dv] == st["noisy_v"], st["true_v"], v[dv]); return q, v


def wrap_active(mod, name):
    """mod.name runs with the perturbation active (the true-plant window); everything else (plant build, scaffold) is nominal."""
    f = getattr(mod, name)
    def g(*a, **k):
        ACTIVE[0] = True
        try: return f(*a, **k)
        finally: ACTIVE[0] = False
    setattr(mod, name, g); return g


mujoco.mj_step = step
