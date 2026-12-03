"""W3 port: engine/nleg.py (+ nleg_sim.py) behind the body spec.

engine/nleg.py is NOT edited. register(body_id) puts the body in NL.ROBOTS and installs a dispatcher on NL.load / NL._spec that, for a
registered ext body, builds the plant from the spec instead of the hard-coded Go2 entry. The port of NL.load below keeps its statement
order and dict layout; it differs only where the spec supplies what the Go2 path hard-coded:
  * model path  -> body.mjcf (vendored menagerie);  keyframe -> body.keyframe (name or "#i");
  * foot geoms  -> support.foot_geoms (names) or support.foot_bodies (the body's lowest sphere contact geom at the keyframe);
  * rated speed -> body.rated_speed (CITED/DECLARED); missing -> ValueError, or OM_OFF = 1e6 rad/s with allow_missing_speed=True (OVERSPEED
                   disclosed off; +inf would make nleg_sim's (|w| - om)/(0.1 om) NaN);
  * servos      -> position/velocity/general actuators on leg joints are converted to gain-1 torque motors at the gear-aware rating
                   (W3 Go2 is already gain-1 motors: no-op), recorded in S["converted"].
Identity: for unitree_go2 the plant, body_spec, predict and a replayed W3 gait must equal the legacy "Go2" route (tests/bodies/test_bodies_nleg.py).
Unmet preconditions are listed by requirements(), never silently patched.
"""
import contextlib, math, os
import numpy as np, mujoco
from engine import nleg as NL
from . import spec as SP, mjcf as X

_EXT = {}                      # body_id -> dict(body, allow_missing_speed)
_ORIG = dict(load=NL.load, _spec=NL._spec)
OM_OFF = 1.0e6                 # 'no rated speed' stand-in: gate effectively off (finite: nleg_sim divides by 0.1 om)
LABELS = ("FL", "FR", "RL", "RR")   # engine.nleg.classify (report-only gait labels) needs these leg names
J = mujoco.mjtObj


def _foot_geom(m, d, body_name):
    b = mujoco.mj_name2id(m, J.mjOBJ_BODY, body_name)
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    sph = [g for g in gs if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    if not sph: return None
    return min(sph, key=lambda g: d.geom_xpos[g][2])


def _key_id(m, kf):
    if kf is None: return -1
    if isinstance(kf, str) and kf.startswith("#"): return int(kf[1:]) if int(kf[1:]) < m.nkey else -1
    return mujoco.mj_name2id(m, J.mjOBJ_KEY, kf)


def _rating(m, a):
    r = X.actuator_row(m, a)
    return r["rated"], r


def resolve(body, m):
    """Foot geom ids (in declared order) from the spec, at the keyframe pose."""
    d = mujoco.MjData(m); k = _key_id(m, body.keyframe)
    if k >= 0: mujoco.mj_resetDataKeyframe(m, d, k)
    mujoco.mj_forward(m, d)
    if body.foot_geoms: return [mujoco.mj_name2id(m, J.mjOBJ_GEOM, n) for n in body.foot_geoms]
    return [_foot_geom(m, d, n) for n in body.foot_bodies]


def requirements(body_id, allow_missing_speed=False):
    """List of unmet W3 preconditions (empty = portable)."""
    b = SP.get(body_id); out = []
    if b.base_type != "floating": out.append(f"base {b.base_type}: W3 needs a floating base")
    if b.support_mode != "legged": out.append(f"support {b.support_mode}: W3 needs legged")
    m = mujoco.MjModel.from_xml_path(b.mjcf)
    if not [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]: out.append("no world floor plane")
    if _key_id(m, b.keyframe) < 0: out.append(f"no keyframe ({b.keyframe!r}): W3 starts and builds the planar spec at a keyframe")
    fg = resolve(b, m)
    if len(fg) < 2: out.append("fewer than 2 feet")
    base = [int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    for i, g in enumerate(fg):
        nm = (b.foot_geoms or b.foot_bodies)[i]
        if g is None or g < 0: out.append(f"foot {nm}: no (sphere) contact geom"); continue
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_SPHERE: out.append(f"foot {nm}: geom not a sphere (W3 uses the sphere radius)")
        chain = _chain(m, int(m.geom_bodyid[g]), base[0]) if base else []
        for j in chain:
            acts = [a for a in range(m.nu) if m.actuator_trnid[a][0] == j and m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT]
            jn = mujoco.mj_id2name(m, J.mjOBJ_JOINT, j)
            if not acts: out.append(f"{jn}: unactuated leg joint"); continue
            rated, row = _rating(m, acts[0])
            if rated is None: out.append(f"{jn}: no force limit (no rating)")
            if abs(m.actuator_gear[acts[0]][0]) != 1: out.append(f"{jn}: gear {m.actuator_gear[acts[0]][0]} (W3 assumes ctrl = joint torque)")
            if b.speed_for(jn) is None and not allow_missing_speed: out.append(f"{jn}: no rated speed in spec")
        sag = [j for j in chain if abs(m.jnt_axis[j][1]) > 0.9]
        if len(sag) < 2: out.append(f"foot {nm}: {len(sag)} sagittal (local-y) hinges, W3 needs 2")
    return out


def _chain(m, b, base):
    chain = []; bb = b
    while bb != base and bb > 0:
        js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == bb and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        chain = js + chain; bb = int(m.body_parentid[bb])
    return chain


def leg_labels(m, b, gids, base):
    """Declared names if they are already FL/FR/RL/RR (Go2: identity), else quadrupeds get FL/FR/RL/RR from the base-frame foot position at
    the keyframe (x > 0 front, y > 0 left); other leg counts keep their declared names (classify then labels 'other')."""
    names = list(b.foot_geoms or b.foot_bodies)
    if set(names) == set(LABELS) or len(gids) != 4: return names
    d = mujoco.MjData(m); k = _key_id(m, b.keyframe)
    if k >= 0: mujoco.mj_resetDataKeyframe(m, d, k)
    mujoco.mj_forward(m, d); R = d.xmat[base].reshape(3, 3)
    p = [R.T @ (d.geom_xpos[g] - d.xpos[base]) for g in gids]
    lab = [("F" if q[0] > 0 else "R") + ("L" if q[1] > 0 else "R") for q in p]
    if sorted(lab) != sorted(LABELS): raise ValueError(f"{b.id}: foot positions do not give one FL/FR/RL/RR each: {lab}")
    return lab


def legacy_spec(body_id):
    """The dict NL._spec would return (foot_geoms, keyframe, omega), for code that reads S['spec']."""
    E = _EXT[body_id]; b = E["body"]
    om = {k: (v["value"] if isinstance(v, dict) else v) for k, v in b.rated_speed.items()}
    return dict(robot=body_id, foot_geoms=list(b.foot_geoms or b.foot_bodies), keyframe=b.keyframe, omega=om,
                source=f"bodyspec ext {b.path}", allow_missing_speed=E["allow_missing_speed"])


def load_ext(robot, dt):
    """Port of NL.load for a registered ext body (same statements, spec-supplied inputs)."""
    E = _EXT[robot]; b = E["body"]; sp = legacy_spec(robot)
    m = mujoco.MjModel.from_xml_path(b.mjcf); m.opt.timestep = dt
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    base = [int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    floor = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE][0]
    legs = []; converted = []; nospeed = []
    gids = resolve(b, m); labels = leg_labels(m, b, gids, base)
    for fname, gid, lab in zip(sp["foot_geoms"], gids, labels):
        bb0 = int(m.geom_bodyid[gid]); chain = _chain(m, bb0, base)
        aid = [[a for a in range(m.nu) if m.actuator_trnid[a][0] == j and m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT][0] for j in chain]
        names = [mujoco.mj_id2name(m, J.mjOBJ_JOINT, j) for j in chain]
        om = []
        for n in names:
            v = b.speed_for(n)
            if v is None:
                if not E["allow_missing_speed"]: raise ValueError(f"no rated speed declared for {n}")
                nospeed.append(n); om.append(OM_OFF)
            else: om.append(float(v["value"] if isinstance(v, dict) else v))
        sag = [i for i, j in enumerate(chain) if abs(m.jnt_axis[j][1]) > 0.9]
        tau = []
        for a in aid:
            r, row = _rating(m, a)
            if r is None: raise ValueError(f"actuator {mujoco.mj_id2name(m, J.mjOBJ_ACTUATOR, a)}: no torque limit (no silent fallback)")
            tau.append(r)
        legs.append(dict(name=lab, src_name=fname, geom=gid, body=bb0, jnt=chain, names=names, dof=[int(m.jnt_dofadr[j]) for j in chain],
                         qad=[int(m.jnt_qposadr[j]) for j in chain], aid=aid, tau=np.array(tau),
                         om=np.array(om), sag=sag, rng=np.array([m.jnt_range[j] for j in chain])))
    for L in legs:                                                    # torque motors at the (gear-aware) rating
        for a, t in zip(L["aid"], L["tau"]):
            if not (m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE and m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
                    and m.actuator_gainprm[a][0] == 1 and m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_NONE):
                converted.append(mujoco.mj_id2name(m, J.mjOBJ_ACTUATOR, a))
                m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED; m.actuator_gainprm[a] = 0; m.actuator_gainprm[a][0] = 1
                m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE; m.actuator_biasprm[a] = 0; m.actuator_dyntype[a] = mujoco.mjtDyn.mjDYN_NONE
                m.actuator_ctrllimited[a] = 1
            m.actuator_ctrlrange[a] = [-t, t]; m.actuator_forcerange[a] = [-t, t]; m.actuator_forcelimited[a] = 1
    S = dict(robot=robot, m=m, base=base, floor=floor, legs=legs, M=float(sum(m.body_mass)), spec=sp, dt=dt, key=_key_id(m, b.keyframe))
    S["dofs"] = np.array(sum([L["dof"] for L in legs], [])); S["qads"] = np.array(sum([L["qad"] for L in legs], []))
    S["aids"] = np.array(sum([L["aid"] for L in legs], [])); S["tau"] = np.concatenate([L["tau"] for L in legs]); S["om"] = np.concatenate([L["om"] for L in legs])
    S["foot_geoms"] = set(L["geom"] for L in legs); S["robot_geoms"] = set(g for g in range(m.ngeom) if m.geom_bodyid[g] != 0)
    S["converted"] = converted; S["no_rated_speed"] = nospeed
    return S


def _load(robot, dt):
    return load_ext(robot, dt) if robot in _EXT else _ORIG["load"](robot, dt)


def _spec(robot):
    return legacy_spec(robot) if robot in _EXT else _ORIG["_spec"](robot)


def register(body_id, allow_missing_speed=False, strict=True):
    """Make NL / nleg_sim treat body_id like the Go2 entry. Returns the list of unmet preconditions (raises if strict and any)."""
    unmet = requirements(body_id, allow_missing_speed)
    if unmet and strict: raise ValueError(f"{body_id}: W3 preconditions unmet: {unmet}")
    b = SP.get(body_id); _EXT[body_id] = dict(body=b, allow_missing_speed=allow_missing_speed)
    NL.ROBOTS[body_id] = dict(mjcf=b.mjcf, spec=None, ext=body_id)
    NL.load = _load; NL._spec = _spec
    return unmet


@contextlib.contextmanager
def results_dir(path):
    """Redirect NL.RES (predict() writes prediction_<robot>.json there; nleg_sim.Ctx reads it) away from results/movements/W3_quadruped."""
    old = NL.RES; os.makedirs(path, exist_ok=True); NL.RES = path
    try: yield path
    finally: NL.RES = old
