"""Actuator transmissions and the derived actuator table (mujoco imported lazily).

Joint actuators keep every legacy code path byte for byte; tendon actuators (Panda `actuator8` on tendon `split`, Shadow
`rh_A_*J0` on fixed tendons) get their own branch: limits from the actuator, servo targets in tendon length, effective
inertia from the tendon Jacobian."""
import numpy as np


def _mj():
    import mujoco
    return mujoco


def is_joint(m, a):
    mj = _mj(); return int(m.actuator_trntype[a]) in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT))


def is_tendon(m, a):
    return int(m.actuator_trntype[a]) == int(_mj().mjtTrn.mjTRN_TENDON)


def transmission(m, a):
    if is_joint(m, a): return "joint"
    if is_tendon(m, a): return "tendon"
    return f"trntype{int(m.actuator_trntype[a])}"


def joint_of(m, a):
    """Joint id of a joint actuator, -1 otherwise (never a tendon id mistaken for a joint)."""
    return int(m.actuator_trnid[a][0]) if is_joint(m, a) else -1


def tendon_of(m, a):
    return int(m.actuator_trnid[a][0]) if is_tendon(m, a) else -1


def dof_of(m, a):
    j = joint_of(m, a); return int(m.jnt_dofadr[j]) if j >= 0 else -1


def name_of(m, a):
    mj = _mj(); n = mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a)
    if n: return n
    j = joint_of(m, a)
    if j >= 0: return mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
    t = tendon_of(m, a)
    return (mj.mj_id2name(m, mj.mjtObj.mjOBJ_TENDON, t) or f"tendon{t}") if t >= 0 else f"actuator{a}"


def tendon_stock_limit(m, a):
    """Stock force limit of a TENDON actuator: the actuator's forcerange, and for a plain motor ctrlrange x gain.
    Units are N (tendon force); raises if the model declares none (no silent fallback, as branch_i.stock_tau)."""
    mj = _mj(); lims = []
    if m.actuator_forcelimited[a]: lims.append(float(max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1]))))
    if (m.actuator_biastype[a] == mj.mjtBias.mjBIAS_NONE and m.actuator_gaintype[a] == mj.mjtGain.mjGAIN_FIXED
            and m.actuator_ctrllimited[a]):
        lims.append(float(max(abs(m.actuator_ctrlrange[a][0]), abs(m.actuator_ctrlrange[a][1]))*abs(m.actuator_gainprm[a][0])))
    if not lims: raise ValueError(f"tendon actuator {a}: the model declares no force limit (no silent fallback)")
    return min(lims)


def tendon_servo_ctrlrange(m, a):
    t = tendon_of(m, a)
    return np.array(m.tendon_range[t]) if m.tendon_limited[t] else np.array([-10.0, 10.0])


def tendon_ieff(m, d, a, Minv):
    """Effective inertia along the tendon: 1 / (J Minv J^T) with J = d.ten_J[tendon] (after mj_forward)."""
    J = np.asarray(d.ten_J[tendon_of(m, a)], float)
    den = float(J @ Minv @ J)
    if den <= 0: raise ValueError(f"tendon actuator {a}: zero tendon Jacobian at this pose")
    return 1.0/den


def tendon_length(d, m, a): return float(d.ten_length[tendon_of(m, a)])


def actuator_table(m, body=None):
    """One row per actuator: name, transmission, joint/tendon, stock limit, and the spec's declared rated torque/speed,
    role and TG class (body = BodySpec or None). Rated torque precedence: spec row (CITED) > stock model limit."""
    import branch_i as BI   # stock_tau lives there (joint rule); imported lazily
    ov = body.actuator_overrides() if body is not None else {}
    rows = []
    for a in range(m.nu):
        nm = name_of(m, a); tr = transmission(m, a)
        try: stock = float(BI.stock_tau(m, a)) if tr == "joint" else tendon_stock_limit(m, a)
        except ValueError: stock = None
        jn = None
        if tr == "joint":
            mj = _mj(); jn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, joint_of(m, a))
        o = ov.get(nm) or (ov.get(jn) if jn else None) or {}
        rated = o.get("rated_torque", {}).get("value") if o.get("rated_torque") else stock
        rows.append(dict(index=a, name=nm, joint=jn, transmission=tr, stock_limit=stock,
                         rated=None if rated is None else float(rated),
                         rated_src=(o.get("rated_torque") or {}).get("src", "stock MJCF" if stock is not None else None),
                         rated_speed=(o.get("rated_speed") or {}).get("value"),
                         role=o.get("role", "other"), tg_class=o.get("tg_class", "graded")))
    return rows


def check_against_model(body, m):
    """Names the spec declares that the compiled model does not have (list of strings; empty = consistent)."""
    mj = _mj(); bad = []
    def has(kind, n): return mj.mj_name2id(m, kind, n) >= 0
    for n in (body.root_body, body.attitude_body): 
        if n and not has(mj.mjtObj.mjOBJ_BODY, n): bad.append(f"body {n}")
    for n in body.foot_bodies:
        if not has(mj.mjtObj.mjOBJ_BODY, n): bad.append(f"foot body {n}")
    for n in body.foot_geoms:
        if not has(mj.mjtObj.mjOBJ_GEOM, n): bad.append(f"foot geom {n}")
    for en, e in body.end_effectors.items():
        if e.get("body") and not has(mj.mjtObj.mjOBJ_BODY, e["body"]): bad.append(f"{en}.body {e['body']}")
        if e.get("site") and not has(mj.mjtObj.mjOBJ_SITE, e["site"]): bad.append(f"{en}.site {e['site']}")
        for j in e.get("closing_joints", []) or []:
            if not has(mj.mjtObj.mjOBJ_JOINT, j): bad.append(f"{en}.closing_joint {j}")
    for role, js in body.roles.items():
        for j in js:
            if not has(mj.mjtObj.mjOBJ_JOINT, j): bad.append(f"role {role} joint {j}")
    return bad
