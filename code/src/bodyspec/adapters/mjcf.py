"""Derive a body description from a compiled MuJoCo model (bodies-dev, 2026-11-23).

Everything here is READ from the MJCF; nothing is typed per body. The spec file (spec/bodies/<id>/body.yaml) only names
what the model cannot say (which body is the robot root, which geoms are feet, which effectors exist, cited speeds).

Actuator rule (the one place this differs from the legacy branch_i.stock_tau):
  transmission-space limit = actuator-force limit x |gear|.  MuJoCo applies force = gain*ctrl (+bias), clamped to
  forcerange, and the transmission maps it through `gear`. stock_tau ignores gear, which is exact for every legacy body
  (G1/H1/Go2: gear 1) but under-reports Cassie by 16-50x (gear 16/25/50). Both numbers are kept: `rated` (this rule) and
  `legacy_stock` (stock_tau-equivalent); `gear_mismatch` flags the difference. No silent fallback: an actuator with no
  declared limit gets rated=None and a flag.

Control classes (from gain/bias type and params):
  motor     gain fixed, bias none            ctrl is a force/torque command
  position  bias affine, biasprm[1] < 0      servo: force = kp*(ctrl - length) - kv*velocity
  velocity  bias affine, biasprm[1] = 0, biasprm[2] < 0
  muscle    gain/bias muscle                 (not supported by any construction; reported)
  general   anything else
Transmission classes: joint | tendon | site (thrust / body-frame wrench) | body (adhesion) | slidercrank.
An actuator on a site whose gear has a force part is `thrust` (schema extension, see BODIES_BUILD_LOG).
"""
import numpy as np


def _mj():
    import mujoco
    return mujoco


def nm(m, kind, i):
    mj = _mj(); return mj.mj_id2name(m, getattr(mj.mjtObj, "mjOBJ_" + kind), i)


def nid(m, kind, name):
    mj = _mj(); return mj.mj_name2id(m, getattr(mj.mjtObj, "mjOBJ_" + kind), name)


JT = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}
TRN = {0: "joint", 1: "jointinparent", 2: "slidercrank", 3: "tendon", 4: "site", 5: "body"}


def _plugin_name(m, p):
    """Best-effort engine-plugin name for plugin instance p. The compiled mjModel does not carry plugin names or config keys, so this is a
    DECLARED HEURISTIC: an actuator plugin instance with exactly 5 config values is taken to be 'mujoco.pid' (its documented config is
    kp, ki, kd, slewmax, imax; it is MuJoCo's only first-party actuator plugin). Anything else -> None (control class 'general')."""
    adr = list(m.plugin_attradr) + [len(m.plugin_attr)]
    raw = bytes(m.plugin_attr[adr[p]:adr[p + 1]]).split(b"\0")
    vals = [v for v in raw if v]
    try: [float(v) for v in vals]
    except ValueError: return None
    return "mujoco.pid" if len(vals) == 5 else None


def control_class(m, a):
    mj = _mj()
    g, b = int(m.actuator_gaintype[a]), int(m.actuator_biastype[a])
    if int(m.actuator_plugin[a]) >= 0: return "pid" if _plugin_name(m, int(m.actuator_plugin[a])) == "mujoco.pid" else "general"
    if g == int(mj.mjtGain.mjGAIN_MUSCLE) or b == int(mj.mjtBias.mjBIAS_MUSCLE): return "muscle"
    if g == int(mj.mjtGain.mjGAIN_FIXED) and b == int(mj.mjtBias.mjBIAS_NONE): return "motor"
    if g == int(mj.mjtGain.mjGAIN_FIXED) and b == int(mj.mjtBias.mjBIAS_AFFINE):
        b1, b2 = float(m.actuator_biasprm[a][1]), float(m.actuator_biasprm[a][2])
        if b1 < 0: return "position"
        if b1 == 0 and b2 < 0: return "velocity"
    return "general"


def transmission(m, a):
    t = TRN.get(int(m.actuator_trntype[a]), f"trn{int(m.actuator_trntype[a])}")
    return "joint" if t == "jointinparent" else t


def actuator_kind(m, a):
    """Physical actuator type for the schema: torque | position | velocity | thrust | wrench | muscle | adhesion | general."""
    tr, cc = transmission(m, a), control_class(m, a)
    if tr == "site":
        return "thrust" if np.linalg.norm(m.actuator_gear[a][:3]) > 0 else "wrench"
    if tr == "body": return "adhesion"
    if cc == "motor": return "torque"
    if cc == "pid": return "position"
    return cc


def force_limit(m, a):
    """Actuator-force limit (actuator units, before gear) and its provenance; (None, reason) if the model declares none."""
    mj = _mj(); lims = []
    if m.actuator_forcelimited[a]:
        lims.append((float(max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1]))), "MJCF actuator forcerange"))
    if (int(m.actuator_biastype[a]) == int(mj.mjtBias.mjBIAS_NONE) and int(m.actuator_gaintype[a]) == int(mj.mjtGain.mjGAIN_FIXED)
            and m.actuator_ctrllimited[a]):
        lims.append((float(max(abs(m.actuator_ctrlrange[a][0]), abs(m.actuator_ctrlrange[a][1]))*abs(m.actuator_gainprm[a][0])),
                     "MJCF motor ctrlrange x gain"))
    if not lims: return None, "model declares no force limit"
    return min(lims)


def actuator_row(m, a):
    tr = transmission(m, a); kind = actuator_kind(m, a); cc = control_class(m, a)
    tid = int(m.actuator_trnid[a][0]); gear = np.array(m.actuator_gear[a], float)
    f, src = force_limit(m, a)
    row = dict(index=a, name=nm(m, "ACTUATOR", a) or f"actuator{a}", transmission=tr, kind=kind, control=cc,
               gear=[round(float(x), 6) for x in gear], ctrlrange=[float(x) for x in m.actuator_ctrlrange[a]] if m.actuator_ctrllimited[a] else None,
               kp=float(m.actuator_gainprm[a][0]) if cc in ("position", "velocity") else None,
               kv=float(-m.actuator_biasprm[a][2]) if cc in ("position", "velocity") else None,
               force_limit=f, force_limit_src=src, flags=[])
    target = None
    if tr == "joint":
        target = nm(m, "JOINT", tid); j = tid
        rated = None if f is None else f*abs(gear[0])
        if m.jnt_actfrclimited[j] and m.jnt_actfrcrange[j][1] > 0:
            jl = float(max(abs(m.jnt_actfrcrange[j][0]), abs(m.jnt_actfrcrange[j][1])))
            if rated is None or jl < rated: rated, src = jl, "MJCF joint actuatorfrcrange"
        row.update(target=target, target_type=JT[int(m.jnt_type[j])], rated=rated, rated_units="N m" if int(m.jnt_type[j]) == 3 else "N",
                   rated_src=None if rated is None else f"DERIVED: {src}" + ("" if abs(gear[0]) == 1 else f" x gear {gear[0]:g}"))
        legacy = [] if f is None else [f]
        if m.jnt_actfrclimited[j] and m.jnt_actfrcrange[j][1] > 0: legacy.append(float(m.jnt_actfrcrange[j][1]))
        row["legacy_stock"] = min(legacy) if legacy else None
        if row["legacy_stock"] is not None and rated is not None and abs(row["legacy_stock"] - rated) > 1e-9*max(1, rated):
            row["flags"].append(f"gear_mismatch: legacy stock_tau {row['legacy_stock']:g} vs gear-aware {rated:g}")
    elif tr == "tendon":
        target = nm(m, "TENDON", tid)
        row.update(target=target, target_type="tendon", rated=None if f is None else f*abs(gear[0]), rated_units="N (tendon)",
                   rated_src=None if f is None else f"DERIVED: {src} x gear {gear[0]:g}", legacy_stock=f)
    elif tr == "site":
        target = nm(m, "SITE", tid)
        fz = float(np.linalg.norm(gear[:3])); tz = float(np.linalg.norm(gear[3:]))
        cmax = float(max(abs(m.actuator_ctrlrange[a][0]), abs(m.actuator_ctrlrange[a][1]))) if m.actuator_ctrllimited[a] else None
        lim = f if f is not None else (cmax*abs(m.actuator_gainprm[a][0]) if cmax is not None else None)
        row.update(target=target, target_type="site", rated_force=None if lim is None else lim*fz, rated_moment=None if lim is None else lim*tz,
                   rated=None if lim is None else lim*max(fz, tz), rated_units="N / N m (site wrench)",
                   rated_src=None if lim is None else "DERIVED: MJCF ctrlrange x gain x |gear| (site)", legacy_stock=None,
                   unidirectional=bool(m.actuator_ctrllimited[a] and m.actuator_ctrlrange[a][0] >= 0))
    else:
        row.update(target=str(tid), target_type=tr, rated=None if f is None else f, rated_units="actuator units",
                   rated_src=None if f is None else f"DERIVED: {src}", legacy_stock=None)
    if row["rated"] is None: row["flags"].append("no declared limit (TG-1 cannot grade this actuator from the model)")
    if kind == "muscle": row["flags"].append("muscle actuator: unsupported by every construction")
    return row


def subtree(m, root):
    out = []
    for b in range(m.nbody):
        x = b
        while x > 0 and x != root: x = int(m.body_parentid[x])
        if x == root and b != 0: out.append(b)
    return out


def robot_roots(m):
    """World children whose subtree holds at least one actuated joint or actuator site (candidate robot roots)."""
    act_bodies = set()
    for a in range(m.nu):
        tr = transmission(m, a); t = int(m.actuator_trnid[a][0])
        if tr == "joint": act_bodies.add(int(m.jnt_bodyid[t]))
        elif tr == "site": act_bodies.add(int(m.site_bodyid[t]))
        elif tr == "body": act_bodies.add(t)
        elif tr == "tendon":
            for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
                if int(m.wrap_type[w]) == int(_mj().mjtWrap.mjWRAP_JOINT): act_bodies.add(int(m.jnt_bodyid[int(m.wrap_objid[w])]))
    out = []
    for b in range(1, m.nbody):
        if int(m.body_parentid[b]) == 0 and any(x in act_bodies for x in subtree(m, b)): out.append(b)
    return out


def base_of(m, root):
    """floating (free joint on the root), planar (slide/hinge joints on the root chain to the world, i.e. a positioned base),
    or fixed (welded: no joint on the root). A root with exactly 3 slides + 3 hinges on independent axes is a 6-dof joint-chain
    floating base (2026-11-23) and reports "floating"."""
    js = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == root]
    if any(int(m.jnt_type[j]) == 0 for j in js): return "floating"
    sl = [j for j in js if int(m.jnt_type[j]) == 2]; hi = [j for j in js if int(m.jnt_type[j]) == 3]
    if len(js) == 6 and len(sl) == 3 and len(hi) == 3:        # 6-dof joint-chain root (biomech models, e.g. ms_human_700's pelvis
        A = np.array([m.jnt_axis[j] for j in sl]); H = np.array([m.jnt_axis[j] for j in hi])   # tx/ty/tz + tilt/list/rotation)
        if abs(np.linalg.det(A)) > 0.5 and abs(np.linalg.det(H)) > 0.5: return "floating"
    if js and all(int(m.jnt_type[j]) in (2, 3) for j in js): return "planar"
    return "fixed"


def tree(m, root):
    out = []
    for b in subtree(m, root):
        js = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == b]
        out.append(dict(body=nm(m, "BODY", b), parent=nm(m, "BODY", int(m.body_parentid[b])) if int(m.body_parentid[b]) else "world",
                        mass=round(float(m.body_mass[b]), 6),
                        joints=[dict(name=nm(m, "JOINT", j), type=JT[int(m.jnt_type[j])],
                                     range=[round(float(x), 6) for x in m.jnt_range[j]] if m.jnt_limited[j] else None) for j in js]))
    return out


def leaf_bodies(m, root):
    st = subtree(m, root); kids = {int(m.body_parentid[b]) for b in st}
    return [b for b in st if b not in kids]


def contact_geoms(m, root):
    return [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in set(subtree(m, root)) and (m.geom_contype[g] or m.geom_conaffinity[g])]


def chain_to(m, tip, root):
    """Actuated-or-not joint ids on the path root (exclusive) -> tip (inclusive), root first; free joints skipped."""
    out = []; b = tip
    while b > 0 and b != root:
        out = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == b and int(m.jnt_type[j]) != 0] + out
        b = int(m.body_parentid[b])
    return out + []


def actuated_joints(m):
    s = set()
    for a in range(m.nu):
        tr = transmission(m, a); t = int(m.actuator_trnid[a][0])
        if tr == "joint": s.add(t)
        elif tr == "tendon":
            for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
                if int(m.wrap_type[w]) == int(_mj().mjtWrap.mjWRAP_JOINT): s.add(int(m.wrap_objid[w]))
    return s


def total_mass(m, root): return float(sum(m.body_mass[b] for b in subtree(m, root)) + m.body_mass[root]*0)


def derive(m, root_name=None):
    """The model-derived half of a body description (JSON-able)."""
    roots = robot_roots(m)
    root = nid(m, "BODY", root_name) if root_name else (roots[0] if roots else 1)
    if root < 0: raise KeyError(f"root body {root_name} not in model")
    rows = [actuator_row(m, a) for a in range(m.nu)]
    kinds = {}
    for r in rows: kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    aj = actuated_joints(m)
    st = subtree(m, root)
    passive = [nm(m, "JOINT", j) for j in range(m.njnt) if int(m.jnt_bodyid[j]) in st and int(m.jnt_type[j]) != 0 and j not in aj]
    return dict(root_body=nm(m, "BODY", root), candidate_roots=[nm(m, "BODY", b) for b in roots], base=base_of(m, root),
                mass=round(float(sum(m.body_mass[b] for b in st)), 6), nq=int(m.nq), nv=int(m.nv), nu=int(m.nu),
                n_bodies=len(st), n_joints=sum(len(t["joints"]) for t in tree(m, root)), passive_joints=passive,
                actuator_kinds=kinds, actuators=rows, leaf_bodies=[nm(m, "BODY", b) for b in leaf_bodies(m, root)],
                n_contact_geoms=len(contact_geoms(m, root)), sites=[nm(m, "SITE", s) for s in range(m.nsite) if int(m.site_bodyid[s]) in st],
                keyframes=[nm(m, "KEY", k) for k in range(m.nkey)], n_equality=int(m.neq), n_tendon=int(m.ntendon),
                tree=tree(m, root))
