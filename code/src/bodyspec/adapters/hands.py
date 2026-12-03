"""H5b port: engine/second_hand.py (and second_hand_peg.py, which imports it) behind the body spec.

engine/second_hand.py is NOT edited. register(body_id) writes SH.HANDS[body_id] from the spec, the same 5 registered names H5b used
(xml, palm, root, distal thumb/index/middle, wrist_pitch); everything else Reg derives from the MJCF as before.
Two things the legacy path did that the port cannot do against the vendored tree:
  * scene() writes scene_h5b_<hash>.xml BESIDE the hand xml (mesh paths are relative). The vendored menagerie must stay unedited, so the
    port points 'xml' at an overlay dir models/_derived/hands/<id>/ (gitignored): symlinks to every upstream file, and the hand xml is
    either a symlink (model already declares ratings: Shadow -> byte-identical, same scene hash) or a derived copy whose ONLY change is
    actuator forcerange from the spec's rated_torque (LEAP, Allegro: Menagerie leaves forcerange unlimited; Reg.rating would be inf).
  * predict()/search() write under SH.OUT (results/hands/H5b_second_hand); use results_dir() to redirect.
wrist_pitch: spec end_effectors.<hand>.wrist_pitch, else capability_hints.wrist_pitch, else None (as H5b's LEAP entry).
"""
import contextlib, os, re
import mujoco
from engine import second_hand as SH
from . import spec as SP

REPO = SP.REPO
DERIVED = os.path.join(REPO, "models", "_derived", "hands")
FINGERS = ("thumb", "index", "middle")


def hand_xml(body):
    """The hand file H5b loads (not the scene): the scene's <include>, or the mjcf itself."""
    p = body.mjcf; txt = open(p).read()
    inc = re.findall(r'<include\s+file="([^"]+)"', txt)
    return os.path.join(os.path.dirname(p), inc[0]) if inc and os.path.basename(p).startswith("scene") else p


def _effector(body):
    hs = [(n, e) for n, e in body.end_effectors.items() if e.get("kind") == "dex_hand"]
    if not hs: raise ValueError(f"{body.id}: no dex_hand end effector")
    return hs[0]


def overlay(body_id):
    """models/_derived/hands/<id>/: upstream files symlinked; the hand xml symlinked or rating-derived. Returns (xml path, applied ratings)."""
    b = SP.get(body_id); src = hand_xml(b); sdir = os.path.dirname(src); out = os.path.join(DERIVED, body_id); os.makedirs(out, exist_ok=True)
    for f in os.listdir(sdir):
        if f.startswith("scene_h5b_") or f == os.path.basename(src): continue
        dst = os.path.join(out, f)
        if not os.path.lexists(dst): os.symlink(os.path.join(sdir, f), dst)
    m = mujoco.MjModel.from_xml_path(src); applied = {}
    for a in range(m.nu):
        if m.actuator_forcelimited[a]: continue
        an = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT else ""
        r = b.torque_for(an) or b.torque_for(jn or an)
        if r is not None: applied[an] = float(r["value"])
    dst = os.path.join(out, os.path.basename(src))
    if not applied:
        if not os.path.lexists(dst): os.symlink(src, dst)
        return dst, applied
    sp = mujoco.MjSpec.from_file(src)
    for act in sp.actuators:
        if act.name in applied: act.forcelimited = 1; act.forcerange = [-applied[act.name], applied[act.name]]
    sp.compile(); xml = sp.to_xml()
    hdr = (f"<!-- DERIVED by bodyspec.adapters.hands from {os.path.relpath(src, REPO)} (vendored, unedited). Only change: actuator forcerange "
           f"= spec rated_torque ({os.path.relpath(b.path, REPO) if b.path else body_id}). Regenerated on register(). -->\n")
    if os.path.islink(dst): os.rename(dst, dst + ".symlink_attic")
    open(dst, "w").write(hdr + xml)
    return dst, applied


def entry(body_id):
    b = SP.get(body_id); _, e = _effector(b); dist = e.get("distal") or {}
    miss = [f for f in FINGERS if f not in dist]
    if miss: raise ValueError(f"{body_id}: H5b needs distal bodies for {FINGERS}; missing {miss}")
    wp = e.get("wrist_pitch") or (b.raw.get("capability_hints") or {}).get("wrist_pitch")
    xml, applied = overlay(body_id)
    return dict(xml=xml, palm=e["body"], wrist_pitch=wp, root=b.root_body, distal={f: dist[f] for f in FINGERS}), applied


def requirements(body_id):
    """Unmet H5b preconditions (empty = portable)."""
    out = []; b = SP.get(body_id)
    if b.base_type != "mounted": out.append(f"base {b.base_type}: H5b mounts the hand root on its own 6-DoF base")
    try: H, applied = entry(body_id)
    except ValueError as ex: return out + [str(ex)]
    m = mujoco.MjModel.from_xml_path(H["xml"])
    for k in ("palm", "root"):
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, H[k]) < 0: out.append(f"{k} body {H[k]} not in model")
    for f, n in H["distal"].items():
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        if bid < 0: out.append(f"distal {f}: body {n} not in model"); continue
        sub = [x for x in range(m.nbody) if x == bid or m.body_parentid[x] == bid]
        if not [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g])]:
            out.append(f"distal {f}: body {n} has no collision geom (pad profile)")
    if H["wrist_pitch"] and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, H["wrist_pitch"]) < 0: out.append(f"wrist_pitch {H['wrist_pitch']} not in model")
    unl = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(m.nu) if not m.actuator_forcelimited[a]]
    if unl: out.append(f"{len(unl)} actuators without a rating (declared or spec rated_torque): {unl[:4]}")
    if m.nkey: out.append(f"hand xml has {m.nkey} keyframes (H5b scene asserts none)")
    install_tip_axes(body_id)
    if not out:   # frozen H5b pad-profile rule (tip axis = largest positive extent; pad side from the distal joint's closing motion)
        import numpy as np
        old = SH.HANDS.get(body_id); SH.HANDS[body_id] = H
        try:
            reg = SH.Reg(m, body_id)
            with np.errstate(all="ignore"): prof, pad = SH.pad_profile(m, reg)
            for f in FINGERS:
                p, n = pad(f, 0.005)
                if not (np.all(np.isfinite(p)) and np.all(np.isfinite(n))):
                    out.append(f"distal {f}: H5b pad-profile rule degenerates (tip axis {prof[f]['tip_ax']} parallel to the distal joint axis "
                               f"{m.jnt_axis[reg.chain[f][-1]].round(3).tolist()}): needs a declared pad/tip axis (an _adapted item)")
        finally:
            if old is None: SH.HANDS.pop(body_id, None)
            else: SH.HANDS[body_id] = old
    return out


def register(body_id, strict=True):
    unmet = requirements(body_id)
    if unmet and strict: raise ValueError(f"{body_id}: H5b preconditions unmet: {unmet}")
    H, applied = entry(body_id); SH.HANDS[body_id] = H; tips = install_tip_axes(body_id)
    return dict(entry=H, ratings_applied=applied, unmet=unmet, adaptations=(["A9 declared tip axis " + str(tips)] if tips else []))


@contextlib.contextmanager
def results_dir(path):
    old = SH.OUT; os.makedirs(path, exist_ok=True); SH.OUT = path
    try: yield path
    finally: SH.OUT = old


# ------------------------------------------------------------------ disclosed adaptation A9 (LEAP), approved by Rohit 2026-11-23 15:27 EST
# H5b pad_profile takes the tip axis = 'the link axis of largest POSITIVE extent'. On LEAP's distal links the fingertip geoms (if_tip, mf_tip,
# th_tip) extend along -y of the link frame, so the rule picks +z (parallel to the DIP axis on if/mf -> NaN normal; a wrong axis on the thumb).
# A9: a spec may DECLARE the tip direction per finger (end_effectors.<hand>.tip_axis: {finger: '+x'|'-x'|'+y'|'-y'|'+z'|'-z'}); the
# profile is then the H5b rule with that axis forced (vertices mirrored so the declared direction is positive, mirrored back in pad()).
# Fingers without a declaration, and every hand without one (Shadow, Allegro), go through the unmodified engine function.
_ORIG_PAD = SH.pad_profile
_TIP_DECL = {}                      # hand id -> {finger: (axis index, sign)}


def _parse_axis(s):
    s = s.strip(); sg = -1.0 if s.startswith("-") else 1.0; return "xyz".index(s[-1]), sg


def _pad_profile(m, reg):
    decl = _TIP_DECL.get(getattr(reg, "hand", None))
    if not decl: return _ORIG_PAD(m, reg)
    import numpy as np
    out0, _ = _ORIG_PAD(m, reg) if set(decl) != set(reg.distal) else ({}, None)
    out = {}
    for fn, b in reg.distal.items():
        if fn not in decl: out[fn] = dict(out0[fn], tsg=1.0); continue
        tip_ax, tsg = decl[fn]
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
        V = []
        for g in gs:                                        # identical vertex extraction to engine.second_hand.pad_profile
            Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); Rg = Rg.reshape(3, 3)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            else:
                u = np.random.default_rng(0).normal(size=(4000, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True); s = m.geom_size[g]
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX: v = np.clip(u*3, -1, 1)*s
                elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE: v = u*s[0] + np.outer(np.sign(u[:, 2]), [0, 0, s[1]])
                elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER: v = np.c_[u[:, :2]/np.linalg.norm(u[:, :2], axis=1, keepdims=True)*s[0], np.clip(u[:, 2]*3, -1, 1)*s[1]]
                else: v = u*s[0]
            V.append(v @ Rg.T + m.geom_pos[g])
        V = np.vstack(V); V[:, tip_ax] *= tsg                          # A9: declared direction made positive
        L = float(V[:, tip_ax].max())
        j = reg.chain[fn][-1]; a = m.jnt_axis[j].copy(); a[tip_ax] *= tsg; lo, hi = m.jnt_range[j]
        if tsg < 0: a = -a                                            # mirroring one axis flips handedness: keep the closing motion direction
        close = 1.0 if abs(hi) >= abs(lo) else -1.0
        p_tip = np.zeros(3); p_tip[tip_ax] = L; v = close*np.cross(a, p_tip); v[tip_ax] = 0
        pad_ax = int(np.argmax(np.abs(v))); sgn = float(np.sign(v[pad_ax])); lat = 3 - tip_ax - pad_ax
        es = np.linspace(0.0005, 0.03, 60); f = []
        for e in es:
            sel = (V[:, tip_ax] > L - e) & (np.abs(V[:, lat]) < 0.004)
            if not sel.any(): sel = V[:, tip_ax] > L - e
            f.append(float((sgn*V[sel, pad_ax]).max()))
        out[fn] = dict(b=b, L=L, es=es, f=np.array(f), df=np.gradient(np.array(f), es), tip_ax=tip_ax, pad_ax=pad_ax, sgn=sgn, tsg=tsg)
    def pad(fn, e):
        P = out[fn]; fe = float(np.interp(e, P["es"], P["f"])); df = float(np.interp(e, P["es"], P["df"]))
        p = np.zeros(3); p[P["tip_ax"]] = P["L"] - e; p[P["pad_ax"]] = P["sgn"]*fe
        n = np.zeros(3); n[P["pad_ax"]] = P["sgn"]; n[P["tip_ax"]] = df; n /= np.linalg.norm(n)
        p[P["tip_ax"]] *= P["tsg"]; n[P["tip_ax"]] *= P["tsg"]                 # A9: mirror back to the link frame
        return p, n
    return out, pad


def install_tip_axes(body_id):
    """Register declared tip axes (A9) for a hand and patch SH.pad_profile (dispatching; undeclared hands unchanged)."""
    b = SP.get(body_id); _, e = _effector(b); ta = e.get("tip_axis") or {}
    if ta: _TIP_DECL[body_id] = {f: _parse_axis(s) for f, s in ta.items()}
    SH.pad_profile = _pad_profile
    return _TIP_DECL.get(body_id, {})
