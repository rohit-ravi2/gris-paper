"""Draft a v1 body spec from an MJCF alone (`mlaw add-body`). Structure only, no names assumed:

  base       a free joint on a child of the world -> floating (root = that body); otherwise fixed (root = first actuated body)
  support    thrust actuators on a floating base -> aerial; >= 2 actuated wheel-like joints -> wheeled; leaf bodies whose geoms
             touch the lowest plane of the robot at the initial pose -> legged (contacts, shape from geom type); fixed -> fixed_base
  effectors  the tip of the longest actuated chain; if it branches into >= 2 actuated finger chains it is a gripper
             (2 -> parallel_jaw, >= 3 -> dex_hand), else a tool point
Every derived field is listed under draft.derived and every guess under draft.todo: a human (or the body engineer) confirms them,
then removes the draft block. Numbers the model declares (limits, ranges) are NOT copied: they stay derived at run time."""
import os
from pathlib import Path
import numpy as np

from .schema import SCHEMA_V1


def _mj():
    import mujoco
    return mujoco


def _children(m):
    ch = {b: [] for b in range(m.nbody)}
    for b in range(1, m.nbody): ch[int(m.body_parentid[b])].append(b)
    return ch


def _license_guess(mjcf):
    d = Path(mjcf).resolve().parent
    for _ in range(3):
        for nm in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
            p = d / nm
            if p.exists():
                head = p.read_text(errors="ignore")[:4000]
                for key, lab in (("Apache License", "Apache-2.0"), ("MIT License", "MIT"), ("Permission is hereby granted", "MIT"),
                                 ("BSD 3-Clause Clear", "BSD-3-Clause-Clear"), ("Redistribution and use", "BSD-3-Clause")):
                    if key in head: return f"{lab} (guessed from {p.name}; confirm)"
                return f"see {p} (unrecognised; confirm)"
        d = d.parent
    return "UNKNOWN (fill in before any release)"


def draft_spec(mjcf, name=None):
    mj = _mj(); mjcf = str(Path(mjcf).resolve())
    m = mj.MjModel.from_xml_path(mjcf); d = mj.MjData(m)
    if m.nkey > 0: mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    ch = _children(m); todo = []; derived = []
    JF, JH, JS = int(mj.mjtJoint.mjJNT_FREE), int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)
    free_bodies = [int(m.jnt_bodyid[j]) for j in range(m.njnt) if int(m.jnt_type[j]) == JF]
    act_j = {}
    for a in range(m.nu):
        t = int(m.actuator_trntype[a])
        if t in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT)): act_j[int(m.actuator_trnid[a][0])] = a
        elif t == int(mj.mjtTrn.mjTRN_TENDON):
            ten = int(m.actuator_trnid[a][0])
            for w in range(int(m.tendon_adr[ten]), int(m.tendon_adr[ten] + m.tendon_num[ten])):
                if int(m.wrap_type[w]) == int(mj.mjtWrap.mjWRAP_JOINT): act_j.setdefault(int(m.wrap_objid[w]), a)
    # robot root: a free body whose subtree holds actuated joints (objects with free joints are skipped)
    def sub(b):
        out = [b]
        for c in ch[b]: out += sub(c)
        return out
    root = None
    for fb in free_bodies:
        if int(m.body_parentid[fb]) == 0 and any(int(m.jnt_bodyid[j]) in sub(fb) for j in act_j) or (int(m.body_parentid[fb]) == 0 and m.nu and any(int(m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_SITE) and int(m.site_bodyid[int(m.actuator_trnid[a][0])]) in sub(fb) for a in range(m.nu))):
            root = fb; break
    floating = root is not None
    if not floating:
        cands = [b for b in ch[0] if any(int(m.jnt_bodyid[j]) in sub(b) for j in act_j)]
        root = cands[0] if cands else (ch[0][0] if ch[0] else 0)
    bname = lambda b: mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or f"body{b}"
    jname = lambda j: mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
    robot = set(sub(root))
    derived.append(f"base: {'free joint on ' + bname(root) if floating else 'no free joint on the robot -> fixed, root ' + bname(root)}")
    # thrust
    thrust = [a for a in range(m.nu) if int(m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_SITE) and np.linalg.norm(m.actuator_gear[a][:3]) > 0]
    # wheels: actuated hinge whose body is a leaf with a round geom spinning about the joint axis
    wheels = []
    for j, a in act_j.items():
        if int(m.jnt_type[j]) != JH: continue
        b = int(m.jnt_bodyid[j])
        if ch[b] or b not in robot: continue
        gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b]
        round_ = [g for g in gs if int(m.geom_type[g]) in (int(mj.mjtGeom.mjGEOM_CYLINDER), int(mj.mjtGeom.mjGEOM_SPHERE), int(mj.mjtGeom.mjGEOM_ELLIPSOID))]
        if round_ and (m.jnt_range[j][0] == 0 and m.jnt_range[j][1] == 0 or not m.jnt_limited[j]):
            ax = d.xmat[b].reshape(3, 3) @ m.jnt_axis[j]; ax = ax / (np.linalg.norm(ax) + 1e-12)
            anchor = d.xanchor[j]
            # a wheel spins about its own centre: the round geom's centre lies on the joint axis (a foot at the end of a shank does not)
            def on_axis(g):
                r = d.geom_xpos[g] - anchor; off = np.linalg.norm(r - (r @ ax) * ax)
                return off <= 0.25 * max(float(m.geom_size[g][0]), 1e-3)
            if abs(ax[2]) < 0.3 and any(on_axis(g) for g in round_): wheels.append(j)     # horizontal spin axis through the wheel centre
    # feet: leaf bodies touching the lowest plane
    contacts = []
    if floating and not thrust and len(wheels) < 2:
        low = {}
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b not in robot or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
            low[g] = float(d.geom_xpos[g][2] - m.geom_rbound[g])
        if low:
            zmin = min(low.values())
            feet = {}
            for g, z in low.items():
                b = int(m.geom_bodyid[g])
                if z <= zmin + 0.03 and not ch[b]: feet.setdefault(b, g)
            for b, g in sorted(feet.items()):
                t = int(m.geom_type[g])
                shape = "point" if t == int(mj.mjtGeom.mjGEOM_SPHERE) else "line" if t == int(mj.mjtGeom.mjGEOM_CAPSULE) else "surface"
                contacts.append(dict(name=bname(b), body=bname(b), shape=shape))
            if contacts: derived.append(f"feet: {len(contacts)} leaf bodies at the lowest plane (z {zmin:+.3f})"); todo.append("confirm support.contacts (feet)")
    if not floating: mode, bt = "fixed_base", "fixed"
    elif thrust: mode, bt = "aerial", "floating"; derived.append(f"aerial: {len(thrust)} thrust actuators")
    elif len(wheels) >= 2: mode, bt = "wheeled", "floating"; derived.append(f"wheels: {[jname(j) for j in wheels]}")
    elif contacts: mode, bt = "legged", "floating"
    else: mode, bt = "floating", "floating"; todo.append("no support found: declare support.mode")
    # end effector: tip of the longest actuated chain (not a foot, not a wheel)
    foot_b = {c["body"] for c in contacts}
    def depth_actuated(b):
        n = 0; x = b
        while x > 0 and x != m.body_parentid[root] and x in robot:
            n += sum(1 for j in range(m.njnt) if int(m.jnt_bodyid[j]) == x and j in act_j and j not in wheels); x = int(m.body_parentid[x])
        return n
    ees = {}
    if mode in ("fixed_base", "mounted", "wheeled", "legged", "floating") and act_j:
        leaves = [b for b in robot if not ch[b] and bname(b) not in foot_b and not any(int(m.jnt_bodyid[j]) == b for j in wheels)]
        if leaves:
            # walk up from each leaf to the first body with >= 2 actuated child branches: that is the palm of a gripper
            def branches(b):
                return [c for c in ch[b] if any(int(m.jnt_bodyid[j]) in sub(c) and j in act_j for j in range(m.njnt))]
            best = None
            for L in sorted(leaves, key=lambda b: -depth_actuated(b)):
                x = L
                while x > 0 and x in robot:
                    if len(branches(x)) >= 2 and x != root:
                        best = (x, len(branches(x))); break
                    x = int(m.body_parentid[x])
                if best: break
            tip = max(leaves, key=depth_actuated)
            if best and depth_actuated(best[0]) >= 2:
                palm, nb = best
                kind = "parallel_jaw" if nb == 2 else "dex_hand"
                e = dict(kind=kind, body=bname(palm))
                sites = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_SITE, s) for s in range(m.nsite) if int(m.site_bodyid[s]) == palm]
                if sites and sites[0]: e["site"] = sites[0]
                ees["gripper" if kind == "parallel_jaw" else "hand"] = e
                derived.append(f"end effector: {kind} at {bname(palm)} ({nb} actuated finger branches)"); todo.append("confirm end_effectors (kind, body, site, open/close)")
            elif depth_actuated(tip) >= 2 and mode != "legged":
                e = dict(kind="tool", body=bname(tip))
                sites = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_SITE, s) for s in range(m.nsite) if int(m.site_bodyid[s]) == tip]
                if sites and sites[0]: e["site"] = sites[0]
                ees["tool"] = e; derived.append(f"end effector: tool point at chain tip {bname(tip)}"); todo.append("confirm end_effectors.tool")
    raw = dict(schema=SCHEMA_V1, name=name or Path(mjcf).stem,
               model=dict(mjcf=mjcf, license=_license_guess(mjcf), floor_geom="floor"),
               base=dict(type=bt, root_body=bname(root), attitude_body=bname(root)),
               support=dict(mode=mode, contacts=contacts, **({"wheels": [jname(j) for j in wheels]} if mode == "wheeled" else {})),
               end_effectors=ees, actuators=[], keyframes=[mj.mj_id2name(m, mj.mjtObj.mjOBJ_KEY, 0)] if m.nkey and mj.mj_id2name(m, mj.mjtObj.mjOBJ_KEY, 0) else [],
               sim=dict(dt_opt=1e-3, dt_check=5e-4), tuned={},
               draft=dict(derived_by="movement_law.spec.draft (structure only)", derived=derived,
                          todo=todo + ["confirm model.license", "cite rated_torque / rated_speed rows where the MJCF limits are not the vendor rating"]))
    if not raw["keyframes"]: raw.pop("keyframes")
    return raw


def write_draft(mjcf, out, name=None, overwrite=False):
    """Write the draft spec YAML (refuses to overwrite unless asked; an existing file is moved to _attic first)."""
    import yaml, time
    raw = draft_spec(mjcf, name)
    out = Path(out)
    if out.exists():
        if not overwrite: raise FileExistsError(f"{out} exists (pass overwrite=True; the old file is moved to _attic/)")
        att = out.parent / "_attic"; att.mkdir(exist_ok=True); out.rename(att / f"{out.name}.{time.strftime('%Y%m%d-%H%M%S')}")
    out.parent.mkdir(parents=True, exist_ok=True)
    from .derive import Body
    rows = Body(raw).actuators()
    hdr = ["# body spec DRAFT written by `mlaw add-body` (movement_law.spec.draft). Review every line, then delete the draft: block.",
           "# Derived actuator table (from the MJCF; NOT copied into the spec, it is re-derived at run time):"]
    for r in rows:
        lim = "unbounded" if r.stock_limit is None else f"{r.stock_limit:g}"
        hdr.append(f"#   {r.index:3d} {r.name:28s} {r.type:9s} {r.transmission:7s} -> {r.target:24s} limit {lim:>9s}  role {r.role}")
    out.write_text("\n".join(hdr) + "\n" + yaml.safe_dump(raw, sort_keys=False, width=140))
    return out, raw
