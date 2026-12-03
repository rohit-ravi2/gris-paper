"""Compile-and-settle smoke test for one extended body spec, at both project timesteps (1 ms and 0.5 ms).

NOT a certificate: one episode per dt, no seeds, no perturbations, no grading campaign. It checks that the body spec and
the vendored model agree (every declared name exists), that the model compiles on the repo's MuJoCo, and that a
spec-derived HOLD (adapters.control) keeps it numerically healthy and, where the spec predicts it, standing / holding /
hovering. The prediction (smoke.expect) is written in the spec BEFORE the first run; misses are reported, never edited away.

usage (from repo root):  python -m bodyspec.adapters.smoke <body_id> [--json out.json]     (PYTHONPATH=src)
"""
import sys, os, json, time
import numpy as np
from . import spec as S, mjcf as X, control as C

DTS = (0.001, 0.0005)
WARN_FATAL = ("mjWARN_BADQACC", "mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_CNSTRFULL", "mjWARN_CONTACTFULL")


def names_check(b, m):
    bad = []
    def has(k, n): return X.nid(m, k, n) >= 0
    for n in {b.root_body, b.attitude_body}:
        if not has("BODY", n): bad.append(f"body {n}")
    for g in b.foot_geoms:
        if not has("GEOM", g): bad.append(f"foot geom {g}")
    for fb in b.foot_bodies:
        if not has("BODY", fb): bad.append(f"foot body {fb}")
    for en, e in b.end_effectors.items():
        if e.get("body") and not has("BODY", e["body"]): bad.append(f"{en}.body {e['body']}")
        if e.get("site") and not has("SITE", e["site"]): bad.append(f"{en}.site {e['site']}")
        for k in ("pads", "distal"):
            for f, bn in (e.get(k) or {}).items():
                if not has("BODY", bn): bad.append(f"{en}.{k}.{f} {bn}")
        for a in e.get("closing_actuators") or []:
            if not has("ACTUATOR", a): bad.append(f"{en}.closing_actuator {a}")
    for j in (b.ext.get("wheels") or []):
        if not has("JOINT", j): bad.append(f"wheel joint {j}")
    for j in (b.ext.get("planar_joints") or []):
        if not has("JOINT", j): bad.append(f"planar joint {j}")
    if b.keyframe and not b.keyframe.startswith("#") and not has("KEY", b.keyframe): bad.append(f"keyframe {b.keyframe}")
    if b.keyframe and b.keyframe.startswith("#") and int(b.keyframe[1:]) >= m.nkey: bad.append(f"keyframe index {b.keyframe}")
    return bad


def _floor(m, b):
    fg = b.raw["model"].get("floor_geom", "floor"); g = X.nid(m, "GEOM", fg)
    if g >= 0: return g
    import mujoco
    pl = [i for i in range(m.ngeom) if int(m.geom_bodyid[i]) == 0 and int(m.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_PLANE)]
    return pl[0] if pl else -1


def episode(b, dt, T=None, seed=None, pert=None, hold="v1"):
    """seed/pert (P-B1, 2026-11-23 amendment): seed -> start offset 1e-9*(1+seed) on every robot hinge/slide qpos;
    pert keys mass (scale on every robot body), mu (sliding friction on every geom), push=(bw, t0, dur, dir xyz) on the root.
    Defaults (None) reproduce the smoke episode exactly."""
    pert = pert or {}
    import mujoco
    m = mujoco.MjModel.from_xml_path(b.mjcf); m.opt.timestep = dt
    d = mujoco.MjData(m)
    root = X.nid(m, "BODY", b.root_body); att = X.nid(m, "BODY", b.attitude_body)
    st = set(X.subtree(m, root)) | {root}
    if pert.get("mass"):
        for bb in st: m.body_mass[bb] *= pert["mass"]; m.body_inertia[bb] *= pert["mass"]
    if pert.get("mu"): m.geom_friction[:, 0] = pert["mu"]
    placed = None
    if b.keyframe:
        k = int(b.keyframe[1:]) if b.keyframe.startswith("#") else X.nid(m, "KEY", b.keyframe)
        mujoco.mj_resetDataKeyframe(m, d, k)
    mujoco.mj_forward(m, d)
    if not b.keyframe and b.base_type == "floating" and b.category != "aerial":
        placed = place_on_floor(m, d, root, st, _floor(m, b))
    rdofs = [i for i in range(m.nv) if int(m.dof_bodyid[i]) in st]
    if seed is not None:
        for j in range(m.njnt):
            if int(m.jnt_bodyid[j]) in st and int(m.jnt_type[j]) in (2, 3): d.qpos[m.jnt_qposadr[j]] += 1e-9*(1 + seed)
        mujoco.mj_forward(m, d)
    push = None
    if pert.get("push"):
        bw, tp, dur, dvec = pert["push"]; Mr = float(sum(m.body_mass[bb] for bb in st)); dv = np.asarray(dvec, float)
        push = (bw*Mr*9.81*dv/np.linalg.norm(dv), tp, dur)
    feet = [(int(m.geom_bodyid[X.nid(m, "GEOM", g)]), X.nid(m, "GEOM", g)) for g in b.foot_geoms]
    feet += [(X.nid(m, "BODY", fb), -1) for fb in b.foot_bodies]
    if hold == "v2t":   # engineering option (disclosed, not graded): stock position servos -> torque motors at their forcerange
        for a in range(m.nu):
            if X.control_class(m, a) == "position" and m.actuator_forcelimited[a]:
                m.actuator_gainprm[a][:] = 0; m.actuator_gainprm[a][0] = 1.0; m.actuator_biasprm[a][:] = 0
                m.actuator_ctrlrange[a] = m.actuator_forcerange[a]; m.actuator_ctrllimited[a] = 1
        hold = "v2"
    if hold == "vm": H = C.HoldM(m, d, b.root_body, feet=feet if b.support_mode == "legged" else None, floor_geom=_floor(m, b))
    elif hold == "v3": H = C.HoldV3(m, d, b.root_body, feet=feet if b.support_mode == "legged" else None, floor_geom=_floor(m, b))
    elif hold == "v2": H = C.HoldV2(m, d, b.root_body, feet=feet if b.support_mode == "legged" else None, floor_geom=_floor(m, b))
    else: H = C.Hold(m, d, b.root_body, feet=feet if b.support_mode == "legged" else None)
    lim = np.array([X.force_limit(m, a)[0] or np.nan for a in range(m.nu)])
    floor = _floor(m, b)
    foot = set()
    for g in b.foot_geoms: foot.add(X.nid(m, "GEOM", g))
    for fb in b.foot_bodies:
        bid = X.nid(m, "BODY", fb); foot |= {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in set(X.subtree(m, bid)) | {bid}}
    wheel_bodies = set()
    for j in (b.ext.get("wheels") or []):
        jb = int(m.jnt_bodyid[X.nid(m, "JOINT", j)]); wheel_bodies |= set(X.subtree(m, jb)) | {jb}
    if b.support_mode == "wheeled":   # every geom on a wheel or a passive caster/roller below the base counts as running gear
        pj = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in st and int(m.jnt_type[j]) == 3 and j not in X.actuated_joints(m)]
        for j in pj: jb = int(m.jnt_bodyid[j]); wheel_bodies |= set(X.subtree(m, jb)) | {jb}
    allowed = foot | {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in wheel_bodies}
    if (b.raw.get("support") or {}).get("passive_contacts") == "root_low":    # skids / caster balls fixed on the base
        allowed |= root_low_geoms(m, d, root, _floor(m, b))
    T = T or float(b.smoke.get("T", 1.0)); n = int(round(T/dt))
    p_start = np.array(d.xpos[root]).copy(); z_start = float(d.xpos[att][2]); bad_contact = set(); eff = []
    t0 = time.time()
    for k in range(n):
        d.ctrl[:] = H(m, d)
        if push is not None:
            d.xfrc_applied[root, :3] = push[0] if push[1] <= k*dt < push[1] + push[2] else 0.0
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)): break
        if k >= int(0.75*n):
            with np.errstate(invalid="ignore", divide="ignore"): eff.append(np.nanmax(np.abs(d.actuator_force)/lim) if m.nu and np.any(np.isfinite(lim)) else 0.0)
        if floor >= 0 and b.support_mode in ("legged", "wheeled"):
            for c in d.contact[:d.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                if floor in (g1, g2):
                    o = g2 if g1 == floor else g1
                    if int(m.geom_bodyid[o]) in st and o not in allowed: bad_contact.add(X.nm(m, "GEOM", o) or f"geom{o}")
    finite = bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)))
    warns = {mujoco.mjtWarning(i).name: int(d.warning[i].number) for i in range(len(d.warning)) if d.warning[i].number}
    R = np.array(d.xmat[att]).reshape(3, 3) if finite else np.full((3, 3), np.nan)
    out = dict(dt=dt, T=T, steps=n, wall_s=round(time.time() - t0, 2), finite=finite, warnings=warns,
               numerics_ok=finite and not any(w in warns for w in WARN_FATAL),
               up=float(R[2, 2]), z_start=z_start, z_end=float(d.xpos[att][2]) if finite else None,
               root_disp=float(np.linalg.norm(d.xpos[root] - p_start)) if finite else None,
               qvel_inf=float(np.max(np.abs(d.qvel[rdofs]))) if (finite and rdofs) else 0.0,
               effort_max=float(np.nanmax(eff)) if eff else None, nonfoot_floor_contact=sorted(bad_contact),
               unsupported_actuators=H.unsupported, placed_on_floor=placed,
               n_limited_actuators=int(np.sum(np.isfinite(lim))))
    out["expect_met"] = expect_met(b.smoke["expect"], out)
    return out


def _lowest(m, d, g):
    import mujoco
    if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_SPHERE): return float(d.geom_xpos[g][2] - m.geom_size[g][0])
    if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
        vs = m.mesh_vertadr[m.geom_dataid[g]]; n = m.mesh_vertnum[m.geom_dataid[g]]
        V = m.mesh_vert[vs:vs + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]; return float(V[:, 2].min())
    # box/capsule/cylinder/ellipsoid: exact enough via the support of the oriented AABB
    R = d.geom_xmat[g].reshape(3, 3); sz = np.array(m.geom_size[g], float)
    t = int(m.geom_type[g])
    if t == int(mujoco.mjtGeom.mjGEOM_BOX) or t == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): ext = np.abs(R[2]) @ sz
    elif t == int(mujoco.mjtGeom.mjGEOM_CAPSULE): ext = sz[0] + abs(R[2, 2])*sz[1]
    elif t == int(mujoco.mjtGeom.mjGEOM_CYLINDER): ext = abs(R[2, 2])*sz[1] + np.sqrt(max(0.0, 1 - R[2, 2]**2))*sz[0]
    else: ext = float(m.geom_rbound[g])
    return float(d.geom_xpos[g][2] - ext)


def place_on_floor(m, d, root, st, floor):
    """No keyframe: shift the free root so the lowest robot contact geom sits 1 mm above the floor plane (settle-drop rule)."""
    import mujoco
    fj = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == root and int(m.jnt_type[j]) == 0]
    cg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in st and (m.geom_contype[g] or m.geom_conaffinity[g])]
    if not fj or not cg: return None
    fz = float(d.geom_xpos[floor][2]) if floor >= 0 else 0.0
    zlow = min(_lowest(m, d, g) for g in cg); dz = fz + 0.001 - zlow
    d.qpos[int(m.jnt_qposadr[fj[0]]) + 2] += dz; mujoco.mj_forward(m, d)
    return round(dz, 4)


def root_low_geoms(m, d, root, floor):
    """Geoms fixed on the root body whose lowest point is within 3 cm of the floor at the start (skids, caster balls)."""
    fz = float(d.geom_xpos[floor][2]) if floor >= 0 else 0.0
    return {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == root and (m.geom_contype[g] or m.geom_conaffinity[g])
            and _lowest(m, d, g) - fz < 0.03}


def expect_met(exp, r):
    if not r["numerics_ok"]: return False
    if exp == "numerics_only": return True
    if exp == "hold": return r["qvel_inf"] < 0.1 and r["root_disp"] < 0.005
    if exp == "stand": return r["up"] > 0.8 and r["z_end"] > 0.75*r["z_start"] and not r["nonfoot_floor_contact"]
    if exp == "hover": return r["root_disp"] < 0.10 and r["up"] > 0.95
    if exp == "roll_still":
        return r["up"] > 0.9 and r["root_disp"] < 0.05 and not r["nonfoot_floor_contact"]
    return False


def run(body_id):
    b = S.get(body_id); import mujoco
    res = dict(body=body_id, category=b.category, mjcf=os.path.relpath(b.mjcf, S.REPO), mujoco=mujoco.__version__,
               expect=b.smoke["expect"])
    try:
        m = mujoco.MjModel.from_xml_path(b.mjcf); res["compile_ok"] = True
    except Exception as e:
        res.update(compile_ok=False, error=str(e)[:300]); return res
    res["names_missing"] = names_check(b, m)
    dv = X.derive(m, b.root_body)
    res["derived_base"] = dv["base"]; res["base_matches_spec"] = (dv["base"] == b.base_type or
                                                                  (b.base_type == "mounted" and dv["base"] in ("fixed", "floating")))
    res["actuator_kinds"] = dv["actuator_kinds"]
    res["episodes"] = [episode(b, dt) for dt in DTS]
    res["numerics_ok"] = all(e["numerics_ok"] for e in res["episodes"])
    res["expect_met"] = all(e["expect_met"] for e in res["episodes"])
    res["two_dt_agree"] = len({e["expect_met"] for e in res["episodes"]}) == 1
    res["pass"] = bool(res["compile_ok"] and not res["names_missing"] and res["base_matches_spec"] and res["numerics_ok"])
    return res


if __name__ == "__main__":
    bid = sys.argv[1]; r = run(bid)
    if "--json" in sys.argv: json.dump(r, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "episodes"}))
    for e in r.get("episodes", []):
        print(f"  dt={e['dt']} ok={e['numerics_ok']} met={e['expect_met']} up={e['up']:.3f} z {e['z_start']:.3f}->{e['z_end']} "
              f"disp={e['root_disp']} qvel={e['qvel_inf']:.3g} eff={e['effort_max']} bad={e['nonfoot_floor_contact'][:4]} warn={e['warnings']}")
