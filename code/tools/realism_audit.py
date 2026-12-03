"""Realism audit of verified cells (engineering diagnostics; dev episodes only, not evidence). MIT licence.

  python tools/realism_audit.py CATALOG.json OUT.jsonl [--only SKILL__BODY ...] [--chunk I/N]
For each verified (skill, body) row: build the cell's own nominal episode and run it once, unchanged, with observers on the
controller and the environment events. Records, per cell:
  static (compiled task model vs. the robot's standalone model and the published real-robot spec, realism.specs):
    equality constraints added by the task scene (welds / connects / joint couplings beyond the robot's own) and the robot's own;
    robot root joint vs. the declared base type (a pinned or welded base presented as free / mobile);
    actuator gain / gear / ctrlrange / forcerange changed by the task, and forcerange above the real spec;
    friction / solref / solimp / condim / margin of robot geoms changed by the task; object masses (< 1 g = weightless);
    gravity, disabled contact / constraint flags, mocap bodies.
  dynamic (one run):
    controller or event writes to qpos / qvel (teleport / invisible hand), xfrc_applied / qfrc_applied (external forces);
    peak joint speed and actuator torque per robot joint vs. the real spec.
Prints one JSON line per cell; 'flags' lists findings that need a redo or a status change, 'notes' lists disclosed task-defined
interventions (e.g. the environment tossing an object) and items without a published spec."""
import argparse, json, os, sys, traceback
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(HERE, "src"))
EQ = {0: "connect", 1: "weld", 2: "joint", 3: "tendon", 4: "flex", 5: "distance"}


def _robot_model(body):
    from movement_law.scene import Scene
    return Scene(body).compile()


def _static(body, m, ref):
    import mujoco as mj
    from movement_law.realism.specs import joint_torque_limits
    flags, notes, out = [], [], {}
    nm = lambda t, i: mj.mj_id2name(m, t, i)
    robot = set(body.robot_bodies(m)); rref = set(body.robot_bodies(ref))
    eqs = []
    for e in range(m.neq):
        t = int(m.eq_type[e]); o1, o2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        on = (lambda o: nm(mj.mjtObj.mjOBJ_BODY, o)) if t in (0, 1) else ((lambda o: nm(mj.mjtObj.mjOBJ_JOINT, o)) if t == 2 else (lambda o: str(o)))
        eqs.append(dict(type=EQ.get(t, t), a=on(o1), b=on(o2), active=bool(m.eq_active0[e]) if hasattr(m, "eq_active0") else True))
    out["equality"] = eqs
    if m.neq > ref.neq:
        flags.append(f"task scene adds {m.neq - ref.neq} equality constraint(s): {eqs[ref.neq:]}")
    for e in eqs[:ref.neq]:
        if e["type"] == "weld": flags.append(f"robot model has a weld constraint {e} (check it exists on hardware)")
        else: notes.append(f"robot model equality {e['type']} {e['a']}~{e['b']} (mechanical coupling in the model)")
    # base
    root = body.roots(m)[0]; ja = int(m.body_jntadr[root]); jt = int(m.jnt_type[ja]) if m.body_jntnum[root] else None
    out["base_type"] = body.base_type; out["root_joint"] = {None: "none (welded to world)", 0: "free", 1: "ball", 2: "slide", 3: "hinge"}.get(jt, jt)
    if body.base_type not in ("fixed",) and jt != 0:
        notes.append(f"base_type {body.base_type} with root joint {out['root_joint']} (planar/slide bases: check the declared base kind)")
    if body.base_type == "fixed" and jt == 0: flags.append("declared fixed base but the root is free")
    # actuators vs robot model and spec
    an = lambda mm, a: mj.mj_id2name(mm, mj.mjtObj.mjOBJ_ACTUATOR, a)
    refa = {an(ref, a): a for a in range(ref.nu)}; changed = []
    for a in range(m.nu):
        n = an(m, a)
        if n not in refa:
            tr = int(m.actuator_trnid[a, 0]); notes.append(f"scene actuator {n} (not part of the robot)"); continue
        b = refa[n]
        for f in ("actuator_gainprm", "actuator_biasprm", "actuator_gear", "actuator_ctrlrange", "actuator_forcerange"):
            x, y = getattr(m, f)[a], getattr(ref, f)[b]
            if not np.allclose(x, y, rtol=1e-6, atol=1e-9): changed.append(f"{n}.{f.split('_', 1)[1]} {np.round(y, 3).tolist()} -> {np.round(x, 3).tolist()}")
    if changed: flags.append("task changes robot actuators: " + "; ".join(changed[:6]))
    jn, fr = [], []
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) != 0: continue
        j = int(m.actuator_trnid[a, 0]); jn.append(nm(mj.mjtObj.mjOBJ_JOINT, j)); fr.append(float(max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1]))) * float(abs(m.actuator_gear[a, 0])) if m.actuator_forcelimited[a] else float("inf"))
    over = [f"{n} model {f:.1f} > spec {s:.1f}" for n, f, s in zip(jn, fr, joint_torque_limits(body.name, jn)) if s is not None and f > 1.02 * s]
    if over: flags.append("model actuator force above the real robot's spec: " + "; ".join(over))
    out["_jn"] = jn
    # robot geoms contact params vs robot model
    gch = []                                  # robot geoms keep their index order in the task model (scene items are appended)
    bn = lambda mm, g: mj.mj_id2name(mm, mj.mjtObj.mjOBJ_BODY, int(mm.geom_bodyid[g]))
    for g in range(min(m.ngeom, ref.ngeom)):
        if int(m.geom_bodyid[g]) not in robot or int(ref.geom_bodyid[g]) not in rref or bn(m, g) != bn(ref, g): continue
        h = g; n = nm(mj.mjtObj.mjOBJ_GEOM, g) or f"geom{g}@{bn(m, g)}"
        for f in ("geom_friction", "geom_solref", "geom_solimp", "geom_condim", "geom_margin", "geom_gap", "geom_priority"):
            if not np.allclose(getattr(m, f)[g], getattr(ref, f)[h]): gch.append(f"{n}.{f[5:]} {np.round(getattr(ref, f)[h], 3).tolist()} -> {np.round(getattr(m, f)[g], 3).tolist()}")
    if gch: flags.append("task changes robot contact parameters: " + "; ".join(gch[:6]))
    # objects
    objs = []
    for b in range(1, m.nbody):
        if b in robot or int(m.body_rootid[b]) in robot: continue
        if m.body_jntnum[b] and int(m.jnt_type[m.body_jntadr[b]]) == 0:
            objs.append(dict(name=nm(mj.mjtObj.mjOBJ_BODY, b), mass=round(float(m.body_subtreemass[b]), 4)))
            if m.body_subtreemass[b] < 1e-3: flags.append(f"weightless free object {objs[-1]}")
        if m.body_mocapid[b] >= 0: notes.append(f"mocap body {nm(mj.mjtObj.mjOBJ_BODY, b)} (kinematically driven scene body)")
    out["objects"] = objs
    sg = [nm(mj.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom) if int(m.geom_bodyid[g]) not in robot and m.geom_friction[g][0] > 1.5]
    if sg: notes.append(f"scene geoms with sliding friction > 1.5: {sg[:6]}")
    # the framework's robot model vs the raw source MJCF (body loader edits)
    try:
        raw = mj.MjModel.from_xml_path(body.mjcf); rn = lambda mm, t, i: mj.mj_id2name(mm, t, i); bch = []
        ra = {rn(raw, mj.mjtObj.mjOBJ_ACTUATOR, a): a for a in range(raw.nu)}
        for a in range(ref.nu):
            n = rn(ref, mj.mjtObj.mjOBJ_ACTUATOR, a)
            if n not in ra: bch.append(f"actuator {n} not in the source MJCF"); continue
            fr_r, fr_f = raw.actuator_forcerange[ra[n]], ref.actuator_forcerange[a]
            if not np.allclose(fr_r, fr_f) and fr_f[0] >= fr_r[0] - 1e-9 and fr_f[1] <= fr_r[1] + 1e-9:
                notes.append(f"{n}: forcerange capped to the real spec {np.round(fr_r, 1).tolist()} -> {np.round(fr_f, 1).tolist()} (realism clamp)")
            for f in ("actuator_gainprm", "actuator_gear", "actuator_ctrlrange", "actuator_forcerange"):
                if f == "actuator_forcerange" and fr_f[0] >= fr_r[0] - 1e-9 and fr_f[1] <= fr_r[1] + 1e-9: continue
                if not np.allclose(getattr(ref, f)[a], getattr(raw, f)[ra[n]]): bch.append(f"{n}.{f.split('_', 1)[1]} src {np.round(getattr(raw, f)[ra[n]], 3).tolist()} -> {np.round(getattr(ref, f)[a], 3).tolist()}")
        for g in range(min(ref.ngeom, raw.ngeom)):
            if rn(ref, mj.mjtObj.mjOBJ_BODY, int(ref.geom_bodyid[g])) != rn(raw, mj.mjtObj.mjOBJ_BODY, int(raw.geom_bodyid[g])): continue
            if not np.allclose(ref.geom_friction[g], raw.geom_friction[g]): bch.append(f"geom {rn(ref, mj.mjtObj.mjOBJ_GEOM, g) or g}.friction src {raw.geom_friction[g].tolist()} -> {ref.geom_friction[g].tolist()}")
        if ref.neq != raw.neq: bch.append(f"equality count src {raw.neq} -> {ref.neq}")
        mr, mf = float(raw.body_subtreemass[0]), float(ref.body_subtreemass[0])
        if abs(mr - mf) > 1e-3 * max(mr, 1e-6): bch.append(f"total mass src {mr:.3f} -> {mf:.3f} kg")
        out["source_mjcf"] = os.path.relpath(body.mjcf, HERE) if body.mjcf.startswith(HERE) else body.mjcf
        if bch: flags.append("framework body model differs from the source MJCF: " + "; ".join(bch[:6]))
    except Exception as e: notes.append(f"source MJCF comparison skipped: {e}"[:160])
    if not np.allclose(m.opt.gravity, [0, 0, -9.81], atol=1e-3): flags.append(f"gravity {m.opt.gravity.tolist()}")
    if int(m.opt.disableflags) & (int(mj.mjtDisableBit.mjDSBL_CONTACT) | int(mj.mjtDisableBit.mjDSBL_CONSTRAINT)): flags.append("contacts or constraints disabled")
    return flags, notes, out


class _Obs:
    """Wraps a callable (controller or event) and records whether it changed the state or applied external forces."""
    def __init__(self, fn, name, log): self.fn = fn; self.name = name; self.log = log

    def __call__(self, m, d):
        q, v, xf, qf, mc = d.qpos.copy(), d.qvel.copy(), d.xfrc_applied.copy(), d.qfrc_applied.copy(), d.mocap_pos.copy()
        r = self.fn(m, d)
        L = self.log.setdefault(self.name, dict(qpos=0, qvel=0, xfrc=0, qfrc=0, mocap=0, first_t=None))
        for k, a, b in (("qpos", q, d.qpos), ("qvel", v, d.qvel), ("xfrc", xf, d.xfrc_applied), ("qfrc", qf, d.qfrc_applied), ("mocap", mc, d.mocap_pos)):
            if not np.array_equal(a, b):
                L[k] += 1; L["first_t"] = L["first_t"] if L["first_t"] is not None else round(float(d.time), 3)
                if k in ("qpos", "qvel"):
                    ch = np.nonzero(np.abs(a - b) > 0)[0]; L.setdefault(k + "_idx", sorted(set(L.get(k + "_idx", [])) | set(int(i) for i in ch[:12])))[:12]
                if k in ("xfrc",):
                    L.setdefault("xfrc_bodies", sorted(set(L.get("xfrc_bodies", [])) | set(int(i) for i in np.nonzero(np.abs(b - a).sum(1) > 0)[0])))
        return r


def audit(skill, body_name, catalog_row=None):
    import mujoco as mj
    from movement_law.spec import load_body
    from movement_law import skills as S
    from movement_law.sim import rollout
    from movement_law.realism.specs import joint_speed_limits, joint_torque_limits, SPECS
    from movement_law.runner import run_episode
    import movement_law.skills.base as B
    body = load_body(body_name); ref = _robot_model(body); log = {}; st = {}
    orig = B.Skill.episode
    def ep_wrap(self, *a, **k):
        ep = orig(self, *a, **k)
        mf = ep.model_fn
        def mfw():
            m = mf(); st["m"] = m; return m
        ep.model_fn = mfw; c = ep.controller
        peak = st.setdefault("peak", {})
        def ctl(m, d):
            r = c(m, d)
            if "jidx" not in st:
                st["jidx"] = [(mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j), int(m.jnt_dofadr[j])) for j in range(m.njnt)
                              if int(m.jnt_bodyid[j]) in set(body.robot_bodies(m)) and int(m.jnt_type[j]) in (2, 3)]
            for n, a in st["jidx"]:
                pv = peak.setdefault(n, [0.0, 0.0]); pv[0] = max(pv[0], abs(float(d.qvel[a]))); pv[1] = max(pv[1], abs(float(d.qfrc_actuator[a])))
            return r
        ep.controller = _Obs(ctl, "controller", log); ep.events = tuple(_Obs(e, f"event{i}:{getattr(e, '__name__', 'event')}", log) for i, e in enumerate(ep.events))
        return ep
    B.Skill.episode = ep_wrap
    try: r = run_episode(body_name, skill)
    finally: B.Skill.episode = orig
    m = st.get("m"); res = dict(skill=skill, body=body_name, ok=bool(r["ok"]), reasons=r["reasons"][:1])
    if m is None: res.update(flags=["could not build"], notes=[]); return res
    flags, notes, info = _static(body, m, ref); res.update({k: v for k, v in info.items() if not k.startswith("_")})
    robot_dofs = set()
    for j in range(m.njnt):
        if int(m.jnt_bodyid[j]) in set(body.robot_bodies(m)):
            a = int(m.jnt_dofadr[j]); n = {0: 6, 1: 3}.get(int(m.jnt_type[j]), 1); robot_dofs |= set(range(a, a + n))
    rq = set()
    for j in range(m.njnt):
        if int(m.jnt_bodyid[j]) in set(body.robot_bodies(m)):
            a = int(m.jnt_qposadr[j]); n = {0: 7, 1: 4}.get(int(m.jnt_type[j]), 1); rq |= set(range(a, a + n))
    for name, L in log.items():
        if name == "controller":
            if L["qpos"] and set(L.get("qpos_idx", [])) & rq: flags.append(f"controller writes robot qpos (teleport) from t={L['first_t']}")
            elif L["qpos"]: flags.append(f"controller writes object qpos (teleport) from t={L['first_t']}")
            if L["qvel"]: flags.append(f"controller writes qvel directly ({'robot' if set(L.get('qvel_idx', [])) & robot_dofs else 'object'}) from t={L['first_t']}")
            if L["xfrc"] or L["qfrc"]: flags.append(f"controller applies external forces (xfrc {L['xfrc']}, qfrc {L['qfrc']} steps; bodies {L.get('xfrc_bodies')})")
            if L["mocap"]: notes.append("controller drives a mocap body")
        else:
            w = [k for k in ("qpos", "qvel", "xfrc", "qfrc", "mocap") if L[k]]
            if w:
                tgt = "robot" if (set(L.get("qvel_idx", [])) & robot_dofs or set(L.get("qpos_idx", [])) & rq) else "object/scene"
                (flags if tgt == "robot" else notes).append(f"environment event {name} writes {w} on {tgt} ({L[k] if (k := w[0]) else 0} steps from t={L['first_t']}; task-defined)")
    pk = st.get("peak", {}); names = list(pk)
    vl, tl = joint_speed_limits(body_name, names), joint_torque_limits(body_name, names)
    res["peak_joint"] = {n: dict(speed=round(pk[n][0], 2), torque=round(pk[n][1], 2)) for n in names}
    ov = [f"{n} {pk[n][0]:.2f} rad/s > {l:.2f}" for n, l in zip(names, vl) if l is not None and pk[n][0] > 1.02 * l]
    ot = [f"{n} {pk[n][1]:.1f} N*m > {l:.1f}" for n, l in zip(names, tl) if l is not None and pk[n][1] > 1.02 * l]
    if ov: flags.append("joint speed above the real robot's rated speed: " + "; ".join(ov))
    if ot: flags.append("joint torque above the real robot's rated torque: " + "; ".join(ot))
    if body_name not in SPECS and not body_name.startswith("toy_"): notes.append("no published speed/torque spec in realism.specs for this body (not checked)")
    if body_name.startswith("toy_"): notes.append("toy body: no real counterpart (spec checks not applicable)")
    res.update(flags=flags, notes=notes); return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("catalog"); ap.add_argument("out"); ap.add_argument("--only", nargs="*", default=None); ap.add_argument("--chunk", default=None)
    ap.add_argument("--static-from", default=None, help="recompute only the static checks (no rollout) for the cells in this jsonl, keep their dynamic findings")
    a = ap.parse_args(); cat = json.load(open(a.catalog))
    if a.static_from:
        from movement_law.spec import load_body
        from movement_law import skills as S
        for ln in open(a.static_from):
            j = json.loads(ln)
            if "error" in j: open(a.out, "a").write(json.dumps(j) + "\n"); continue
            body = load_body(j["body"]); ep = S.get(j["skill"]).episode(body); m = ep.model_fn()
            fl, no, info = _static(body, m, _robot_model(body))
            dyn_f = [f for f in j["flags"] if f.startswith(("controller ", "environment event", "joint speed", "joint torque"))]
            dyn_n = [n for n in j["notes"] if n.startswith(("environment event", "controller drives", "no published", "toy body"))]
            j.update({k: v for k, v in info.items() if not k.startswith("_")}, flags=fl + dyn_f, notes=no + dyn_n, static_recomputed=True)
            open(a.out, "a").write(json.dumps(j, default=str) + "\n"); print(j["skill"], j["body"], len(j["flags"]), flush=True)
        return
    cells = sorted({(r["skill"], r["body"]) for r in cat["rows"] if r.get("status") == "verified" and r.get("body")})
    if a.only: cells = [c for c in cells if f"{c[0]}__{c[1]}" in set(a.only)]
    if a.chunk: i, n = map(int, a.chunk.split("/")); cells = cells[i::n]
    done = set()
    if os.path.exists(a.out):
        for ln in open(a.out):
            try: j = json.loads(ln); done.add((j["skill"], j["body"]))
            except Exception: pass
    for s, b in cells:
        if (s, b) in done: continue
        try: res = audit(s, b)
        except Exception as e: res = dict(skill=s, body=b, error=f"{type(e).__name__}: {e}"[:300], flags=["audit error"], notes=[], tb=traceback.format_exc()[-400:])
        with open(a.out, "a") as f: f.write(json.dumps(res, default=str) + "\n")
        print(s, b, res.get("ok"), len(res.get("flags", [])), flush=True)


if __name__ == "__main__":
    main()
