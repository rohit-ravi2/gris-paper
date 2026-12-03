"""Independent physics verifier for H2_precision_pinch (does not modify the builder code).

Re-runs the builder's best configurations on FRESH plants at dt 1 ms and 0.5 ms: nominal + 3 NEW perturbations V1-V3
(distinct from P1-P4 and the search training sets). mujoco.mj_step is wrapped to audit, from the live simulation:
  - equality constraints in the model (neq, eq_active), object joint (single free joint), applied forces on the object;
  - who touches the object while it is lifted (hand bodies only = contact-only holding; table/other robot = support);
  - unwanted contacts (non-hand robot geoms on table/object; hand-table after lift);
  - realised actuator force limits (finger, arm) vs the stock MJCF declaration, finger kp;
  - an independent slip measure (object pose in the wrist frame, from the lift-end sample to the end).
Usage: python engine/verify_h2_physics.py [one <job_index>] | all
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import precision_pinch as PP
from engine import precision_pinch_edge as PE
from engine import world as W

OUT = f"{PP.OUT}/verify"
R = PP.OUT
VPERTS = {
    "V1": dict(dx=0.009, dy=0.009, yaw=-0.18, mass=1.2, mu=0.82),
    "V2": dict(dx=-0.010, dy=-0.009, yaw=0.22, mass=0.9, mu=0.88),
    "V3": dict(dx=0.004, dy=-0.012, yaw=0.15, mass=1.3, mu=0.80),
}
CFG = {
    "cube2": ("pp", json.load(open(f"{R}/cube2/validation_noslip_nativemulti_objoff.json"))["z"]),
    "cube3": ("pp", json.load(open(f"{R}/cube3/validation_noslip_nativemulti_objoff.json"))["z"]),
    "pen": ("pp", json.load(open(f"{R}/pen/search_s5_best.json"))["z"]),
    "disc_edge": ("edge", json.load(open(f"{R}/disc_edge/z0.json"))["z"]),
    "disc_direct": ("pp", [0.0]*PP.NZ),
}
JOBS = [(o, dt, k) for o in ("cube2", "cube3", "pen", "disc_edge") for dt in (0.001, 0.0005) for k in ["nominal"] + list(VPERTS)] \
     + [("disc_direct", dt, "nominal") for dt in (0.001, 0.0005)]

A = {}
_step = mujoco.mj_step


def audit_step(m, d):
    _step(m, d)
    if A.get("d") is not d:                      # (re)initialise on every new MjData: the last one is the rollout's (settle steps are discarded)
        A.clear(); A["d"] = d
        nm = lambda t, i: mujoco.mj_id2name(m, t, i) or ""
        A["og"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom"); A["ob"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
        A["tbl"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top"); A["hb"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        A["bname"] = [nm(mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) for g in range(m.ngeom)]
        root = int(m.body_rootid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")])
        A["robot"] = {g for g in range(m.ngeom) if int(m.body_rootid[int(m.geom_bodyid[g])]) == root}
        A["hand"] = {g for g in A["robot"] if A["bname"][g].startswith("right_hand")}
        ojs = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == A["ob"]]
        m0 = mujoco.MjModel.from_xml_path(W.BASE["G1H"]); rat = {}
        for n in PP.ARM + PP.FJ:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n); j0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, n)
            a = [a for a in range(m.nu) if int(m.actuator_trnid[a][0]) == j][0]
            rt = float(m.actuator_forcerange[a][1]) if m.actuator_forcelimited[a] else np.inf
            jt = float(m.jnt_actfrcrange[j][1]) if m.jnt_actfrclimited[j] else np.inf
            rat[n.replace("right_", "").replace("_joint", "")] = dict(declared=float(m0.jnt_actfrcrange[j0][1]), runtime=round(min(rt, jt), 4),
                                                                     kp=round(float(m.actuator_gainprm[a][0]), 2), dyntype=int(m.actuator_dyntype[a]))
        A["model"] = dict(neq=int(m.neq), eq_active=int(np.sum(m.eq_active0)) if m.neq else 0, obj_joints=[int(m.jnt_type[j]) for j in ojs],
                          noslip=int(m.opt.noslip_iterations), cone=int(m.opt.cone), dt=float(m.opt.timestep),
                          nativeccd=bool(m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_NATIVECCD)), multiccd=bool(m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_MULTICCD)),
                          obj_contact=dict(condim=int(m.geom_condim[A["og"]]), friction=m.geom_friction[A["og"]].round(5).tolist(), solref=m.geom_solref[A["og"]].round(5).tolist(),
                                           solimp=m.geom_solimp[A["og"]].round(5).tolist(), priority=int(m.geom_priority[A["og"]]), mass=round(float(m.body_mass[A["ob"]]), 5)),
                          ratings=rat)
        A["n"] = 0; A["z0"] = float(d.xpos[A["ob"]][2]); A["samples"] = []; A["unw"] = {}; A["xfrc"] = 0.0; A["lifted_steps"] = 0; A["lifted_nonhand"] = {}; A["hold_bodies"] = {}
        A["every"] = max(1, int(round(0.0025/m.opt.timestep)))
    A["n"] += 1
    ob, og, tbl = A["ob"], A["og"], A["tbl"]
    A["xfrc"] = max(A["xfrc"], float(np.abs(d.xfrc_applied[ob]).max()), float(np.abs(d.qfrc_applied[int(m.body_dofadr[ob]):int(m.body_dofadr[ob]) + 6]).max()))
    if A["n"] % A["every"]: return
    zo = float(d.xpos[ob][2]); lifted = zo - A["z0"] > 0.02
    partners = set()
    for ci in range(d.ncon):
        c = d.contact[ci]; g1, g2 = int(c.geom1), int(c.geom2)
        if og in (g1, g2):
            o = g2 if g1 == og else g1; partners.add(o)
        for a, b in ((g1, g2), (g2, g1)):
            if a in A["robot"] and a not in A["hand"] and b in (tbl, og):     # non-hand robot body on table or object
                k = f"{A['bname'][a]}-{'table' if b == tbl else 'obj'}"; A["unw"][k] = A["unw"].get(k, 0) + 1
            if a in A["hand"] and b == tbl and lifted:
                k = f"{A['bname'][a]}-table(lifted)"; A["unw"][k] = A["unw"].get(k, 0) + 1
    if lifted:
        A["lifted_steps"] += 1
        for o in partners:
            nmb = A["bname"][o] if o != tbl else "table"
            if o in A["hand"]: A["hold_bodies"][nmb] = A["hold_bodies"].get(nmb, 0) + 1
            else: A["lifted_nonhand"][nmb] = A["lifted_nonhand"].get(nmb, 0) + 1
    Rw = d.xmat[A["hb"]].reshape(3, 3); rel = Rw.T @ (d.xpos[ob] - d.xpos[A["hb"]])
    A["samples"].append([d.time, zo - A["z0"], *rel])


def run(job):
    obj, dt, key = job; kind, z = CFG[obj]; pert = VPERTS.get(key)
    mujoco.mj_step = audit_step; A.clear(); t0 = time.time()
    m_lag = PP.LAG
    if kind == "edge": r = PE.run_one(z, dt, pert)
    else: r = PP.run_one(obj if obj != "disc_direct" else "disc", z, dt, pert)
    S = np.array(A["samples"]); lift_h = PP.LIFT - 0.01
    up = np.where(S[:, 1] >= lift_h)[0]; indep_slip = None
    if len(up):
        i0 = up[0] + int(0.3/(A["every"]*dt)); i0 = min(i0, len(S) - 1)        # 0.3 s after first reaching lift height (lift ramp ends)
        indep_slip = round(float(np.linalg.norm(S[i0:, 2:] - S[i0, 2:], axis=1).max()), 4)
    import resource
    out = dict(obj=obj, dt=dt, key=key, pert=pert, builder_gate=dict(ok=r.get("ok"), reasons=r.get("reasons"), lift=r.get("lift"), slip=r.get("slip"), slip_hold=r.get("slip_hold"),
               grip_frac=r.get("grip_frac"), contacts_lift=r.get("contacts_lift"), z_end=r.get("z_end"), pen_min_mm=r.get("pen_min_mm"), balanced=r.get("balanced")),
               indep=dict(slip_from_lift=indep_slip, rise_max=round(float(S[:, 1].max()), 4), final_rise=round(float(S[-1, 1]), 4), lifted_frac=round(A["lifted_steps"]/len(S), 3),
                          lifted_nonhand_contacts=A["lifted_nonhand"], hold_bodies=A["hold_bodies"], unwanted=A["unw"], max_applied_force_on_obj=A["xfrc"]),
               model=A["model"], lag_s=m_lag, n_steps=A["n"], wall_s=round(time.time() - t0, 1), maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(f"{OUT}/{obj}_{key}_dt{dt}.json", "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "one":
        o = run(JOBS[int(sys.argv[2])]); print(json.dumps({k: o[k] for k in ("builder_gate", "indep", "wall_s", "maxrss_mb")}, default=float))
    else:
        from multiprocessing import Pool
        idx = [int(i) for i in sys.argv[3].split(",")] if len(sys.argv) > 3 else range(len(JOBS))
        with Pool(int(sys.argv[2]), maxtasksperchild=1) as p:
            for o in p.imap_unordered(run, [JOBS[i] for i in idx]):
                g = o["builder_gate"]; print(o["obj"], o["key"], o["dt"], g["ok"], g["reasons"], "slip", g["slip"], "indep", o["indep"]["slip_from_lift"], "nonhand", o["indep"]["lifted_nonhand_contacts"], "unw", o["indep"]["unwanted"], o["wall_s"], "s", o["maxrss_mb"], "MB", flush=True)
