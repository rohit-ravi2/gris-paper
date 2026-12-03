"""G1 bit-identity regression for the portability groundwork (2026-11-23).

Runs ONE short existing case in this process against the source tree given by --tree and prints a JSON line of sha256 digests
of every output array/record. Run the same case on the baseline tree (portability-audit-20261123, 42008722 = code at 150b335d)
and on portability-groundwork, one process at a time under a memory cap, and compare: every digest must match exactly.

  python tests/g1_identity_regression.py --tree <worktree> --case plant_G1 [--out file.jsonl]
cases: constants plant_G1 plant_G1H plant_H1 balance_push wbc_push tg_probe_G1
No portability probe runs; G1/G1H/H1 only; nothing is written except --out (and pytest-style tmp dirs for tg_probe_G1)."""
import os, sys, json, hashlib, argparse, time, tempfile
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
ap = argparse.ArgumentParser(); ap.add_argument("--tree", required=True); ap.add_argument("--case", required=True); ap.add_argument("--out")
A = ap.parse_args()
TREE = os.path.abspath(A.tree); sys.path.insert(0, os.path.join(TREE, "src"))
import numpy as np


def H(x):
    """Exact digest: arrays by dtype+shape+bytes, everything else by canonical JSON (floats via repr)."""
    h = hashlib.sha256()
    def feed(o):
        if isinstance(o, np.ndarray): h.update(f"nd{o.dtype}{o.shape}".encode()); h.update(np.ascontiguousarray(o).tobytes())
        elif isinstance(o, dict):
            h.update(b"{")
            for k in o: feed(k); feed(o[k])
            h.update(b"}")
        elif isinstance(o, (list, tuple, set)):
            h.update(type(o).__name__.encode()); [feed(v) for v in (sorted(o, key=repr) if isinstance(o, set) else o)]
        elif isinstance(o, (np.floating, float)): h.update(float(o).hex().encode())
        elif isinstance(o, (np.integer, int, bool, np.bool_)): h.update(repr(int(o) if not isinstance(o, (bool, np.bool_)) else bool(o)).encode())
        elif isinstance(o, str): h.update(repr(o.replace(TREE, "<REPO>")).encode())    # worktree root differs between trees
        else: h.update(repr(o).encode())
    feed(x); return h.hexdigest()[:20]


def model_digest(m):
    return {f: H(np.array(getattr(m, f))) for f in ("actuator_gainprm", "actuator_biasprm", "actuator_biastype", "actuator_forcerange",
            "actuator_ctrlrange", "actuator_forcelimited", "actuator_ctrllimited", "geom_solref", "geom_friction", "jnt_range",
            "dof_damping", "dof_armature", "body_mass", "key_qpos")} | {"timestep": float(m.opt.timestep).hex()}


def plant_digest(S):
    out = dict(model=model_digest(S["m"]), q_settled=H(np.asarray(S["q_settled"])), v_settled=H(np.asarray(S["v_settled"])),
               held=H([tuple(float(x) if isinstance(x, (float, np.floating)) else int(x) for x in h) for h in S["held"]]),
               foot_geoms=H(set(int(g) for g in S["foot_geoms"])), act_dof=H(np.asarray(S["act_dof"])) if "act_dof" in S else None,
               keys=sorted(k for k in S if not k.startswith("_")))
    out["keys"] = H(out["keys"]); return out


t0 = time.time(); case = A.case; res = {}
if case == "constants":
    import branch_i as BI, balance as B, throw as T
    from engine import world as W, core, precision_pinch as PP, object_path as OP
    res = dict(ROBOTS=H(BI.ROBOTS), ROBOTS_json=hashlib.sha256(json.dumps(BI.ROBOTS, sort_keys=True, default=str).replace(TREE, "<REPO>").encode()).hexdigest()[:20],
               CFG=H(T.CFG), CFG_json=hashlib.sha256(json.dumps(T.CFG, sort_keys=True, default=str).replace(TREE, "<REPO>").encode()).hexdigest()[:20],
               world=H([W.SCENE_DIRS, W.BASE, W.HAND, W.FINGER_JOINTS, W.FINGER_OPEN, W.FINGER_CLOSE, W.SCENE_DIR]),
               balance=H([B.JN, B.CROUCH_DIR]), core=H([core.LANDING_PAR, core.H1_START]),
               pinch=H([PP.TOP, PP.HAND, PP.OBJ_XY, PP.ARM, PP.FJ, OP.CONTACT_LINK]),
               solref={r: BI.geom_solref(r) for r in BI.ROBOTS})
elif case.startswith("plant_"):
    from engine import core
    import branch_i as BI
    r = case.split("_", 1)[1]; S = core.plant(r, fresh=True)
    res = dict(at_DT_OPT=plant_digest(S))
    BI.apply_dt(S, 5e-4); res["at_5e-4"] = plant_digest(S)          # apply_dt rebuilds holds and re-settles
elif case == "balance_push":
    from engine import core
    import balance as B
    S = core.plant("G1", fresh=True); ctrl, par = core.landing_controller(S, "G1")
    o = B.simulate(S, ctrl, np.array(S["q_settled"]), np.array(S["v_settled"]), T=1.5, push=(0.3, 0.1, [90.0, 0.0, 0.0]), record=True)
    res = dict(ok=o["ok"], metrics=H({k: v for k, v in o.items() if k != "trace"}), trace=H(o["trace"]), n=len(o["trace"]))
elif case == "wbc_push":
    from wbc import run as WR
    o = WR.rollout("G1", T=2.0, push=(120.0, 0.1, (1.0, 0.0, 0.0)), t_push=0.5, record_q=True)
    drop = ("wall_s", "solve_ms_mean", "solve_ms_max")
    res = dict(ok=o["ok"], reason=o["reason"], q=H(o["q"]), trace=H(o["trace"]), worst=H(o["worst"]),
               record=H({k: v for k, v in o.items() if k not in drop}))
elif case == "tg_probe_G1":
    os.environ.pop("TG_BODY_SPEC", None)
    sys.path.insert(0, os.path.join(TREE, "results", "v101", "torque"))
    import mujoco, tg_probe
    from engine import core
    import balance as B
    from movement_law.paths import MODELS_S
    out = tempfile.mkdtemp(prefix="g1id_probe_")
    S = core.plant("G1", fresh=True); ctrl, par = core.landing_controller(S, "G1")
    P = tg_probe.Probe(mujoco, out, f"{MODELS_S}/mujoco_menagerie/unitree_g1")
    try: o = B.simulate(S, ctrl, np.array(S["q_settled"]), np.array(S["v_settled"]), T=1.0, push=(0.3, 0.1, [150.0, 0.0, 0.0]), record=True)
    finally: mujoco.mj_step = P.orig
    P.close()
    import glob
    recs = sorted((json.load(open(f)) for f in glob.glob(os.path.join(out, "*.json"))), key=lambda r: r["k"])
    keep = lambda r: {k: v for k, v in r.items() if k not in ("tag", "pid", "wall_s", "callers")}
    res = dict(n_records=len(recs), records=H([keep(r) for r in recs]), trace=H(o["trace"]),
               actuators=H([r["actuators"] for r in recs]), unsupported=[r["unsupported"] for r in recs],
               n_clipped=sum(a["steps_clipped"] for r in recs for a in r["actuators"]))
else:
    raise SystemExit(f"unknown case {case}")
line = dict(case=case, tree=TREE, res=res, wall_s=round(time.time() - t0, 1))
print(json.dumps(line))
if A.out:
    with open(A.out, "a") as f: f.write(json.dumps(line) + "\n")
