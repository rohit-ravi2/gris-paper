"""Tim: the deterministic tools a lab card may call. Each tool declares its knobs, its outputs, a run count, and a cap.

Knobs are controller settings that apply to every object. Robot hardware, contact constants, gates, and pad height are
not knobs, so no card can reach them.
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMP = os.path.join(ROOT, "results", "overnight", "competence")
H2_OBJECTS = ("cube3", "cube2", "pen", "disc")
H5A_OBJECTS = ("sphere15", "cube4", "block", "cyl2x8", "plate_slot", "mug")
OBJECT_NAMES = H2_OBJECTS + H5A_OBJECTS
DTS = (0.001, 0.0005)
# code identity as loaded by this process (the ledger records this, not the file as it may later stand on disk)
import hashlib as _hl
CODE_HASH = {f: _hl.sha256(open(os.path.join(ROOT, "src", "engine", f), "rb").read()).hexdigest()[:16]
             for f in ("lab.py", "lab_tools.py", "precision_pinch.py")}

# Fresh conditions for the sealed suite, drawn once from a frozen seed. Nothing has been run on them before this file.
_rng = np.random.default_rng(20261025)
SEALED_V1 = {f"S{i + 1}": dict(dx=round(float(_rng.uniform(-0.012, 0.012)), 4), dy=round(float(_rng.uniform(-0.012, 0.012)), 4),
                               yaw=round(float(_rng.uniform(-0.25, 0.25)), 3), mass=round(float(_rng.uniform(0.85, 1.3)), 3),
                               mu=round(float(_rng.uniform(0.78, 0.95)), 3)) for i in range(3)}


def _conds():
    from engine import precision_pinch as PP
    return dict(nom={}, **PP.PERTS, **PP.TRAIN), PP


def suite(name):
    conds, PP = _conds()
    if name == "dev":
        return [(o, k, conds[k]) for o in H2_OBJECTS for k in ("nom", "T1", "T2")]
    if name == "seen_h5a":
        return [(o, k, conds[k]) for o in H5A_OBJECTS for k in ("nom", "P1", "P2", "P3", "P4")]
    if name == "sealed_v1":
        return [(o, k, c) for o in H5A_OBJECTS for k, c in SEALED_V1.items()]
    if name == "sealed_v2":
        return [(o, k, c) for o in H5A_OBJECTS for k, c in SEALED_V2.items()]
    if name == "sealed_v3":
        return [(o, k, c) for o in H5A_OBJECTS for k, c in SEALED_V3.items()]
    if name == "sealed_v4":
        return [(o, k, c) for o in H5A_OBJECTS for k, c in SEALED_V4.items()]
    raise ValueError(f"no suite {name}")


_rng2 = np.random.default_rng(20261026)
SEALED_V2 = {f"R{i + 1}": dict(dx=round(float(_rng2.uniform(-0.012, 0.012)), 4), dy=round(float(_rng2.uniform(-0.012, 0.012)), 4),
                               yaw=round(float(_rng2.uniform(-0.25, 0.25)), 3), mass=round(float(_rng2.uniform(0.85, 1.3)), 3),
                               mu=round(float(_rng2.uniform(0.78, 0.95)), 3)) for i in range(3)}
_rng3 = np.random.default_rng(20261027)
SEALED_V3 = {f"Q{i + 1}": dict(dx=round(float(_rng3.uniform(-0.012, 0.012)), 4), dy=round(float(_rng3.uniform(-0.012, 0.012)), 4),
                               yaw=round(float(_rng3.uniform(-0.25, 0.25)), 3), mass=round(float(_rng3.uniform(0.85, 1.3)), 3),
                               mu=round(float(_rng3.uniform(0.78, 0.95)), 3)) for i in range(10)}   # 10 draws: the confirmation suite
_rng4 = np.random.default_rng(20261028)
SEALED_V4 = {f"W{i + 1}": dict(dx=round(float(_rng4.uniform(-0.012, 0.012)), 4), dy=round(float(_rng4.uniform(-0.012, 0.012)), 4),
                               yaw=round(float(_rng4.uniform(-0.25, 0.25)), 3), mass=round(float(_rng4.uniform(0.85, 1.3)), 3),
                               mu=round(float(_rng4.uniform(0.78, 0.95)), 3)) for i in range(10)}   # second 10-draw confirmation suite
SEALED = ("sealed_v1", "sealed_v2", "sealed_v3", "sealed_v4")
SUITES = ("dev", "seen_h5a", "sealed_v1", "sealed_v2", "sealed_v3", "sealed_v4")
CONTROL_KEYS = ("grip", "track", "approach", "ff", "body_ik", "preshape")
BASELINE_CTL = dict(grip="search", track="baseline", approach="vertical", ff="off", body_ik="off", preshape="off")   # the frozen pre-loop controller


def _grasp_job(args):
    obj, cond, pert, dt, ctl = args
    os.environ["GRIP_REFLEX"] = "0"
    os.environ["GRIP_LAW"] = "v1"
    os.environ["H2_SAGCORR"] = "0"
    os.environ["H2_PRECLEAR"] = "0"
    os.environ["H2_REACHSCAN"] = "0"
    if ctl["approach"] == "vertical":
        os.environ.pop("H2_APPROACH", None)
    else:
        os.environ["H2_APPROACH"] = ctl["approach"]
    from engine import h5a_heldout  # noqa: F401  registers the held-out objects
    from engine import precision_pinch as PP
    PP.GRIP = ctl["grip"]
    PP.TRACK = "" if ctl["track"] == "baseline" else ctl["track"]
    PP.ARM_FF = ctl["ff"] == "on"
    PP.BODY_IK = ctl["body_ik"] == "on"
    PP.PRESHAPE = ctl["preshape"] if ctl["preshape"] in ("clear", "clear10", "clear_fb") else "fixed"
    PP.PLAN_FILE = f"{h5a_heldout.OUT}/plans.json" if obj in H5A_OBJECTS else None
    if not PP.load_plan(obj).get("feasible", True):   # the spec-derived plan says this contact class cannot be made here
        return dict(obj=obj, cond=cond, dt=dt, ok=False, hold=False, lift=0.0, unsupported=True,
                    reasons=["UNSUPPORTED_CONTACT_CLASS"])
    try:
        r = PP.run_one(obj, np.zeros(PP.NZ), dt, pert=pert, seed=0, reflex=False)
    except Exception as ex:  # a broken plant is a recorded failure, not a silent skip
        return dict(obj=obj, cond=cond, dt=dt, ok=False, hold=False, lift=0.0, error=str(ex)[:200])
    lift = float(r.get("lift") or 0.0)
    slip_hold = r.get("slip_hold")
    hold = lift >= PP.LIFT - 0.01 and slip_hold is not None and float(slip_hold) < PP.SLIP_MAX
    return dict(obj=obj, cond=cond, dt=dt, ok=bool(r["ok"]), hold=bool(hold), lift=round(lift, 4),
                slip=r.get("slip"), slip_hold=slip_hold, reasons=r.get("reasons"), grip_frac=r.get("grip_frac"),
                c_err_mm=r.get("c_err_mm"), pre_mm=r.get("pre_mm"), pre_base_mm=r.get("pre_base_mm"), pre_arm_mm=r.get("pre_arm_mm"), body_ik_pos_mm=r.get("body_ik_pos_mm"), body_ik_rot_rad=r.get("body_ik_rot_rad"), margin_mm=r.get("margin_mm"), preshape_gap_mm=r.get("preshape_gap_mm"), kin_z_mm=r.get("kin_z_mm"), W_pos=r.get("W_pos"),
                pad_steps=r.get("pad_steps"), stop_reason=r.get("stop_reason"), first_contact=r.get("first_contact"),
                swept_status=r.get("swept_status"))


def _scenes(cases):
    """Write any missing generated scene once, serially, so parallel workers never race on the same file."""
    from engine import h5a_heldout  # noqa: F401
    from engine import precision_pinch as PP
    for o, _, c in cases:
        PP.scene(o, {k: c[k] for k in ("dx", "dy", "yaw") if k in c})


def _pool(jobs, fn):
    workers = int(os.environ.get("LAB_WORKERS", "6"))
    with Pool(workers, maxtasksperchild=1) as pool:
        return pool.map(fn, jobs, chunksize=1)


def _summary(rows, objects):
    def frac(xs):
        return round(sum(xs) / len(xs), 4) if xs else 0.0
    out = dict(n_runs=len(rows), errors=sum(1 for r in rows if r.get("error")))
    out["pass_frac"] = frac([r["ok"] for r in rows])
    out["hold_frac"] = frac([r["hold"] for r in rows])
    for dt, tag in ((0.001, "1ms"), (0.0005, "05ms")):
        out[f"pass_{tag}"] = frac([r["ok"] for r in rows if r["dt"] == dt])
    pair = {}
    for r in rows:
        pair.setdefault((r["obj"], r["cond"]), {})[r["dt"]] = r["ok"]
    both = [v.get(0.001) and v.get(0.0005) for v in pair.values()]
    out["pass_both_dt"] = frac(both)
    n_, k_ = len(both), sum(1 for b in both if b)
    if n_:
        z, ph = 1.96, k_ / n_
        c_ = (ph + z * z / (2 * n_)) / (1 + z * z / n_); h_ = z * np.sqrt(ph * (1 - ph) / n_ + z * z / (4 * n_ * n_)) / (1 + z * z / n_)
        out["both_dt_ci_lo"], out["both_dt_ci_hi"] = round(float(c_ - h_), 4), round(float(c_ + h_), 4)
    else:
        out["both_dt_ci_lo"], out["both_dt_ci_hi"] = 0.0, 0.0
    out["dt_disagree"] = frac([v.get(0.001) != v.get(0.0005) for v in pair.values()])
    objs = []
    for o in OBJECT_NAMES:
        xs = [r["ok"] for r in rows if r["obj"] == o]
        out[f"obj_{o}"] = frac(xs) if xs else -1.0
        if xs:
            objs.append(out[f"obj_{o}"])
    out["worst_obj"] = min(objs) if objs else 0.0
    unsup = {r["obj"] for r in rows if r.get("unsupported")}
    out["n_unsupported_objects"] = len(unsup)
    out["supported_pass_frac"] = frac([r["ok"] for r in rows if r["obj"] not in unsup])
    ce = [float(r["c_err_mm"]) for r in rows if r.get("c_err_mm") is not None]
    pr = [float(r["pre_mm"]) for r in rows if r.get("pre_mm") is not None]
    out["c_err_mean_mm"] = round(float(np.mean(ce)), 2) if ce else 99.0
    out["c_err_absmax_mm"] = round(float(np.max(np.abs(ce))), 2) if ce else 99.0
    out["pre_mean_mm"] = round(float(np.mean(pr)), 2) if pr else 99.0
    pg = [float(r["preshape_gap_mm"]) for r in rows if r.get("preshape_gap_mm") is not None]
    out["preshape_gap_min_mm"] = round(min(pg), 2) if pg else -99.0
    bk = [float(r["body_ik_pos_mm"]) for r in rows if r.get("body_ik_pos_mm") is not None]
    out["body_ik_res_max_mm"] = round(max(bk), 2) if bk else -1.0
    for key in ("pre_base_mm", "pre_arm_mm"):
        xs = [float(r[key]) for r in rows if r.get(key) is not None]
        out[key.replace("_mm", "_mean_mm")] = round(float(np.mean(xs)), 2) if xs else 99.0
    out["objects_any_pass"] = sum(1 for x in objs if x > 0)
    out["objects_all_pass"] = sum(1 for x in objs if x >= 1.0)
    return out


def grasp_suite(params, artifact):
    ctl = {k: params.get(k, "off") for k in CONTROL_KEYS}
    cases = suite(params["suite"])
    _scenes(cases)
    jobs = [(o, k, c, dt, ctl) for o, k, c in cases for dt in DTS]
    rows = _pool(jobs, _grasp_job)
    out = _summary(rows, OBJECT_NAMES)
    json.dump(dict(params=params, rows=rows, outputs=out), open(artifact, "w"), indent=1, default=str)
    return out


def _grasp_check(params, ledger):
    """The sealed suite runs once per candidate, and only for the exact controller that already ran on dev."""
    reasons = []
    ctl = {k: params.get(k, "off") for k in CONTROL_KEYS}
    if params.get("suite") not in SEALED and ctl != BASELINE_CTL:
        base = [e for e in ledger if e["kind"] == "accepted" and e["card"]["tool"] == "grasp_suite"
                and e["card"]["params"].get("suite") == params.get("suite")
                and {k: e["card"]["params"].get(k, "off") for k in CONTROL_KEYS} == BASELINE_CTL]
        done = {e.get("card_id") for e in ledger if e["kind"] == "result"}
        if not any(b["card_id"] in done for b in base):
            reasons.append(f"run the baseline controller {BASELINE_CTL} on suite {params.get('suite')} first")
    if params.get("suite") not in SEALED:
        return reasons
    cand = params.get("candidate")
    if not cand:
        return ["the sealed suite needs `candidate`: the dev card whose controller is frozen"]
    res = [e for e in ledger if e.get("card_id") == cand and e["kind"] == "result"]
    if not res:
        return [f"candidate {cand} has no dev result"]
    cc = res[-1]
    card = next((e["card"] for e in ledger if e.get("card_id") == cand and e["kind"] == "accepted"), None)
    if card is None or card["params"].get("suite") != "dev":
        reasons.append(f"candidate {cand} did not run on the dev suite")
    elif any(card["params"].get(k, "off") != params.get(k, "off") for k in CONTROL_KEYS):
        reasons.append("controller settings differ from the frozen candidate")
    suite_ = params.get("suite")
    for e in ledger:
        if e["kind"] == "accepted" and e["card"]["params"].get("suite") == suite_ and e["card"]["params"].get("candidate") == cand:
            reasons.append(f"{suite_} already ran for candidate {cand}")
    opened = [e["seq"] for e in ledger if e["kind"] == "accepted" and e["card"]["params"].get("suite") == suite_]
    born = [e["seq"] for e in ledger if e["kind"] == "accepted" and e.get("card_id") == cand]
    if opened and born and born[0] > opened[0]:
        reasons.append(f"candidate {cand} was frozen after {suite_} was first opened; use a sealed suite opened later")
    del cc
    return reasons


# ---------------------------------------------------------------- P3 boundary
MASS_GRID = (1.0, 1.25, 1.5, 2.0)
MU_GRID = (1.0, 0.8, 0.65, 0.5)
P3_POSE = dict(dx=0.006, dy=0.012, yaw=0.10)


def grasp_boundary(params, artifact):
    ctl = {k: params.get(k, "off") for k in CONTROL_KEYS}
    jobs = [("sphere15", f"m{m}_mu{u}", dict(P3_POSE, mass=m, mu=u), dt, ctl)
            for m in MASS_GRID for u in MU_GRID for dt in DTS]
    rows = _pool(jobs, _grasp_job)
    ok = {(r["cond"], r["dt"]): r["ok"] for r in rows}
    both = {(m, u): ok[(f"m{m}_mu{u}", 0.001)] and ok[(f"m{m}_mu{u}", 0.0005)] for m in MASS_GRID for u in MU_GRID}
    out = _summary(rows, ("sphere15",))
    out["p3_cell_both"] = 1.0 if both[(1.25, 0.8)] else 0.0
    out["min_mu_both_m1"] = min([u for u in MU_GRID if both[(1.0, u)]], default=9.0)
    out["min_mu_both_m125"] = min([u for u in MU_GRID if both[(1.25, u)]], default=9.0)
    out["max_mass_both_mu08"] = max([m for m in MASS_GRID if both[(m, 0.8)]], default=0.0)
    out["cells_both"] = float(sum(both.values()))
    json.dump(dict(params=params, rows=rows, outputs=out), open(artifact, "w"), indent=1, default=str)
    return out


# ---------------------------------------------------------------- wall push (sustained force, unilateral palm contact)
WALL_FORCES = (20, 40, 60)


def _wall_job(args):
    F, dt, ramp = args
    from engine import wall_push as WP
    try:
        r = WP.run(F, dt=dt, law=True, seed=0, T_ramp=float(ramp))
    except Exception as ex:  # a broken plant is a recorded failure
        return dict(F=F, dt=dt, ok=0, error=str(ex)[:200])
    keep = ("ok", "F_mean", "F_err_frac", "foot_travel_max", "palm_slip_m", "pelvis_drift", "palm_contact_frac",
            "util_max", "sat_frac", "fail_gates", "reason")
    return dict(F=F, dt=dt, **{k: r.get(k) for k in keep})


def wall_ladder(params, artifact):
    jobs = [(F, dt, params["ramp"]) for F in WALL_FORCES for dt in DTS]
    workers = int(os.environ.get("LAB_WORKERS", "6"))
    with Pool(min(workers, len(jobs)), maxtasksperchild=1) as pool:
        rows = pool.map(_wall_job, jobs, chunksize=1)
    ok = {(r["F"], r["dt"]): bool(r.get("ok")) for r in rows}
    out = dict(n_runs=len(rows), errors=sum(1 for r in rows if r.get("error")))
    for F in WALL_FORCES:
        out[f"pass_{F}"] = 1.0 if ok[(F, 0.001)] and ok[(F, 0.0005)] else 0.0
        sub = [r for r in rows if r["F"] == F and not r.get("error")]
        out[f"foot_travel_{F}_mm"] = round(1000*max(float(r.get("foot_travel_max") or 0) for r in sub), 1) if sub else -1.0
        out[f"palm_slip_{F}_mm"] = round(1000*max(float(r.get("palm_slip_m") or 0) for r in sub), 1) if sub else -1.0
    out["max_F_both"] = float(max([F for F in WALL_FORCES if out[f"pass_{F}"]], default=0))
    json.dump(dict(params=params, rows=rows, outputs=out), open(artifact, "w"), indent=1, default=str)
    return out


# ---------------------------------------------------------------- hook grasp on loop objects
def loop_object(rng):
    """A handled object drawn from one frozen distribution: cylindrical body + vertical bar + two struts (the mug's form).
    Every dimension is drawn; nothing is chosen per object afterwards."""
    R = rng.uniform(0.028, 0.045); Hh = rng.uniform(0.035, 0.050); gap = rng.uniform(0.020, 0.034)
    t = rng.uniform(0.0028, 0.005); wy = rng.uniform(0.005, 0.009); s = 0.0035
    win = rng.uniform(0.014, 0.024); win = min(win, Hh - 2*s - 0.004)
    zc = float(np.clip(rng.uniform(-0.006, 0.006), -(Hh - win - 2*s - 0.002), Hh - win - 2*s - 0.002))
    mb = rng.uniform(0.08, 0.22); bar_x = -(R + gap + t); Bh = win + 2*s
    parts = [dict(kind="cylinder", size=[R, Hh, 0], pos=[0, 0, 0], mass=mb),
             dict(kind="box", size=[t, wy, Bh], pos=[bar_x, 0, zc], mass=0.006),
             dict(kind="box", size=[gap/2, wy, s], pos=[-(R + gap/2), 0, zc + win + s], mass=0.0045),
             dict(kind="box", size=[gap/2, wy, s], pos=[-(R + gap/2), 0, zc - win - s], mass=0.0045)]
    r6 = lambda v: [round(float(x), 5) for x in v]
    for pt in parts: pt["size"], pt["pos"], pt["mass"] = r6(pt["size"]), r6(pt["pos"]), round(float(pt["mass"]), 4)
    return dict(kind="cylinder", size=r6([R, Hh, 0]), mass=round(float(mb + 0.015), 4), h=round(2*Hh, 5), width=round(2*R, 5),
                support_h=round(float(Hh + zc - win), 5), parts=parts,
                feature=dict(xy=r6([bar_x, 0.0]), half=r6([t, wy, Bh]), bottom=round(float(Hh + zc - Bh), 5), top=round(float(Hh + zc + Bh), 5)))


def _loops(seed, n, prefix):
    rng = np.random.default_rng(seed)
    return {f"{prefix}{i + 1}": loop_object(rng) for i in range(n)}


LOOPS_DEV = _loops(20261101, 5, "loopd")
LOOPS_SEALED = _loops(20261102, 10, "loops")   # never printed; opened once per frozen construction


def _register_loops():
    from engine import h5a_heldout  # noqa: F401
    from engine import precision_pinch as PP
    PP.OBJECTS.update(LOOPS_DEV); PP.OBJECTS.update(LOOPS_SEALED)
    return PP


def hook_cases(name):
    _, PP = _conds()
    if name == "mug_seen":
        return [("mug", k, {} if k == "nom" else PP.PERTS[k]) for k in ("nom", "P1", "P2", "P3", "P4")]
    if name == "loops_dev":
        return [(o, "nom", {}) for o in LOOPS_DEV]
    if name == "loops_sealed":
        return [(o, "nom", {}) for o in LOOPS_SEALED]
    raise ValueError(name)


def _hook_job(args):
    obj, cond, pert, dt = args
    os.environ["GRIP_REFLEX"] = "0"
    for k in ("H2_SAGCORR", "H2_PRECLEAR", "H2_REACHSCAN"): os.environ[k] = "0"
    os.environ.pop("H2_APPROACH", None)
    _register_loops()
    from engine import hook_grasp as HG
    try:
        r = HG.run_one(obj, dt, pert or None, seed=0)
    except Exception as ex:  # a broken plan or plant is a recorded failure
        return dict(obj=obj, cond=cond, dt=dt, ok=False, unsupported=False, error=str(ex)[:200])
    return dict(obj=obj, cond=cond, dt=dt, ok=bool(r.get("ok")), unsupported=bool(r.get("unsupported")),
                reasons=r.get("reasons"), lift=r.get("lift"), slip=r.get("slip"), slip_hold=r.get("slip_hold"),
                loop=r.get("loop"))


def hook_suite(params, artifact):
    cases = hook_cases(params["suite"])
    PP = _register_loops()
    for o, _, c in cases:   # write any missing generated scene once, serially
        PP.scene(o, {k: c[k] for k in ("dx", "dy", "yaw") if k in c})
    rows = _pool([(o, k, c, dt) for o, k, c in cases for dt in DTS], _hook_job)
    pair = {}
    for r in rows:
        pair.setdefault((r["obj"], r["cond"]), {})[r["dt"]] = r
    sup = [v for v in pair.values() if not any(x.get("unsupported") for x in v.values())]
    both = [bool(v[0.001]["ok"] and v[0.0005]["ok"]) for v in sup]
    out = dict(n_runs=len(rows), errors=sum(1 for r in rows if r.get("error")), n_conditions=len(pair),
               n_unsupported=len(pair) - len(sup), n_supported=len(sup),
               supported_pass_both_dt=round(sum(both) / len(both), 4) if both else 0.0,
               all_pass_both_dt=round(sum(both) / len(pair), 4) if pair else 0.0)
    n_, k_ = len(both), sum(both)
    if n_:
        z, ph = 1.96, k_ / n_
        c_ = (ph + z*z/(2*n_)) / (1 + z*z/n_); h_ = z*np.sqrt(ph*(1 - ph)/n_ + z*z/(4*n_*n_)) / (1 + z*z/n_)
        out["supported_ci_lo"], out["supported_ci_hi"] = round(float(c_ - h_), 4), round(float(c_ + h_), 4)
    else:
        out["supported_ci_lo"], out["supported_ci_hi"] = 0.0, 0.0
    sl = [float(r["slip"]) for r in rows if r.get("slip") is not None and not r.get("unsupported")]
    out["slip_max_mm"] = round(1000*max(sl), 2) if sl else -1.0
    out["dt_disagree"] = round(sum(1 for v in sup if bool(v[0.001]["ok"]) != bool(v[0.0005]["ok"])) / len(sup), 4) if sup else 0.0
    json.dump(dict(params=params, rows=rows, outputs=out), open(artifact, "w"), indent=1, default=str)
    return out


def _hook_check(params, ledger):
    if params.get("suite") != "loops_sealed":
        return []
    reasons = []
    devs = [e.get("card_id") for e in ledger if e["kind"] == "accepted" and e["card"]["tool"] == "hook_suite"
            and e["card"]["params"].get("suite") == "loops_dev"]
    done = {e.get("card_id") for e in ledger if e["kind"] == "result"}
    if not any(d in done for d in devs):
        reasons.append("the hook needs a loops_dev result before loops_sealed")
    if any(e["kind"] == "accepted" and e["card"]["tool"] == "hook_suite" and e["card"]["params"].get("suite") == "loops_sealed"
           for e in ledger):
        reasons.append("loops_sealed already ran for this frozen hook construction")
    return reasons


# ---------------------------------------------------------------- contact-model fidelity (never a capability)
def p3_fidelity(params, artifact):
    """Same controller, contact dimension 4 (no rolling resistance) versus 6 (rolling and torsional friction from the
    friction vector already in the scene). A simulator-configuration result: it cannot feed a candidate."""
    ctl = {k: params.get(k, "off") for k in CONTROL_KEYS}
    cases = [(c, dict(P3_POSE, **extra)) for c, extra in (("nom", {}), ("p3", dict(mass=1.25, mu=0.8)))]
    jobs = [("sphere15", f"{c}_c{cd}", dict(pert, condim=cd), dt, ctl) for c, pert in cases for cd in (4, 6) for dt in DTS]
    rows = _pool(jobs, _grasp_job)
    ok = {(r["cond"], r["dt"]): r["ok"] for r in rows}
    out = dict(n_runs=len(rows), errors=sum(1 for r in rows if r.get("error")))
    for c in ("nom", "p3"):
        for cd in (4, 6):
            out[f"{c}_both_c{cd}"] = 1.0 if ok[(f"{c}_c{cd}", 0.001)] and ok[(f"{c}_c{cd}", 0.0005)] else 0.0
            out[f"{c}_1ms_c{cd}"] = 1.0 if ok[(f"{c}_c{cd}", 0.001)] else 0.0
    json.dump(dict(params=params, rows=rows, outputs=out, label="simulator configuration, not a capability"),
              open(artifact, "w"), indent=1, default=str)
    return out


# ---------------------------------------------------------------- P3 spin (stored data, no simulation)
def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _spin_series(row):
    out = []
    for s in row["measure"]["dense"]:
        cs = [c for c in s["contacts"] if c["fn"] > 0.02]
        fn = sum(c["fn"] for c in cs)
        w_rel = np.array(s["angvel"]) - np.array(s["wrist_angvel"])
        th = [c for c in cs if "thumb" in c["body"]]
        ix = [c for c in cs if "index" in c["body"] or "middle" in c["body"]]
        frac = None
        if th and ix and np.linalg.norm(w_rel) > 1e-6:
            R = _quat_mat(s["obj_quat"])
            axis = R @ (np.array(th[0]["point"]) - np.array(ix[0]["point"]))
            if np.linalg.norm(axis) > 1e-6:
                frac = float(abs(w_rel @ axis) / (np.linalg.norm(w_rel) * np.linalg.norm(axis)))
        out.append((float(s["t"]), fn, float(np.linalg.norm(w_rel)), frac))
    return out


def p3_spin(params, artifact):
    doc = json.load(open(os.path.join(COMP, "p3_transition.json")))
    rows = {(r["cell"], r["dt"]): r for r in doc["rows"]}
    fail = _spin_series(rows[("combined", 0.001)])
    twin = _spin_series(rows[("friction", 0.001)])
    fine = _spin_series(rows[("combined", 0.0005)])

    def window(series, a=9.30, b=9.40):
        return [x for x in series if a <= x[0] <= b]

    def at(series, t):
        return min(series, key=lambda x: abs(x[0] - t))
    fn0 = at(fail, 9.30)[1]
    drop_t = next((x[0] for x in fail if x[0] >= 9.30 and x[1] < 0.9 * fn0), 99.0)
    rise_t = next((x[0] for x in fail if x[0] >= 9.30 and x[2] > 0.5 and x[2] > 3 * max(at(twin, x[0])[2], 0.05)), 99.0)
    peak = max(window(fail), key=lambda x: x[2])
    out = dict(
        rel_spin_fail_peak=round(peak[2], 3),
        rel_spin_twin_peak=round(max(x[2] for x in window(twin)), 3),
        rel_spin_fine_peak=round(max(x[2] for x in window(fine)), 3),
        axis_frac_at_peak=round(peak[3] if peak[3] is not None else -1.0, 3),
        force_drop_t=round(drop_t, 4),
        spin_rise_t=round(rise_t, 4),
        spin_lead_s=round(drop_t - rise_t, 4),
    )
    json.dump(dict(outputs=out, fail=fail, twin=twin, fine=fine), open(artifact, "w"))
    return out


# ---------------------------------------------------------------- registry
CTL_PARAMS = {
    "grip": ("choice", ("search", "rated")),
    "track": ("choice", ("baseline", "pad")),
    "approach": ("choice", ("vertical", "side", "swept")),
    "ff": ("choice", ("off", "on"), "optional"),
    "body_ik": ("choice", ("off", "on"), "optional"),
    "preshape": ("choice", ("off", "clear", "clear10", "clear_fb"), "optional"),
}
GRASP_OUTPUTS = ("n_runs", "errors", "pass_frac", "hold_frac", "pass_1ms", "pass_05ms", "pass_both_dt", "dt_disagree",
                 "worst_obj", "objects_any_pass", "objects_all_pass",
                 "c_err_mean_mm", "c_err_absmax_mm", "pre_mean_mm",
                 "n_unsupported_objects", "supported_pass_frac", "pre_base_mean_mm", "pre_arm_mean_mm", "body_ik_res_max_mm", "preshape_gap_min_mm",
                 "both_dt_ci_lo", "both_dt_ci_hi") + tuple(f"obj_{o}" for o in OBJECT_NAMES)

def task_fanout(params, artifact):
    from engine import task_compiler as TC
    return TC.fanout(params["family"], int(params["n"]), int(params["seed"]), artifact=artifact)


TOOLS = {
    "task_fanout": dict(
        fn=task_fanout, max_runs=200, cost_s=200,
        params={"family": ("choice", ("place", "stack", "catch", "wrap", "throw")), "n": ("choice", ("8", "16", "24", "32", "48")), "seed": ("choice", tuple(str(i) for i in range(1, 50)))},
        outputs=("n_runs", "pass_1ms", "pass_05ms", "pass_both", "both_ci_lo", "both_ci_hi", "errors", "dt_disagree"),
        count=lambda p: 2*int(p["n"]),
        doc=("TASK FAN-OUT (overnight 2026-11-13, src/engine/task_compiler.py): n configurations of one task family drawn from a frozen "
             "seeded distribution, each compiled onto the capability its certificate admits and run by the gated executor at both "
             "timesteps in parallel workers. `place` = pinch an object (cube2/cube3/cube25, sealed-suite pose/mass/friction draw) and set "
             "it down at a drawn destination (contact-gated lowering, free-gated opening). `stack` = the same, set down on a drawn base "
             "cube. `catch` = a ball tossed from a drawn point and flight time, caught by the arrival gate with the catch pose from reach. "
             "`wrap` = a standing tool of drawn radius/length/mass wrapped and tilted to 90 deg, with the certificate's predicted tilt. `throw` = a floor target at a drawn distance (4-8 m) and bearing (+-20 deg): a 30-iteration state-release refine warm from the nearest stored throw, then fresh plants at both timesteps and 4 draws (pass = nominal hit at both and >= 3/4 draws). "
             "pass_both = fraction of configurations passing at BOTH timesteps; both_ci_* = Wilson 95%; errors = runs that raised."),
    ),
    "grasp_suite": dict(
        fn=grasp_suite, check=_grasp_check, max_runs=120, cost_s=60,
        params=dict(CTL_PARAMS, suite=("choice", SUITES), candidate=("ref", "dev card id", "optional")),
        outputs=GRASP_OUTPUTS,
        count=lambda p: 2 * len(suite(p["suite"])),
        doc=("Runs the frozen pinch construction (z = 0 plan, no per-object tuning, reflex off) on a suite of objects and "
             "conditions at both timesteps. A pass is the full gate: lift, slip under 5 mm through the 3 s hold and the "
             "2 s wrist shake, balance. `dev` = cube3, cube2, pen, disc x nominal, T1, T2 (24 runs). `seen_h5a` = the six "
             "held-out shapes x nominal, P1-P4 (60 runs; these conditions were inspected before). `sealed_v1` / `sealed_v2` = the six "
             "held-out shapes x 3 fresh pose/mass/friction draws each (36 runs); `sealed_v3` / `sealed_v4` = confirmation suites, 10 fresh draws per shape each (120 runs) (sealed suites: once per frozen candidate; a candidate frozen after a sealed suite was first opened must use a later suite). "
             "`grip`: `search` = finger torque limit 0.6 x declared rating (what every hand card since Oct 22 used), "
             "`rated` = 1.0 x declared rating. `track`: `pad` = the held 4 mm pad-midpoint step. `approach`: `side` = "
             "the shared sideways-retreat rule. `ff` (optional, default off): `on` adds arm gravity/bias feedforward to the "
             "arm servo targets (target + qfrc_bias/kp, inside the same ranges), the model-based fix for the arm tracking error. obj_<name> is that object's pass fraction (-1 if not in the suite). both_dt_ci_lo / both_dt_ci_hi = Wilson 95% interval on the fraction of conditions passing at BOTH timesteps. c_err_* = live pad-midpoint height error at the close (mm, + = above the plan); pre_mean_mm = the same error at the end of the descent, before closing (99 if unavailable). It splits as pre_base_mean_mm (the COMMANDED arm pose placed on the body as it actually stands then: error from the legs, waist and torso moving since the plan) + pre_arm_mean_mm (actual minus commanded arm: servo tracking). `body_ik` (optional, default off): `on` re-solves the arm IK for the same planned contact on the body as it actually stands, 6 times during the descent (vertical approach only), instead of once on the settled stance. body_ik_res_max_mm = the largest position residual of the final body_ik solve (mm; large = the arm cannot reach the target from the body as it stands; -1 if body_ik is off). `preshape` (optional, default off = the fixed 10 mm opening margin per side): `clear` picks the symmetric opening (1-16 mm per side) that maximizes the smallest gap between any hand geom and any object part or fixture at the planned grasp pose (geometry only, no object names); `clear10` does the same over 1-10 mm, so it only ever narrows the default opening; `clear_fb` is `clear`, except that when no opening clears (best gap < 0) it keeps the default opening. preshape_gap_min_mm = the smallest such gap over the suite (negative = no opening clears; -99 if preshape is off)."),
    ),
    "grasp_boundary": dict(
        fn=grasp_boundary, max_runs=32, cost_s=60,
        params=dict(CTL_PARAMS),
        outputs=GRASP_OUTPUTS + ("p3_cell_both", "min_mu_both_m1", "min_mu_both_m125", "max_mass_both_mu08", "cells_both"),
        count=lambda p: 2 * len(MASS_GRID) * len(MU_GRID),
        doc=("Sphere at the P3 pose over mass scale (1.0, 1.25, 1.5, 2.0) x friction scale (1.0, 0.8, 0.65, 0.5), both "
             "timesteps: the region where the grasp survives the shake. p3_cell_both = 1 if mass 1.25, friction 0.8 passes "
             "both timesteps. min_mu_both_* = lowest friction scale passing both timesteps at that mass (9 if none). "
             "max_mass_both_mu08 = highest mass passing at friction 0.8 (0 if none). cells_both = cells of 16 passing both."),
    ),
    "hook_suite": dict(
        fn=hook_suite, check=_hook_check, max_runs=30, cost_s=500, params={"suite": ("choice", ("mug_seen", "loops_dev", "loops_sealed"))},
        count=lambda p: 2 * len(hook_cases(p["suite"])),
        outputs=("n_runs", "errors", "n_conditions", "n_unsupported", "n_supported", "supported_pass_both_dt",
                 "all_pass_both_dt", "supported_ci_lo", "supported_ci_hi", "slip_max_mm", "dt_disagree"),
        doc=("HOOK GRASP, a new contact class (src/engine/hook_grasp.py, frozen): detects a graspable loop from an object's "
             "parts (bar + struts + body) or returns UNSUPPORTED with the geometric reason; hangs the object on the distal "
             "phalanx of one finger through the loop; same gates as grasp_suite (lift, 3 s hold, 2 s wrist shake), both "
             "timesteps. Built and developed on the mug (nominal, P1, P2), checked once on P3 and P4: 10/10. "
             "`mug_seen` = the mug x nominal, P1-P4 (seen). `loops_dev` = 5 generated loop objects (one frozen distribution "
             "of body radius/height, window gap/height, bar thickness/width, handle height, mass; nominal pose). "
             "`loops_sealed` = 10 more from the same distribution, never opened, run once, only after a loops_dev result. "
             "Some draws may be too tight for a finger: those should come back UNSUPPORTED. supported_* counts only "
             "objects the construction accepted; all_pass_both_dt counts every object. ~3-15 min per run (planning)."),
    ),
    "wall_ladder": dict(
        fn=wall_ladder, max_runs=6, cost_s=45, params={"ramp": ("choice", ("1.0", "2.5", "4.0"))}, count=lambda p: 6,
        outputs=("n_runs", "errors", "pass_20", "pass_40", "pass_60", "max_F_both", "foot_travel_20_mm",
                 "foot_travel_40_mm", "foot_travel_60_mm", "palm_slip_20_mm", "palm_slip_40_mm", "palm_slip_60_mm"),
        doc=("SUSTAINED FORCE, a different effect family: stock G1H stands facing a rigid wall and pushes with both palms "
             "through ordinary unilateral contact (no weld) to a declared horizontal force, held 4 s, at both timesteps. "
             "Pose from a spec-only capacity LP (predicted max 76.6 N); capacity-weighted palm-force law, gravity "
             "feed-forward, stand-controller CoP shift. Gates: force within 15%, palms on the wall >= 95% with slip < 2 cm, "
             "foot travel < 3 cm, pelvis drift < 10 cm. Round-0 build result (ramp 1.0 s): 20 N passes both timesteps; "
             "40-80 N fail on palm slip and foot travel because the stand controller lags the whole-body lean the ramp "
             "asks for (5-15 cm behind) and the thumb tips, which stand 2.9 cm proud of the palm, slide outward. "
             "`ramp` = seconds to ramp from the start pose to the full force. pass_F = 1 if force F passes at both "
             "timesteps; max_F_both = the largest such F (0 if none); *_mm = worst over both timesteps."),
    ),
    "p3_fidelity": dict(
        fn=p3_fidelity, max_runs=8, cost_s=60, params=dict(CTL_PARAMS), count=lambda p: 8,
        outputs=("n_runs", "errors", "nom_both_c4", "nom_both_c6", "p3_both_c4", "p3_both_c6",
                 "nom_1ms_c4", "nom_1ms_c6", "p3_1ms_c4", "p3_1ms_c6"),
        doc=("SIMULATOR-FIDELITY probe, never a capability: the sphere at the P3 pose, nominal and P3 mass/friction, with "
             "the object contact at condim 4 (MuJoCo point contact with sliding plus torsional friction; rolling is "
             "unresisted) versus condim 6 (adds rolling resistance from the scene's existing friction vector, "
             "0.0001 m). Real deformable fingertip pads resist rolling; a point contact does not. <c>_both_c<k> = 1 if that "
             "case passes at both timesteps."),
    ),
    "p3_spin": dict(
        fn=p3_spin, max_runs=0, cost_s=1, params={}, count=lambda p: 0,
        outputs=("rel_spin_fail_peak", "rel_spin_twin_peak", "rel_spin_fine_peak", "axis_frac_at_peak",
                 "force_drop_t", "spin_rise_t", "spin_lead_s"),
        doc=("No simulation. Reads the stored dense P3 traces (failing 1 ms combined, passing 1 ms friction-only twin, "
             "passing 0.5 ms combined). Sphere angular velocity relative to the wrist, 9.30-9.40 s (rad/s). "
             "axis_frac_at_peak = |w_rel . pinch axis| / |w_rel| at the failing peak (1 = spinning about the line through "
             "the thumb and index contacts). force_drop_t = first time grip force < 0.9 x its 9.30 s value. spin_rise_t = "
             "first time relative spin > 0.5 rad/s and > 3x the twin (99 if never). spin_lead_s = force_drop_t - spin_rise_t."),
    ),
}

FACTS = [
    "The movement engine derives each grasp from the hand and object geometry (pinch or tripod, pad profile, Jacobian "
    "force synthesis). The plan is frozen at z = 0 for held-out objects: no per-object search.",
    "Kinematic pad target error is 0.1-0.2 mm. Live pads close 6-12 mm high because the arm servo does not track the "
    "pose. One held 4 mm pad-midpoint step (`track=pad`) recovers the sphere lift at both timesteps.",
    "Cylinder, plate, and mug touch the object before the descent ends, so the pad step never runs on them. The shared "
    "sideways retreat (`approach=side`) did not recover them. The mug may need a hook or wrap grasp the construction lacks.",
    "P3 (sphere, mass x1.25, friction x0.8): quiet hold passes; the 2 Hz wrist shake drops it at 1 ms and not at 0.5 ms. "
    "Mass alone and friction alone pass. Grip force falls ~10 N in 30 ms at 9.33-9.36 s, before measurable slip.",
    "Every hand card since Oct 22 used `grip=search` with z = 0, which caps finger torque at 0.6 x the declared rating. "
    "The thumb_1 and index_0 joints sit at that cap (0.84 of 1.4 N m). `grip=rated` allows the full declared rating; "
    "it is within the hardware spec. The earlier claim that no further squeeze was available was made at the 0.6 cap.",
    "At 9.348 s the failing sphere turns at 1.34 rad/s in the world while the passing runs are near 0.2 rad/s. A two-point "
    "pinch leaves the sphere free to rotate about the line between the contacts, resisted only by torsional friction.",
    "The untuned v1 grip reflex engaged and lost P3 earlier (9.03 s).",
    "Smoke (one run, not a card): cube2 nominal 1 ms, grip=search, track=baseline: pads close +6.0 mm with ff=off and "
    "+9.4 mm with ff=on. Gravity feedforward raised the pads, so the high-pad bias is not servo sag.",
    "Track B (Oct 17) studied sustained force (sled push/pull) with the hand WELDED to the sled; unilateral palm contact "
    "was never tested. A wall-push construction is being built separately and is not a tool yet.",
    "Grasp type comes from the spec: the index and middle pads sit 57 mm apart, so objects shorter than about 7.7 cm get a "
    "two-finger pinch (thumb vs index) and longer ones a tripod. A third finger contact is geometrically impossible on the "
    "15 mm sphere, so rolling between two pads can only be resisted by grip force, pad geometry, or the contact model.",
    "The disc (3 mm thick, lying flat) has an INFEASIBLE spec-derived plan: a side pinch needs the fingertips 5-13 mm "
    "below the contact, inside the table. From round 4 on, grasp tools return such objects as UNSUPPORTED_CONTACT_CLASS "
    "without a rollout (still counted as not passing). Picking up a flat thin object needs a different primitive (slide to "
    "an edge, or tilt it against a support), which the construction does not have.",
    "Smoke (one run per row, nominal, 1 ms, grip=rated, track=baseline; NOT a card): pre-close pad error splits as "
    "cube2 +5.0 = base +7.6, arm -2.5 mm; sphere +4.8 = base +7.6, arm -2.8 mm. With body_ik=on: cube2 -2.4 = base 0.0, "
    "arm -2.4; sphere -2.6 = base 0.0, arm -2.6, and the sphere lifts with no pad step. The arm sag sign is what ff=on "
    "cancels; ff=on alone raised the pads because the base error dominated.",
    "Smoke (one run each, nominal, 1 ms, rated/body_ik/ff=on, preshape=clear; NOT a card): plate lifts (pre-close +0.4 mm, "
    "first contact at the close); cube2 passes (pre-close +0.7 mm); mug still fails, the index link striking the mug body "
    "during the descent (first contact 2.825 s, 33 mm above the plan).",
    "Cross-family pattern (orchestrator read, not a card): the hand's pre-close bias and the wall push's failure share a "
    "cause. The stand controller does not anticipate how the task moves the body: the torso drifts during a reach "
    "(+7.6 mm at the hand) and lags the lean a push needs (5-15 cm). body_ik compensates on the arm side for the hand only.",
    "Confirmed on sealed_v3 (60 unseen conditions, paired): baseline 0.30 [0.20, 0.43], rated/body_ik 0.63 [0.51, 0.74], "
    "rated/body_ik/preshape=clear 0.78 [0.66, 0.87]. The block fell to 16/20 under clear: on 2 draws no opening clears and the "
    "least-bad 1 mm opening lands on the block top (NOTE on that card). Named presets: pinch_v1 (baseline), pinch_v2 "
    "(rated/body_ik/clear), pinch_v2_1 (rated/body_ik/clear_fb). sealed_v3 is spent for every candidate frozen before it.",
    "Diagnostic (orchestrator, kinematic, nominal): the pre-shape clearance minimum on block and cube4 is set by the index "
    "fingertip link (an intended contact link) against the object, -0.6 / -0.5 mm at every opening, so the clearance curve is "
    "flat there and clear / clear_fb choose on a tie-break; on the plate the thumb link limits and opening helps (+2.6 mm). "
    "pinch_v2 and pinch_v2_1 tie on sealed_v4 (0.80); pinch_v2 stays the named construction.",
    "Wall push, geometry-chosen surface (orchestrator read of a builder's report, results/wall_push_contact/): a fingertip "
    "tripod surface chosen from hull facets failed at every force (the old flat hand passes 20 N). The binding problem is the "
    "arm: its plans ignore the torso (the arms collide with it in simulation, so they never reach the planned pose) and the "
    "joint-space arm servo cannot hold the hand orientation a multi-point contact needs. Not a tool; no knob addresses it yet.",
    "Hook on generated loops (lalima-hook-loopsdev-12): 0/3 accepted objects pass at both timesteps; larger bodies put the "
    "handle past the arm's reach (lift 6-7 cm) and wider gaps let the object swing; the mug-like loop passes at 1 ms only. "
    "loops_sealed stays unopened for this frozen hook.",
    "Verified constructions: 0. A construction is robust only if it passes at both timesteps across conditions and objects.",
]

OBJECTIVE = (
    "Increase how far one frozen, physics-derived grasp construction generalizes: the fraction of objects and conditions "
    "that pass the full gate at both timesteps, with no per-object settings. Prefer the measurement that best separates "
    "competing explanations for the current failures, and promote a controller setting to the sealed suite only after it "
    "wins on dev without losing objects. Report a result that rules your favoured idea out as readily as one that supports it."
)
