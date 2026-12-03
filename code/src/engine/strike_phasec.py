"""Strike comparison. Five variants, one budget, nominal tee and a taller tee.

Not a landing result. The hundred is not run. No new search.

The task is the stored stationary ball on a tee (strike_ball, seed 0). The
perturbation raises that ball by 0.12 m. A palm sphere sitting on the nominal
ball center misses the raised ball by 3 cm. A wider swing may still touch it.

Budget cap: 2 evaluations each. An evaluation is one policy on both tees at
both timesteps, or a feasibility answer with no rollout.

  direct imitation: stored z, stored amplitude, stored tscale, today's wind-up
    along the supplied direction (0, 0). The reference pin was never written.
    Nominal must match the stored speeds within 0.005 m/s or this script stops
    before the other variants.
  rules-only: zero knots, amplitude 0.6, tscale 1.02. That tscale is z = 0
    under the range (0.87, 1.17) this ledger was written with. The later
    default range is not used. Same forward wind-up on both tees.
  expert-guided: stored knots and amplitude. Tscale moves one quarter from
    the stored value toward 1.02. The wind-up stays forward. The ball position
    is not read.
  task-law: zero knots and the same prior scalars. The wind-up direction is
    the world direction from the settled palm to that tee's ball. The task
    cone stays (0, 0). The counted tscale is not read.
  task-law plus physical feedback: where the 1 ms palm got closest, if that
    distance does not meet the collider, one capped step of the aim. The cap
    is 0.30 rad. The cone is not a feedback signal.

Kept only if task-law or the feedback revision has strictly more valid cells
than direct imitation and strictly more than rules-only. Four cells: two tees,
two timesteps. A closer miss is not a keep.

Predictions, graded and not the keep rule:
  expert, nominal, 1 ms stays valid.
  expert, raised tee, 1 ms is not valid.
  task-law's 1 ms miss on the raised tee is shorter than rules-only's.
"""
import copy
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, "task_law"))

import throw as T
import strike_request as SR
from adapter import MovementLawAdapter
from engine.construct import SCENARIOS, make_task

OUT = os.path.join(ROOT, "results", "generalize_auto")
PLAN_PATH = os.path.join(OUT, "strike_plan.json")
RESULT_PATH = os.path.join(OUT, "strike_phasec.json")
REF_PATH = os.path.join(OUT, "strike_refs.pkl")
HORIZON_PATH = os.path.join(OUT, "strike_horizon.json")
STRETCH_PATH = os.path.join(OUT, "strike_stretch.json")
STRETCH_TSCALE = 0.644 / 0.49
GAIN_PATH = os.path.join(OUT, "strike_gain.json")
GAIN_OMEGA = 40.0
STANCE_PATH = os.path.join(OUT, "strike_stance.json")
STANCE_CROSS = {"nominal": 0.47, "perturbed": 0.46}
MATCH_SPEED = 0.005
FORWARD = (0.0, 0.0)


def _demand(base, pos):
    demand = copy.deepcopy(base)
    demand["object"] = dict(demand["object"], pos=[float(v) for v in pos])
    demand["direction"] = FORWARD
    return demand


def _palm(S):
    import mujoco
    d = mujoco.MjData(S["m"])
    d.qpos[:] = S["q_settled"]
    mujoco.mj_forward(S["m"], d)
    return [float(v) for v in d.site_xpos[S["site"]]]


def _pair(task, base):
    """Settled palms. Nominal plant first, then the raised tee. No strike rollout."""
    plants = {}
    palms = {}
    for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos())):
        demand = _demand(base, pos)
        S = task.plant(demand, dt=0.001)
        if S.get("site") is None:
            raise SystemExit("plant has no effector site")
        palms[name] = _palm(S)
        plants[name] = (S, demand)
        print(f"palm {name} {palms[name]} site {S['site']}", flush=True)
    aims = {name: SR.aim_from(palms[name], pos) for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos()))}
    return plants, palms, aims


def _plan_body(task, base, led):
    plants, palms, aims = _pair(task, base)
    step = SR.expert_step(led["result"]["tscale"])
    ad = MovementLawAdapter()
    feas = {}
    for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos())):
        feas[name] = ad.estimate_feasibility(dict(kind="strike", effector="right_palm", target=list(pos)))
    return dict(
        nominal_pos=list(SR.NOMINAL_POS),
        perturbed_pos=list(SR.perturbed_pos()),
        shift=list(SR.SHIFT),
        clearance_m=SR.sphere_clearance(),
        palms=palms,
        aims={k: [float(v[0]), float(v[1])] for k, v in aims.items()},
        prior_amp=SR.prior_amp(),
        prior_tscale=step["prior"],
        expert=step,
        ledger_amp=float(led["result"]["amp"]),
        ledger_tscale=float(led["result"]["tscale"]),
        feasibility={k: dict(status=v["status"], reason=v["reason"], ran=v["ran"]) for k, v in feas.items()},
        match_speed=MATCH_SPEED,
    )


def plan():
    os.makedirs(OUT, exist_ok=True)
    led = json.load(open(SR.ledger_path()))
    task, base = make_task("G1", SCENARIOS["strike_ball"])
    body = _plan_body(task, base, led)
    json.dump(body, open(PLAN_PATH, "w"), indent=1)
    print("plan", json.dumps(body), flush=True)
    print("wrote", PLAN_PATH, flush=True)


def _load_plan(task, base, led):
    if not os.path.exists(PLAN_PATH):
        raise SystemExit("no strike plan; run --plan before the rollouts")
    locked = json.load(open(PLAN_PATH))
    fresh = _plan_body(task, base, led)
    for name in ("nominal", "perturbed"):
        if max(abs(a - b) for a, b in zip(locked["palms"][name], fresh["palms"][name])) > 1e-6:
            raise SystemExit(f"palm {name} moved since the plan")
        if max(abs(a - b) for a, b in zip(locked["aims"][name], fresh["aims"][name])) > 1e-6:
            raise SystemExit(f"aim {name} moved since the plan")
        if fresh["feasibility"][name]["status"] != "feasible-but-unverified":
            raise SystemExit(f"{name} feasibility {fresh['feasibility'][name]}")
    if abs(fresh["expert"]["delta"] - locked["expert"]["delta"]) > 1e-12:
        raise SystemExit("expert step moved since the plan")
    return locked


def _reference(task, S, base, direction):
    demand = copy.deepcopy(base)
    demand["direction"] = (float(direction[0]), float(direction[1]))
    print(f"reference aim {demand['direction']}", flush=True)
    ref = task.ref(S, demand)
    print(f"reference built takeoff {float(ref['takeoff_ref']):.4f} wind {ref['windup_steps']} path {ref['path_steps']}", flush=True)
    return ref


def _zeros(S, ref):
    nT = len(S["types"])
    z = np.zeros(nT * T.NK + 3)
    z[nT * T.NK] = 2 * (float(ref["takeoff_ref"]) - T.T_REL_MIN) / (T.HOR - T.T_REL_MIN) - 1
    return z


def _params(task, S, demand, z, amp, tscale):
    p = task.unpack(S, demand, z)
    p["amp"] = float(amp)
    p["tscale"] = float(tscale)
    p["omega"] = 20.0
    return p


def _ctrl(task, S, demand, p, ref):
    if ref.get("prep_qpos") is not None:
        a0 = np.array([S["a_hold"][t] for t in S["types"]])
        a1 = task.one_foot_hold(S, demand, ref)
        t0 = 0.05 * p["tscale"]
        t1 = ref["t_prep_end"] * p["tscale"]
        S["hold_sched"] = lambda tt, a0=a0, a1=a1, t0=t0, t1=t1: a0 + (a1 - a0) * float(np.clip((tt - t0) / max(t1 - t0, 1e-6), 0.0, 1.0))
    else:
        S.pop("hold_sched", None)
    qad = np.asarray(S["jarr"]["qad"])
    if int(qad.max()) >= len(np.asarray(ref["Q"])[0]):
        raise SystemExit("reference is shorter than this plant's driven joints")
    return T.tracker(S, T.scaled_ref(ref, p["amp"]), p["omega"], p["tscale"])


def _roll(task, demand, p, ref, dt, record):
    """One rollout at the requested timestep.

    ImpactTask.plant caches one MuJoCo model per scene and apply_dt overwrites
    that model's timestep. A later 1 ms call would otherwise reuse the 0.5 ms
    model. Re-apply the timestep here so each cell is the dt it names.
    """
    import branch_i as BI
    S = task.plant(demand, dt=dt)
    BI.apply_dt(S, dt)
    if abs(float(S["m"].opt.timestep) - float(dt)) > 1e-12:
        raise SystemExit(f"timestep {S['m'].opt.timestep} != {dt}")
    ctrl = _ctrl(task, S, demand, p, ref)
    rec = task.rollout(S, demand, p, ctrl_fn=ctrl, record=record)
    return S, rec


def _row(variant, condition, dt, rec, aim, amp, tscale):
    extra = rec["extra"]
    return dict(
        variant=variant, condition=condition, dt=dt, valid=bool(rec["valid"]),
        ball_speed=float(extra["ball_speed"]), dmin=float(extra["dmin_obj"]),
        reasons=list(rec["reasons"]), ball_elev=float(extra["ball_elev"]),
        ball_az=float(extra["ball_az"]), aim=[float(aim[0]), float(aim[1])],
        amp=float(amp), tscale=float(tscale),
    )


def _show(row):
    print(f"{row['variant']} {row['condition']} dt={row['dt']} valid={row['valid']} "
          f"ball={row['ball_speed']:.4f} dmin={row['dmin']:.4f} reasons={row['reasons']}", flush=True)


def _closest(S, rec, ball):
    import mujoco
    trace = rec.get("trace") or {}
    if not trace.get("q"):
        raise SystemExit("1 ms trace has no qpos")
    m = S["m"]
    d = mujoco.MjData(m)
    sid = S["site"]
    ball = np.asarray(ball, float)
    best_d, best_p = 1e9, None
    for q in trace["q"]:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        palm = np.array(d.site_xpos[sid], float)
        dist = float(np.linalg.norm(palm - ball))
        if dist < best_d:
            best_d, best_p = dist, palm
    return best_d, [float(v) for v in best_p]


def _cells(task, demands, spec, refs, record_1ms):
    rows = []
    closest = {}
    for name in ("nominal", "perturbed"):
        demand = demands[name]
        p = spec[name]["p"]
        ref = refs[name]
        aim = spec[name]["aim"]
        for dt in (0.001, 0.0005):
            record = bool(record_1ms and dt == 0.001)
            S, rec = _roll(task, demand, p, ref, dt, record)
            row = _row(spec["variant"], name, dt, rec, aim, p["amp"], p["tscale"])
            rows.append(row)
            _show(row)
            if record:
                dist, palm = _closest(S, rec, demand["object"]["pos"])
                closest[name] = dict(trace_dmin=dist, palm=palm, task_dmin=row["dmin"])
                print(f"closest {name} trace {dist:.4f} task {row['dmin']:.4f} palm {palm}", flush=True)
            del rec
    return rows, closest


def _summary(name, rows, n_eval, info_gain):
    invalid = [r for r in rows if not r["valid"]]
    return dict(
        variant=name, n_valid=sum(1 for r in rows if r["valid"]), n_cells=len(rows),
        n_eval=n_eval, failure_cost=(None if not invalid else float(np.mean([r["dmin"] for r in invalid]))),
        info_gain=int(info_gain),
    )


def _bits(rows):
    return tuple(bool(r["valid"]) for r in rows)


def _rank_key(summary):
    cost = 0.0 if summary["failure_cost"] is None else summary["failure_cost"]
    return (-summary["n_valid"], cost, summary["n_eval"])


def _write(payload):
    os.makedirs(OUT, exist_ok=True)
    json.dump(payload, open(RESULT_PATH, "w"), indent=1, default=float)
    print("wrote", RESULT_PATH, flush=True)


def run():
    os.makedirs(OUT, exist_ok=True)
    led = json.load(open(SR.ledger_path()))
    task, base = make_task("G1", SCENARIOS["strike_ball"])
    locked = _load_plan(task, base, led)
    demands = {name: _demand(base, pos) for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos()))}
    S0 = task.plant(demands["nominal"], dt=0.001)
    aims = {name: tuple(locked["aims"][name]) for name in ("nominal", "perturbed")}
    ref_forward = _reference(task, S0, demands["nominal"], FORWARD)
    ref_aim = {name: _reference(task, S0, demands["nominal"], aims[name]) for name in ("nominal", "perturbed")}
    import pickle
    pickle.dump(dict(forward=ref_forward, aim=ref_aim), open(REF_PATH, "wb"))
    print("wrote", REF_PATH, flush=True)

    z_expert = np.asarray(led["z"], float)
    amp_expert = float(led["result"]["amp"])
    tscale_expert = float(led["result"]["tscale"])
    tscale_guided = float(locked["expert"]["after"])
    prior_amp = float(locked["prior_amp"])
    prior_tscale = float(locked["prior_tscale"])
    z_forward = _zeros(S0, ref_forward)
    z_aim = {name: _zeros(S0, ref_aim[name]) for name in ("nominal", "perturbed")}
    if len(z_expert) != len(z_forward):
        raise SystemExit(f"z length {len(z_expert)} != {len(z_forward)}")

    def spec_for(variant, z_by, amp, tscale, aim_by):
        out = {"variant": variant}
        for name in ("nominal", "perturbed"):
            demand = demands[name]
            z = z_by[name]
            out[name] = dict(p=_params(task, S0, demand, z, amp, tscale), aim=aim_by[name])
        return out

    forward_aim = {name: FORWARD for name in ("nominal", "perturbed")}
    z_same = {name: z_expert for name in ("nominal", "perturbed")}
    z_prior = {name: z_forward for name in ("nominal", "perturbed")}
    variants_1 = [
        spec_for("direct_imitation", z_same, amp_expert, tscale_expert, forward_aim),
        spec_for("rules_only", z_prior, prior_amp, prior_tscale, forward_aim),
        spec_for("expert_guided", z_same, amp_expert, tscale_guided, forward_aim),
        spec_for("task_law", z_aim, prior_amp, prior_tscale, aims),
    ]
    refs_of = {
        "direct_imitation": {name: ref_forward for name in ("nominal", "perturbed")},
        "rules_only": {name: ref_forward for name in ("nominal", "perturbed")},
        "expert_guided": {name: ref_forward for name in ("nominal", "perturbed")},
        "task_law": ref_aim,
    }

    scored = {}
    closest = {}
    stored = {m["dt"]: m for m in led["result"]["meas"]}
    for spec in variants_1:
        name = spec["variant"]
        print(f"rolling {name}", flush=True)
        rows, near = _cells(task, demands, spec, refs_of[name], record_1ms=(name == "task_law"))
        if name == "direct_imitation":
            for row in rows:
                if row["condition"] != "nominal":
                    continue
                meas = stored[row["dt"]]
                ok = row["valid"] is True and abs(row["ball_speed"] - float(meas["value"])) <= MATCH_SPEED and meas["valid"] is True
                if not ok:
                    payload = dict(plan=locked, mismatch=True, rows=rows, stored_meas=led["result"]["meas"])
                    _write(payload)
                    raise SystemExit(
                        f"imitation nominal dt={row['dt']} ball={row['ball_speed']} stored={meas['value']} valid={row['valid']} reasons={row['reasons']}"
                    )
            print("imitation nominal matches the stored strike", flush=True)
        scored[name] = rows
        if near:
            closest = near

    feedback_rows = scored["task_law"]
    feedback_eval = 1
    revision = {}
    need = False
    new_aims = dict(aims)
    for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos())):
        hit = closest[name]
        met = SR.contact_geometry(hit["trace_dmin"])
        revised, proposed, changed = SR.revise_aim(aims[name], hit["palm"], pos)
        revision[name] = dict(trace_dmin=hit["trace_dmin"], task_dmin=hit["task_dmin"], palm=hit["palm"],
                              proposed=[float(proposed[0]), float(proposed[1])],
                              revised=[float(revised[0]), float(revised[1])],
                              contact=bool(met), changed=bool(changed and not met))
        if (not met) and changed:
            new_aims[name] = revised
            need = True
        print(f"feedback {name} contact {met} changed {changed and not met} dmin {hit['trace_dmin']:.4f}", flush=True)
    if need:
        print("rolling task_law_feedback", flush=True)
        ref_new = {name: _reference(task, S0, demands["nominal"], new_aims[name]) for name in ("nominal", "perturbed")}
        pickle.dump(dict(forward=ref_forward, aim=ref_aim, revised=ref_new), open(REF_PATH, "wb"))
        z_new = {name: _zeros(S0, ref_new[name]) for name in ("nominal", "perturbed")}
        spec = spec_for("task_law_feedback", z_new, prior_amp, prior_tscale, new_aims)
        feedback_rows, _ = _cells(task, demands, spec, ref_new, record_1ms=False)
        feedback_eval = 2
    else:
        feedback_rows = [dict(r, variant="task_law_feedback") for r in scored["task_law"]]
        for row in feedback_rows:
            _show(row)

    im = scored["direct_imitation"]
    ru = scored["rules_only"]
    ex = scored["expert_guided"]
    tl = scored["task_law"]
    fb = feedback_rows
    im_bits = _bits(im)
    pred_expert_nominal = next(r["valid"] for r in ex if r["condition"] == "nominal" and r["dt"] == 0.001)
    pred_expert_raised = next(r["valid"] for r in ex if r["condition"] == "perturbed" and r["dt"] == 0.001)
    dmin_task = next(r["dmin"] for r in tl if r["condition"] == "perturbed" and r["dt"] == 0.001)
    dmin_rules = next(r["dmin"] for r in ru if r["condition"] == "perturbed" and r["dt"] == 0.001)
    predictions = dict(
        expert_nominal_1ms_valid=bool(pred_expert_nominal),
        expert_nominal_1ms_expected=True,
        expert_raised_1ms_valid=bool(pred_expert_raised),
        expert_raised_1ms_expected=False,
        task_raised_dmin=dmin_task,
        rules_raised_dmin=dmin_rules,
        task_closer_than_rules=bool(dmin_task < dmin_rules),
    )
    expert_pred_fails = (pred_expert_nominal is not True) or (pred_expert_raised is not False)
    task_pred_fails = not (dmin_task < dmin_rules)
    summaries = [
        _summary("direct_imitation", im, 1, _bits(im) != im_bits),
        _summary("rules_only", ru, 1, _bits(ru) != im_bits),
        _summary("expert_guided", ex, 1, (_bits(ex) != im_bits) or expert_pred_fails),
        _summary("task_law", tl, 1, (_bits(tl) != im_bits) or task_pred_fails),
        _summary("task_law_feedback", fb, feedback_eval, _bits(fb) != im_bits),
    ]
    best = min(summaries, key=_rank_key)
    im_sum = summaries[0]
    beats = any(s["variant"] != "direct_imitation" and _rank_key(s) < _rank_key(im_sum) for s in summaries)
    def _n(variant):
        return next(s["n_valid"] for s in summaries if s["variant"] == variant)
    kept = (_n("task_law") > _n("direct_imitation") and _n("task_law") > _n("rules_only")) or (
        _n("task_law_feedback") > _n("direct_imitation") and _n("task_law_feedback") > _n("rules_only"))
    payload = dict(
        plan=locked, revision=revision, predictions=predictions, summaries=summaries,
        better_alternative=best["variant"], beats_imitation=bool(beats), kept=bool(kept),
        rows=im + ru + ex + tl + fb, mismatch=False,
    )
    _write(payload)
    print(f"KEPT {kept} BETTER {best['variant']} BEATS {beats} "
          f"VALID im {_n('direct_imitation')} rules {_n('rules_only')} expert {_n('expert_guided')} "
          f"task {_n('task_law')} feedback {_n('task_law_feedback')}", flush=True)
    print(f"PREDICTIONS expert_nominal {predictions['expert_nominal_1ms_valid']} "
          f"expert_raised {predictions['expert_raised_1ms_valid']} "
          f"task_closer {predictions['task_closer_than_rules']} "
          f"dmin {dmin_task:.4f} vs {dmin_rules:.4f}", flush=True)


CLIPS = (
    ("strike_im_n0_1ms", "direct_imitation", "nominal"),
    ("strike_im_hi_1ms", "direct_imitation", "perturbed"),
    ("strike_rules_n0_1ms", "rules_only", "nominal"),
    ("strike_ex_n0_1ms", "expert_guided", "nominal"),
    ("strike_ex_hi_1ms", "expert_guided", "perturbed"),
    ("strike_task_n0_1ms", "task_law", "nominal"),
    ("strike_task_hi_1ms", "task_law", "perturbed"),
)


def _palm_path(S, qs, ball):
    import mujoco
    m = S["m"]
    d = mujoco.MjData(m)
    sid = S["site"]
    ball = np.asarray(ball, float)
    palm0 = None
    best = None
    travel = 0.0
    end = None
    for i, q in enumerate(qs):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        palm = np.array(d.site_xpos[sid], float)
        if palm0 is None:
            palm0 = palm.copy()
        dist = float(np.linalg.norm(palm - ball))
        travel = max(travel, float(np.linalg.norm(palm - palm0)))
        if best is None or dist < best[0]:
            best = (dist, i, palm.copy())
        end = palm
    return dict(d_stance=float(np.linalg.norm(palm0 - ball)), d_min=best[0], i_min=int(best[1]),
                d_end=float(np.linalg.norm(end - ball)), travel=travel,
                palm_min=[float(v) for v in best[2]])


def clips():
    """Replay the graded 1 ms swings for the clips. Not a new variant."""
    import pickle
    os.makedirs(os.path.join(OUT, "renders"), exist_ok=True)
    led = json.load(open(SR.ledger_path()))
    locked = json.load(open(PLAN_PATH))
    doc = json.load(open(RESULT_PATH))
    refs = pickle.load(open(REF_PATH, "rb"))
    graded = {(r["variant"], r["condition"], r["dt"]): r for r in doc["rows"]}
    task, base = make_task("G1", SCENARIOS["strike_ball"])
    demands = {name: _demand(base, pos) for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos()))}
    S0 = task.plant(demands["nominal"], dt=0.001)
    ref_forward = refs["forward"]
    ref_aim = refs["aim"]
    z_expert = np.asarray(led["z"], float)
    amp_e = float(led["result"]["amp"])
    ts_e = float(led["result"]["tscale"])
    ts_g = float(locked["expert"]["after"])
    aims = {name: tuple(locked["aims"][name]) for name in ("nominal", "perturbed")}
    z_forward = _zeros(S0, ref_forward)
    z_aim = {name: _zeros(S0, ref_aim[name]) for name in ("nominal", "perturbed")}
    choice = {
        "direct_imitation": (z_expert, amp_e, ts_e, ref_forward, FORWARD),
        "rules_only": (z_forward, locked["prior_amp"], locked["prior_tscale"], ref_forward, FORWARD),
        "expert_guided": (z_expert, amp_e, ts_g, ref_forward, FORWARD),
        "task_law": None,
    }
    travel = {}
    for stem, variant, cond in CLIPS:
        demand = demands[cond]
        if variant == "task_law":
            z, amp, ts, ref, aim = z_aim[cond], locked["prior_amp"], locked["prior_tscale"], ref_aim[cond], aims[cond]
        else:
            z, amp, ts, ref, aim = choice[variant]
            if isinstance(z, dict):
                z = z[cond]
        p = _params(task, S0, demand, z, amp, ts)
        S, rec = _roll(task, demand, p, ref, 0.001, True)
        row = _row(variant, cond, 0.001, rec, aim, p["amp"], p["tscale"])
        want = graded[(variant, cond, 0.001)]
        if abs(row["ball_speed"] - want["ball_speed"]) > 1e-6 or row["valid"] != want["valid"] or abs(row["dmin"] - want["dmin"]) > 1e-6:
            raise SystemExit(f"{stem} replay ball {row['ball_speed']} valid {row['valid']} dmin {row['dmin']} != graded")
        qs = rec["trace"]["q"]
        stats = _palm_path(S, qs, demand["object"]["pos"])
        stats["ball_speed"] = row["ball_speed"]
        stats["eff_speed"] = float(rec["extra"]["eff_speed"])
        stats["valid"] = row["valid"]
        stats["reasons"] = row["reasons"]
        travel[stem] = stats
        stride = max(1, int(round(0.01 / S["m"].opt.timestep)))
        Q = np.asarray(qs[::stride], float)
        scene = S["_setup_kw"]["mjcf"]
        look = np.asarray(demand["object"]["pos"], float)
        closest_t = stats["i_min"] * float(S["m"].opt.timestep)
        path = os.path.join(OUT, "renders", stem + ".npz")
        np.savez(path, Q=Q, dt=np.array(0.01), scene=np.array(scene), kind=np.array("strike"),
                 lookat=look, closest_t=np.array(closest_t))
        print(f"CLIP {stem} valid={row['valid']} ball={row['ball_speed']:.4f} dmin={row['dmin']:.4f} "
              f"travel={stats['travel']:.4f} d_stance={stats['d_stance']:.4f} d_end={stats['d_end']:.4f} "
              f"eff={stats['eff_speed']:.3f} reasons={row['reasons']}", flush=True)
        del rec
    json.dump(travel, open(os.path.join(OUT, "strike_palm.json"), "w"), indent=1)
    print("clips match the graded rows", flush=True)


def horizon():
    """Same prior controllers, cutoff at the reference horizon. Not a new variant.

    The release latent is set to +1 so the rollout runs to the horizon. Knots
    stay zero. Amplitude, tscale, omega, and the aim are the locked prior.
    """
    import pickle
    import mujoco
    locked = json.load(open(PLAN_PATH))
    refs = pickle.load(open(REF_PATH, "rb"))
    if "forward" not in refs or "aim" not in refs:
        raise SystemExit("strike refs missing forward or aim")
    task, base = make_task("G1", SCENARIOS["strike_ball"])
    demands = {name: _demand(base, pos) for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos()))}
    S0 = task.plant(demands["nominal"], dt=0.001)
    nT = len(S0["types"])
    aims = {name: tuple(locked["aims"][name]) for name in ("nominal", "perturbed")}
    cells = (
        ("rules_only", "nominal", refs["forward"], FORWARD),
        ("task_law", "nominal", refs["aim"]["nominal"], aims["nominal"]),
        ("task_law", "perturbed", refs["aim"]["perturbed"], aims["perturbed"]),
    )
    rows = []
    for variant, cond, ref, aim in cells:
        demand = demands[cond]
        z = _zeros(S0, ref)
        z[nT * T.NK] = 1.0
        for dt in (0.001, 0.0005):
            p = _params(task, S0, demand, z, locked["prior_amp"], locked["prior_tscale"])
            if abs(float(p["x"][-1]) - 1.0) > 1e-12:
                raise SystemExit(f"release latent {p['x'][-1]} != 1")
            if abs(float(p["amp"]) - float(locked["prior_amp"])) > 1e-12:
                raise SystemExit("amplitude moved")
            if abs(float(p["tscale"]) - float(locked["prior_tscale"])) > 1e-12:
                raise SystemExit("tscale moved")
            S, rec = _roll(task, demand, p, ref, dt, True)
            row = _row(variant, cond, dt, rec, aim, p["amp"], p["tscale"])
            qs = rec["trace"]["q"]
            pdt = float(S["m"].opt.timestep)
            ball = np.asarray(demand["object"]["pos"], float)
            d = mujoco.MjData(S["m"])
            dist = []
            for q in qs:
                d.qpos[:] = q
                mujoco.mj_forward(S["m"], d)
                dist.append(float(np.linalg.norm(d.site_xpos[S["site"]] - ball)))
            dist = np.asarray(dist)
            i_min = int(np.argmin(dist))
            i54 = min(int(round(0.54 / pdt)), len(dist) - 1)
            samples = []
            t_s = 0.0
            while t_s <= 0.80 + 1e-9:
                i = min(int(round(t_s / pdt)), len(dist) - 1)
                samples.append(dict(t=round(i * pdt, 4), dist=float(dist[i])))
                t_s += 0.05
            entry = dict(row, t_end=float((len(dist) - 1) * pdt),
                         d_stance=float(dist[0]), d_min=float(dist[i_min]),
                         t_min=float(i_min * pdt), d_at_0_54=float(dist[i54]),
                         samples=samples)
            if variant == "task_law" and cond == "nominal" and abs(dt - 0.001) < 1e-12:
                if abs(entry["d_at_0_54"] - 0.5355) > 0.01:
                    raise SystemExit(f"aimed nominal 1 ms at 0.54 s is {entry['d_at_0_54']} not 0.5355")
            rows.append(entry)
            print(f"HORIZON {variant} {cond} dt={dt} valid={row['valid']} ball={row['ball_speed']:.4f} "
                  f"dmin_grade={row['dmin']:.4f} d_min={entry['d_min']:.4f} t_min={entry['t_min']:.3f} "
                  f"d54={entry['d_at_0_54']:.4f} t_end={entry['t_end']:.3f} reasons={row['reasons']}", flush=True)
            del rec
    aimed = [r for r in rows if r["variant"] == "task_law" and r["condition"] == "nominal" and abs(r["dt"] - 0.001) < 1e-12][0]
    prediction = bool(aimed["d_min"] < 0.260)
    doc = dict(cutoff_s=0.80, match_m=0.5355, match_tol_m=0.01, prediction_closer_than_stance=prediction,
               kept=False, rows=rows)
    json.dump(doc, open(HORIZON_PATH, "w"), indent=1)
    print(f"PREDICTION closer_than_stance {prediction} d_min {aimed['d_min']:.4f}", flush=True)
    print("wrote", HORIZON_PATH, flush=True)


def horizon_clip():
    """Replay the two 1 ms aimed cells for a clip. Not a new cutoff."""
    import pickle
    locked = json.load(open(PLAN_PATH))
    doc = json.load(open(HORIZON_PATH))
    refs = pickle.load(open(REF_PATH, "rb"))
    task, base = make_task("G1", SCENARIOS["strike_ball"])
    demands = {name: _demand(base, pos) for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos()))}
    S0 = task.plant(demands["nominal"], dt=0.001)
    nT = len(S0["types"])
    aims = {name: tuple(locked["aims"][name]) for name in ("nominal", "perturbed")}
    want = {(r["variant"], r["condition"], r["dt"]): r for r in doc["rows"]}
    clips = (
        ("strike_hz_task_n0_1ms", "nominal", refs["aim"]["nominal"], aims["nominal"]),
        ("strike_hz_task_hi_1ms", "perturbed", refs["aim"]["perturbed"], aims["perturbed"]),
    )
    os.makedirs(os.path.join(OUT, "renders"), exist_ok=True)
    for stem, cond, ref, aim in clips:
        demand = demands[cond]
        z = _zeros(S0, ref)
        z[nT * T.NK] = 1.0
        p = _params(task, S0, demand, z, locked["prior_amp"], locked["prior_tscale"])
        S, rec = _roll(task, demand, p, ref, 0.001, True)
        row = _row("task_law", cond, 0.001, rec, aim, p["amp"], p["tscale"])
        graded = want[("task_law", cond, 0.001)]
        if abs(row["ball_speed"] - graded["ball_speed"]) > 1e-6 or row["valid"] != graded["valid"] or abs(row["dmin"] - graded["dmin"]) > 1e-6:
            raise SystemExit(f"{stem} replay does not match the horizon row")
        qs = rec["trace"]["q"]
        stats = _palm_path(S, qs, demand["object"]["pos"])
        if abs(stats["d_min"] - graded["d_min"]) > 1e-6:
            raise SystemExit(f"{stem} palm min {stats['d_min']} != {graded['d_min']}")
        stride = max(1, int(round(0.01 / float(S["m"].opt.timestep))))
        Q = np.asarray(qs[::stride], float)
        path = os.path.join(OUT, "renders", stem + ".npz")
        np.savez(path, Q=Q, dt=np.array(0.01), scene=np.array(S["_setup_kw"]["mjcf"]),
                 kind=np.array("strike"), lookat=np.asarray(demand["object"]["pos"], float),
                 closest_t=np.array(stats["i_min"] * float(S["m"].opt.timestep)))
        print(f"HCLIP {stem} d_min={stats['d_min']:.4f} t_min={stats['i_min'] * float(S['m'].opt.timestep):.3f} "
              f"d_end={stats['d_end']:.4f}", flush=True)
        del rec
    print("horizon clips match", flush=True)


def stretch():
    """One slower tscale on the aimed prior. Locked before this rollout. Not a keep."""
    import pickle
    import mujoco
    if abs(STRETCH_TSCALE - (0.644 / 0.49)) > 1e-12:
        raise SystemExit("stretch tscale is not the locked ratio")
    locked = json.load(open(PLAN_PATH))
    refs = pickle.load(open(REF_PATH, "rb"))
    task, base = make_task("G1", SCENARIOS["strike_ball"])
    demands = {name: _demand(base, pos) for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos()))}
    S0 = task.plant(demands["nominal"], dt=0.001)
    nT = len(S0["types"])
    aims = {name: tuple(locked["aims"][name]) for name in ("nominal", "perturbed")}
    cells = (
        ("nominal", refs["aim"]["nominal"], aims["nominal"]),
        ("perturbed", refs["aim"]["perturbed"], aims["perturbed"]),
    )
    rows = []
    for cond, ref, aim in cells:
        demand = demands[cond]
        z = _zeros(S0, ref)
        z[nT * T.NK] = 1.0
        for dt in (0.001, 0.0005):
            p = _params(task, S0, demand, z, locked["prior_amp"], STRETCH_TSCALE)
            if abs(float(p["amp"]) - 0.6) > 1e-9 or abs(float(p["omega"]) - 20.0) > 1e-12:
                raise SystemExit("amp or omega moved")
            if abs(float(np.max(np.abs(p["x"][:-1])))) > 1e-12:
                raise SystemExit("knots are not zero")
            S, rec = _roll(task, demand, p, ref, dt, True)
            row = _row("task_law_stretch", cond, dt, rec, aim, p["amp"], p["tscale"])
            qs = rec["trace"]["q"]
            pdt = float(S["m"].opt.timestep)
            ball = np.asarray(demand["object"]["pos"], float)
            d = mujoco.MjData(S["m"])
            dist = []
            for q in qs:
                d.qpos[:] = q
                mujoco.mj_forward(S["m"], d)
                dist.append(float(np.linalg.norm(d.site_xpos[S["site"]] - ball)))
            dist = np.asarray(dist)
            i_min = int(np.argmin(dist))
            entry = dict(row, t_end=float((len(dist) - 1) * pdt), d_stance=float(dist[0]),
                         d_min=float(dist[i_min]), t_min=float(i_min * pdt))
            rows.append(entry)
            print(f"STRETCH {cond} dt={dt} valid={row['valid']} ball={row['ball_speed']:.4f} "
                  f"d_min={entry['d_min']:.4f} t_min={entry['t_min']:.3f} reasons={row['reasons']}", flush=True)
            del rec
    aimed = [r for r in rows if r["condition"] == "nominal" and abs(r["dt"] - 0.001) < 1e-12][0]
    prediction = bool(aimed["d_min"] < 0.244977)
    doc = dict(tscale=STRETCH_TSCALE, cutoff_s=0.80, prediction_closer=prediction, kept=False, rows=rows)
    json.dump(doc, open(STRETCH_PATH, "w"), indent=1)
    print(f"PREDICTION closer {prediction} d_min {aimed['d_min']:.4f} tscale {STRETCH_TSCALE:.6f}", flush=True)
    print("wrote", STRETCH_PATH, flush=True)


def gain():
    """One higher tracking gain on the aimed prior. Locked before this rollout. Not a keep."""
    import pickle
    import mujoco
    if abs(GAIN_OMEGA - 40.0) > 1e-12:
        raise SystemExit("omega is not the locked step")
    locked = json.load(open(PLAN_PATH))
    refs = pickle.load(open(REF_PATH, "rb"))
    task, base = make_task("G1", SCENARIOS["strike_ball"])
    demands = {name: _demand(base, pos) for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos()))}
    S0 = task.plant(demands["nominal"], dt=0.001)
    nT = len(S0["types"])
    aims = {name: tuple(locked["aims"][name]) for name in ("nominal", "perturbed")}
    rows = []
    for cond in ("nominal", "perturbed"):
        demand = demands[cond]
        ref = refs["aim"][cond]
        aim = aims[cond]
        z = _zeros(S0, ref)
        z[nT * T.NK] = 1.0
        for dt in (0.001, 0.0005):
            p = _params(task, S0, demand, z, locked["prior_amp"], locked["prior_tscale"])
            p["omega"] = GAIN_OMEGA
            if abs(float(p["tscale"]) - float(locked["prior_tscale"])) > 1e-12:
                raise SystemExit("tscale moved")
            S, rec = _roll(task, demand, p, ref, dt, True)
            row = _row("task_law_gain", cond, dt, rec, aim, p["amp"], p["tscale"])
            qs = rec["trace"]["q"]
            pdt = float(S["m"].opt.timestep)
            ball = np.asarray(demand["object"]["pos"], float)
            d = mujoco.MjData(S["m"])
            dist = []
            for q in qs:
                d.qpos[:] = q
                mujoco.mj_forward(S["m"], d)
                dist.append(float(np.linalg.norm(d.site_xpos[S["site"]] - ball)))
            dist = np.asarray(dist)
            i_min = int(np.argmin(dist))
            entry = dict(row, omega=GAIN_OMEGA, t_end=float((len(dist) - 1) * pdt),
                         d_stance=float(dist[0]), d_min=float(dist[i_min]), t_min=float(i_min * pdt))
            rows.append(entry)
            print(f"GAIN {cond} dt={dt} valid={row['valid']} ball={row['ball_speed']:.4f} "
                  f"d_min={entry['d_min']:.4f} t_min={entry['t_min']:.3f} reasons={row['reasons']}", flush=True)
            del rec
    aimed = [r for r in rows if r["condition"] == "nominal" and abs(r["dt"] - 0.001) < 1e-12][0]
    prediction = bool(aimed["d_min"] < 0.244977)
    doc = dict(omega=GAIN_OMEGA, cutoff_s=0.80, prediction_closer=prediction, kept=False, rows=rows)
    json.dump(doc, open(GAIN_PATH, "w"), indent=1)
    print(f"PREDICTION closer {prediction} d_min {aimed['d_min']:.4f}", flush=True)
    print("wrote", GAIN_PATH, flush=True)


def _cross_index(ref, ball, site_id, model):
    """First amp-0.6 sample at or after 0.40 s whose palm is back within the stance distance."""
    import mujoco
    start = np.asarray(ref["start"], float)
    Q = start[None] + 0.6 * (np.asarray(ref["Q"], float) - start[None])
    d = mujoco.MjData(model)
    dist = []
    for q in Q:
        d.qpos[:] = q
        mujoco.mj_forward(model, d)
        dist.append(float(np.linalg.norm(d.site_xpos[site_id] - ball)))
    dist = np.asarray(dist)
    t = np.arange(len(dist)) / float(ref["fps"])
    stance = float(dist[0])
    hit = np.where((t >= 0.40) & (dist <= stance + 1e-4))[0]
    if len(hit) == 0:
        raise SystemExit("release never returns to the stance distance")
    return int(hit[0]), float(t[int(hit[0])]), stance


def from_stance():
    """Drop the cock. The release that starts at the stance is unchanged. Not a keep."""
    import pickle
    import mujoco
    locked = json.load(open(PLAN_PATH))
    refs = pickle.load(open(REF_PATH, "rb"))
    task, base = make_task("G1", SCENARIOS["strike_ball"])
    demands = {name: _demand(base, pos) for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos()))}
    S0 = task.plant(demands["nominal"], dt=0.001)
    nT = len(S0["types"])
    aims = {name: tuple(locked["aims"][name]) for name in ("nominal", "perturbed")}
    rows = []
    for cond in ("nominal", "perturbed"):
        demand = demands[cond]
        ref = dict(refs["aim"][cond])
        ball = np.asarray(demand["object"]["pos"], float)
        ix, tc, stance = _cross_index(ref, ball, S0["site"], S0["m"])
        if abs(tc - STANCE_CROSS[cond]) > 0.005:
            raise SystemExit(f"{cond} crossing {tc} != {STANCE_CROSS[cond]}")
        Q = np.asarray(ref["Q"], float).copy()
        Q[:ix] = np.asarray(ref["start"], float)
        ref["Q"] = Q
        aim = aims[cond]
        z = _zeros(S0, ref)
        z[nT * T.NK] = 1.0
        for dt in (0.001, 0.0005):
            p = _params(task, S0, demand, z, locked["prior_amp"], locked["prior_tscale"])
            if abs(float(p["omega"]) - 20.0) > 1e-12 or abs(float(p["amp"]) - float(locked["prior_amp"])) > 1e-9:
                raise SystemExit("amp or omega moved")
            S, rec = _roll(task, demand, p, ref, dt, True)
            row = _row("task_law_stance", cond, dt, rec, aim, p["amp"], p["tscale"])
            qs = rec["trace"]["q"]
            pdt = float(S["m"].opt.timestep)
            d = mujoco.MjData(S["m"])
            dist = []
            for q in qs:
                d.qpos[:] = q
                mujoco.mj_forward(S["m"], d)
                dist.append(float(np.linalg.norm(d.site_xpos[S["site"]] - ball)))
            dist = np.asarray(dist)
            i_min = int(np.argmin(dist))
            entry = dict(row, cross_t=tc, d_stance=float(dist[0]), d_min=float(dist[i_min]),
                         t_min=float(i_min * pdt), t_end=float((len(dist) - 1) * pdt))
            rows.append(entry)
            print(f"STANCE {cond} dt={dt} cross={tc:.2f} valid={row['valid']} ball={row['ball_speed']:.4f} "
                  f"d_min={entry['d_min']:.4f} t_min={entry['t_min']:.3f} reasons={row['reasons']}", flush=True)
            del rec
    aimed = [r for r in rows if r["condition"] == "nominal" and abs(r["dt"] - 0.001) < 1e-12][0]
    prediction = bool(aimed["d_min"] < 0.244977)
    doc = dict(cross=STANCE_CROSS, cutoff_s=0.80, prediction_closer=prediction, kept=False, rows=rows)
    json.dump(doc, open(STANCE_PATH, "w"), indent=1)
    print(f"PREDICTION closer {prediction} d_min {aimed['d_min']:.4f}", flush=True)
    print("wrote", STANCE_PATH, flush=True)


def stance_clip():
    """Replay the two 1 ms from-stance cells for a clip. Not a new cut."""
    import pickle
    locked = json.load(open(PLAN_PATH))
    doc = json.load(open(STANCE_PATH))
    refs = pickle.load(open(REF_PATH, "rb"))
    task, base = make_task("G1", SCENARIOS["strike_ball"])
    demands = {name: _demand(base, pos) for name, pos in (("nominal", SR.NOMINAL_POS), ("perturbed", SR.perturbed_pos()))}
    S0 = task.plant(demands["nominal"], dt=0.001)
    nT = len(S0["types"])
    aims = {name: tuple(locked["aims"][name]) for name in ("nominal", "perturbed")}
    want = {(r["condition"], r["dt"]): r for r in doc["rows"]}
    clips = (
        ("strike_st_n0_1ms", "nominal"),
        ("strike_st_hi_1ms", "perturbed"),
    )
    os.makedirs(os.path.join(OUT, "renders"), exist_ok=True)
    for stem, cond in clips:
        demand = demands[cond]
        ref = dict(refs["aim"][cond])
        ball = np.asarray(demand["object"]["pos"], float)
        ix, tc, _stance = _cross_index(ref, ball, S0["site"], S0["m"])
        if abs(tc - STANCE_CROSS[cond]) > 0.005:
            raise SystemExit(f"{cond} crossing {tc} != {STANCE_CROSS[cond]}")
        Q = np.asarray(ref["Q"], float).copy()
        Q[:ix] = np.asarray(ref["start"], float)
        ref["Q"] = Q
        aim = aims[cond]
        z = _zeros(S0, ref)
        z[nT * T.NK] = 1.0
        p = _params(task, S0, demand, z, locked["prior_amp"], locked["prior_tscale"])
        S, rec = _roll(task, demand, p, ref, 0.001, True)
        row = _row("task_law_stance", cond, 0.001, rec, aim, p["amp"], p["tscale"])
        graded = want[(cond, 0.001)]
        if abs(row["ball_speed"] - graded["ball_speed"]) > 1e-6 or row["valid"] != graded["valid"] or abs(row["dmin"] - graded["dmin"]) > 1e-6:
            raise SystemExit(f"{stem} replay does not match the stance row")
        qs = rec["trace"]["q"]
        stats = _palm_path(S, qs, demand["object"]["pos"])
        if abs(stats["d_min"] - graded["d_min"]) > 1e-6:
            raise SystemExit(f"{stem} palm min {stats['d_min']} != {graded['d_min']}")
        stride = max(1, int(round(0.01 / float(S["m"].opt.timestep))))
        path = os.path.join(OUT, "renders", stem + ".npz")
        np.savez(path, Q=np.asarray(qs[::stride], float), dt=np.array(0.01),
                 scene=np.array(S["_setup_kw"]["mjcf"]), kind=np.array("strike"),
                 lookat=np.asarray(demand["object"]["pos"], float),
                 closest_t=np.array(stats["i_min"] * float(S["m"].opt.timestep)))
        print(f"SCLIP {stem} d_min={stats['d_min']:.4f} t_min={stats['i_min'] * float(S['m'].opt.timestep):.3f} "
              f"d_end={stats['d_end']:.4f}", flush=True)
        del rec
    print("stance clips match", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--plan":
        plan()
    elif len(sys.argv) > 1 and sys.argv[1] == "--clips":
        clips()
    elif len(sys.argv) > 1 and sys.argv[1] == "--horizon":
        horizon()
    elif len(sys.argv) > 1 and sys.argv[1] == "--horizon-clip":
        horizon_clip()
    elif len(sys.argv) > 1 and sys.argv[1] == "--stretch":
        stretch()
    elif len(sys.argv) > 1 and sys.argv[1] == "--gain":
        gain()
    elif len(sys.argv) > 1 and sys.argv[1] == "--from-stance":
        from_stance()
    elif len(sys.argv) > 1 and sys.argv[1] == "--stance-clip":
        stance_clip()
    else:
        run()
