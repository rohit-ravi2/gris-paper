"""P3 contact response. Stage 1 reads the stored transition log. Stage 2 is one snapshot rollout.

The prediction is results/overnight/competence/P3_CONTACT.md. This file does not edit it.
A second invocation skips a stage that is already stored. It does not rerun p3_transition.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.contact_response import (
    CHAR_T0,
    CHAR_T1,
    FAIL_T0,
    FAIL_T1,
    interpret_branches,
    interpret_stored,
    reconstruct_window,
)

PREDICTION = {
    "card": "results/overnight/competence/P3_CONTACT.md",
    "question": (
        "Can the combined 1 ms unload be predicted from the MuJoCo 3.2.7 contact response, "
        "fit only on the passing rows, or does a same-state branch show coupled motion or a timestep split?"
    ),
    "stage1": "through-origin gain on friction-only 1 ms; internal transfer is combined 0.5 ms; predict combined 1 ms",
    "stage2": "one combined 1 ms snapshot rollout to 9.45 s, then timestep, separation, velocity, and warm-start",
    "not_a_certification": "H2_TEND stops the rollout; ok is not a grasp gate; a timestep branch is not a new certificate",
}

SCENE_DIGEST = "913578e766"
PERT = dict(dx=0.006, dy=0.012, yaw=0.10, mass=1.25, mu=0.8)
REQUIRED_LABELS = (9.2, 9.3, 9.33, 9.36, 9.375)
FIDELITY_SPANS = ((9.3, 9.36, 60), (9.36, 9.39, 30))
BRANCH_LABELS = (9.3, 9.36)
HORIZON = 30
OTHER_DT = 0.0005
STIFF_SCALE = 5e-5
SCALES = (2.5e-5, -2.5e-5, 5e-5, -5e-5, 1.0e-4, -1.0e-4)
SPEEDS = (0.001, -0.001, 0.01, -0.01)
STORED_MATCH_N = 1.0
ANCHORS = (9.2, 9.3, 9.33, 9.36, 9.375)
ABSENT = (
    "efc_vel", "efc_aref", "efc_R", "diagApprox", "efc_J", "efc_force",
    "qpos", "qvel", "qacc_warmstart", "ctrl", "act",
)
STAGE1_CODE = ("src/engine/contact_response.py", "src/engine/p3_contact.py")
ROLLOUT_CODE = ("src/engine/precision_pinch.py", "src/engine/state_snapshot.py")
BRANCH_CODE = ("src/engine/contact_branch.py", "src/engine/p3_contact.py")
INCONCLUSIVE = {"telemetry_insufficient", "window_miss", "snapshot_unfaithful", "unresolved"}


def _root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _out():
    path = os.path.join(_root(), "results", "overnight", "competence")
    os.makedirs(path, exist_ok=True)
    return os.path.join(path, "p3_contact.json")


def _hash(rel):
    return hashlib.sha256(open(os.path.join(_root(), rel), "rb").read()).hexdigest()[:16]


def _hashes(rels):
    return {rel: _hash(rel) for rel in rels}


def _ordered(samples):
    times = [round(float(s["t"]), 6) for s in samples]
    if len(times) != len(set(times)):
        raise ValueError("duplicate sample times")
    return sorted(samples, key=lambda s: float(s["t"]))


def stage1_from_samples(friction, fine, fail):
    """Fit on the friction rows only. The failing rows are the prediction target."""
    specs = (
        ("friction", friction, 0.001, CHAR_T0, CHAR_T1),
        ("fine", fine, 0.0005, CHAR_T0, CHAR_T1),
        ("fail", fail, 0.001, FAIL_T0, FAIL_T1),
    )
    windows = {}
    rows = {}
    fracs = []
    for name, samples, dt, t0, t1 in specs:
        got = reconstruct_window(_ordered(samples), dt, t0, t1)
        windows[name] = dict(n_window=got["n_window"], n_used=got["n_used"], n_missing=got["n_missing"], dt=dt)
        rows[name] = got["rows"]
        fracs.append(1.0 if got["n_window"] == 0 else got["n_missing"] / got["n_window"])
    missing = max(fracs) if fracs else 1.0
    verdict = interpret_stored(rows["friction"], rows["fine"], rows["fail"], missing)
    return dict(verdict=verdict, windows=windows, missing_frac=missing, rows=rows)


def trace_between(trace, t0, t1):
    """Steps strictly after t0, through t1. The snapshot's own row is not replayed."""
    rows = [r for r in trace if t0 + 1e-9 < float(r["t"]) <= t1 + 1e-9]
    rows.sort(key=lambda r: float(r["t"]))
    return rows


def ctrls_after(trace, t0, n, dt=0.001):
    """The n commands that produced the steps after t0. Missing or duplicate times return None."""
    out = []
    for k in range(1, n + 1):
        target = round(float(t0) + k * dt, 6)
        hits = [r for r in trace if abs(float(r["t"]) - target) <= 1e-9]
        if len(hits) != 1:
            return None
        out.append(hits[0]["ctrl"])
    return out


def snap_at(snaps, label):
    hits = [s for s in snaps if abs(float(s.get("label_s", 1e9)) - float(label)) <= 1e-9]
    return None if len(hits) != 1 else hits[0]


def assemble_branch_report(snaps_present, fidelity_ok, separation, timesteps, warms):
    """One dict for interpret_branches. Reductions are the ones named in the card."""
    report = dict(
        fidelity_ok=bool(snaps_present and fidelity_ok),
        mean_decompression_norm=1.0,
        per_contact=[],
        contacts_stable=False,
        first_step_dt_n=0.0,
        horizon_dt_n=0.0,
        warm_n=0.0,
    )
    if not report["fidelity_ok"]:
        return report
    if separation is not None:
        report["mean_decompression_norm"] = float(separation["axes"]["mean_decompression_norm"])
        trial = None
        for row in separation["trials"]:
            if abs(float(row["scale_m"]) - STIFF_SCALE) < 1e-12:
                trial = row
                break
        if trial is not None:
            raw = trial["per_contact"]
            if raw and all(p.get("dfn") is not None for p in raw):
                report["per_contact"] = [dict(dfn=float(p["dfn"])) for p in raw]
                report["contacts_stable"] = bool(trial["contacts_stable"])
    if not timesteps:
        report["fidelity_ok"] = False
        return report
    first = max(timesteps, key=lambda r: abs(float(r["first_step_dt_n"])))
    horizon = max(timesteps, key=lambda r: abs(float(r["horizon_dt_n"])))
    report["first_step_dt_n"] = float(first["first_step_dt_n"])
    report["horizon_dt_n"] = float(horizon["horizon_dt_n"])
    if warms:
        warm = max(warms, key=lambda r: abs(float(r["warm_n"])))
        report["warm_n"] = float(warm["warm_n"])
    return report


def _sum_fn(sample):
    return sum(float(c["fn"]) for c in (sample.get("contacts") or []))


def _anchors(samples):
    by_t = {round(float(s["t"]), 6): s for s in samples}
    out = {}
    for label in ANCHORS:
        hit = by_t.get(round(float(label), 6))
        out[f"{label:.3f}"] = None if hit is None else round(_sum_fn(hit), 4)
    return out


def _absent(sample):
    keys = set(sample) | set((sample.get("contacts") or [{}])[0])
    return [name for name in ABSENT if name in keys]


def _load_transition():
    path = os.path.join(_root(), "results", "overnight", "competence", "p3_transition.json")
    doc = json.load(open(path))
    by = {(r["cell"], r["dt"]): r["measure"]["dense"] for r in doc["rows"]}
    return by[("friction", 0.001)], by[("combined", 0.0005)], by[("combined", 0.001)]


def _scene(pp):
    o = pp.OBJECTS["sphere15"]
    desc = json.dumps(dict(
        v=1, o=o, name="sphere15", c=pp.CONTACT, t=pp.TABLE_CONTACT, top=pp.TOP,
        xy=pp.OBJ_XY, dx=PERT["dx"], dy=PERT["dy"], yaw=PERT["yaw"],
    ), sort_keys=True)
    digest = hashlib.sha256(desc.encode()).hexdigest()[:10]
    if digest != SCENE_DIGEST:
        raise SystemExit(f"scene hash drifted: {digest}")
    path = f"{pp.W.SCENE_DIRS['G1H']}/scene_h2pinch_{digest}.xml"
    if not os.path.exists(path):
        raise SystemExit(f"refusing to create a scene: {path}")
    return path


def _contract(model):
    import mujoco
    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
    if g < 0:
        return ["obj_geom missing"]
    problems = []
    solref = [round(float(x), 6) for x in model.geom_solref[g][:2]]
    solimp = [round(float(x), 6) for x in model.geom_solimp[g][:5]]
    if solref != [0.004, 1.0]:
        problems.append(f"solref {solref}")
    if solimp != [0.99, 0.999, 0.001, 0.5, 2.0]:
        problems.append(f"solimp {solimp}")
    if abs(float(model.geom_margin[g])) > 1e-12 or abs(float(model.geom_gap[g])) > 1e-12:
        problems.append("margin or gap is not zero")
    if int(model.geom_condim[g]) != 4 or int(model.geom_priority[g]) != 2:
        problems.append("condim or priority drifted")
    if abs(float(model.geom_friction[g][0]) - 0.64) > 1e-3:
        problems.append(f"friction {float(model.geom_friction[g][0])}")
    if abs(float(model.opt.timestep) - 0.001) > 1e-12:
        problems.append(f"timestep {float(model.opt.timestep)}")
    if int(model.opt.noslip_iterations) != 10:
        problems.append(f"noslip {int(model.opt.noslip_iterations)}")
    if int(model.na) != 0:
        problems.append(f"na {int(model.na)}")
    return problems


def _prepare_env():
    os.environ["H2_TRACK"] = "pad"
    os.environ["GRIP_REFLEX"] = "0"
    os.environ["GRIP_LAW"] = "v1"
    os.environ["H2_SAGCORR"] = "0"
    os.environ["H2_PRECLEAR"] = "0"
    os.environ["H2_REACHSCAN"] = "0"
    os.environ.pop("H2_APPROACH", None)
    os.environ.pop("H2_CONTACT_LOG", None)
    os.environ["H2_STATE_SNAP"] = "1"
    os.environ["H2_SNAP_TIMES"] = "9.200,9.300,9.330,9.360,9.375"
    os.environ["H2_TEND"] = "9.45"


def _save(doc):
    json.dump(doc, open(_out(), "w"), indent=1)
    print("wrote", _out(), flush=True)


def _match_code(stored, rels):
    now = _hashes(rels)
    old = {rel: (stored or {}).get(rel) for rel in rels}
    return old == now


def _run_branches(model, data, brake, snaps, trace, hand_bodies, obj, qadr, vadr):
    from engine.contact_branch import fidelity, normal_velocity, separation, timestep_compare, warm_start
    evidence = dict(fidelity=[], separation={}, velocity={}, timestep={}, warm={})
    if any(snap_at(snaps, label) is None for label in REQUIRED_LABELS):
        evidence["missing_labels"] = [label for label in REQUIRED_LABELS if snap_at(snaps, label) is None]
        return evidence, False
    fidelity_ok = True
    for t0, t1, count in FIDELITY_SPANS:
        rows = trace_between(trace, t0, t1)
        if len(rows) != count:
            fidelity_ok = False
            evidence["fidelity"].append(dict(t0=t0, t1=t1, steps=len(rows), expected=count, fidelity_ok=False))
            continue
        report = fidelity(model, data, snap_at(snaps, t0), rows, hand_bodies, obj, pre_step=brake)
        report.update(t0=t0, t1=t1)
        evidence["fidelity"].append(report)
        fidelity_ok = fidelity_ok and bool(report["fidelity_ok"])
    timesteps = []
    warms = []
    separation_9300 = None
    for label in BRANCH_LABELS:
        snap = snap_at(snaps, label)
        sep = separation(model, data, snap, qadr, hand_bodies, obj, SCALES)
        evidence["separation"][f"{label:.3f}"] = _slim_sep(sep)
        if abs(label - 9.3) <= 1e-9:
            separation_9300 = sep
        evidence["velocity"][f"{label:.3f}"] = _slim_vel(
            normal_velocity(model, data, snap, qadr, vadr, hand_bodies, obj, SPEEDS))
        commands = ctrls_after(trace, label, HORIZON, 0.001)
        if commands is None:
            fidelity_ok = False
            evidence["timestep"][f"{label:.3f}"] = dict(missing_commands=True)
            continue
        step = timestep_compare(
            model, data, snap, commands, OTHER_DT, HORIZON, hand_bodies, obj, pre_step=brake)
        evidence["timestep"][f"{label:.3f}"] = step
        timesteps.append(step)
        warm = warm_start(model, data, snap, commands[0], hand_bodies, obj, pre_step=brake)
        evidence["warm"][f"{label:.3f}"] = warm
        warms.append(warm)
    report = assemble_branch_report(True, fidelity_ok, separation_9300, timesteps, warms)
    evidence["assembled"] = report
    return evidence, fidelity_ok


def _slim_sep(sep):
    axes = sep["axes"]
    return dict(
        mean_decompression_norm=axes["mean_decompression_norm"],
        opposed=axes["opposed"],
        n=len(axes["contacts"]),
        trials=[dict(scale_m=t["scale_m"], contacts_stable=t["contacts_stable"], per_contact=t["per_contact"])
                for t in sep["trials"]],
    )


def _slim_vel(vel):
    return dict(trials=vel["trials"])


def _fn_at(trace, label):
    hits = [r for r in trace if abs(float(r["t"]) - float(label)) <= 1e-9]
    if len(hits) != 1:
        return None
    return float(hits[0]["fn"])


def main():
    path = _out()
    doc = {}
    if os.path.exists(path):
        doc = json.load(open(path))
        if doc.get("interpretation"):
            raise SystemExit(f"refusing to overwrite {path}")
        if doc.get("prediction") != PREDICTION:
            raise SystemExit("prediction on disk does not match the frozen text")
    else:
        doc = dict(prediction=PREDICTION, stage1=None, rollout=None, branches=None)
    doc["prediction"] = PREDICTION
    if doc.get("stage1") and not _match_code(doc["stage1"].get("code"), STAGE1_CODE):
        raise SystemExit("stage-1 code changed after the score was stored")
    if doc.get("stage1") is None:
        friction, fine, fail = _load_transition()
        surprise = _absent(fail[0]) if fail else list(ABSENT)
        anchors = _anchors(fail)
        scored = stage1_from_samples(friction, fine, fail)
        doc["stage1"] = dict(
            code=_hashes(STAGE1_CODE),
            windows=scored["windows"],
            missing_frac=scored["missing_frac"],
            verdict=scored["verdict"],
            anchors=anchors,
            absent_fields_present=surprise,
            rows={name: scored["rows"][name] for name in ("friction", "fine", "fail")},
        )
        _save(doc)
        print("stage1", scored["verdict"].get("survived"), "missing", round(scored["missing_frac"], 4), flush=True)
        del friction, fine, fail, scored
    if doc.get("rollout") and not _match_code(doc["rollout"].get("code"), ROLLOUT_CODE):
        raise SystemExit("rollout code changed after the snapshot row was stored")
    if doc.get("branches") and not _match_code(doc["branches"].get("code"), BRANCH_CODE):
        raise SystemExit("branch code changed after the branch record was stored")
    if doc.get("rollout") is None or doc.get("branches") is None:
        _prepare_env()
        import numpy as np
        import mujoco
        import branch_i as BI
        from engine import h5a_heldout  # registers sphere15; does not step
        from engine import precision_pinch as PP
        if PP.SAGCORR or PP.PRECLEAR or PP.REACHSCAN or PP.TRACK != "pad":
            raise SystemExit("frozen flags are not the reflex-off pad law")
        scene = _scene(PP)
        if doc.get("rollout") is None:
            pose = {k: PERT[k] for k in ("dx", "dy", "yaw")}
            plant = PP.plant("sphere15", 0.001, pose)
            PP.apply_object_perturbation(plant["m"], "sphere15", PERT)
            problems = _contract(plant["m"])
            if problems:
                doc["contract"] = problems
                _save(doc)
                raise SystemExit("compiled contact contract does not match the card: " + "; ".join(problems))
            print("rollout start", flush=True)
            result = PP.rollout(plant, "sphere15", np.zeros(PP.NZ), PP.load_plan("sphere15"),
                                seed=0, reflex=False, measure=False)
            snaps = result.get("state_snaps") or []
            trace = result.get("ctrl_trace") or []
            doc["rollout"] = dict(
                code=_hashes(ROLLOUT_CODE),
                versions=dict(python=sys.version.split()[0], mujoco=mujoco.__version__),
                scene=scene,
                cell="combined", dt=0.001, seed=0, reflex="off",
                tend_s=result.get("tend_s"), certification=False,
                ok_not_a_gate=result.get("ok"), lift=result.get("lift"),
                n_snaps=len(snaps), n_trace=len(trace),
                labels=[s.get("label_s") for s in snaps],
                state_snaps=snaps, ctrl_trace=trace,
            )
            _save(doc)
            print("rollout snaps", len(snaps), "trace", len(trace), flush=True)
            del result
        else:
            pose = {k: PERT[k] for k in ("dx", "dy", "yaw")}
            plant = PP.plant("sphere15", 0.001, pose)
            PP.apply_object_perturbation(plant["m"], "sphere15", PERT)
            problems = _contract(plant["m"])
            if problems:
                raise SystemExit("compiled contact contract does not match the card: " + "; ".join(problems))
        if doc.get("branches") is None:
            model = plant["m"]
            data = mujoco.MjData(model)
            brake = lambda m, d: BI.backemf_brake(m, d, plant)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
            obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj")
            wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
            qadr = int(model.jnt_qposadr[jid])
            vadr = int(model.jnt_dofadr[jid])
            hand_bodies = {b for b in range(model.nbody)
                           if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand")
                           or b == int(wrist)}
            evidence, _ok = _run_branches(
                model, data, brake, doc["rollout"]["state_snaps"], doc["rollout"]["ctrl_trace"],
                hand_bodies, obj, qadr, vadr)
            doc["branches"] = dict(code=_hashes(BRANCH_CODE), evidence=evidence)
            _save(doc)
            print("branches fidelity", evidence.get("assembled", {}).get("fidelity_ok"), flush=True)
    assembled = doc["branches"]["evidence"].get("assembled")
    if assembled is None:
        stage2 = dict(survived=("snapshot_unfaithful",), notes=("a required snapshot or command trace is missing",))
    else:
        stage2 = interpret_branches(assembled)
    notes = list(stage2.get("notes") or [])
    anchors = doc["stage1"].get("anchors") or {}
    trace = doc["rollout"]["ctrl_trace"]
    for label, key in ((9.3, "9.300"), (9.36, "9.360")):
        live = _fn_at(trace, label)
        stored = anchors.get(key)
        if live is None or stored is None or abs(live - float(stored)) > STORED_MATCH_N:
            notes.append(f"stored_trajectory_mismatch at {key}")
    if doc["stage1"].get("absent_fields_present"):
        notes.append("a field declared absent is present in the stored sample")
    names = []
    for name in list(doc["stage1"]["verdict"]["survived"]) + list(stage2["survived"]):
        if name not in names:
            names.append(name)
    state = "inconclusive" if INCONCLUSIVE.intersection(names) else "completed"
    doc["interpretation"] = dict(
        survived=names,
        stage1=doc["stage1"]["verdict"],
        stage2=dict(survived=list(stage2["survived"]), notes=notes),
        catalog_state=state,
        controller="not_opened",
        verified_constructions=0,
    )
    _save(doc)
    print("survived", names, flush=True)
    print("catalog", state, flush=True)


if __name__ == "__main__":
    main()
