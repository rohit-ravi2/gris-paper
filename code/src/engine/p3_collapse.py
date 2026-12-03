"""Same-state continuation of the stored 9.330 s P3 snapshot.

The prediction is results/overnight/competence/P3_COLLAPSE.md. This file does not
edit it. It does not call precision_pinch.rollout and it does not rerun p3_contact.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.contact_response import HORIZON_DT_N, IMMEDIATE_DT_N, MIN_DROP_N
from engine.p3_contact import (
    PERT,
    _contract,
    _prepare_env,
    _scene,
    ctrls_after,
    snap_at,
    trace_between,
)

PREDICTION = {
    "card": "results/overnight/competence/P3_COLLAPSE.md",
    "question": (
        "From the stored 9.330 s snapshot, does a 0.5 ms continuation unload with the "
        "1 ms continuation across the next 30 ms, or do the timesteps diverge?"
    ),
    "window": "label 9.330 s, 30 recorded steps through 9.360 s, both timesteps",
    "gates": "fidelity 5e-5 m and 0.5 N; immediate 2 N; horizon 5 N; drop 8 N",
    "not_a_certification": "open-loop recorded ctrl; a timestep branch is not a grasp gate",
}

LABEL = 9.33
T1 = 9.36
HORIZON = 30
OTHER_DT = 0.0005
SOURCE_NAME = "p3_contact.json"
REQUIRED = {
    "src/engine/precision_pinch.py": "60ba6fce81ef20cb",
    "src/engine/state_snapshot.py": "03dc43506a6c8bde",
    "src/engine/contact_branch.py": "126a416f9d0a3bb5",
}
INCONCLUSIVE = {"snapshot_unfaithful", "unresolved"}


def _root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _out():
    path = os.path.join(_root(), "results", "overnight", "competence")
    os.makedirs(path, exist_ok=True)
    return os.path.join(path, "p3_collapse.json")


def _hash(rel):
    return hashlib.sha256(open(os.path.join(_root(), rel), "rb").read()).hexdigest()[:16]


def interpret_collapse(fidelity_ok, drop_1ms, drop_fine, immediate, first_step, horizon):
    """Score one window. Thresholds are the imported constants, not fitted numbers."""
    if not fidelity_ok:
        return dict(survived=("snapshot_unfaithful",), notes=())
    names = []
    notes = []
    if float(drop_1ms) >= MIN_DROP_N:
        names.append("collapse_reproduced")
    if abs(float(immediate)) > IMMEDIATE_DT_N or abs(float(first_step)) > IMMEDIATE_DT_N:
        names.append("immediate_numerical")
    splits = abs(float(horizon)) > HORIZON_DT_N
    if splits:
        names.append("timestep_divergence")
    if float(drop_1ms) >= MIN_DROP_N and float(drop_fine) >= MIN_DROP_N and not splits:
        names.append("collapse_shared")
    if float(drop_1ms) >= MIN_DROP_N and float(drop_fine) < MIN_DROP_N and not splits:
        notes.append("fine drop is under 8 N and the horizon split is at most 5 N")
    if not names:
        names.append("unresolved")
    return dict(survived=tuple(names), notes=tuple(notes))


def _check_source_hashes():
    problems = []
    for rel, digest in REQUIRED.items():
        got = _hash(rel)
        if got != digest:
            problems.append(f"{rel} {got} != {digest}")
    return problems


def _load_source():
    path = os.path.join(_root(), "results", "overnight", "competence", SOURCE_NAME)
    doc = json.load(open(path))
    rollout = doc.get("rollout") or {}
    stored = dict(rollout.get("code") or {})
    stored.update((doc.get("branches") or {}).get("code") or {})
    for rel, digest in REQUIRED.items():
        if stored.get(rel) != digest:
            raise SystemExit(f"source record does not carry the required hash for {rel}")
    snaps = rollout.get("state_snaps") or []
    trace = rollout.get("ctrl_trace") or []
    snap = snap_at(snaps, LABEL)
    rows = trace_between(trace, LABEL, T1)
    commands = ctrls_after(trace, LABEL, HORIZON, 0.001)
    if snap is None or len(rows) != HORIZON or commands is None:
        raise SystemExit("the stored 9.330 s snapshot or its 30 commands are missing")
    return snap, rows, commands


def _install_recorded_servos(PP, plant):
    """Give the fresh model the position servos rollout installs before the grasp.

    The stored command is a position target. ``plant`` leaves torque motors.
    The gains are the pre-loop law, computed at the settled pose. This does not
    change ``solref``, ``solimp``, or the object contact parameters, and it does
    not run the grasp.
    """
    import mujoco
    import numpy as np
    import branch_i as BI
    from engine import core

    model = plant["m"]
    BI.settle(plant)
    BI._set_capacity_limits(model, plant, None)
    data = mujoco.MjData(model)
    data.qpos[:] = plant["q_settled"]
    data.qvel[:] = plant["v_settled"]
    data.qpos[0] += 1e-9
    mujoco.mj_forward(model, data)
    jid, _bid = PP._ids(model)
    aid_of = {int(model.actuator_trnid[a][0]): a for a in range(model.nu)}
    arm = {aid_of[jid(n)] for n in PP.ARM}
    joint = plant["jarr"]
    stiff = core.landing_controller(plant, "G1H")[0].p["stiff"]
    ieff = np.array([1.0 / float(plant["Minv_key"][dof, dof]) for dof in joint["dof"]])
    for i, act in enumerate(joint["aid"]):
        omega = PP.OMEGA_ARM if int(act) in arm else stiff
        kp = omega * omega * ieff[i]
        BI._as_servo(model, int(act), kp, 2.0 * np.sqrt(kp * ieff[i]), float(joint["tau"][i]))
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, mass, data.qM)
    frac = PP.grip_frac(0.0)
    for name, act in zip(PP.FJ, [aid_of[jid(n)] for n in PP.FJ]):
        j = jid(name)
        dof = int(model.jnt_dofadr[j])
        inertia = float(mass[dof, dof])
        tau = float(model.jnt_actfrcrange[j][1])
        scale = frac if name != "right_hand_thumb_0_joint" else 1.0
        BI._as_servo(model, act, PP.FINGER_KP, 2.0 * np.sqrt(PP.FINGER_KP * inertia), tau * scale)


def _save(doc):
    json.dump(doc, open(_out(), "w"), indent=1)
    print("wrote", _out(), flush=True)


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
        doc = dict(prediction=PREDICTION, measured=None, interpretation=None)
    doc["prediction"] = PREDICTION
    own = "src/engine/p3_collapse.py"
    started = _hash(own)
    if doc.get("measured") and doc["measured"].get("code", {}).get(own) != started:
        raise SystemExit("collapse code changed after the measurement was stored")
    problems = _check_source_hashes()
    if problems:
        raise SystemExit("snapshot plant hash drifted: " + "; ".join(problems))
    snap, rows, commands = _load_source()
    _prepare_env()
    import mujoco
    import branch_i as BI
    from engine import h5a_heldout  # registers sphere15; does not step
    from engine import precision_pinch as PP
    from engine.contact_branch import fidelity, sum_hand_normal, timestep_compare

    if PP.SAGCORR or PP.PRECLEAR or PP.REACHSCAN or PP.TRACK != "pad":
        raise SystemExit("frozen flags are not the reflex-off pad law")
    scene = _scene(PP)
    pose = {k: PERT[k] for k in ("dx", "dy", "yaw")}
    plant = PP.plant("sphere15", 0.001, pose)
    PP.apply_object_perturbation(plant["m"], "sphere15", PERT)
    contract = _contract(plant["m"])
    if contract:
        doc["contract"] = contract
        _save(doc)
        raise SystemExit("compiled contact contract does not match the card: " + "; ".join(contract))
    _install_recorded_servos(PP, plant)
    model = plant["m"]
    data = mujoco.MjData(model)
    brake = lambda m, d: BI.backemf_brake(m, d, plant)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
    obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj")
    wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    hand = {b for b in range(model.nbody)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand")
            or b == int(wrist)}
    report = fidelity(model, data, snap, rows, hand, obj, pre_step=brake)
    step = timestep_compare(model, data, snap, commands, OTHER_DT, HORIZON, hand, obj, pre_step=brake)
    fn_fine, fine_rows = sum_hand_normal(model, data, hand, obj)
    n_fine = len(fine_rows)
    fn_1 = float(fn_fine) - float(step["horizon_dt_n"])
    drop_1 = float(step["fn_immediate"][0]) - fn_1
    drop_fine = float(step["fn_immediate"][1]) - float(fn_fine)
    verdict = interpret_collapse(
        report["fidelity_ok"], drop_1, drop_fine,
        step["immediate_dt_n"], step["first_step_dt_n"], step["horizon_dt_n"],
    )
    state = "inconclusive" if any(n in INCONCLUSIVE for n in verdict["survived"]) else "completed"
    doc["measured"] = dict(
        code={own: started},
        versions=dict(python=sys.version.split()[0], mujoco=mujoco.__version__),
        scene=scene,
        source=SOURCE_NAME,
        label_s=LABEL, t1_s=T1, horizon=HORIZON, other_dt=OTHER_DT,
        certification=False,
        fidelity=report,
        timestep=dict(
            immediate_dt_n=step["immediate_dt_n"],
            first_step_dt_n=step["first_step_dt_n"],
            horizon_dt_n=step["horizon_dt_n"],
            fn_immediate=list(step["fn_immediate"]),
            fn_horizon_1ms=fn_1,
            fn_horizon_fine=float(fn_fine),
            contacts_immediate=list(step["contacts_immediate"]),
            contacts_horizon=list(step["contacts_horizon"]),
            contacts_fine_end=int(n_fine),
            qpos_first_step_max=step["qpos_first_step_max"],
        ),
        drop_1ms_n=drop_1,
        drop_fine_n=drop_fine,
    )
    doc["interpretation"] = dict(
        survived=list(verdict["survived"]),
        notes=list(verdict["notes"]),
        catalog_state=state,
        controller="not_opened",
        verified_constructions=0,
    )
    if _hash(own) != started:
        raise SystemExit("p3_collapse.py changed during the measurement")
    _save(doc)
    print("survived", verdict["survived"], "state", state, flush=True)


if __name__ == "__main__":
    main()
