"""Observational log of the P3 contact transition. Reflex off. No solver change.

The prediction below is frozen before these rollouts. The logger reads. It does
not write controls, positions, or the model.
"""
import hashlib
import json
import os
import sys

os.environ["H2_TRACK"] = "pad"
os.environ["GRIP_REFLEX"] = "0"
os.environ["GRIP_LAW"] = "v1"
os.environ["H2_SAGCORR"] = "0"
os.environ["H2_PRECLEAR"] = "0"
os.environ["H2_REACHSCAN"] = "0"
os.environ.pop("H2_APPROACH", None)
os.environ["H2_CONTACT_LOG"] = "1"
os.environ["H2_LOG_T0"] = "9.20"
os.environ["H2_LOG_T1"] = "9.80"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from engine import h5a_heldout  # registers sphere15; does not step
from engine import precision_pinch as PP
from engine.contact_stability import event_timeline, interpret_transition

# Combined, then the friction twin, then the finer-timestep control. Pose is P3.
ROWS = (
    ("combined", 0.001, dict(dx=0.006, dy=0.012, yaw=0.10, mass=1.25, mu=0.8)),
    ("friction", 0.001, dict(dx=0.006, dy=0.012, yaw=0.10, mass=1.0, mu=0.8)),
    ("combined", 0.0005, dict(dx=0.006, dy=0.012, yaw=0.10, mass=1.25, mu=0.8)),
)

PREDICTION = {
    "question": (
        "On the failing P3 combination, what changes before the normal-force drop: "
        "object-frame contact geometry, actuator tracking, load share, or the solver iteration count?"
    ),
    "no_privileged_mechanism": (
        "None of geometric_leads, tracking_leads, redistribution_leads, or numerical_leads is the leading prediction. "
        "Each survives only when its declared signal precedes the force drop on the 1 ms combination and does not do so "
        "on the 1 ms friction twin."
    ),
    "known": (
        "Pose, mass 1.25, and friction 0.8 each pass both timesteps. Only the combination fails, and only at 1 ms. "
        "Stored loss is 9.72 s. The 0.1 s traces match until 9.3 s and cannot order the next 75 ms. H5 is not re-decided."
    ),
    "window_s": [9.20, 9.80],
    "twin": "friction at 1 ms",
    "timestep_control": "combined at 0.5 ms",
    "loss_reference_s": 9.72,
    "loss_tolerance_s": 0.15,
    "logger": "reads after mj_step; does not write ctrl, qpos, qvel, actuator limits, or model fields",
}


def _root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _path():
    out = os.path.join(_root(), "results", "overnight", "competence")
    os.makedirs(out, exist_ok=True)
    return os.path.join(out, "p3_transition.json")


def _hash(rel):
    path = os.path.join(_root(), rel)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def _scene(pert):
    o = PP.OBJECTS["sphere15"]
    dx, dy, yaw = pert["dx"], pert["dy"], pert["yaw"]
    desc = json.dumps(dict(v=1, o=o, name="sphere15", c=PP.CONTACT, t=PP.TABLE_CONTACT, top=PP.TOP,
                           xy=PP.OBJ_XY, dx=dx, dy=dy, yaw=yaw), sort_keys=True)
    path = f"{PP.W.SCENE_DIRS['G1H']}/scene_h2pinch_{hashlib.sha256(desc.encode()).hexdigest()[:10]}.xml"
    if not os.path.exists(path):
        raise SystemExit(f"refusing to create a scene: {path}")
    return path


def _timeline(samples, dt):
    if not samples:
        return event_timeline([], dt), "empty"
    gaps = [float(samples[i]["t"]) - float(samples[i - 1]["t"]) for i in range(1, len(samples))]
    note = None
    if gaps and (min(gaps) <= 0.0 or max(gaps) > 1.5 * dt):
        note = "sample period is not the integration step"
    return event_timeline(samples, dt), note


def _keep(row):
    """Drop the per-step joint table from the returned view. The file keeps it."""
    meas = row["measure"]
    dense = meas.get("dense") or []
    return dict(
        n=len(dense),
        t0=None if not dense else dense[0]["t"],
        t1=None if not dense else dense[-1]["t"],
    )


def main():
    if PP.SAGCORR or PP.PRECLEAR or PP.REACHSCAN or PP.TRACK != "pad":
        raise SystemExit("frozen flags are not the reflex-off pad law")
    if os.environ.get("H2_APPROACH") == "side":
        raise SystemExit("H2_APPROACH must stay unset")
    import mujoco
    codes = {
        "src/engine/precision_pinch.py": _hash("src/engine/precision_pinch.py"),
        "src/engine/contact_stability.py": _hash("src/engine/contact_stability.py"),
        "src/engine/p3_transition.py": _hash("src/engine/p3_transition.py"),
    }
    scene = _scene(ROWS[0][2])
    path = _path()
    if os.path.exists(path):
        doc = json.load(open(path))
        if doc.get("interpretation"):
            raise SystemExit(f"refusing to overwrite {path}")
        if doc.get("prediction") != PREDICTION:
            raise SystemExit("prediction on disk does not match the frozen text")
        if doc.get("code") and doc["code"] != codes and doc.get("rows"):
            raise SystemExit("code changed after partial rows")
    else:
        doc = dict(prediction=PREDICTION, rows=[])
    doc["prediction"] = PREDICTION
    doc["code"] = codes
    doc["versions"] = dict(python=sys.version.split()[0], mujoco=mujoco.__version__)
    doc["scene"] = scene
    doc["rows"] = doc.get("rows") or []
    json.dump(doc, open(path, "w"), indent=1)
    done = {(r["cell"], r["dt"]) for r in doc["rows"]}
    z = np.zeros(PP.NZ)
    for name, dt, pert in ROWS:
        if (name, dt) in done:
            print("skip", name, dt, flush=True)
            continue
        if name == "combined" and dt == 0.001 and doc["rows"]:
            raise SystemExit("combined 1 ms is the first row")
        r = PP.run_one("sphere15", z, dt, pert=pert, seed=0, reflex=False, measure=True)
        meas = r["measure"]
        if meas.get("obj_mass") is None or abs(meas["obj_mass"] - PP.OBJECTS["sphere15"]["mass"] * pert["mass"]) > 1e-4:
            row_mass_bad = True
        else:
            row_mass_bad = False
        if meas.get("obj_mu") is None or abs(meas["obj_mu"] - PP.CONTACT["friction"][0] * pert["mu"]) > 1e-3:
            row_mu_bad = True
        else:
            row_mu_bad = False
        row = {k: r.get(k) for k in ("ok", "reasons", "lift", "slip", "slip_hold", "c_err_mm", "pad_steps",
                                      "stop_reason", "first_contact")}
        row.update(cell=name, dt=dt, seed=0, reflex="off", mass_scale=pert["mass"], mu_scale=pert["mu"],
                   measure=meas)
        doc["rows"].append(row)
        json.dump(doc, open(path, "w"), indent=1)
        loss = next((e["t"] for e in meas["events"] if e["kind"] == "contact_loss"), None)
        print(name, dt, "ok", row["ok"], "lost", meas["contact_lost"], "loss", loss,
              "intact", meas["intact_tangent_m"], "mass", meas.get("obj_mass"), "mu", meas.get("obj_mu"),
              "dense", len(meas.get("dense") or []), "span", _keep(row), flush=True)
        if row_mass_bad or row_mu_bad:
            doc["interpretation"] = dict(
                survived=["plant_mismatch"],
                notes=[f"compiled mass or friction was wrong on {name} at {dt}; remaining rows were not run"],
                status=None,
            )
            json.dump(doc, open(path, "w"), indent=1)
            print("survived", doc["interpretation"]["survived"], flush=True)
            return
    by = {(r["cell"], r["dt"]): r for r in doc["rows"]}
    fail = by[("combined", 0.001)]
    twin = by[("friction", 0.001)]
    fine = by[("combined", 0.0005)]
    fail_tl, fail_note = _timeline(fail["measure"].get("dense") or [], 0.001)
    twin_tl, twin_note = _timeline(twin["measure"].get("dense") or [], 0.001)
    fine_tl, fine_note = _timeline(fine["measure"].get("dense") or [], 0.0005)
    got = interpret_transition(fail, twin, fine, fail_tl, twin_tl)
    for label, note in (("fail", fail_note), ("twin", twin_note), ("fine", fine_note)):
        if note:
            got["notes"].append(f"{label}: {note}")
    got["fine_events"] = fine_tl.get("events")
    got["fine_unavailable"] = fine_tl.get("unavailable")
    got["fail_unavailable"] = fail_tl.get("unavailable")
    got["twin_unavailable"] = twin_tl.get("unavailable")
    doc["interpretation"] = got
    json.dump(doc, open(path, "w"), indent=1)
    print("survived", got["survived"], flush=True)
    print("status", got.get("status"), flush=True)
    print("force", got.get("force_reduction_t"), flush=True)
    print("fail_events", got.get("fail_events"), flush=True)
    print("twin_events", got.get("twin_events"), flush=True)
    print("fine_events", got.get("fine_events"), flush=True)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
