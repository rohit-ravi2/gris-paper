"""Mass versus friction at the P3 pose. Reflex off. Frozen before these rollouts.

The full P3 cell is the stored p3_hold row. It is not rerun.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from engine import h5a_heldout  # registers sphere15; does not step
from engine import precision_pinch as PP
from engine.contact_stability import classify_contacts

# P3 pose, with the two scales crossed. mass and mu are the perturbation scales.
CELLS = (
    ("pose", dict(dx=0.006, dy=0.012, yaw=0.10, mass=1.0, mu=1.0)),
    ("mass", dict(dx=0.006, dy=0.012, yaw=0.10, mass=1.25, mu=1.0)),
    ("friction", dict(dx=0.006, dy=0.012, yaw=0.10, mass=1.0, mu=0.8)),
)
SPEC_MASS = 0.005
SPEC_MU = 0.8

PREDICTION = {
    "known_before_run": (
        "Full P3, reflex off, fails at 1 ms during the shake and passes at 0.5 ms. "
        "The reflex v1 comparison engaged and still lost that 1 ms case, so this factorial "
        "uses the reflex-off controller. The pose is the P3 pose. Mass scale 1.25 and "
        "friction scale 0.8 are the P3 magnitudes. The controller sees the pose and does not see the true mass or mu."
    ),
    "leading": (
        "friction_only and timestep_persists. A 25 percent mass change alters the weight by about 0.01 N. "
        "Contact forces in the hold are tens of newtons. At mu 0.64 the pyramidal stick limit is 0.213; "
        "the reflex-off P3 hold sat near Ft/N 0.22. At mu 0.8 the limit is 0.267, and the nominal hold was inside it."
    ),
    "friction_only": "At 1 ms the friction cell fails and the mass cell and the pose cell pass. The stored full-P3 cell already fails.",
    "mass_only": "At 1 ms the mass cell fails and the friction cell passes.",
    "both_required": "At 1 ms the pose, mass, and friction cells pass, and the stored full-P3 cell fails.",
    "either_sufficient": "At 1 ms both the mass cell and the friction cell fail.",
    "pose_sufficient": "At 1 ms the pose cell, with nominal mass and nominal friction, fails.",
    "timestep_persists": "A cell that fails does so at exactly one timestep.",
    "plant_mismatch": "A new row whose compiled mass or object sliding friction differs from the requested scale.",
}


def _root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _path():
    out = os.path.join(_root(), "results", "overnight", "competence")
    os.makedirs(out, exist_ok=True)
    return os.path.join(out, "p3_factor.json")


def _scene(pert):
    o = PP.OBJECTS["sphere15"]
    dx, dy, yaw = pert.get("dx", 0.0), pert.get("dy", 0.0), pert.get("yaw", 0.0)
    desc = json.dumps(dict(v=1, o=o, name="sphere15", c=PP.CONTACT, t=PP.TABLE_CONTACT, top=PP.TOP,
                           xy=PP.OBJ_XY, dx=dx, dy=dy, yaw=yaw), sort_keys=True)
    path = f"{PP.W.SCENE_DIRS['G1H']}/scene_h2pinch_{hashlib.sha256(desc.encode()).hexdigest()[:10]}.xml"
    if not os.path.exists(path):
        raise SystemExit(f"refusing to create a scene: {path}")
    return path


def _failed(row):
    m = row["measure"]
    return (not row["ok"]) or bool(m["contact_lost"]) or float(m["intact_tangent_m"]) >= 0.005


def _hold_mu(row):
    for e in row["measure"]["events"]:
        if e["kind"] == "hold_0.5s" and e["contacts"]:
            return sorted({c["mu"] for c in e["contacts"]})
    return []


def _mismatch(row, scale_mass, scale_mu):
    m = row["measure"]
    mass = m.get("obj_mass")
    mu = m.get("obj_mu")
    if mass is None or mu is None:
        return True
    if abs(mass - SPEC_MASS * scale_mass) > 1e-4:
        return True
    if abs(mu - SPEC_MU * scale_mu) > 1e-3:
        return True
    return False


def interpret(doc, both_rows):
    """Frozen cause rules. The contact classification is a labeled approximation and does not choose the cause."""
    rows = {(r["cell"], r["dt"]): r for r in doc["rows"]}
    both = {r["dt"]: r for r in both_rows}
    survived = []
    notes = []
    bad = []
    for name, pert in CELLS:
        for dt in (0.001, 0.0005):
            if _mismatch(rows[(name, dt)], pert["mass"], pert["mu"]):
                bad.append(f"{name} {dt}")
    if bad:
        survived.append("plant_mismatch")
        notes.append("mismatched rows: " + ", ".join(bad))
        return dict(survived=survived, notes=notes, cells={})
    fail = {name: {dt: _failed(rows[(name, dt)]) for dt in (0.001, 0.0005)} for name, _ in CELLS}
    fail["both"] = {dt: _failed(both[dt]) for dt in (0.001, 0.0005)}
    pose, mass, fric = fail["pose"][0.001], fail["mass"][0.001], fail["friction"][0.001]
    if pose:
        survived.append("pose_sufficient")
    elif mass and not fric:
        survived.append("mass_only")
    elif fric and not mass:
        survived.append("friction_only")
    elif mass and fric:
        survived.append("either_sufficient")
    elif fail["both"][0.001] and not mass and not fric:
        survived.append("both_required")
    else:
        notes.append("no 1 ms cell failed")
    one_dt = [name for name, pair in fail.items() if pair[0.001] != pair[0.0005]]
    if one_dt:
        survived.append("timestep_persists")
    classes = {}
    for key, row, mu in (
        ("pose_1ms", rows[("pose", 0.001)], SPEC_MU),
        ("mass_1ms", rows[("mass", 0.001)], SPEC_MU),
        ("friction_1ms", rows[("friction", 0.001)], SPEC_MU * 0.8),
    ):
        hold = next((e for e in row["measure"]["events"] if e["kind"] == "hold_0.5s"), None)
        if hold is None or hold["fn"] <= 0:
            classes[key] = dict(status="no_contact", approximate=True)
        else:
            classes[key] = classify_contacts([dict(fn=hold["fn"], ft=hold["ft"])], mu, 4)
            classes[key]["summed"] = True
            classes[key]["hold_mu"] = _hold_mu(row)
    return dict(survived=survived, notes=notes, fail=fail, classes=classes)


def main():
    if PP.SAGCORR:
        raise SystemExit("SAGCORR is on")
    os.environ["GRIP_REFLEX"] = "0"
    os.environ["GRIP_LAW"] = "v1"
    os.environ["H2_SAGCORR"] = "0"
    os.environ["H2_TRACK"] = "pad"
    reflex = json.load(open(os.path.join(_root(), "results", "overnight", "competence", "p3_reflex.json")))
    if "rescues_margin" in reflex.get("interpretation", {}).get("survived", []):
        raise SystemExit("reflex rescued P3; this runner is the reflex-off factorial and must not run")
    _scene(CELLS[0][1])
    path = _path()
    if os.path.exists(path):
        doc = json.load(open(path))
        if doc.get("interpretation"):
            raise SystemExit(f"refusing to overwrite {path}")
        if doc.get("prediction") != PREDICTION:
            raise SystemExit("prediction on disk does not match the frozen text")
    else:
        doc = dict(prediction=PREDICTION, rows=[])
    doc["prediction"] = PREDICTION
    doc["rows"] = doc.get("rows") or []
    json.dump(doc, open(path, "w"), indent=1)
    done = {(r["cell"], r["dt"]) for r in doc["rows"]}
    PP.TRACK = "pad"
    z = np.zeros(PP.NZ)
    for name, pert in CELLS:
        for dt in (0.001, 0.0005):
            if (name, dt) in done:
                print("skip", name, dt, flush=True)
                continue
            r = PP.run_one("sphere15", z, dt, pert=pert, seed=0, reflex=False, measure=True)
            row = {k: r.get(k) for k in ("ok", "reasons", "lift", "slip", "slip_hold", "c_err_mm", "pad_steps",
                                          "stop_reason", "first_contact")}
            row.update(cell=name, dt=dt, seed=0, reflex="off", mass_scale=pert["mass"], mu_scale=pert["mu"],
                       measure=r["measure"])
            doc["rows"].append(row)
            json.dump(doc, open(path, "w"), indent=1)
            print(name, dt, "ok", row["ok"], "intact", r["measure"]["intact_tangent_m"],
                  "lost", r["measure"]["contact_lost"], "mass", r["measure"].get("obj_mass"),
                  "mu", r["measure"].get("obj_mu"), flush=True)
    off = json.load(open(os.path.join(_root(), "results", "overnight", "competence", "p3_hold.json")))
    both = [r for r in off["rows"] if r["label"] == "P3"]
    doc["interpretation"] = interpret(doc, both)
    json.dump(doc, open(path, "w"), indent=1)
    print("survived", doc["interpretation"]["survived"], flush=True)
    print("fail", doc["interpretation"].get("fail"), flush=True)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
