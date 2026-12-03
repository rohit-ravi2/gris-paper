"""p3_reflex comparison. Frozen before the reflex-on rollouts.

Reflex-off rows are the stored p3_hold measurement. This file runs the existing v1 grip reflex,
untuned, on the same sphere, pad law, seed, and gates. It does not edit that law.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from engine import h5a_heldout  # registers sphere15; does not step
from engine import precision_pinch as PP

T_SHAKE = 8.7
T_SLIP_LATE = 9.30
PEAK_T0 = 8.7
PEAK_T1 = 10.7

# Written before the reflex-on rollouts. Do not edit after a result exists.
PREDICTION = {
    "known_before_run": (
        "p3_hold, reflex not constructed: nominal passes both timesteps, P3 at 0.5 ms passes, "
        "P3 at 1 ms loses contact at 9.72 s during the shake. Intact tangent at loss is 6.5 mm. "
        "Legacy slip of 0.5526 m is the drop after that. Active-contact friction is 0.80 and 0.64. "
        "The quiet hold passes. The v1 reflex is the existing law: K_SAFETY from the 17 ms loop, "
        "V_SLIP about 5.9 mm/s, mu_spec 0.8, declared sphere mass, not the perturbed mass or mu. "
        "It replaces finger torque limits. It is not add-only. GRIP_LAW stays v1."
    ),
    "leading": (
        "responds_but_loses or activates_after_slip, and timestep_still_splits. "
        "G_base for a 5 g sphere at mu 0.8 is about 0.09 N, while the position servo already "
        "holds about 9 N per contact. The reflex does not see mu 0.64. Slip detection waits for "
        "filtered speed above V_SLIP, and the reflex-off slide starts at 9.375 s."
    ),
    "rescues_margin": (
        "P3 passes the existing gate at both timesteps, intact tangent stays under 5 mm, "
        "contact is kept, nominal still passes, and the shake peak normal force stays within "
        "twice the reflex-off peak. Engagement time is not None."
    ),
    "excessive_force": (
        "The gates pass, and the shake peak normal force is more than twice the reflex-off peak "
        "or at_rating_frac is at least 0.5."
    ),
    "responds_but_loses": (
        "The reflex engages, its slip flag rises before 9.30 s, nominal still passes, "
        "and P3 at 1 ms still loses the object or crosses 5 mm of intact tangent."
    ),
    "activates_after_slip": (
        "P3 at 1 ms still fails, nominal still passes, and the reflex slip flag is absent "
        "or first becomes 1 at or after 9.30 s."
    ),
    "never_engages": "t_on is None on P3 at 1 ms.",
    "nominal_worse": "A nominal row that passed with the reflex off fails, loses contact, or crosses 5 mm intact tangent.",
    "timestep_still_splits": "Exactly one of the two P3 timesteps fails the intact gate under the reflex.",
    "saturated_and_loses": (
        "P3 at 1 ms still fails and the shake peak normal force is more than twice the reflex-off peak "
        "or at_rating_frac is at least 0.5."
    ),
    "factorial_rule": (
        "After this card, the mass-friction factorial uses the controller that still fails P3. "
        "If the reflex rescues both timesteps, the factorial is run on the reflex. "
        "If the reflex does not rescue P3 at 1 ms, the factorial is run with the reflex off, "
        "at the P3 pose, crossing mass 1 versus 1.25 and mu 1 versus 0.8. Full P3 is not rerun."
    ),
}

SCHEMA = {
    "controller_off": "stored p3_hold rows, reflex not constructed",
    "controller_on": "grip reflex v1, GRIP_REFLEX=1, not retuned",
    "pad": "z=0, 4 mm step, 0.05 s interval, 12 step cap",
    "object": "sphere15",
    "seed": 0,
    "conditions": ["nominal", "P3"],
    "dt_s": [0.001, 0.0005],
    "gates": "existing precision_pinch gates, unchanged",
    "late_slip_s": T_SLIP_LATE,
    "force_ratio": 2.0,
    "rating_frac": 0.5,
}


def _root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _path():
    out = os.path.join(_root(), "results", "overnight", "competence")
    os.makedirs(out, exist_ok=True)
    return os.path.join(out, "p3_reflex.json")


def _off_path():
    return os.path.join(_root(), "results", "overnight", "competence", "p3_hold.json")


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _scene(pert):
    o = PP.OBJECTS["sphere15"]
    dx, dy, yaw = pert.get("dx", 0.0), pert.get("dy", 0.0), pert.get("yaw", 0.0)
    desc = json.dumps(dict(v=1, o=o, name="sphere15", c=PP.CONTACT, t=PP.TABLE_CONTACT, top=PP.TOP,
                           xy=PP.OBJ_XY, dx=dx, dy=dy, yaw=yaw), sort_keys=True)
    path = f"{PP.W.SCENE_DIRS['G1H']}/scene_h2pinch_{hashlib.sha256(desc.encode()).hexdigest()[:10]}.xml"
    if not os.path.exists(path):
        raise SystemExit(f"refusing to create a scene: {path}")
    return path


def _peak_fn(row, t0=PEAK_T0, t1=PEAK_T1):
    xs = [tr["fn"] for tr in row["measure"]["trace"] if t0 <= tr["t"] <= t1]
    return max(xs) if xs else None


def _slip_t(row):
    for tr in row["measure"].get("reflex_trace") or []:
        if tr["slip"]:
            return tr["t"]
    return None


def _failed(row):
    m = row["measure"]
    return (not row["ok"]) or bool(m["contact_lost"]) or float(m["intact_tangent_m"]) >= 0.005


def _force_high(on_row, off_row):
    summary = on_row["measure"].get("reflex_summary") or {}
    rating = summary.get("at_rating_frac") or 0.0
    a = _peak_fn(on_row)
    b = _peak_fn(off_row) if off_row is not None else None
    peak = a is not None and b is not None and a > 2.0 * max(b, 1e-6)
    return bool(peak or rating >= 0.5)


def interpret(doc, off_rows):
    """Apply the frozen rules. Does not change the prediction."""
    on = {(r["label"], r["dt"]): r for r in doc["rows"]}
    off = {(r["label"], r["dt"]): r for r in off_rows}
    survived = []
    notes = []
    nom_bad = any(_failed(on[("nominal", dt)]) for dt in (0.001, 0.0005))
    p3_1 = on[("P3", 0.001)]
    p3_5 = on[("P3", 0.0005)]
    p3_1_fail = _failed(p3_1)
    p3_5_fail = _failed(p3_5)
    t_on = (p3_1["measure"].get("reflex_summary") or {}).get("t_on")
    slip_t = _slip_t(p3_1)
    high = _force_high(p3_1, off.get(("P3", 0.001)))
    if nom_bad:
        survived.append("nominal_worse")
    if t_on is None:
        survived.append("never_engages")
    elif (not nom_bad) and (not p3_1_fail) and (not p3_5_fail) and not high:
        survived.append("rescues_margin")
    elif (not nom_bad) and (not p3_1_fail) and (not p3_5_fail) and high:
        survived.append("excessive_force")
    elif p3_1_fail:
        if slip_t is None or slip_t >= T_SLIP_LATE:
            survived.append("activates_after_slip")
        else:
            survived.append("responds_but_loses")
        if high:
            survived.append("saturated_and_loses")
    if p3_1_fail != p3_5_fail:
        survived.append("timestep_still_splits")
    if not survived:
        notes.append("no frozen reflex mechanism matched")
    peaks = {}
    for label in ("nominal", "P3"):
        for dt in (0.001, 0.0005):
            peaks[f"{label}_{dt}_on"] = _peak_fn(on[(label, dt)])
            if (label, dt) in off:
                peaks[f"{label}_{dt}_off"] = _peak_fn(off[(label, dt)])
    return dict(survived=survived, notes=notes, t_on=t_on, slip_t=slip_t, force_high=high, peaks=peaks)


def _empty_row():
    return dict(prediction=PREDICTION, schema=SCHEMA, rows=[], off_sha256=None)


def main():
    if PP.SAGCORR:
        raise SystemExit("SAGCORR is on; the frozen times assume it is off")
    os.environ["GRIP_LAW"] = "v1"
    os.environ["GRIP_REFLEX"] = "1"
    os.environ["H2_SAGCORR"] = "0"
    os.environ["H2_TRACK"] = "pad"
    from engine import grip_reflex as GR
    if GR.LAW != "v1":
        raise SystemExit(f"refusing to run with GRIP_LAW={GR.LAW}")
    off_path = _off_path()
    if not os.path.exists(off_path):
        raise SystemExit(f"missing reflex-off card: {off_path}")
    off_doc = json.load(open(off_path))
    if len(off_doc.get("rows") or []) != 4:
        raise SystemExit("reflex-off card does not have four rows")
    _scene({})
    _scene(PP.PERTS["P3"])
    path = _path()
    if os.path.exists(path):
        doc = json.load(open(path))
        if doc.get("interpretation"):
            raise SystemExit(f"refusing to overwrite a finished card: {path}")
        if doc.get("prediction") != PREDICTION:
            raise SystemExit("prediction on disk does not match the frozen text")
    else:
        doc = _empty_row()
    doc["prediction"] = PREDICTION
    doc["schema"] = SCHEMA
    doc["off"] = "results/overnight/competence/p3_hold.json"
    doc["off_sha256"] = _sha(off_path)
    doc.setdefault("rows", [])
    json.dump(doc, open(path, "w"), indent=1)
    done = {(r["label"], r["dt"]) for r in doc["rows"]}
    PP.TRACK = "pad"
    z = np.zeros(PP.NZ)
    for label, pert in (("nominal", None), ("P3", PP.PERTS["P3"])):
        for dt in (0.001, 0.0005):
            if (label, dt) in done:
                print("skip", label, dt, flush=True)
                continue
            r = PP.run_one("sphere15", z, dt, pert=pert, seed=0, reflex=True, measure=True)
            row = {k: r.get(k) for k in ("ok", "reasons", "lift", "slip", "slip_hold", "c_err_mm", "kin_z_mm",
                                          "pad_steps", "stop_reason", "contact_at_seek", "first_contact", "W_pos")}
            row.update(label=label, dt=dt, seed=0, reflex="on", measure=r["measure"])
            doc["rows"].append(row)
            json.dump(doc, open(path, "w"), indent=1)
            summary = r["measure"].get("reflex_summary") or {}
            print(label, dt, "ok", row["ok"], "lift", row["lift"], "intact", r["measure"]["intact_tangent_m"],
                  "lost", r["measure"]["contact_lost"], "t_on", summary.get("t_on"),
                  "slip_events", summary.get("slip_events"), "mu_est_min", summary.get("mu_est_min"),
                  "frac_max", summary.get("frac_max"), "at_rating", summary.get("at_rating_frac"), flush=True)
    if _sha(off_path) != doc["off_sha256"]:
        raise SystemExit("reflex-off file changed during the run")
    off_doc = json.load(open(off_path))
    doc["interpretation"] = interpret(doc, off_doc["rows"])
    json.dump(doc, open(path, "w"), indent=1)
    print("survived", doc["interpretation"]["survived"], flush=True)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
