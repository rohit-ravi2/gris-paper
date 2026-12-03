"""hand_track. Predictions in PREDICTION were written before any rollout in this file.

baseline, sphere15: kinematic pad height within 1 mm of the plan, close error above 4 mm, lift fails.
guard, sphere15: stopping at first contact does not by itself put the close error under 2 mm.
  The stored descent log has no contact at 3.2 s, so this arm should still fail the lift.
pad, sphere15: the live pad is stepped down 4 mm at a time and stops at first contact.
  Either the close error falls below 2 mm, or a contact stops it with a residual.
  Which of those happens is the result. It is not tuned after the fact.
cube4: the baseline lifts. guard and pad are rejected if the cube no longer lifts.
cyl2x8: the baseline does not lift. No prediction that either intervention lifts it.

z = 0, seed 0, 1 ms, nominal. The pad-height constant is not an input.

Phase 2 was written after phase 1 was scored, and before any phase-2 rollout.
Pad no longer latches on a descent contact. Guard rows from phase 1 are kept.
The 4 mm step, the 0.05 s interval, the 12-step cap, z, and the gates are unchanged.
sphere15 pad at 1 ms should repeat: close error under 2 mm, or a contact residual, and the lift should recur,
  because phase 1 had no descent contact on the sphere.
sphere15 at 0.5 ms, baseline: kinematic height within 1 mm, close error above 4 mm, lift fails.
sphere15 at 0.5 ms, pad: the height error should move as it did at 1 ms.
  A failed lift at a corrected height is a timestep split, not a reason to change the step.
cube4 pad at 1 ms: the seek must start (pad_steps > 0) unless contact is already present at t_desc.
  The cube must still lift, or this seek is rejected. No prediction of the signed close error.
cyl2x8 pad at 1 ms: no prediction that the lift succeeds.
  pad_steps 0 means the hand was already in contact when the seek opened.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

PREDICTION = {
    "sphere15": {
        "baseline": {"kin_z_abs_mm_max": 1.0, "c_err_mm_min": 4.0, "ok": False},
        "guard": {"c_err_mm_min": 2.0, "ok": False},
        "pad": {"outcome": "c_err under 2 mm, or a contact stop with a residual"},
    },
    "cube4": {"baseline": {"ok": True}, "guard": {"ok": True}, "pad": {"ok": True}},
    "cyl2x8": {"baseline": {"ok": False}},
}

# Written after phase 1 was read, before any phase-2 rollout. Do not edit this to match those rows.
PREDICTION_2 = {
    "change": "pad does not latch during the open-loop descent. guard rows from phase 1 stand.",
    "unchanged": ["step_mm_4", "interval_s_0.05", "cap_12", "z_0", "gates", "pad_height"],
    "sphere15": {
        "pad_1ms": "close error under 2 mm, or a contact residual; the phase-1 lift should recur",
        "baseline_0.5ms": {"kin_z_abs_mm_max": 1.0, "c_err_mm_min": 4.0, "ok": False},
        "pad_0.5ms": "height error moves as at 1 ms; a failed lift at a corrected height is a timestep split",
    },
    "cube4": {
        "pad_1ms": "pad_steps > 0 unless contact_at_seek; ok must stay true or the seek is rejected; signed close error is not predicted",
    },
    "cyl2x8": {
        "pad_1ms": "lift is not predicted; pad_steps 0 means contact was already present when the seek opened",
    },
}

# Written after phase 2 was scored, before any phase-3 rollout. The published H5a nominal
# seed-0 1 ms rows are the baseline prior: block lifts at 5.8 mm, plate fails at 13.7 mm, mug fails at 22.4 mm.
# Step, interval, cap, z, gates, and preclear (off) are unchanged. No wrap is added for the mug.
PREDICTION_3 = {
    "change": "same uncoupled pad seek, on the three H5a objects phase 1 did not run",
    "unchanged": ["step_mm_4", "interval_s_0.05", "cap_12", "z_0", "gates", "pad_height", "preclear_off"],
    "block": {
        "baseline": {"ok": True, "kin_z_abs_mm_max": 1.0, "c_err_mm_min": 2.0},
        "pad": "ok must stay true or the seek is rejected; signed close error is not predicted",
    },
    "plate_slot": {
        "baseline": {"ok": False, "kin_z_abs_mm_max": 1.0, "c_err_mm_min": 4.0},
        "pad": "lift is not predicted",
    },
    "mug": {
        "baseline": {"ok": False, "kin_z_abs_mm_max": 1.0, "c_err_mm_min": 4.0},
        "pad": "lift is not predicted; this seek does not add a hook",
    },
}

# Written after phases 1-3 were scored, before any phase-4 rollout.
# The 4 mm step, the interval, the cap, z, and the gates are unchanged. No per-object offset.
PREDICTION_4 = {
    "sphere_seeds_1_and_2": (
        "Both timesteps. Baseline: kinematic error within 1 mm, close error above 4 mm, lift fails, "
        "and the first hand contact is absent or at t >= 3.2 s. "
        "Pad: the lift recurs on a seed whose baseline has no contact before 3.2 s."
    ),
    "descent_contact": (
        "cyl2x8, plate_slot, mug, and the sphere control, baseline, seed 0, 1 ms. "
        "On the cylinder, plate, and mug the first contact is with the object before t = 3.2 s "
        "and the pad is still above the plan. On the sphere the first contact is absent before 3.2 s. "
        "The three blocked lifts still fail."
    ),
}

# The published c05 nominal gate passed at both timesteps with z = 0. This checks that gate again.
# Perturbations are not part of this pass. Written before the regression rollout.
PREDICTION_PEG = {
    "c05_nominal_seed0": {"ok": True, "both_dt": True, "z": "zeros"},
}

# Written after phase 4 and the peg nominal were scored, before any perturbation rollout.
# The 4 mm step, the interval, the cap, z, and the gates are unchanged. No per-object offset.
# P1-P4 scenes are cached. This runner refuses to create a new file.
PREDICTION_5 = {
    "sphere_P1_P4_seed0": (
        "Sphere15 only, seed 0, z = 0, P1 through P4, both timesteps. "
        "Baseline: kinematic error within 1 mm, first contact with the object at t >= 3.2 s, "
        "close error above 4 mm, lift fails. "
        "Pad: contact is not already present when the seek opens, at least one held 4 mm step runs, "
        "and the lift succeeds at both timesteps on every perturbation. "
        "That is stronger than the project count of 3 of 4. "
        "Cylinder, plate, and mug are not in this slice. A pass here does not verify the contact family."
    ),
}


def _row(r, name, mode, dt, seed=0):
    row = {k: r.get(k) for k in (
        "ok", "reasons", "lift", "slip", "ik_err_mm", "kin_z_mm", "c_err_mm", "pre_mm",
        "track", "stop_reason", "pad_steps", "contact_at_seek", "first_contact", "contacts_close", "W_pos")}
    row.update(obj=name, mode=mode or "baseline", dt=dt, seed=seed)
    return row


def _load():
    from engine import h5a_heldout as H
    from engine import precision_pinch as PP
    os.environ["GRIP_REFLEX"] = "0"
    if not os.path.exists(H.PP.PLAN_FILE or ""):
        H.predict()
    return PP


def _path():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "results", "overnight", "competence")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, "hand_track.json")


def main():
    PP = _load()
    path = _path()
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}; phase 1 is already recorded")
    rows = []
    json.dump({"prediction": PREDICTION, "rows": rows}, open(path, "w"), indent=1)
    z = np.zeros(PP.NZ)
    for mode in ("", "guard", "pad"):
        os.environ["H2_TRACK"] = mode
        PP.TRACK = mode
        for name in ("sphere15", "cube4", "cyl2x8"):
            r = PP.run_one(name, z, 0.001, seed=0)
            rows.append(_row(r, name, mode, 0.001))
            json.dump({"prediction": PREDICTION, "rows": rows}, open(path, "w"), indent=1)
            row = rows[-1]
            print(name, row["mode"], "ok", row["ok"], "kin", row["kin_z_mm"], "pre", row["pre_mm"],
                  "c", row["c_err_mm"], "stop", row["stop_reason"], "pad", row["pad_steps"], flush=True)
    print("wrote", path, flush=True)


def phase2():
    """Append the uncoupled pad seek and the sphere 0.5 ms check. Does not rerun phase 1."""
    PP = _load()
    path = _path()
    doc = json.load(open(path))
    if doc.get("rows_2"):
        raise SystemExit("phase 2 already recorded")
    doc["prediction_2"] = PREDICTION_2
    doc["rows_2"] = []
    json.dump(doc, open(path, "w"), indent=1)
    z = np.zeros(PP.NZ)
    jobs = (
        ("pad", "sphere15", 0.001),
        ("pad", "cube4", 0.001),
        ("pad", "cyl2x8", 0.001),
        ("", "sphere15", 0.0005),
        ("pad", "sphere15", 0.0005),
    )
    for mode, name, dt in jobs:
        os.environ["H2_TRACK"] = mode
        PP.TRACK = mode
        r = PP.run_one(name, z, dt, seed=0)
        row = _row(r, name, mode, dt)
        row["phase"] = 2
        doc["rows_2"].append(row)
        json.dump(doc, open(path, "w"), indent=1)
        print(name, row["mode"], dt, "ok", row["ok"], "kin", row["kin_z_mm"], "pre", row["pre_mm"],
              "c", row["c_err_mm"], "stop", row["stop_reason"], "pad", row["pad_steps"],
              "at_seek", row["contact_at_seek"], flush=True)
    print("wrote", path, flush=True)


def phase4():
    """New sphere seeds, and the first-contact time on the blocked shapes. No controller change."""
    PP = _load()
    path = _path()
    doc = json.load(open(path))
    if doc.get("rows_4"):
        raise SystemExit("phase 4 already recorded")
    doc["prediction_4"] = PREDICTION_4
    doc["rows_4"] = []
    json.dump(doc, open(path, "w"), indent=1)
    z = np.zeros(PP.NZ)
    jobs = [(mode, "sphere15", dt, seed) for seed in (1, 2) for dt in (0.001, 0.0005) for mode in ("", "pad")]
    jobs += [("", name, 0.001, 0) for name in ("sphere15", "cyl2x8", "plate_slot", "mug")]
    for mode, name, dt, seed in jobs:
        os.environ["H2_TRACK"] = mode
        PP.TRACK = mode
        r = PP.run_one(name, z, dt, seed=seed)
        row = _row(r, name, mode, dt, seed)
        row["phase"] = 4
        doc["rows_4"].append(row)
        json.dump(doc, open(path, "w"), indent=1)
        fc = row["first_contact"]
        print(name, row["mode"], dt, "s", seed, "ok", row["ok"], "c", row["c_err_mm"],
              "pad", row["pad_steps"], "first", fc, flush=True)
    print("wrote", path, flush=True)


def peg_nominal():
    """c05 nominal, z = 0, seed 0, both timesteps. One plant at a time. Does not rewrite the H3 validation files."""
    import hashlib
    from engine import peg_in_hole as peg
    from engine import world as W
    path = _path()
    doc = json.load(open(path))
    if doc.get("peg_rows"):
        raise SystemExit("peg regression already recorded")
    doc["prediction_peg"] = PREDICTION_PEG
    doc["peg_rows"] = []
    json.dump(doc, open(path, "w"), indent=1)
    z = np.zeros(peg.PP.NZ)
    desc = json.dumps(dict(v=1, p=peg.PEG, c=peg.PP.CONTACT, t=peg.PP.TABLE_CONTACT, top=peg.TOP,
                           xy=peg.PEG_XY, hole=peg.HOLE_XY, R=peg.PEG["size"][0] + peg.CLEARANCE["c05"],
                           bh=peg.BLOCK_H, hd=peg.HOLE_DEPTH, w=peg.WALL, n=peg.NSTAVE,
                           d=[0.0, 0.0, 0.0, 0.0, 0.0]), sort_keys=True)
    nominal = f"{W.SCENE_DIRS['G1H']}/scene_h3peg_{hashlib.sha256(desc.encode()).hexdigest()[:10]}.xml"
    if not os.path.exists(nominal):
        raise SystemExit(f"refusing to create a new peg scene: {nominal}")
    for dt in (0.001, 0.0005):
        r = peg.run_one("c05", z, dt, seed=0)
        row = {k: r.get(k) for k in ("ok", "reasons", "depth_end_mm", "depth_max_mm", "lift", "clr", "dt")}
        row.update(seed=0, phase="peg")
        doc["peg_rows"].append(row)
        json.dump(doc, open(path, "w"), indent=1)
        print("peg", dt, "ok", row["ok"], "depth", row["depth_end_mm"], row["reasons"], flush=True)
    print("wrote", path, flush=True)


def _pinch_cached(PP, name, pert):
    """Same hash as precision_pinch.scene. Missing means stop, not a new menagerie file."""
    import hashlib
    from engine import world as W
    o = PP.OBJECTS[name]
    dx, dy, yaw = pert.get("dx", 0.0), pert.get("dy", 0.0), pert.get("yaw", 0.0)
    desc = json.dumps(dict(v=1, o=o, name=name, c=PP.CONTACT, t=PP.TABLE_CONTACT, top=PP.TOP,
                           xy=PP.OBJ_XY, dx=dx, dy=dy, yaw=yaw), sort_keys=True)
    path = f"{W.SCENE_DIRS['G1H']}/scene_h2pinch_{hashlib.sha256(desc.encode()).hexdigest()[:10]}.xml"
    if not os.path.exists(path):
        raise SystemExit(f"refusing to create a new pinch scene: {path}")
    return path


def phase5():
    """Sphere P1-P4, both timesteps, baseline and pad. Seed 0. Cached scenes only."""
    PP = _load()
    path = _path()
    doc = json.load(open(path))
    if doc.get("rows_5"):
        raise SystemExit("phase 5 already recorded")
    for k in ("P1", "P2", "P3", "P4"):
        _pinch_cached(PP, "sphere15", PP.PERTS[k])
    doc["prediction_5"] = PREDICTION_5
    doc["rows_5"] = []
    json.dump(doc, open(path, "w"), indent=1)
    z = np.zeros(PP.NZ)
    jobs = [(mode, k, dt) for k in ("P1", "P2", "P3", "P4") for dt in (0.001, 0.0005) for mode in ("", "pad")]
    for mode, k, dt in jobs:
        os.environ["H2_TRACK"] = mode
        PP.TRACK = mode
        r = PP.run_one("sphere15", z, dt, pert=PP.PERTS[k], seed=0)
        row = _row(r, "sphere15", mode, dt, 0)
        row.update(phase=5, pert=k)
        doc["rows_5"].append(row)
        json.dump(doc, open(path, "w"), indent=1)
        fc = row["first_contact"]
        print(k, row["mode"], dt, "ok", row["ok"], "kin", row["kin_z_mm"], "c", row["c_err_mm"],
              "pad", row["pad_steps"], "at", row["contact_at_seek"], "first", fc, flush=True)
    print("wrote", path, flush=True)


def phase3():
    """Baseline and uncoupled pad on block, plate, and mug. Does not rerun phase 1 or 2."""
    PP = _load()
    path = _path()
    doc = json.load(open(path))
    if doc.get("rows_3"):
        raise SystemExit("phase 3 already recorded")
    doc["prediction_3"] = PREDICTION_3
    doc["rows_3"] = []
    json.dump(doc, open(path, "w"), indent=1)
    z = np.zeros(PP.NZ)
    jobs = tuple((mode, name, 0.001) for name in ("block", "plate_slot", "mug") for mode in ("", "pad"))
    for mode, name, dt in jobs:
        os.environ["H2_TRACK"] = mode
        PP.TRACK = mode
        r = PP.run_one(name, z, dt, seed=0)
        row = _row(r, name, mode, dt)
        row["phase"] = 3
        doc["rows_3"].append(row)
        json.dump(doc, open(path, "w"), indent=1)
        print(name, row["mode"], "ok", row["ok"], "kin", row["kin_z_mm"], "pre", row["pre_mm"],
              "c", row["c_err_mm"], "stop", row["stop_reason"], "pad", row["pad_steps"],
              "at_seek", row["contact_at_seek"], flush=True)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "phase2":
        phase2()
    elif len(sys.argv) > 1 and sys.argv[1] == "phase3":
        phase3()
    elif len(sys.argv) > 1 and sys.argv[1] == "phase4":
        phase4()
    elif len(sys.argv) > 1 and sys.argv[1] == "peg":
        peg_nominal()
    elif len(sys.argv) > 1 and sys.argv[1] == "phase5":
        phase5()
    else:
        main()
