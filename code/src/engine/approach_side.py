"""Frozen approach_side comparison. Reflex off. Pad law. Both timesteps.

The prediction is results/overnight/competence/APPROACH.md. This file does not edit it.
Scenes are used only when the cached file already exists.
"""
import hashlib
import json
import os
import sys

os.environ["GRIP_REFLEX"] = "0"
os.environ["GRIP_LAW"] = "v1"
os.environ["H2_SAGCORR"] = "0"
os.environ["H2_PRECLEAR"] = "0"
os.environ["H2_REACHSCAN"] = "0"
os.environ["H2_TRACK"] = "pad"
os.environ["H2_APPROACH"] = "side"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from engine import h5a_heldout  # registers the six objects; does not step or write a scene
from engine import precision_pinch as PP
from engine.approach_geometry import interpret_approach

ORDER = ("sphere15", "cube4", "block", "cyl2x8", "plate_slot", "mug")
DTS = (0.001, 0.0005)
KNOWN = {
    "sphere15": "4ecc82bcca",
    "cube4": "80e906c387",
    "cyl2x8": "a5706ae3d0",
    "block": "713dfc8881",
    "plate_slot": "d46e2f782d",
    "mug": "9ef0c869fb",
}
CODE = (
    "src/engine/approach_geometry.py",
    "src/engine/precision_pinch.py",
    "src/engine/approach_side.py",
)


def _root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _path():
    out = os.path.join(_root(), "results", "overnight", "competence")
    os.makedirs(out, exist_ok=True)
    return os.path.join(out, "approach_side.json")


def _hashes():
    out = {}
    for rel in CODE:
        out[rel] = hashlib.sha256(open(os.path.join(_root(), rel), "rb").read()).hexdigest()[:16]
    return out


def _scene(name):
    o = PP.OBJECTS[name]
    desc = json.dumps(dict(v=1, o=o, name=name, c=PP.CONTACT, t=PP.TABLE_CONTACT, top=PP.TOP,
                           xy=PP.OBJ_XY, dx=0.0, dy=0.0, yaw=0.0), sort_keys=True)
    digest = hashlib.sha256(desc.encode()).hexdigest()[:10]
    path = f"{PP.W.SCENE_DIRS['G1H']}/scene_h2pinch_{digest}.xml"
    if digest != KNOWN[name]:
        raise SystemExit(f"scene hash drifted for {name}: {digest}")
    if not os.path.exists(path):
        raise SystemExit(f"refusing to create a scene: {path}")
    return path


def _baselines():
    """Stored pad rows. A later failure does not erase an earlier pass on the same key."""
    doc = json.load(open(os.path.join(_root(), "results", "overnight", "competence", "hand_track.json")))
    found = {}
    for value in doc.values():
        if not isinstance(value, list):
            continue
        for row in value:
            if not isinstance(row, dict) or row.get("mode") != "pad":
                continue
            if "obj" not in row or "dt" not in row:
                continue
            key = (row["obj"], row["dt"])
            if key not in found or row.get("ok"):
                found[key] = {"ok": bool(row.get("ok"))}
    return found


def _row(name, dt, result):
    approach = result.get("approach") or {}
    contact = result.get("first_contact")
    return dict(
        obj=name, dt=dt, seed=0, reflex="off", track="pad",
        ok=bool(result.get("ok")), reasons=result.get("reasons"),
        lift=result.get("lift"), slip=result.get("slip"), slip_hold=result.get("slip_hold"),
        c_err_mm=result.get("c_err_mm"), pad_steps=result.get("pad_steps"),
        stop_reason=result.get("stop_reason"), contact_at_seek=result.get("contact_at_seek"),
        first_contact=contact,
        retreat_m=approach.get("retreat_m"), supported=approach.get("supported"),
        clearance_m=approach.get("clearance_m"), direction=approach.get("direction"),
        kind=approach.get("kind"), contact_height_changed=approach.get("contact_height_changed"),
        hook=approach.get("hook"), hook_numbers=approach.get("hook_numbers"),
        approach=approach, measure=result.get("measure"),
    )


def main():
    if PP.SAGCORR or PP.PRECLEAR or PP.REACHSCAN:
        raise SystemExit("SAGCORR, PRECLEAR, or REACHSCAN is on")
    PP.TRACK = "pad"
    for name in ORDER:
        _scene(name)
    path = _path()
    code = _hashes()
    if os.path.exists(path):
        doc = json.load(open(path))
        if doc.get("interpretation"):
            raise SystemExit(f"refusing to overwrite {path}")
        if doc.get("rows") and doc.get("code") != code:
            raise SystemExit("code changed after a partial approach_side run")
    else:
        doc = dict(card="approach_side", prediction="results/overnight/competence/APPROACH.md",
                   code=code, rows=[])
    doc["code"] = code
    doc["rows"] = doc.get("rows") or []
    json.dump(doc, open(path, "w"), indent=1)
    done = {(r["obj"], r["dt"]) for r in doc["rows"]}
    z = np.zeros(PP.NZ)
    for name in ORDER:
        for dt in DTS:
            if (name, dt) in done:
                print("skip", name, dt, flush=True)
                continue
            print("begin", name, dt, flush=True)
            result = PP.run_one(name, z, dt, seed=0, reflex=False, measure=True)
            if result.get("approach") is None:
                raise SystemExit("H2_APPROACH did not record an approach")
            row = _row(name, dt, result)
            doc["rows"].append(row)
            json.dump(doc, open(path, "w"), indent=1)
            print("done", name, dt, "ok", row["ok"], "kind", row["kind"], "retreat", row["retreat_m"],
                  "clear", row["clearance_m"], "hook", row["hook"],
                  "t", None if not row["first_contact"] else row["first_contact"].get("t"),
                  "link", None if not row["first_contact"] else row["first_contact"].get("link"),
                  flush=True)
    if len(doc["rows"]) != len(ORDER) * len(DTS):
        print("incomplete", len(doc["rows"]), flush=True)
        return
    bases = _baselines()
    doc["baselines"] = {f"{a}:{b}": v for (a, b), v in bases.items()}
    doc["interpretation"] = interpret_approach(doc["rows"], bases)
    json.dump(doc, open(path, "w"), indent=1)
    print("survived", doc["interpretation"]["survived"], flush=True)
    print("notes", doc["interpretation"]["notes"], flush=True)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
