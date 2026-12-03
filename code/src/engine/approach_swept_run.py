"""Six-object full-hand approach. Dynamics run only after VALID_APPROACH.

The prediction is results/overnight/competence/APPROACH_SWEPT.md. This file does not edit it.
Scene files are used only when the cached digest matches the closed approach card.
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
os.environ["H2_APPROACH"] = "swept"
os.environ.pop("H2_STATE_SNAP", None)
os.environ.pop("H2_TEND", None)
os.environ.pop("H2_CONTACT_LOG", None)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from engine import h5a_heldout  # registers the six objects; does not step or write a scene
from engine import precision_pinch as PP
from engine.approach_swept import SUITE, interpret_swept

# Same digests as approach_side.KNOWN. A drift stops the run.
KNOWN = {
    "sphere15": "4ecc82bcca",
    "cube4": "80e906c387",
    "cyl2x8": "a5706ae3d0",
    "block": "713dfc8881",
    "plate_slot": "d46e2f782d",
    "mug": "9ef0c869fb",
}
DTS = (0.001, 0.0005)
STATUSES = ("VALID_APPROACH", "INFEASIBLE", "NO_PATH_FOUND_WITHIN_BUDGET", "UNSUPPORTED_CONTACT_CLASS")
CODE = (
    "src/engine/approach_swept.py",
    "src/engine/approach_geometry.py",
    "src/engine/precision_pinch.py",
    "src/engine/approach_swept_run.py",
)
PREDICTION = {
    "card": "results/overnight/competence/APPROACH_SWEPT.md",
    "question": "Does a bounded full-hand sweep reach the existing open grasp, or is that grasp blocked at the planned orientation?",
    "dynamics": "only VALID_APPROACH, both timesteps, seed 0, reflex off",
    "grid": "existing directions, 4 mm steps, 40 mm cap, budget 64, orientation not searched",
}


def _root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _path():
    out = os.path.join(_root(), "results", "overnight", "competence")
    os.makedirs(out, exist_ok=True)
    return os.path.join(out, "approach_swept.json")


def _hashes():
    return {rel: hashlib.sha256(open(os.path.join(_root(), rel), "rb").read()).hexdigest()[:16]
            for rel in CODE}


def _scene(name):
    o = PP.OBJECTS[name]
    desc = json.dumps(dict(v=1, o=o, name=name, c=PP.CONTACT, t=PP.TABLE_CONTACT, top=PP.TOP,
                           xy=PP.OBJ_XY, dx=0.0, dy=0.0, yaw=0.0), sort_keys=True)
    digest = hashlib.sha256(desc.encode()).hexdigest()[:10]
    if digest != KNOWN[name]:
        raise SystemExit(f"scene hash drifted for {name}: {digest}")
    path = f"{PP.W.SCENE_DIRS['G1H']}/scene_h2pinch_{digest}.xml"
    if not os.path.exists(path):
        raise SystemExit(f"refusing to create a scene: {path}")
    return path


def _default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def _save(doc):
    json.dump(doc, open(_path(), "w"), indent=1, default=_default)


def _row(name, dt, result):
    approach = result.get("approach") or {}
    status = approach.get("status") or result.get("swept_status")
    if status not in STATUSES:
        raise SystemExit(f"unexpected status for {name} at {dt}: {status}")
    rolled = status == "VALID_APPROACH" and result.get("swept_status") is None
    return dict(
        obj=name, dt=dt, seed=0, reflex="off", track="pad",
        status=status, rolled=bool(rolled), ok=bool(result.get("ok")) if rolled else False,
        reasons=result.get("reasons"), lift=result.get("lift"), slip=result.get("slip"),
        slip_hold=result.get("slip_hold"), c_err_mm=result.get("c_err_mm"),
        pad_steps=result.get("pad_steps"), stop_reason=result.get("stop_reason"),
        contact_at_seek=result.get("contact_at_seek"), first_contact=result.get("first_contact"),
        retreat_m=approach.get("retreat_m"), clearance_m=approach.get("clearance_m"),
        direction=approach.get("direction"), kind=approach.get("kind"),
        orientation_searched=approach.get("orientation_searched"),
        contact_height_changed=approach.get("contact_height_changed"),
        hook=approach.get("hook"), evaluated=approach.get("evaluated"),
        approach=approach,
    )


def main():
    if PP.SAGCORR or PP.PRECLEAR or PP.REACHSCAN or PP.TRACK != "pad":
        raise SystemExit("frozen flags are not the reflex-off pad law")
    if os.environ.get("H2_APPROACH") != "swept":
        raise SystemExit("H2_APPROACH must be swept")
    for name in SUITE:
        _scene(name)
    path = _path()
    code = _hashes()
    if os.path.exists(path):
        doc = json.load(open(path))
        if doc.get("interpretation"):
            raise SystemExit(f"refusing to overwrite {path}")
        if doc.get("prediction") != PREDICTION:
            raise SystemExit("prediction on disk does not match the frozen text")
        if doc.get("code") and doc["code"] != code and doc.get("rows"):
            raise SystemExit("code changed after partial rows")
    else:
        doc = dict(prediction=PREDICTION, rows=[])
    doc["prediction"] = PREDICTION
    doc["code"] = code
    doc["rows"] = doc.get("rows") or []
    _save(doc)
    done = {(r["obj"], r["dt"]) for r in doc["rows"]}
    z = np.zeros(PP.NZ)
    for name in SUITE:
        for dt in DTS:
            if (name, dt) in done:
                print("skip", name, dt, flush=True)
                continue
            result = PP.run_one(name, z, dt, seed=0, reflex=False, measure=False)
            row = _row(name, dt, result)
            doc["rows"].append(row)
            _save(doc)
            print(name, dt, row["status"], "rolled", row["rolled"], "ok", row["ok"],
                  "retreat", row["retreat_m"], "clearance", row["clearance_m"], flush=True)
    got = interpret_swept(doc["rows"])
    doc["interpretation"] = dict(
        survived=list(got["survived"]),
        notes=list(got["notes"]),
        recovered=list(got["recovered"]),
        verified_constructions=0,
    )
    _save(doc)
    print("survived", got["survived"], flush=True)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
