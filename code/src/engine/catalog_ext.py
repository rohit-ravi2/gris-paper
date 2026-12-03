"""Catalog extension (v1.0.1 dev, grasp breadth): more pinchable kinds for the table worlds. Each kind is registered in the pinch plant
(precision_pinch.OBJECTS: geometry the grasp planner derives a plan from) and in the IR catalog (task_ir.CATALOG, half extents for the
predicates). A kind enters a generator only after certification (results/v101/grasp/certify.py: plan derived, pick + lift + hold pass at
dt 1 ms and 0.5 ms at the nominal spot and at the pick-band offsets). CERTIFIED lists the kinds that passed; nothing else is drawn."""
import json, os

NEW = {
    # name: (plant geometry, catalog entry). Boxes: half sizes; h = height on the table; width = the pinch opening across world x
    "cube35":  (dict(kind="box", size=(0.0175, 0.0175, 0.0175), mass=0.090, h=0.035, width=0.035), dict(size=0.035, half=(0.0175, 0.0175, 0.0175), mass=0.090, grasp="pinch")),
    "cube15":  (dict(kind="box", size=(0.0075, 0.0075, 0.0075), mass=0.010, h=0.015, width=0.015), dict(size=0.015, half=(0.0075, 0.0075, 0.0075), mass=0.010, grasp="pinch")),
    "block32": (dict(kind="box", size=(0.010, 0.015, 0.010), mass=0.030, h=0.020, width=0.020), dict(size=0.020, half=(0.010, 0.015, 0.010), mass=0.030, grasp="pinch")),
    "block42": (dict(kind="box", size=(0.010, 0.020, 0.0125), mass=0.045, h=0.025, width=0.020), dict(size=0.025, half=(0.010, 0.020, 0.0125), mass=0.045, grasp="pinch")),
    "cyl25":   (dict(kind="cylinder", size=(0.0125, 0.015, 0), mass=0.035, h=0.030, width=0.025), dict(size=0.030, half=(0.0125, 0.0125, 0.015), mass=0.035, grasp="pinch")),
    "puck":    (dict(kind="cylinder", size=(0.020, 0.0075, 0), mass=0.040, h=0.015, width=0.040), dict(size=0.015, half=(0.020, 0.020, 0.0075), mass=0.040, grasp="pinch")),
}
CERT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results/v101/grasp/CERTIFIED.json")


def register():
    from engine import precision_pinch as PP, task_ir as TI
    for k, (geo, cat) in NEW.items():
        PP.OBJECTS.setdefault(k, geo); TI.CATALOG.setdefault(k, cat)
    for k in CERTIFIED: TI.PINCH_CLASS.setdefault(k, k)


# LEFT CATALOG (2026-11-23, Rohit: the frozen catalog is never changed in place): the left hand's certificates are a VERSIONED catalog,
# results/v101/grasp/catalog_left_v2/ (LEFT_PREREG's certificates, unchanged; VERSION.json), read only with WIDE_LEFT_CERT=1. Off: the
# left side is empty, as in every frozen result (generator hash v1 425a47c84031385b); on: generator hash v2_left (v1.WIDE_HASHES).
LEFT_CATALOG = os.path.join(os.path.dirname(CERT_FILE), "catalog_left_v2")
LEFT_ON = os.environ.get("WIDE_LEFT_CERT") == "1"


def _load(side="right"):
    if side == "left" and not LEFT_ON: return {}
    f = CERT_FILE if side == "right" else os.path.join(LEFT_CATALOG, f"CERTIFIED_{side}.json")
    try: return json.load(open(f))
    except (OSError, ValueError): return {}


def certified(side="right"):
    return [k for k, v in _load(side).items() if v.get("certified")]


CERTIFIED = certified()
# per-kind pick band (y offset from the nominal pick spot, m) from the certificate; kinds without one use the v1 window (-0.05..-0.02 RE-STAND rule)
BAND = {k: v["band"] for k, v in _load().items() if v.get("certified") and v.get("band")}
# LEFT hand (PINCH_SIDE=left, 2026-11-20): certificates from CERTIFIED_left.json; bands are in the RIGHT-hand convention (mirror y to use)
CERTIFIED_LEFT = certified("left")
BAND_LEFT = {k: v["band"] for k, v in _load("left").items() if v.get("certified") and v.get("band")}


def use_left(on):
    """Switch the left catalog in this process (engine.task_wide.left_catalog; the A/B's arm switch): what a process started with or
    without WIDE_LEFT_CERT=1 has. The environment is not touched."""
    global LEFT_ON, CERTIFIED_LEFT, BAND_LEFT
    LEFT_ON = bool(on); CERTIFIED_LEFT = certified("left"); BAND_LEFT = {k: v["band"] for k, v in _load("left").items() if v.get("certified") and v.get("band")}


def _yaw_ok(side="right"):
    """Kinds whose orientation sweep (results/v101/grasp/certify_yaw.jsonl) passed every run at both dt: the generator may rotate them."""
    f = os.path.join(os.path.dirname(CERT_FILE), "certify_yaw.jsonl" if side == "right" else f"certify_yaw_{side}.jsonl"); by = {}
    try:
        for l in open(f):
            r = json.loads(l)
            if any(str(x).startswith("KeyError(") for x in (r.get("reasons") or [])): continue     # harness error (kind not registered), not a test
            by.setdefault(r["kind"], []).append(r)
    except OSError: return []
    return sorted(k for k, v in by.items() if v and all(r["ok"] for r in v) and {r["dt"] for r in v} >= {0.001, 0.0005})


YAW_OK = _yaw_ok()
YAW_OK_LEFT = _yaw_ok("left")
YAW_MAX_DEG = 45.0


# ALIGNED PICKS AT YAW (2026-11-21, dev): object_path PICK_YAW_ALIGN=1 turns the grasp by the object's folded yaw. A kind may be picked
# that way only inside the band its aligned-pick certificate gives (results/v101/grasp/certify.py CERT_YAW_ALIGN -> CERTIFIED_yaw_align
# [_left].json, written by code). No file, or a kind without a certified band: never aligned.
YAW_ALIGN_FILE = CERT_FILE.replace("CERTIFIED.json", "CERTIFIED_yaw_align.json")


def yaw_align_band(kind, side="right", path=None):
    """The certified |yaw| band (deg) for aligned picks of `kind` by the side's hand, or None."""
    f = path or (YAW_ALIGN_FILE if side == "right" else YAW_ALIGN_FILE.replace(".json", f"_{side}.json"))
    try: c = json.load(open(f)).get(kind) or {}
    except (OSError, ValueError): return None
    return c.get("band_deg") if c.get("certified") else None


def yaw_align_certified(kind, yaw_deg, side="right", path=None):
    """May an aligned pick of `kind` at yaw `yaw_deg` (deg, table frame) be made? Inside the certified band only."""
    b = yaw_align_band(kind, side, path)
    return b is not None and abs(float(yaw_deg)) <= b + 1e-9
