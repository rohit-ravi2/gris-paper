"""Schema v0 for spec/bodies/<name>.yaml: required fields, enums, and validation (pure Python, no mujoco)."""
SCHEMA_ID = "movement-law/body-spec/v0"
BASE_TYPES = ("floating", "fixed", "mounted")
SUPPORT_MODES = ("legged", "fixed_base", "mounted", "wheeled", "floating")
EFFECTOR_KINDS = ("weld", "dex_hand", "parallel_jaw", "foot", "tool", "none")
TG_CLASSES = ("graded", "descriptive")
ROLES = ("support", "manipulation", "finger", "mount", "other")
TRANSMISSIONS = ("joint", "tendon")

# field -> required?  (dotted paths)
REQUIRED = ("schema", "name", "model.mjcf", "model.license", "base.type", "base.root_body", "support.mode")


def _get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d


def validate(raw):
    """Return a list of error strings (empty = valid). Checks structure only; model-level checks (names exist in the MJCF)
    are bodyspec.actuators.check_against_model."""
    err = []
    for p in REQUIRED:
        if _get(raw, p) in (None, ""): err.append(f"missing {p}")
    if raw.get("schema") not in (None, SCHEMA_ID): err.append(f"schema must be {SCHEMA_ID}, got {raw.get('schema')}")
    bt = _get(raw, "base.type"); sm = _get(raw, "support.mode")
    if bt is not None and bt not in BASE_TYPES: err.append(f"base.type {bt} not in {BASE_TYPES}")
    if sm is not None and sm not in SUPPORT_MODES: err.append(f"support.mode {sm} not in {SUPPORT_MODES}")
    if sm == "legged":
        if bt != "floating": err.append("support.mode legged needs base.type floating")
        if not _get(raw, "support.foot_bodies") and not _get(raw, "support.foot_geoms"):
            err.append("support.mode legged needs support.foot_bodies or support.foot_geoms")
    if sm in ("fixed_base",) and bt != "fixed": err.append("support.mode fixed_base needs base.type fixed")
    if sm == "mounted":
        if bt != "mounted": err.append("support.mode mounted needs base.type mounted")
        mt = _get(raw, "base.mount")
        if not isinstance(mt, dict) or not mt.get("joints") or not mt.get("rating"):
            err.append("base.mount needs joints and rating (declared positioning base)")
    for n, e in (_get(raw, "end_effectors") or {}).items():
        if e.get("kind") not in EFFECTOR_KINDS: err.append(f"end_effectors.{n}.kind {e.get('kind')} not in {EFFECTOR_KINDS}")
        if not e.get("body"): err.append(f"end_effectors.{n}.body missing")
    for i, a in enumerate(_get(raw, "actuators") or []):
        if "name" not in a: err.append(f"actuators[{i}] missing name")
        if a.get("tg_class", "graded") not in TG_CLASSES: err.append(f"actuators[{i}].tg_class invalid")
        if a.get("role", "other") not in ROLES: err.append(f"actuators[{i}].role invalid")
        rt = a.get("rated_torque")
        if rt is not None and not (isinstance(rt, dict) and "value" in rt and "src" in rt):
            err.append(f"actuators[{i}].rated_torque needs value and src (provenance rule)")
    tuned = _get(raw, "tuned") or {}
    if not isinstance(tuned, dict): err.append("tuned must be a mapping")
    return err
