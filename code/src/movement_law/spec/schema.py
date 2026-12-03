"""Body-spec schemas v0 (groundwork, unchanged semantics) and v1 (all form factors). Pure Python: validation of structure only;
model-level checks (named bodies/actuators exist in the MJCF) live in movement_law.spec.derive.Body.check()."""
SCHEMA_V0 = "movement-law/body-spec/v0"
SCHEMA_V1 = "movement-law/body-spec/v1"
SCHEMAS = (SCHEMA_V0, SCHEMA_V1)

BASE_TYPES = ("floating", "fixed", "mounted", "wheeled")
SUPPORT_MODES = ("legged", "fixed_base", "mounted", "wheeled", "aerial", "floating")
EFFECTOR_KINDS = ("parallel_jaw", "dex_hand", "tool", "foot", "thruster", "weld", "none")
ACTUATOR_TYPES = ("torque", "position", "velocity", "thrust", "moment", "muscle", "other")
TRANSMISSIONS = ("joint", "tendon", "site", "other")
TG_CLASSES = ("graded", "descriptive")
ROLES = ("support", "manipulation", "finger", "mount", "locomotion", "propulsion", "other")
SOURCE_TAGS = ("CITED", "DERIVED", "DECLARED", "INVENTED")
CONTACT_SHAPES = ("surface", "line", "point")

# support mode -> base types it may sit on
SUPPORT_BASE = {"legged": ("floating",), "fixed_base": ("fixed",), "mounted": ("mounted",), "wheeled": ("wheeled", "floating"),
                "aerial": ("floating",), "floating": ("floating",)}

REQUIRED = ("schema", "name", "model.mjcf", "model.license", "base.type", "base.root_body", "support.mode")


def _get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d


def _v0(raw):
    """v0 rules: delegated to the groundwork validator so v0 files keep exactly their old meaning."""
    try: from bodyspec.schema import validate as v0                   # installed alongside (wheel) or src/ on the path (checkout)
    except ImportError:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # src/
        from bodyspec.schema import validate as v0
    return v0(raw)


def validate(raw):
    """List of error strings for a raw spec dict (empty = valid). v0 files are checked by the v0 rules, v1 by the rules below."""
    if not isinstance(raw, dict): return ["spec must be a mapping"]
    sch = raw.get("schema")
    if sch == SCHEMA_V0: return _v0(raw)
    if sch not in SCHEMAS: return [f"schema must be one of {SCHEMAS}, got {sch!r}"]
    err = []
    for p in REQUIRED:
        if _get(raw, p) in (None, ""): err.append(f"missing {p}")
    bt = _get(raw, "base.type"); sm = _get(raw, "support.mode")
    if bt is not None and bt not in BASE_TYPES: err.append(f"base.type {bt!r} not in {BASE_TYPES}")
    if sm is not None and sm not in SUPPORT_MODES: err.append(f"support.mode {sm!r} not in {SUPPORT_MODES}")
    if sm in SUPPORT_BASE and bt in BASE_TYPES and bt not in SUPPORT_BASE[sm]:
        err.append(f"support.mode {sm} needs base.type in {SUPPORT_BASE[sm]}, got {bt}")
    contacts = _get(raw, "support.contacts") or []
    if not isinstance(contacts, list): err.append("support.contacts must be a list")
    else:
        for i, c in enumerate(contacts):
            if not isinstance(c, dict) or not (c.get("body") or c.get("geom") or c.get("site")):
                err.append(f"support.contacts[{i}] needs body, geom or site"); continue
            if c.get("shape", "surface") not in CONTACT_SHAPES: err.append(f"support.contacts[{i}].shape not in {CONTACT_SHAPES}")
    if sm == "legged" and not contacts and not _get(raw, "support.foot_bodies") and not _get(raw, "support.foot_geoms"):
        err.append("support.mode legged needs support.contacts (or v0 foot_bodies/foot_geoms)")
    if sm == "wheeled" and not (_get(raw, "support.wheels") or contacts):
        err.append("support.mode wheeled needs support.wheels (wheel joints) or support.contacts")
    if bt == "mounted":
        mt = _get(raw, "base.mount")
        if not isinstance(mt, dict) or not mt.get("joints") or not mt.get("rating"):
            err.append("base.mount needs joints and rating (a DECLARED positioning base)")
    ees = _get(raw, "end_effectors") or {}
    if not isinstance(ees, dict): err.append("end_effectors must be a mapping name -> effector")
    else:
        for n, e in ees.items():
            if not isinstance(e, dict): err.append(f"end_effectors.{n} must be a mapping"); continue
            if e.get("kind") not in EFFECTOR_KINDS: err.append(f"end_effectors.{n}.kind {e.get('kind')!r} not in {EFFECTOR_KINDS}")
            if not (e.get("body") or e.get("site")): err.append(f"end_effectors.{n} needs body or site")
            for k in ("closing_actuators", "pads"):
                if k in e and not isinstance(e[k], (list, dict)): err.append(f"end_effectors.{n}.{k} must be a list")
    acts = _get(raw, "actuators") or []
    if not isinstance(acts, list): err.append("actuators must be a list of rows")
    else:
        for i, a in enumerate(acts):
            if not isinstance(a, dict) or "name" not in a: err.append(f"actuators[{i}] missing name"); continue
            if a.get("type") is not None and a["type"] not in ACTUATOR_TYPES: err.append(f"actuators[{i}].type {a['type']!r} not in {ACTUATOR_TYPES}")
            if a.get("tg_class", "graded") not in TG_CLASSES: err.append(f"actuators[{i}].tg_class not in {TG_CLASSES}")
            if a.get("role", "other") not in ROLES: err.append(f"actuators[{i}].role not in {ROLES}")
            for key in ("rated_torque", "rated_speed"):
                rt = a.get(key)
                if rt is None: continue
                if not (isinstance(rt, dict) and "value" in rt and "src" in rt):
                    err.append(f"actuators[{i}].{key} needs value and src (provenance rule)")
                elif rt.get("tag") is not None and rt["tag"] not in SOURCE_TAGS:
                    err.append(f"actuators[{i}].{key}.tag not in {SOURCE_TAGS}")
                elif rt.get("tag") == "INVENTED" and not raw.get("draft"):
                    err.append(f"actuators[{i}].{key} is INVENTED: allowed only in a draft spec (cite, declare or remove it)")
    # v1.1 optional fields (all additive; a v1 file without them means exactly what it meant before)
    pj = _get(raw, "base.planar_joints")
    if pj is not None and not (isinstance(pj, list) and 2 <= len(pj) <= 3): err.append("base.planar_joints must list 2-3 joints (x, y[, yaw])")
    rs = _get(raw, "base.roots")
    if rs is not None and not isinstance(rs, list): err.append("base.roots must be a list of body names")
    pc = _get(raw, "support.passive_contacts")
    if pc is not None and not (pc == "root_low" or isinstance(pc, list)): err.append("support.passive_contacts must be 'root_low' or a list of geom/body names")
    kf = raw.get("keyframes")
    if isinstance(kf, list):
        for k in kf:
            if isinstance(k, str) and k.startswith("#") and not k[1:].isdigit(): err.append(f"keyframe {k!r}: '#i' needs an integer index")
    sim = _get(raw, "sim") or {}
    if sim:
        a, b = sim.get("dt_opt", 1e-3), sim.get("dt_check", 5e-4)
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and b < a): err.append("sim.dt_check must be smaller than sim.dt_opt")
    tuned = raw.get("tuned") or {}
    if not isinstance(tuned, dict): err.append("tuned must be a mapping (empty for a 'from spec' run)")
    return err
