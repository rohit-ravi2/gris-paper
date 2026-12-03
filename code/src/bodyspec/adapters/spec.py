"""Body-spec v0 + extension draft (movement-law/body-spec-ext/v1-draft) for the new bodies in spec/bodies/<id>/body.yaml.

Why a separate loader: the core loader (bodyspec.loader, owned by the lead) indexes only spec/bodies/*.yaml and validates
schema v0, whose enums cannot express planar bases, wheels or thrust. New bodies live one directory down
(spec/bodies/<id>/body.yaml) so the core index and its legacy-identity tests are untouched. Each ExtBody carries
  .raw    the file as written (v0 fields + extension fields)
  .core   a bodyspec.loader.BodySpec built from the v0 PROJECTION (planar -> fixed/fixed_base, aerial floating ->
          floating/floating), so core consumers (check_against_model, actuator_table, support predicates) work unchanged
  .ext    the extension fields (category, true base/support mode, wheels, thrust, rated_speed, smoke prediction)
Placeholders: <vendored> = models/menagerie (unedited upstream checkout, commit in models/MENAGERIE_PIN),
<vendored_pinned> = models/menagerie_pinned (older upstream commits for folders that need MuJoCo > 3.2.7 at HEAD),
plus the core ones (<menagerie>, <menagerie_hands>, <models>, <repo>).
"""
import os, glob, copy

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SPEC_ROOT = os.path.join(REPO, "spec", "bodies")
VENDORED = os.path.join(REPO, "models", "menagerie")
PINNED = os.path.join(REPO, "models", "menagerie_pinned")

EXT_ID = "movement-law/body-spec-ext/v1-draft"
V0, V1 = "movement-law/body-spec/v0", "movement-law/body-spec/v1"   # files are v1 since migrate_v1 (2026-11-23); v0+ext still read
CATEGORIES = ("humanoid", "quadruped", "biped", "arm", "dual_arm", "mobile_manipulator", "hand", "gripper", "wheeled", "aerial")
EXT_BASE_TYPES = ("floating", "fixed", "mounted", "planar")
EXT_SUPPORT_MODES = ("legged", "fixed_base", "mounted", "wheeled", "floating", "planar")
EFFECTOR_KINDS = ("weld", "dex_hand", "parallel_jaw", "foot", "tool", "none", "suction", "body")
SMOKE_EXPECT = ("hold", "stand", "hover", "roll_still", "numerics_only")
TAGS = ("CITED", "DERIVED", "INVENTED", "DECLARED")
_CACHE = {}


def resolve(s, spec_file=None):
    if not isinstance(s, str): return s
    s = s.replace("<vendored_pinned>", PINNED).replace("<vendored>", VENDORED)
    if spec_file and not s.startswith("<") and not os.path.isabs(s):          # v1: relative to the spec file
        return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(spec_file)), s))
    from .. import loader as L
    return L.resolve(s)


def _get(d, p):
    for k in p.split("."):
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d


def validate_ext(raw):
    """Structure checks for v0 + extension (model-level name checks: adapters.smoke / check_against_model)."""
    e = []
    for p in ("schema", "ext", "name", "category", "model.mjcf", "model.license", "model.menagerie_folder", "base.type",
              "base.root_body", "support.mode", "smoke.expect"):
        if _get(raw, p) in (None, ""): e.append(f"missing {p}")
    if raw.get("ext") not in (None, EXT_ID): e.append(f"ext must be {EXT_ID}")
    if raw.get("schema") not in (V0, V1): e.append(f"schema must be {V0} or {V1}")
    try:                                                                   # the framework's own v1 rules, when importable
        if raw.get("schema") == V1:
            from movement_law.spec.schema import validate as _v1
            e += [f"v1: {x}" for x in _v1(raw)]
    except ImportError: pass
    raw = _ext_view(raw)
    if raw.get("category") not in CATEGORIES: e.append(f"category {raw.get('category')} not in {CATEGORIES}")
    bt, sm = _get(raw, "base.type"), _get(raw, "support.mode")
    if bt not in EXT_BASE_TYPES: e.append(f"base.type {bt} not in {EXT_BASE_TYPES}")
    if sm not in EXT_SUPPORT_MODES: e.append(f"support.mode {sm} not in {EXT_SUPPORT_MODES}")
    if sm == "legged" and not (_get(raw, "support.foot_geoms") or _get(raw, "support.foot_bodies")): e.append("legged needs feet")
    if sm == "wheeled" and not _get(raw, "support.wheels"): e.append("wheeled needs support.wheels (driven wheel joints)")
    if sm == "planar" and not _get(raw, "base.planar_joints"): e.append("planar needs base.planar_joints")
    if raw.get("category") == "aerial" and sm != "floating": e.append("aerial bodies use support.mode floating")
    if sm in ("legged", "wheeled", "floating") and bt != "floating": e.append(f"support.mode {sm} needs base.type floating")
    if sm == "fixed_base" and bt != "fixed": e.append("fixed_base needs base.type fixed")
    if sm == "planar" and bt != "planar": e.append("planar support needs base.type planar")
    if sm == "mounted" and bt != "mounted": e.append("mounted support needs base.type mounted")
    for n, ef in (raw.get("end_effectors") or {}).items():
        if ef.get("kind") not in EFFECTOR_KINDS: e.append(f"end_effectors.{n}.kind {ef.get('kind')}")
        if not ef.get("body"): e.append(f"end_effectors.{n}.body missing")
    for k, v in (raw.get("rated_torque") or {}).items():   # ext: ratings for actuators the MJCF leaves unlimited (applied by adapters.hands)
        if not (isinstance(v, dict) and "value" in v and "src" in v and v.get("tag") in TAGS):
            e.append(f"rated_torque.{k} needs value, src, tag (provenance rule)")
    for k, v in (raw.get("rated_speed") or {}).items():
        if not (isinstance(v, dict) and "value" in v and "src" in v and v.get("tag") in TAGS):
            e.append(f"rated_speed.{k} needs value, src, tag (provenance rule)")
    if _get(raw, "smoke.expect") not in SMOKE_EXPECT: e.append(f"smoke.expect not in {SMOKE_EXPECT}")
    if raw.get("tuned"): e.append("tuned must be empty for a from-spec body (G5)")
    pc = _get(raw, "support.passive_contacts")
    if pc not in (None, "root_low") and not isinstance(pc, list): e.append("support.passive_contacts must be root_low or a geom list")
    for k in raw.get("keyframes") or []:
        if isinstance(k, str) and k.startswith("#") and not k[1:].isdigit(): e.append(f"keyframe index {k} must be #<int>")
    return e


def _ext_view(raw):
    """v1 file -> the ext-internal view (aerial -> floating support, ext_base planar, ext_keyframe, suffix maps from actuator rows)."""
    if raw.get("schema") != V1: return raw
    r = copy.deepcopy(raw)
    if r["support"].get("mode") == "aerial": r["support"]["mode"] = "floating"
    if (r.get("ext_base") or {}).get("type") == "planar":
        r["base"]["type"] = "planar"; r["base"]["planar_joints"] = r["ext_base"]["planar_joints"]; r["support"]["mode"] = "planar"
    if r.get("ext_keyframe"): r["keyframes"] = [r["ext_keyframe"]]
    for row in r.get("actuators") or []:
        for k in ("rated_speed", "rated_torque"):
            if k in row: r.setdefault(k, {})[row["name"]] = row[k]
    r.pop("actuators", None)
    return r


def project_v0(raw):
    """The v0-valid projection handed to the core BodySpec."""
    raw = _ext_view(raw)
    r = copy.deepcopy({k: v for k, v in raw.items() if k in ("schema", "name", "model", "base", "support", "keyframes",
                                                          "end_effectors", "roles", "actuators", "effect_targets", "tuned")})
    r["schema"] = V0
    r["model"] = {k: resolve(v, raw.get("_spec_file")) for k, v in r["model"].items() if k in ("mjcf", "license", "floor_geom", "scene_base", "scene_dir")}
    b, s = r["base"], r["support"]
    if b["type"] == "planar": b["type"] = "fixed"
    if s["mode"] == "planar": s["mode"] = "fixed_base"
    b.pop("planar_joints", None)
    for k in ("wheels", "casters", "thrust", "passive_contacts"): s.pop(k, None)
    r["keyframes"] = [k for k in (r.get("keyframes") or []) if not str(k).startswith("#")]
    if b.get("mount"): b["mount"] = dict(joints=list(b["mount"]["joints"]), rating={k: b["mount"]["rating"].get(k) for k in ("slide", "hinge")})
    if b["type"] == "mounted" and not b.get("mount"):
        b["mount"] = dict(joints=["(adapter)"], rating={"slide": None, "hinge": None})
    r["end_effectors"] = {n: {k: v for k, v in e.items()} for n, e in (r.get("end_effectors") or {}).items()}
    for e in r["end_effectors"].values():
        if e.get("kind") not in ("weld", "dex_hand", "parallel_jaw", "foot", "tool", "none"): e["kind"] = "tool"
    r["tuned"] = {}
    return r


class ExtBody:
    def __init__(self, raw, path=None):
        err = validate_ext(raw)
        if err: raise ValueError(f"invalid body spec {path or raw.get('name')}: " + "; ".join(err))
        from ..loader import BodySpec
        self.file_raw = raw; raw = _ext_view(raw); raw["_spec_file"] = path
        self.raw = raw; self.path = path; self.id = raw["name"]; self.name = raw["name"]; self.schema = self.file_raw.get("schema")
        self.category = raw["category"]; self.mjcf = resolve(raw["model"]["mjcf"], path)
        self.base_type = raw["base"]["type"]; self.support_mode = raw["support"]["mode"]
        self.root_body = raw["base"]["root_body"]; self.attitude_body = raw["base"].get("attitude_body", self.root_body)
        self.end_effectors = dict(raw.get("end_effectors") or {})
        self.keyframe = (raw.get("keyframes") or [None])[0]
        self.rated_speed = dict(raw.get("rated_speed") or {})
        self.rated_torque = dict(raw.get("rated_torque") or {})
        self.smoke = dict(raw.get("smoke") or {})
        self.core = BodySpec(project_v0(raw), path)
        self.ext = {k: raw.get(k) for k in ("category", "rated_speed", "rated_torque", "smoke", "notes", "capability_hints")}
        self.ext.update(base_type=self.base_type, support_mode=self.support_mode,
                        wheels=_get(raw, "support.wheels"), planar_joints=_get(raw, "base.planar_joints"),
                        thrust=_get(raw, "support.thrust"))

    @property
    def foot_geoms(self): return tuple(_get(self.raw, "support.foot_geoms") or ())
    @property
    def foot_bodies(self): return tuple(_get(self.raw, "support.foot_bodies") or ())

    def speed_for(self, joint):
        """CITED/DECLARED rated speed for a joint (longest matching name suffix), else None (OVERSPEED gate disclosed off)."""
        best = None
        for k, v in self.rated_speed.items():
            if joint == k or joint.endswith(k):
                if best is None or len(k) > len(best[0]): best = (k, v)
        return None if best is None else best[1]

    def torque_for(self, name):
        """rated_torque entry for an actuator/joint name (longest suffix; '*' = any), else None. Only used where the MJCF declares none."""
        best = None
        for k, v in self.rated_torque.items():
            if k == "*" or name == k or name.endswith(k):
                L = -1 if k == "*" else len(k)
                if best is None or L > best[0]: best = (L, v)
        return None if best is None else best[1]

    def __repr__(self): return f"ExtBody({self.id}, {self.category}, base={self.base_type}, support={self.support_mode})"


def load_file(path):
    import yaml
    with open(path) as f: return ExtBody(yaml.safe_load(f), path)


def index():
    if "_idx" not in _CACHE:
        idx = {}
        for p in sorted(glob.glob(os.path.join(SPEC_ROOT, "*", "body.yaml"))):
            import yaml
            with open(p) as f: n = (yaml.safe_load(f) or {}).get("name")
            if n: idx[n] = p
        _CACHE["_idx"] = idx
    return _CACHE["_idx"]


def ids(category=None):
    out = list(index())
    if category: out = [i for i in out if get(i).category == category]
    return out


def get(body_id):
    if body_id in _CACHE: return _CACHE[body_id]
    p = index().get(body_id)
    if p is None: raise KeyError(f"no extended body spec {body_id!r} under {SPEC_ROOT}/*/body.yaml (have {ids()})")
    _CACHE[body_id] = load_file(p); return _CACHE[body_id]


def clear_cache(): _CACHE.clear()
