"""Load and resolve spec/bodies/<name>.yaml. Pure Python + PyYAML; files are read lazily and cached."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, MODELS_S as _MODELS  # noqa: E402
import os, glob
from .schema import validate

SPEC_DIR = os.path.join(_REPO, "spec", "bodies")
# Placeholders are replaced by exactly the strings the engine already builds (branch_i.MEN = f"{_MODELS}/mujoco_menagerie"),
# so registry entries derived from a spec are byte-identical to the old literals.
_PLACE = {"<menagerie>": f"{_MODELS}/mujoco_menagerie", "<menagerie_hands>": f"{_MODELS}/menagerie_hands",
          "<models>": _MODELS, "<repo>": _REPO}
_CACHE = {}


def resolve(s):
    if not isinstance(s, str): return s
    for k, v in _PLACE.items(): s = s.replace(k, v)
    return s


def _tup(v):
    return tuple(_tup(x) for x in v) if isinstance(v, list) else v


class BodySpec:
    """One body. Attributes mirror the schema; see docs in spec/bodies/README.md."""
    def __init__(self, raw, path=None):
        errs = validate(raw)
        if errs: raise ValueError(f"invalid body spec {path or raw.get('name')}: " + "; ".join(errs))
        self.raw = raw; self.path = path; self.name = raw["name"]
        m = raw["model"]; b = raw["base"]; s = raw["support"]
        self.mjcf = resolve(m["mjcf"]); self.license = m["license"]; self.floor_geom = m.get("floor_geom", "floor")
        self.scene_base = resolve(m.get("scene_base")) if m.get("scene_base") else None
        self.scene_dir = resolve(m.get("scene_dir")) if m.get("scene_dir") else (os.path.dirname(self.mjcf) if self.mjcf else None)
        self.ratings = resolve(raw.get("ratings")) if raw.get("ratings") else None
        self.base_type = b["type"]; self.root_body = b["root_body"]; self.attitude_body = b.get("attitude_body", b["root_body"])
        self.mount = b.get("mount")
        self.support_mode = s["mode"]
        self.foot_bodies = tuple(s.get("foot_bodies") or ())
        self.foot_geoms = tuple(s.get("foot_geoms") or ())
        self.foot_sites = dict(s.get("foot_sites") or {})
        self.foot_shape = s.get("foot_shape", "surface")
        self.stability = dict(s.get("stability") or {})
        self.keyframes = tuple(raw.get("keyframes") or ())
        self.end_effectors = dict(raw.get("end_effectors") or {})
        self.roles = {k: tuple(v) for k, v in (raw.get("roles") or {}).items()}
        self.crouch_dir = dict(raw.get("crouch_dir") or {})
        self.tuned = {k: resolve(v) for k, v in (raw.get("tuned") or {}).items()}
        self.actuators = list(raw.get("actuators") or [])
        self.task_config = raw.get("task_config")
        self.effect_targets = dict(raw.get("effect_targets") or {})
        self.registry_extra = dict(raw.get("registry_extra") or {})
        self.legacy = bool(raw.get("legacy", False))

    # ---- support-mode predicates (bodyspec.support uses these)
    @property
    def floating(self): return self.base_type == "floating"
    @property
    def legged(self): return self.support_mode == "legged"

    def actuator_overrides(self):
        """name -> declared row (rated_torque, rated_speed, role, tg_class, transmission)."""
        return {a["name"]: a for a in self.actuators}

    def effector(self, name=None):
        if name is None:
            if len(self.end_effectors) != 1: raise KeyError(f"{self.name}: name an end effector of {list(self.end_effectors)}")
            name = next(iter(self.end_effectors))
        return self.end_effectors[name]

    def registry_entry(self):
        """The dict branch_i.ROBOTS has always held for this body (same keys, same order, tuples where it used tuples)."""
        e = dict(mjcf=self.mjcf, spec=self.ratings, foot_bodies=self.foot_bodies, keyframes=self.keyframes)
        for k, v in self.registry_extra.items(): e[k] = _tup(v)
        return e

    def __repr__(self): return f"BodySpec({self.name}, base={self.base_type}, support={self.support_mode})"


def load_file(path):
    import yaml
    with open(path) as f: raw = yaml.safe_load(f)
    return BodySpec(raw, path)


def _index():
    if "_index" not in _CACHE:
        idx = {}
        for p in sorted(glob.glob(os.path.join(SPEC_DIR, "*.yaml"))):
            import yaml
            with open(p) as f: nm = (yaml.safe_load(f) or {}).get("name")
            if nm: idx[nm] = p
        _CACHE["_index"] = idx
    return _CACHE["_index"]


def names(): return list(_index())


def get(name, default=None):
    """BodySpec for a registered body name ("G1", "G1H", ...). default is returned for unknown names if given."""
    if name in _CACHE: return _CACHE[name]
    p = _index().get(name)
    if p is None:
        # not a v0 spec: a v1 spec/bodies/<name>/body.yaml projected to v0 by bodyspec.adapters.spec (2026-11-23, framework-dev);
        # the v0 index above is consulted first, so every legacy body resolves exactly as before
        try:
            from .adapters import spec as _V1
            ext = _V1.get(name); core = ext.core; core._ext = ext; _CACHE[name] = core; return core
        except (KeyError, ImportError, ValueError):
            pass
        if default is not None: return default
        raise KeyError(f"no body spec named {name!r} in {SPEC_DIR} (have {names()})")
    _CACHE[name] = load_file(p); return _CACHE[name]


LEGACY_ORDER = ("G1", "G1H", "H1", "Apollo", "T1")


def robots_registry(order=LEGACY_ORDER):
    """{name: registry_entry} for the given bodies, in order (branch_i.ROBOTS)."""
    return {n: get(n).registry_entry() for n in order}


def clear_cache(): _CACHE.clear()


def register(spec):
    """Register a BodySpec (or a raw dict) under its name for this process (tests, notebooks, bodies outside spec/bodies)."""
    if isinstance(spec, dict): spec = BodySpec(spec)
    _index(); _CACHE[spec.name] = spec; return spec


def unregister(name): _CACHE.pop(name, None)
