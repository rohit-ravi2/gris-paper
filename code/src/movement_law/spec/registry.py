"""Where body specs are found, and how a spec file is read (pure Python + PyYAML, lazy).

Search order (first match by name wins; names are case-insensitive):
  1. bodies registered in this process (register_spec)
  2. every directory on $MOVEMENT_LAW_SPEC_PATH (os.pathsep-separated)
  3. <repo>/spec/bodies            (v0 specs from the groundwork; new bodies as spec/bodies/<name>/body.yaml or <name>.yaml)
  4. the package's own bodies      (movement_law/bodies/<name>/body.yaml: dependency-free toy bodies for demos and tests)
A directory may hold <x>.yaml files and/or <x>/body.yaml | <x>/<x>.yaml sub-folders. Paths inside a spec (model.mjcf) may be
absolute, relative to the spec file, or use the placeholders <menagerie>, <menagerie_hands>, <models>, <repo>, <repo_models>,
<spec_dir>."""
import os, glob
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PKG_BODIES = _HERE.parent / "bodies"
_REGISTERED = {}
_INDEX = {}


def _paths():
    from movement_law.paths import REPO, MODELS
    return REPO, MODELS


def search_dirs():
    REPO, _ = _paths()
    env = [p for p in os.environ.get("MOVEMENT_LAW_SPEC_PATH", "").split(os.pathsep) if p]
    return [Path(p) for p in env] + [REPO / "spec" / "bodies", PKG_BODIES]


def _candidates(d):
    d = Path(d)
    if not d.is_dir(): return []
    out = sorted(Path(p) for p in glob.glob(str(d / "*.yaml")))
    for sub in sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        for nm in ("body.yaml", f"{sub.name}.yaml"):
            if (sub / nm).exists(): out.append(sub / nm); break
    return out


def _read(p):
    import yaml
    with open(p) as f: return yaml.safe_load(f) or {}


def _index():
    key = tuple(str(p) for p in search_dirs())
    if _INDEX.get("_key") != key:
        idx = {}
        for d in search_dirs():
            for p in _candidates(d):
                try: nm = _read(p).get("name")
                except Exception: continue
                if nm and nm.lower() not in idx: idx[nm.lower()] = p
        _INDEX.clear(); _INDEX.update(idx); _INDEX["_key"] = key
    return {k: v for k, v in _INDEX.items() if k != "_key"}


def list_specs():
    """[(name, path or '<registered>')] for every body spec on the search path."""
    out = [(n, "<registered>") for n in _REGISTERED]
    for n, p in _index().items():
        if n not in {k.lower() for k in _REGISTERED}: out.append((_read(p).get("name", n), str(p)))
    return out


def spec_path(name):
    if name.lower() in {k.lower() for k in _REGISTERED}: return None
    p = _index().get(name.lower())
    if p is None: raise KeyError(f"no body spec named {name!r} (have {[n for n, _ in list_specs()]})")
    return p


def resolve_path(s, spec_file=None):
    """Expand placeholders and make a spec-relative path absolute."""
    if not isinstance(s, str): return s
    REPO, MODELS = _paths()
    sd = str(Path(spec_file).resolve().parent) if spec_file else os.getcwd()
    rep = {"<menagerie>": os.environ.get("MOVEMENT_LAW_MENAGERIE", f"{MODELS}/mujoco_menagerie"),
           "<menagerie_hands>": f"{MODELS}/menagerie_hands", "<models>": str(MODELS), "<repo_models>": str(REPO / "models"),
           "<repo>": str(REPO), "<spec_dir>": sd}
    for k, v in rep.items(): s = s.replace(k, v)
    if not os.path.isabs(s): s = os.path.normpath(os.path.join(sd, s))
    return s


def load_spec(path):
    """(raw dict, path) for a spec file; raises ValueError listing every schema error."""
    from .schema import validate
    raw = _read(path)
    errs = validate(raw)
    if errs: raise ValueError(f"invalid body spec {path}: " + "; ".join(errs))
    return raw, Path(path)


def get_spec(name):
    """(raw dict, path or None) for a body name."""
    for k, v in _REGISTERED.items():
        if k.lower() == name.lower(): return v
    return load_spec(spec_path(name))


def register_spec(raw, path=None):
    """Register a raw spec dict for this process (tests, notebooks, bodies outside the search path)."""
    from .schema import validate
    errs = validate(raw)
    if errs: raise ValueError("invalid body spec: " + "; ".join(errs))
    _REGISTERED[raw["name"]] = (raw, Path(path) if path else None)
    return raw["name"]


def unregister_spec(name): _REGISTERED.pop(name, None)
