"""Where generated scene XMLs go.

Legacy (unchanged): next to the robot's assets in the Menagerie folder. New: a cache directory outside the model folders,
used (1) whenever MOVEMENT_LAW_SCENE_CACHE is set, and (2) always for bodies that are not legacy humanoids. A scene written
to the cache gets ABSOLUTE meshdir/texturedir so it compiles from anywhere; tests/test_bodyspec.py checks that the compiled
model is identical to the legacy file's."""
import os
_ENV = "MOVEMENT_LAW_SCENE_CACHE"


def default_cache_dir():
    from movement_law.paths import REPO
    return str(REPO.parent / "scene_cache")


def cache_dir():
    v = os.environ.get(_ENV)
    return v if v else None


def scene_dir_for(legacy_dir, body=None):
    """Directory for a generated scene. Legacy bodies without the env var -> legacy_dir (the old behaviour)."""
    c = cache_dir()
    if c is None and (body is None or body.legacy): return legacy_dir
    d = os.path.join(c or default_cache_dir(), os.path.basename(os.path.normpath(legacy_dir)))
    os.makedirs(d, exist_ok=True); return d


def absolutize(spec, base_xml):
    """Make an MjSpec's asset dirs absolute (relative to the base model file's folder) before writing it elsewhere."""
    root = os.path.dirname(os.path.abspath(base_xml))
    for attr in ("meshdir", "texturedir"):
        v = getattr(spec, attr, "") or ""
        if not os.path.isabs(v): setattr(spec, attr, os.path.join(root, v) if v else root)
    return spec


def write_scene(spec, base_xml, path):
    """Atomic write; absolutizes asset dirs when the target folder differs from the base model's folder."""
    if os.path.dirname(os.path.abspath(path)) != os.path.dirname(os.path.abspath(base_xml)): absolutize(spec, base_xml)
    spec.compile()                                   # validates; MjSpec.to_xml needs a compiled spec
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f: f.write(spec.to_xml())
    os.replace(tmp, path)
    return path
