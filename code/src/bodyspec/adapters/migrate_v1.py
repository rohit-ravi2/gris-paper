"""One-shot migration: spec/bodies/<id>/body.yaml from (v0 + ext v1-draft) to the framework's movement-law/body-spec/v1
(FRAMEWORK_INTERFACES.md, framework-dev 7c5f1255..). The old file is MOVED to spec/bodies/<id>/_attic/body.ext_v1draft.yaml.
Changes (nothing else is touched; extra keys such as category/smoke/ext/notes are ignored by the v1 validator):
  schema v0 -> v1; model.mjcf <vendored>/<vendored_pinned> -> spec-relative (../../../models/...), so the file resolves wherever spec/ and
  models/ sit side by side (framework <repo_models> would point at the framework checkout, which has no menagerie);
  aerial: support.mode floating -> aerial;  mounted: base.mount = the H5b A1 positioning base (DECLARED 200 N / 50 N m);
  planar (tidybot): base.type fixed + support fixed_base, the planar truth kept in ext_base {type: planar, planar_joints};
  keyframes ['#i'] -> [] + ext_keyframe '#i' (v1 Body uses key 0 when none is named; the ext loader still honours '#i');
  rated_speed / rated_torque suffix maps -> v1 actuators rows with EXACT joint / actuator names (expanded on the compiled model).
usage: python -m bodyspec.adapters.migrate_v1 [--dry]"""
import glob, os, sys, yaml, shutil
import mujoco
from . import spec as SP

V1 = "movement-law/body-spec/v1"


class _NoAlias(yaml.SafeDumper):
    def ignore_aliases(self, data): return True
MOUNT = dict(joints=["h5_base_0", "h5_base_1", "h5_base_2", "h5_base_3", "h5_base_4", "h5_base_5"],
             rating=dict(slide=200.0, hinge=50.0, src="engine/second_hand.py BASE_RATING (H5b A1), added by the adapter", tag="DECLARED"),
             note="3 slides + 3 hinges on the root body, added by bodyspec.adapters (not in the MJCF)")


def _rel(path, spec_file):
    return os.path.relpath(path, os.path.dirname(os.path.abspath(spec_file)))


def migrate(f, dry=False):
    txt = open(f).read(); hdr = txt.split("\n", 1)[0]; r = yaml.safe_load(txt)
    if r.get("schema") == V1: return None
    b = SP.ExtBody(r, f); m = mujoco.MjModel.from_xml_path(b.mjcf); ch = []
    r["schema"] = V1
    r["model"]["mjcf"] = _rel(b.mjcf, f); ch.append("mjcf spec-relative")
    if r["category"] == "aerial": r["support"]["mode"] = "aerial"; ch.append("support aerial")
    if r["base"]["type"] == "mounted" and not r["base"].get("mount"): r["base"]["mount"] = MOUNT; ch.append("mount A1")
    if r["base"]["type"] == "planar":
        r["ext_base"] = dict(type="planar", planar_joints=r["base"].pop("planar_joints")); r["base"]["type"] = "fixed"; r["support"]["mode"] = "fixed_base"; ch.append("planar->ext_base")
    ks = r.get("keyframes") or []
    if ks and str(ks[0]).startswith("#"): r["ext_keyframe"] = ks[0]; r["keyframes"] = []; ch.append("keyframe index")
    rows = {}
    jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    for j in jn:
        if j and b.speed_for(j) is not None: rows.setdefault(j, dict(name=j))["rated_speed"] = b.speed_for(j)
    for a in range(m.nu):
        an = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        if m.actuator_forcelimited[a]: continue
        t = b.torque_for(an)
        if t is not None: rows.setdefault(an, dict(name=an))["rated_torque"] = t
    if rows: r["actuators"] = list(rows.values()); ch.append(f"{len(rows)} actuator rows")
    r.pop("rated_speed", None); r.pop("rated_torque", None)
    r["migrated"] = "2026-11-23 to body-spec v1 by bodyspec.adapters.migrate_v1 (old file in _attic/body.ext_v1draft.yaml); " + ", ".join(ch)
    if not dry:
        os.makedirs(os.path.join(os.path.dirname(f), "_attic"), exist_ok=True)
        shutil.move(f, os.path.join(os.path.dirname(f), "_attic", "body.ext_v1draft.yaml"))
        open(f, "w").write(hdr.replace("(v0 + ext draft)", "(v1 + ext draft)") + "\n" + yaml.dump(r, Dumper=_NoAlias, sort_keys=False, width=140, allow_unicode=True))
    return ch


if __name__ == "__main__":
    dry = "--dry" in sys.argv
    for f in sorted(glob.glob(os.path.join(SP.SPEC_ROOT, "*", "body.yaml"))):
        print(os.path.basename(os.path.dirname(f)), migrate(f, dry))
