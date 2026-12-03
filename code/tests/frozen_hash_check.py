"""Frozen-hash checks for the portability groundwork (2026-11-23): every frozen/sealed hash the repo computes, for one tree.
Prints one JSON line; run on the baseline tree and on portability-groundwork and compare.
  python tests/frozen_hash_check.py --tree <worktree> [--left 0|1]"""
import os, sys, json, argparse, hashlib, glob
ap = argparse.ArgumentParser(); ap.add_argument("--tree", required=True); ap.add_argument("--left", default="0"); A = ap.parse_args()
TREE = os.path.abspath(A.tree); sys.path.insert(0, os.path.join(TREE, "src"))
if A.left == "1": os.environ["WIDE_LEFT_CERT"] = "1"
else: os.environ.pop("WIDE_LEFT_CERT", None)
out = {}
from engine import v1 as V
out["generator_hash"] = V.generator_hash()
out["generator_hash_wide"] = V.generator_hash_wide(); out["wide_version"] = V.generator_version()
out["wide_matches_WIDE_HASHES"] = out["generator_hash_wide"] == V.WIDE_HASHES[out["wide_version"]]
try:
    import evaluator as EV
    out["evaluator_benchmark_hash"] = EV.benchmark_hash()[:16]
    fz = EV.EVAL / "frozen.json"
    out["evaluator_frozen_ok"] = (json.loads(fz.read_text())["hash"] == EV.benchmark_hash()) if fz.exists() else "no frozen.json"
except Exception as e: out["evaluator"] = f"ERR {type(e).__name__}: {e}"
# sealed cloth manifests: file-byte hashes (any edit to a listed file changes these, by design)
from engine import cloth_acquire2 as C2, cloth_acquire3 as C3, cloth_acquire4 as C4, cloth_attach as AT
cur = {}
for mod in (C2, C3, C4, AT): cur.update(mod.code_hashes())
out["cloth_code_hashes"] = cur
sealed = {}
for man in sorted(glob.glob(os.path.join(TREE, "results", "cloth_*", "sealed", "manifest.json"))):
    ch = json.load(open(man)).get("code_hashes") or {}
    diff = sorted(f for f, h in ch.items() if f in cur and cur[f] != h)
    sealed[os.path.relpath(man, TREE)] = dict(n=len(ch), differ_now=diff)
out["sealed_manifests"] = sealed
print(json.dumps(out))
