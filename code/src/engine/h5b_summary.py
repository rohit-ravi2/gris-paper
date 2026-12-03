"""H5b summary: every validation JSON under results/hands/H5b_second_hand/shadow -> summary.json + paired A/B counts.
Pairing: same object, same z, same (seed, key, dt) rows; 'both-dt pass' per (seed, key). Sign test (exact binomial) on
discordant keys."""
import os, sys, json, glob
from math import comb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import core
D = f"{core.RES}/hands/H5b_second_hand/shadow"


def keys_ok(V):
    seeds = sorted({k.split("/")[0] for k in V["rows"]}); keys = sorted({k.split("/")[1].split("@")[0] for k in V["rows"]})
    return {(s, k): bool(V["rows"][f"{s}/{k}@1ms"]["ok"] and V["rows"][f"{s}/{k}@0.5ms"]["ok"]) for s in seeds for k in keys}


def sign_p(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return min(1.0, 2*sum(comb(n, i) for i in range(k + 1))/2**n)


def main():
    out = dict(validations={}, pairs={})
    for f in sorted(glob.glob(f"{D}/*/validation*.json")):
        V = json.load(open(f)); tag = os.path.relpath(f, D); r = list(V["rows"].values())
        out["validations"][tag] = dict(summary=V["summary"], z=V["z"], runs_ok=f"{sum(x['ok'] for x in r)}/{len(r)}", errors=sum("error" in str(x.get("reasons")) for x in r))
    pairs = [("cube2", "validation_h2_z0", "validation_rated_z0", "CLOSE z=0"), ("cube3", "validation_h2_z0", "validation_rated_z0", "CLOSE z=0"),
             ("pen", "validation_h2_z0", "validation_rated_z0", "CLOSE z=0"), ("peg_c10", "validation_h2_z0", "validation_rated_z0", "CLOSE z=0"),
             ("cube2", "validation_h2_zA", "validation_rated_zA", "CLOSE z=z_A"), ("cube3", "validation_h2_zA", "validation_rated_zA", "CLOSE z=z_A"),
             ("pen", "validation_h2_zA", "validation_rated_zA", "CLOSE z=z_A"),
             ("peg_c10", "validation_rated_z0", "validation_rated_j2min_z0", "COUPLE (close rated) z=0"),
             ("peg_c10", "validation_h2_z0", "validation_h2_j2min_z0", "COUPLE (close h2) z=0")]
    for o, a, b, lab in pairs:
        fa, fb = f"{D}/{o}/{a}.json", f"{D}/{o}/{b}.json"
        if not (os.path.exists(fa) and os.path.exists(fb)): continue
        A, B = keys_ok(json.load(open(fa))), keys_ok(json.load(open(fb))); ks = sorted(set(A) & set(B))
        bw = sum(B[k] and not A[k] for k in ks); aw = sum(A[k] and not B[k] for k in ks)
        out["pairs"][f"{o}: {lab}"] = dict(A=a, B=b, keys=len(ks), A_pass=sum(A[k] for k in ks), B_pass=sum(B[k] for k in ks), B_only=bw, A_only=aw, sign_p=round(sign_p(bw, aw), 4))
    json.dump(out, open(f"{D}/../summary.json", "w"), indent=1, default=float)
    for k, v in out["validations"].items(): print(k, v["summary"].get("valid_nominal"), v["summary"].get("P_pooled"), v["summary"].get("V_pooled"), "robust", v["summary"]["robust"], v["runs_ok"], "err", v["errors"])
    for k, v in out["pairs"].items(): print(k, v)


if __name__ == "__main__": main()
