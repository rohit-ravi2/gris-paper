"""Summarise seeded replicates (h2_repair.py rep): per object x perturbation, pass rate per dt and 'pass at both dt' rate over seeds."""
import sys, os, json, glob, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import precision_pinch as PP
tag = sys.argv[1]; D = f"{PP.OUT}/repair/{tag}"
R = collections.defaultdict(dict)
for f in glob.glob(f"{D}/s*/*.json"):
    o = json.load(open(f)); sd = int(os.path.basename(os.path.dirname(f))[1:])
    R[(o["obj"], o["key"])][(o["dt"], sd)] = (bool(o["builder_gate"]["ok"]), o["builder_gate"]["reasons"], o["builder_gate"]["slip"])
out = {}
for obj in sorted({k[0] for k in R}):
    rows = {}; tot = [0, 0]
    for key in sorted(k[1] for k in R if k[0] == obj):
        r = R[(obj, key)]; seeds = sorted({s for _, s in r})
        both = [r.get((0.001, s), (False,))[0] and r.get((0.0005, s), (False,))[0] for s in seeds if (0.001, s) in r and (0.0005, s) in r]
        rows[key] = dict(p_1ms=f"{sum(r[(0.001, s)][0] for s in seeds if (0.001, s) in r)}/{sum((0.001, s) in r for s in seeds)}",
                         p_05ms=f"{sum(r[(0.0005, s)][0] for s in seeds if (0.0005, s) in r)}/{sum((0.0005, s) in r for s in seeds)}",
                         both=f"{sum(both)}/{len(both)}", fails={f"{dt}@s{s}": v[1] for (dt, s), v in sorted(r.items()) if not v[0]})
        tot[0] += sum(both); tot[1] += len(both)
    out[obj] = dict(rows=rows, pooled_both=f"{tot[0]}/{tot[1]}", pooled_rate=round(tot[0]/max(tot[1], 1), 3))
json.dump(out, open(f"{D}/summary.json", "w"), indent=1)
for obj, v in out.items():
    print(obj, "pooled both-dt", v["pooled_both"], v["pooled_rate"])
    for k, r in v["rows"].items(): print("  ", k, "1ms", r["p_1ms"], "0.5ms", r["p_05ms"], "both", r["both"])
