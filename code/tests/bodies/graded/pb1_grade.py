"""Grade P-B1 per the frozen rule (amendment sha a1ccdbc7 / 83d87fb1). usage: pb1_grade.py <stage dir>"""
import json, sys, glob, collections
D = sys.argv[1]; R = [json.loads(l) for f in sorted(glob.glob(f"{D}/episodes*.jsonl")) for l in open(f)]
by = collections.defaultdict(list)
for r in R: by[(r["body"], r["cond"])].append(r)
bodies = sorted({r["body"] for r in R}); cat = {r["body"]: r["category"] for r in R}; out = dict(n_episodes=len(R), errors=[r for r in R if r.get("error")], bodies={})
for b in bodies:
    cs = {c: rows for (bb, c), rows in by.items() if bb == b}
    cond = {c: dict(n=len(rows), met=sum(bool(r["expect_met"]) for r in rows), passed=len(rows) == 10 and all(r["expect_met"] for r in rows)) for c, rows in cs.items()}
    out["bodies"][b] = dict(category=cat[b], expect=cs["nominal"][0]["expect"], conds=cond, hold_certified=all(v["passed"] for v in cond.values()))
pc = collections.Counter(); tot = collections.Counter()
for b, v in out["bodies"].items(): tot[v["category"]] += 1; pc[v["category"]] += v["hold_certified"]
out["certified_by_category"] = {k: f"{pc[k]}/{tot[k]}" for k in sorted(tot)}
out["certified_total"] = f"{sum(pc.values())}/{len(bodies)}"
cc = collections.defaultdict(lambda: [0, 0])
for b, v in out["bodies"].items():
    for c, x in v["conds"].items(): cc[c][0] += x["passed"]; cc[c][1] += 1
out["condition_pass"] = {c: f"{a}/{n}" for c, (a, n) in sorted(cc.items())}
out["failing"] = {b: {c: f"{x['met']}/{x['n']}" for c, x in v["conds"].items() if not x["passed"]} for b, v in out["bodies"].items() if not v["hold_certified"]}
json.dump(out, open(f"{D}/GRADE.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ("n_episodes", "certified_total", "certified_by_category", "condition_pass")}, indent=1)); print("errors", len(out["errors"]))
for b, f in out["failing"].items(): print("FAIL", b, out["bodies"][b]["expect"], f)
