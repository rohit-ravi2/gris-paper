"""MATRIX-1 grader. Reads records_lane*.jsonl and writes grade.json, MATRIX.md and matrix.csv. Pure function of the records.

Cell labels (first that applies):
  ERROR       the cell process crashed, timed out or raised outside a rollout (infrastructure; counted as not certified)
  NONDET      the repeated rollout differed (determinism kill K2 for that cell)
  CERTIFIED   every rollout in dts x seeds x perturbations reached the goal AND every null controller failed at every dt
  PASS        every rollout passed, null screen not run (development passes only; not a certificate)
  VACUOUS     every rollout passed but a null controller also passed (certifies nothing; not counted)
  PARTIAL     pass rate >= 0.70, or every rollout at one dt passed
  REFUSED     every rollout failed at construction (the body cannot do the drawn instance; a failure, reported apart)
  FAIL        otherwise
TG-1 is reported per cell (CLEAN / THIN / FAIL / NOT-COVERED / NONE) and never changes a label (prereg D3)."""
import os, sys, json, glob, collections

LABELS = ("CERTIFIED", "PASS", "VACUOUS", "PARTIAL", "REFUSED", "FAIL", "NONDET", "ERROR")
PARTIAL_RATE = 0.70


def label(r):
    if r.get("status") != "done" or not r.get("n_runs"): return "ERROR"
    if r.get("repeat_equal") is False: return "NONDET"
    if r["n_ok"] == r["n_runs"]:
        if r.get("non_vacuous") is None: return "PASS"          # dev pass without the null screen: never reported as certified
        return "CERTIFIED" if r.get("non_vacuous") else "VACUOUS"
    if r["n_ok"] / r["n_runs"] >= PARTIAL_RATE or any(v["ok"] == v["n"] for v in r.get("by_dt", {}).values()): return "PARTIAL"
    if r.get("construction_error") and r["n_ok"] == 0: return "REFUSED"
    return "FAIL"


def tg(r):
    v = r.get("tg1_verdicts") or {}
    if r.get("tg1_not_covered") and not v: return "NOT-COVERED"
    if not v: return "NONE"
    if v.get("FAIL"): return "FAIL"
    if v.get("PASS-THIN"): return "THIN"
    return "CLEAN"


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return (round(max(0.0, (c - h) / d), 4), round(min(1.0, (c + h) / d), 4))


def main(out_dir, cells_json=None):
    recs = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "records_lane*.jsonl"))):
        for l in open(f):
            r = json.loads(l); recs[(r["body"], r["skill"])] = r
    expected = [tuple(c) for c in json.load(open(cells_json))["cells"]] if cells_json else sorted(recs)
    missing = [c for c in expected if c not in recs]
    rows = []
    for (b, s) in expected:
        if (b, s) not in recs: continue
        r = recs[(b, s)]; rows.append(dict(body=b, skill=s, label=label(r), tg1=tg(r), n_ok=r.get("n_ok"), n_runs=r.get("n_runs"), support=r.get("support"),
                                           effect=r.get("effect"), contact_mode=r.get("contact_mode"), toy=b.startswith("toy_"), has_ranges=r.get("has_ranges"),
                                           wall_s=r.get("wall_s"), peak_rss_mb=r.get("peak_rss_mb"), why=(r.get("first_failures") or [{}])[0].get("reasons", [r.get("error", "")])[:1]))
    sup_of = {}
    for x in rows:
        if x["support"]: sup_of.setdefault(x["body"], x["support"])
    for x in rows: x["support"] = x["support"] or sup_of.get(x["body"]) or "unknown"      # a crashed cell carries no body facts: take them from the body's other cells
    cnt = collections.Counter(x["label"] for x in rows)
    def sub(pred):
        rr = [x for x in rows if pred(x)]; c = collections.Counter(x["label"] for x in rr); k = c["CERTIFIED"]
        return dict(n=len(rr), **{l: c[l] for l in LABELS}, certified_rate=round(k / max(1, len(rr)), 4), wilson95=wilson(k, len(rr)))
    cert = [x for x in rows if x["label"] == "CERTIFIED"]
    skills_cert = sorted({x["skill"] for x in cert}); bodies_cert = sorted({x["body"] for x in cert})
    by_skill = {s: sub(lambda x, s=s: x["skill"] == s) for s in sorted({x["skill"] for x in rows})}
    by_body = {b: sub(lambda x, b=b: x["body"] == b) for b in sorted({x["body"] for x in rows})}
    behav = sorted({(x["effect"], x["contact_mode"]) for x in cert})
    behav_real = sorted({(x["effect"], x["contact_mode"]) for x in cert if not x["toy"]})
    real_c = [x for x in cert if not x["toy"]]; n_real = sum(1 for x in rows if not x["toy"]); n_toy = sum(1 for x in rows if x["toy"])
    real_rate = len(real_c) / max(1, n_real); toy_rate = sum(1 for x in cert if x["toy"]) / max(1, n_toy)
    forms = sorted({x["support"] for x in real_c}); n_rb = len({x["body"] for x in real_c})
    if real_rate < 0.10 or toy_rate < 0.65: tier = "Fails"
    elif real_rate >= 0.50 and len(forms) >= 4 and n_rb >= 25: tier = "Strong"
    elif real_rate >= 0.30 and len(forms) >= 3: tier = "Counts"
    else: tier = "Needs work"                                             # includes >= 30% on fewer than 3 form factors
    strict = [x for x in real_c if x["tg1"] in ("CLEAN", "THIN")]
    tier_d = dict(tier=tier, real_certified_rate=round(real_rate, 4), toy_certified_rate=round(toy_rate, 4), form_factors_with_real_certified=forms, real_bodies_with_certified=n_rb,
                  real_certified_and_tg1_not_fail=len(strict), real_certified_and_tg1_not_fail_rate=round(len(strict) / max(1, n_real), 4),
                  real_certified_and_tg1_not_fail_wilson95=wilson(len(strict), n_real))
    g = dict(tier=tier_d, n_expected=len(expected), n_graded=len(rows), missing=missing, complete=not missing, counts={l: cnt[l] for l in LABELS},
             all=sub(lambda x: True), toy=sub(lambda x: x["toy"]), real=sub(lambda x: not x["toy"]),
             by_support={k: sub(lambda x, k=k: x["support"] == k) for k in sorted({str(x["support"]) for x in rows})},
             skills_total=len(by_skill), skills_certified_on_any_body=len(skills_cert), skills_certified_on_real_body=len({x["skill"] for x in cert if not x["toy"]}),
             skills_certified_on_2plus_real_bodies=sum(1 for s in by_skill if len({x["body"] for x in cert if x["skill"] == s and not x["toy"]}) >= 2),
             distinct_behaviours_certified=len(behav), distinct_behaviours_certified_real=len(behav_real),
             bodies_total=len(by_body), bodies_with_a_certified_cell=len(bodies_cert), real_bodies_with_a_certified_cell=len([b for b in bodies_cert if not b.startswith("toy_")]),
             tg1_among_certified=dict(collections.Counter(x["tg1"] for x in cert)), tg1_all=dict(collections.Counter(x["tg1"] for x in rows)),
             by_skill=by_skill, by_body=by_body, peak_rss_mb_max=max([x["peak_rss_mb"] or 0 for x in rows] or [0]), wall_s_total=round(sum(x["wall_s"] or 0 for x in rows), 1))
    json.dump(dict(grade=g, rows=rows), open(os.path.join(out_dir, "grade.json"), "w"), indent=1)
    sym = dict(PASS="P", CERTIFIED="C", VACUOUS="v", PARTIAL="p", REFUSED="r", FAIL="x", NONDET="N", ERROR="E")
    skills = sorted(by_skill); bodies = sorted(by_body, key=lambda b: (b.startswith("toy_"), b)); lab = {(x["body"], x["skill"]): x["label"] for x in rows}
    with open(os.path.join(out_dir, "matrix.csv"), "w") as f:
        f.write("body," + ",".join(skills) + "\n")
        for b in bodies: f.write(b + "," + ",".join(sym.get(lab.get((b, s)), "") for s in skills) + "\n")
    with open(os.path.join(out_dir, "MATRIX.md"), "w") as f:
        f.write(f"# MATRIX-1 grade\n\ncells {g['n_graded']}/{g['n_expected']} (complete: {g['complete']}); counts {g['counts']}\n\n")
        f.write("| slice | n | certified | rate | Wilson 95% | partial | vacuous | refused | fail | error |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for k, v in [("all", g["all"]), ("real (Menagerie) bodies", g["real"]), ("toy bodies", g["toy"])] + [("support: " + k, v) for k, v in g["by_support"].items()]:
            f.write(f"| {k} | {v['n']} | {v['CERTIFIED']} | {v['certified_rate']} | {v['wilson95']} | {v['PARTIAL']} | {v['VACUOUS']} | {v['REFUSED']} | {v['FAIL']} | {v['ERROR'] + v['NONDET']} |\n")
        f.write(f"\nskills certified on >= 1 body: {g['skills_certified_on_any_body']}/{g['skills_total']}; on >= 1 real body: {g['skills_certified_on_real_body']}; on >= 2 real bodies: {g['skills_certified_on_2plus_real_bodies']}\n")
        f.write(f"distinct (effect, contact mode) behaviours certified: {g['distinct_behaviours_certified']} (real bodies: {g['distinct_behaviours_certified_real']})\n")
        f.write(f"bodies with >= 1 certified cell: {g['bodies_with_a_certified_cell']}/{g['bodies_total']} (real: {g['real_bodies_with_a_certified_cell']})\n")
        f.write(f"TG-1 among certified cells (reported, not gating): {g['tg1_among_certified']}\n\n## per body\n\n| body | cells | certified | partial | fail+refused | other |\n|---|---|---|---|---|---|\n")
        for b in bodies:
            v = by_body[b]; f.write(f"| {b} | {v['n']} | {v['CERTIFIED']} | {v['PARTIAL']} | {v['FAIL'] + v['REFUSED']} | {v['VACUOUS'] + v['ERROR'] + v['NONDET']} |\n")
        f.write("\n## per skill\n\n| skill | cells | certified | certified bodies |\n|---|---|---|---|\n")
        for s in skills:
            v = by_skill[s]; f.write(f"| {s} | {v['n']} | {v['CERTIFIED']} | {', '.join(x['body'] for x in cert if x['skill'] == s)} |\n")
    print(json.dumps({k: g[k] for k in ("n_expected", "n_graded", "complete", "tier", "counts", "skills_certified_on_any_body", "skills_certified_on_real_body", "distinct_behaviours_certified", "bodies_with_a_certified_cell", "tg1_among_certified", "peak_rss_mb_max", "wall_s_total")}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
