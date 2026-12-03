"""MATRIX-2 grader v2 (DRAFT; not frozen; never run on held-out records until Rohit's go). Pure function of the records.

Fixes every MATRIX-1 caveat found in review:
  1. reserved held-out flag: every record must carry heldout_token_sha256 equal to the reservation token hash given to the grader
     (the token is created at freeze; a bare allow_heldout flag is not enough) and instances inside the bars' held-out range;
     otherwise the cell is INVALID (not certified, listed).
  2. TG-1 NOT-COVERED: NOT-COVERED when every probe verdict of the cell is NOT-COVERED (MATRIX-1 fell through to CLEAN).
  3. repeat_equal required: a missing field is UNCHECKED (not certified); False is NONDET. Step-level digests must also match.
  4. full null screen as a gate: every null x every instance x every perturbation x every dt; any null pass -> VACUOUS.
  5. open-loop gate: the skill's own recorded control sequence replayed open-loop under the perturbations; if the replay passes
     every perturbed rollout the perturbations do not test feedback -> OPENLOOP (not certified).
  6. bars: read from bars.json whose sha256 must equal the hash recorded in the prereg (passed as --bars-sha); refuses otherwise.

Labels (first that applies): INVALID, ERROR, UNCHECKED, NONDET, REFUSED, CERTIFIED, VACUOUS, OPENLOOP, PARTIAL, FAIL.
CERTIFIED = every rollout passed AND the full null screen ran and every null failed everywhere AND the open-loop replay failed
at least one perturbed rollout AND repeats equal (verdict, metrics and step digest)."""
import argparse, collections, glob, hashlib, json, os, sys

LABELS = ("CERTIFIED", "VACUOUS", "OPENLOOP", "PARTIAL", "REFUSED", "FAIL", "NONDET", "UNCHECKED", "ERROR", "INVALID")


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_bars(path, expected_sha):
    got = sha256_file(path)
    if expected_sha is None or got != expected_sha:
        raise SystemExit(f"bars file hash {got[:12]} != prereg-recorded {str(expected_sha)[:12]}: refusing to grade (bars changed after drafting?)")
    return json.load(open(path))


def label(r, bars, token_sha):
    ho = bars["heldout"]
    inst = r.get("instances") or []
    if r.get("heldout_token_sha256") != token_sha or not inst or not all(ho["instance_min"] <= int(i) <= ho["instance_max"] for i in inst):
        return "INVALID"
    if r.get("status") != "done" or not r.get("n_runs"): return "ERROR"
    if bars.get("repeat_equal_required", True):
        if "repeat_equal" not in r or "step_digest_equal" not in r: return "UNCHECKED"
    if r.get("repeat_equal") is False or r.get("step_digest_equal") is False: return "NONDET"
    if r.get("construction_error") and r.get("n_ok", 0) == 0: return "REFUSED"
    if r["n_ok"] == r["n_runs"]:
        nulls = r.get("null_screen")        # {"n": rollouts screened, "passed": null rollouts that met the goal, "complete": bool}
        if bars.get("full_null_screen_gate", True) and (not nulls or not nulls.get("complete")): return "UNCHECKED"
        if nulls and nulls.get("passed", 0) > 0: return "VACUOUS"
        ol = r.get("openloop")              # {"n": perturbed replays, "passed": replays that met the goal}
        if bars.get("openloop_gate", True):
            if not ol or not ol.get("n"): return "UNCHECKED"
            if ol.get("passed", 0) >= ol["n"]: return "OPENLOOP"
        return "CERTIFIED"
    if r["n_ok"] / r["n_runs"] >= bars["partial_rate"] or any(v["ok"] == v["n"] for v in (r.get("by_dt") or {}).values()): return "PARTIAL"
    return "FAIL"


def tg(r):
    v = r.get("tg1_verdicts") or {}
    if not v: return "NONE"
    graded = {k: n for k, n in v.items() if k != "NOT-COVERED" and n}
    if not graded: return "NOT-COVERED"           # MATRIX-1 erratum fixed: all-NOT-COVERED is NOT-COVERED, not CLEAN
    if graded.get("FAIL"): return "FAIL"
    if graded.get("PASS-THIN"): return "THIN"
    return "CLEAN"


def tier(rows, bars):
    real = [x for x in rows if not x["toy"]]; toy = [x for x in rows if x["toy"]]
    rr = sum(x["label"] == "CERTIFIED" for x in real) / max(1, len(real)); tr = sum(x["label"] == "CERTIFIED" for x in toy) / max(1, len(toy))
    forms = sorted({x["support"] for x in real if x["label"] == "CERTIFIED" and x["support"]})
    nrb = len({x["body"] for x in real if x["label"] == "CERTIFIED"})
    t = bars["tier"]
    if rr < t["fails"]["real_rate_below"] or tr < t["fails"]["toy_rate_below"]: name = "Fails"
    elif rr >= t["strong"]["real_rate"] and len(forms) >= t["strong"]["min_forms"] and nrb >= t["strong"]["min_real_bodies"]: name = "Strong"
    elif rr >= t["counts"]["real_rate"] and len(forms) >= t["counts"]["min_forms"]: name = "Counts"
    else: name = "Needs work"
    return dict(tier=name, real_rate=round(rr, 4), toy_rate=round(tr, 4), forms=forms, real_bodies=nrb)


def grade(records, bars, token_sha):
    rows = []
    for r in records:
        rows.append(dict(body=r["body"], skill=r["skill"], label=label(r, bars, token_sha), tg1=tg(r), toy=r["body"].startswith("toy_"),
                         support=r.get("support"), effect=r.get("effect"), contact_mode=r.get("contact_mode"), variant_of=r.get("variant_of")))
    cnt = collections.Counter(x["label"] for x in rows)
    cert = [x for x in rows if x["label"] == "CERTIFIED"]
    behaviours = sorted({(x["effect"], x["contact_mode"]) for x in cert if x["effect"]})
    behaviours_real = sorted({(x["effect"], x["contact_mode"]) for x in cert if x["effect"] and not x["toy"]})
    return dict(counts={l: cnt.get(l, 0) for l in LABELS}, tier=tier(rows, bars), rows=rows,
                cells_certified=len(cert), distinct_behaviours_certified=len(behaviours), distinct_behaviours_certified_real=len(behaviours_real))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("records_dir"); ap.add_argument("--bars", default=os.path.join(os.path.dirname(__file__), "bars.json"))
    ap.add_argument("--bars-sha", required=True); ap.add_argument("--token-sha", required=True); a = ap.parse_args(argv)
    bars = load_bars(a.bars, a.bars_sha)
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.records_dir, "records_lane*.jsonl"))) for l in open(f) if l.strip()]
    g = grade(recs, bars, a.token_sha)
    json.dump(g, open(os.path.join(a.records_dir, "grade_v2.json"), "w"), indent=1)
    print(json.dumps({k: g[k] for k in ("counts", "tier", "cells_certified", "distinct_behaviours_certified", "distinct_behaviours_certified_real")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
