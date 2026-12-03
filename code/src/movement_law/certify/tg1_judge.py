"""TG-1 judge (TORQUE_GATE_PREREG.md; BARS quoted there verbatim). Pure: reads probe records and run records, writes a verdict.

  python tg_judge.py manip  --probe DIR --runs A.jsonl [B.jsonl ...] --orig A0.jsonl [B0.jsonl ...] --out verdict.json
  python tg_judge.py overnight --probe DIR --cands candidates.jsonl --orig-dir /home/rohit/robotics_overnight_20261109/validated --out verdict.json
--runs: the rerun's run records in EXECUTION order (pilot first); --orig: the certified run records they must reproduce (K2)."""
import os, re, sys, json, glob, argparse

BARS = dict(
    tg1=dict(
        cls="body",                 # graded actuators: every non-hand actuator (hands are reported, never graded: TG-1H)
        at_limit_u=0.999,           # at limit: applied >= 0.999 x rated, or the command was clipped
        f1_episode_s=0.050,         # F1: any single episode at limit longer than 50 ms -> FAIL
        f2_total_frac=0.05,         # F2: total time at limit on one actuator > 5% of the graded rollout -> FAIL
        f3_overshoot=1.5,           # F3: an episode longer than f3_min_s whose commanded torque exceeded 1.5 x rated -> FAIL
        f3_min_s=0.005,
        thin_u=0.90,                # PASS-THIN: no F1-F3 but peak applied >= 0.90 x rated; else PASS-CLEAN
        init_window_s=0.050,        # episodes starting in the rollout's first 50 ms are labelled initial (graded, also reported apart: TG-1x)
    ),
    sensitivity=dict(f1_episode_s=[0.020, 0.100], f3_overshoot=[1.25, 2.0], thin_u=[0.80, 0.95]),   # secondary, never graded
)


def load_probe(d):
    recs = []
    for f in glob.glob(os.path.join(d, "*.json")):
        try: recs.append(json.load(open(f)))
        except Exception as e: recs.append(dict(tag=os.path.basename(f), broken=repr(e)))
    return sorted(recs, key=lambda r: tuple(int(x) for x in r["tag"].split("_")) if "broken" not in r else (0, 0, 0))


def grade(rec, B=BARS["tg1"], f1=None, f3=None, thin=None, skip_init=False):
    f1 = B["f1_episode_s"] if f1 is None else f1; f3 = B["f3_overshoot"] if f3 is None else f3; thin = B["thin_u"] if thin is None else thin
    T = rec["sim_s"]; t0 = rec["t0"]; fails = []; peak = 0.0; worst = None; init = []
    for a in rec["actuators"]:
        if a["cls"] != B["cls"]: continue
        eps = [e for e in a["episodes"] if not (skip_init and e[0] - t0 < B["init_window_s"])]
        init += [dict(joint=a["joint"], t=e[0], dur_s=e[2], u_cmd=e[3]) for e in a["episodes"] if e[0] - t0 < B["init_window_s"]]
        tot = sum(e[2] for e in eps)
        if a["peak_u_app"] > peak: peak = a["peak_u_app"]; worst = a["joint"]
        long_ = [e for e in eps if e[2] > f1]
        if long_: fails.append(dict(bar="F1", joint=a["joint"], longest_s=max(e[2] for e in long_), n=len(long_)))
        if T > 0 and tot > B["f2_total_frac"] * T: fails.append(dict(bar="F2", joint=a["joint"], total_s=round(tot, 4), frac=round(tot / T, 4)))
        over = [e for e in eps if e[2] > B["f3_min_s"] and not e[4] and e[3] > f3]
        if over: fails.append(dict(bar="F3", joint=a["joint"], peak_u_cmd=max(e[3] for e in over)))
    unknown = sum(1 for a in rec["actuators"] if a["cls"] == B["cls"] for e in a["episodes"] if e[4] and e[2] > B["f3_min_s"])
    v = "FAIL" if fails else ("PASS-THIN" if peak >= thin else "PASS-CLEAN")
    return dict(verdict=v, fails=fails, peak_body_u_app=round(peak, 4), peak_joint=worst, init_episodes=init, f3_unknown_episodes=unknown)


def k1(rec):
    """harness error checks on one graded record."""
    errs = []
    if "broken" in rec: return [f"unreadable probe record {rec['tag']}"]
    if not rec.get("final"): errs.append("record not finalised (process killed?)")
    bad = [a["joint"] for a in rec["actuators"] if a["mismatch_steps"] > 0]
    if bad: errs.append(f"clamp-model mismatch on {bad}")
    ub = [u for u in rec.get("unsupported", []) if "hand" not in u]
    if ub: errs.append(f"unsupported body actuators {ub}")
    return errs


def hands(rec):
    hs = [a for a in rec["actuators"] if a["cls"] == "hand"]
    if not hs: return None
    w = max(hs, key=lambda a: sum(e[2] for e in a["episodes"]))
    return dict(joint=w["joint"], total_at_limit_s=round(sum(e[2] for e in w["episodes"]), 4), frac=round(sum(e[2] for e in w["episodes"]) / max(rec["sim_s"], 1e-9), 4),
                longest_s=w["longest_s"], peak_u_cmd=w["peak_u_cmd"])


def full(rec):
    g = grade(rec); g["tg1x"] = grade(rec, skip_init=True)["verdict"]; g["hands"] = hands(rec)
    S = BARS["sensitivity"]
    g["sens"] = {f"f1={x}": grade(rec, f1=x)["verdict"] for x in S["f1_episode_s"]} | {f"f3={x}": grade(rec, f3=x)["verdict"] for x in S["f3_overshoot"]} | {f"thin={x}": grade(rec, thin=x)["verdict"] for x in S["thin_u"]}
    return g


def rows(paths):
    out = []
    for p in paths:
        out += [dict(json.loads(l), _file=os.path.basename(p)) for l in open(p) if l.strip()]
    return out


# Amendment 4 (2026-11-23, judge accounting only; no bar, expectation, stage or kill threshold changed)
PRE_PHYSICS_REASONS = {"no reachable certified node"}      # planner refusals: the run ends before any rollout is stepped
_SET_LIT = re.compile(r"\{((?:'[^']*'|\"[^\"]*\")(?:, (?:'[^']*'|\"[^\"]*\"))*)\}")


def canon_reason(s):
    """Amendment 4 C: sort the elements of Python set literals {'a', 'b'} inside a reason string (str set order follows
    per-process hash randomisation, so the text is not deterministic even when the physics is). Nothing else changes."""
    if not isinstance(s, str): return s
    return _SET_LIT.sub(lambda m: "{" + ", ".join(sorted(re.findall(r"'[^']*'|\"[^\"]*\"", m.group(1)))) + "}", s)


def canon_reasons(rs):
    return [canon_reason(x) for x in rs] if isinstance(rs, list) else canon_reason(rs)


def pre_physics_refusal(r):
    """Amendment 4 B: ok false, err_xy and res_xy null, and every reason a pre-physics reason."""
    rs = r.get("reasons") or []
    return r.get("ok") is False and r.get("err_xy") is None and r.get("res_xy") is None and bool(rs) and all(x in PRE_PHYSICS_REASONS for x in rs)


def children(recs):
    """Amendment 4 A: the probe's processes (one spawn Pool child per run), ordered by first-step time (the tag's ns prefix)."""
    by = {}
    for r in recs:
        if "broken" in r: continue
        t, pid = r["tag"].split("_")[:2]
        c = by.setdefault(pid, dict(pid=pid, t0=int(t), recs=[]))
        c["t0"] = min(c["t0"], int(t)); c["recs"].append(r)
    return sorted(by.values(), key=lambda c: c["t0"])


def is_exec(r):
    return "broken" not in r and r.get("callers", [""])[0].endswith("object_path.py:execute")


def manip(a):
    # graded = the rollouts that object_path.execute steps itself (its settles and scratch data step from other functions)
    allrecs = load_probe(a.probe)
    probe = [r for r in allrecs if is_exec(r)]
    runs = rows(a.runs); orig = rows(a.orig) if a.orig else []
    V = dict(kind="manip", bars=BARS, amendment=4, n_runs=len(runs), n_graded_records=len(probe), harness_errors=[], k2_mismatch=[], runs=[], no_rollout=[])
    broken = [r["tag"] for r in allrecs if "broken" in r]
    if broken: V["harness_errors"].append(f"K1: unreadable probe records {broken}")
    ch = children(allrecs); V["n_children"] = len(ch)
    # Amendment 4 A: pair the n-th run record with the n-th child process, not the n-th execute() record
    if len(ch) != len(runs): V["harness_errors"].append(f"K1: {len(ch)} probe child processes for {len(runs)} run records")
    key = lambda r: "|".join(str(x) for x in (r.get("obj") or r.get("kind"), "/".join(r.get("sups", [])), r.get("stage", "pick"), r.get("side", "right")))
    for i, (r, c) in enumerate(zip(runs, ch)):
        ex = [p for p in c["recs"] if is_exec(p)]
        if len(ex) > 1: V["harness_errors"].append(dict(i=i, pid=c["pid"], errors=[f"{len(ex)} execute() records in one child"])); continue
        if not ex:
            if pre_physics_refusal(r):      # Amendment 4 B: N/A (no rollout), excluded from TG-1 counts, still a task failure
                V["no_rollout"].append(dict(i=i, pid=c["pid"], file=r["_file"], key=key(r), dt=r.get("dt"), pert=r.get("pert"), ok=r.get("ok"), reasons=r.get("reasons"), verdict="N/A (no rollout)"))
            else:
                V["harness_errors"].append(dict(i=i, pid=c["pid"], errors=["K1: no execute() record for a run that is not a pre-physics refusal"]))
            continue
        p = ex[0]; e = k1(p)
        if r.get("dt") is not None and abs(float(r["dt"]) - p["dt"]) > 1e-12: e.append(f"dt {r['dt']} vs probe {p['dt']}")
        if e: V["harness_errors"].append(dict(i=i, pid=c["pid"], errors=e)); continue
        V["runs"].append(dict(i=i, pid=c["pid"], tag=p["tag"], file=r["_file"], key=key(r), dt=r.get("dt"), pert=r.get("pert"), ok=r.get("ok"), **full(p)))
    keys = lambda r: (r.get("obj") or r.get("kind"), tuple(r.get("sups", [])), r.get("stage", "pick"), r.get("side", "right"), r.get("dt"), json.dumps(r.get("pert"), sort_keys=True))
    om = {}
    for r in orig: om.setdefault(keys(r), []).append(r)
    for r in runs:
        if "pilot" in r["_file"] or not orig: continue
        c = om.get(keys(r))
        if not c: V["k2_mismatch"].append(dict(run=keys(r), why="no certified record")); continue
        o = c.pop(0)
        # Amendment 4 C: reasons compared after sorting set literals; ok and err_xy exactly as before
        if (o.get("ok"), canon_reasons(o.get("reasons")), o.get("err_xy")) != (r.get("ok"), canon_reasons(r.get("reasons")), r.get("err_xy")):
            V["k2_mismatch"].append(dict(run=keys(r), orig=[o.get("ok"), o.get("reasons"), o.get("err_xy")], rerun=[r.get("ok"), r.get("reasons"), r.get("err_xy")]))
    by, na = {}, {}
    for r in V["runs"]:
        if "pilot" in r["file"]: continue
        by.setdefault(r["key"], []).append(r)
    for r in V["no_rollout"]:
        if "pilot" in r["file"]: continue
        na.setdefault(r["key"], []).append(r)
    V["certificates"] = {}
    for k in list(by) + [k for k in na if k not in by]:
        v = by.get(k, []); z = na.get(k, [])
        V["certificates"][k] = dict(n=len(v) + len(z), n_graded=len(v), n_no_rollout=len(z), all_ok=all(x["ok"] for x in v + z), tg1=sorted({x["verdict"] for x in v}),
                                    n_fail=sum(x["verdict"] == "FAIL" for x in v), n_thin=sum(x["verdict"] == "PASS-THIN" for x in v),
                                    peak_body_u_app=max([x["peak_body_u_app"] for x in v] or [None], key=lambda x: -1 if x is None else x))
    return V


def exit_code(V):
    """Amendment 4: K1 harness errors set bit 4, K2 mismatches set bit 2 (so 6 = both; neither hides the other); 0 graded."""
    return (4 if V["harness_errors"] else 0) | (2 if V["k2_mismatch"] else 0)


def overnight(a):
    probe = load_probe(a.probe)
    cands = rows([a.cands])
    V = dict(kind="overnight", bars=BARS, harness_errors=[], k2_mismatch=[], candidates=[])
    for c in cands:
        trials = c.get("trials", []); T = min([t.get("T") or 0 for t in trials] or [0])
        recs = [r for r in probe if r.get("env", {}).get("TG_RUN_LABEL") == c["id"] and any(x.endswith(("runner.py:head_trial", "runner.py:push_trial")) for x in r.get("callers", []))
                and not any("settle" in x for x in r.get("callers", [])) and r.get("sim_s", 0) >= 0.9 * T]   # the trial rollouts, not settles
        if len(recs) < len(trials): V["harness_errors"].append(dict(id=c["id"], errors=[f"{len(recs)} trial records for {len(trials)} trials"])); continue
        recs = recs[:len(trials)]                                          # the 5th is the render record rollout, reported apart
        errs = [e for r in recs for e in k1(r)] + [f"trial {i} dt {t['dt']} vs {r['dt']}" for i, (t, r) in enumerate(zip(trials, recs)) if abs(t["dt"] - r["dt"]) > 1e-12]
        if errs: V["harness_errors"].append(dict(id=c["id"], errors=errs)); continue
        o = json.load(open(os.path.join(a.orig_dir, c["id"], "metrics.json")))
        for i, (t, ot) in enumerate(zip(trials, o["trials"])):
            for k in ("harness_gate",):
                if t.get(k) != ot.get(k): V["k2_mismatch"].append(dict(id=c["id"], trial=i, field=k, orig=ot.get(k), rerun=t.get(k)))
            for k in ("tau_util_startup", "tau_util_post"):
                if abs(t["physics"][k] - ot["physics"][k]) > 1e-9: V["k2_mismatch"].append(dict(id=c["id"], trial=i, field=k, orig=ot["physics"][k], rerun=t["physics"][k]))
        if c.get("passed") != o.get("passed"): V["k2_mismatch"].append(dict(id=c["id"], field="passed", orig=o.get("passed"), rerun=c.get("passed")))
        g = [dict(trial=i, dt=r["dt"], **full(r)) for i, r in enumerate(recs)]
        V["candidates"].append(dict(id=c["id"], family=c["row"]["family"], verdict="FAIL" if any(x["verdict"] == "FAIL" for x in g) else ("PASS-THIN" if any(x["verdict"] == "PASS-THIN" for x in g) else "PASS-CLEAN"),
                                    tg1x="FAIL" if any(x["tg1x"] == "FAIL" for x in g) else "PASS", trials=g))
    return V


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["manip", "overnight"]); ap.add_argument("--probe", required=True)
    ap.add_argument("--runs", nargs="*", default=[]); ap.add_argument("--orig", nargs="*", default=[]); ap.add_argument("--cands"); ap.add_argument("--orig-dir")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    V = manip(a) if a.mode == "manip" else overnight(a)
    V["rc"] = exit_code(V)
    json.dump(V, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in V.items() if k in ("harness_errors", "k2_mismatch", "certificates")}, indent=1)[:4000])
    sys.exit(V["rc"])
