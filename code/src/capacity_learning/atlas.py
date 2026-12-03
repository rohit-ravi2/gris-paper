"""Movement-capability atlas (campaign deliverable E): a structured inventory of what the G1 has been observed to do,
from which starting states, with what constraint readings, and how robustly — built from the records on disk, never
from claims. Every entry carries its evidence files and its verification status from the evaluator's rules.

Usage: PYTHONPATH=src python -m capacity_learning.atlas            writes results/unified/campaign_20261103/atlas.{json,md}
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from movement_law.paths import RESULTS

U = RESULTS / "unified"
OUT = U / "campaign_20261103"


def _load(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def falls():
    """k2 falls from commit states: three timestep tests per fall."""
    out = []
    for p in sorted((U / "fall" / "traj").glob("D*_opt.json")):
        rid = p.name.split("_")[0]
        j = _load(p); b = j["best"]
        same = _load(U / "fall" / "traj" / f"{rid}_opt_same_dt0.0005.json")
        pipe = _load(U / "fall" / "traj" / f"{rid}_opt_dt0.0005.json")
        def held(r):
            return bool(r) and r.get("settled") and not r.get("head_hit") and r.get("util_limit", 0) <= 1.0 and r.get("util_speed", 0) <= 1.0
        checks = dict(primary=held(b), same_state=held(same["rec"]) if same else None, pipeline=held(pipe["rec"]) if pipe else None)
        status = "validated" if all(v for v in checks.values()) else ("rejected" if checks["primary"] is False else "provisional")
        fc = sorted(b["first_contact"].items(), key=lambda kv: kv[1])
        out.append(dict(id=rid, family="k2 (2 keyframes, time-switched)", start="commit state (v1 tuck rule) of a v5.1 dev failure",
                        outcome="settled fall, no head contact" if held(b) else "not settled / head / over a modelled limit",
                        J_1ms=b["J"], J_same_05=same["rec"]["J"] if same else None, J_pipeline_05=pipe["rec"]["J"] if pipe else None,
                        contact_order=[k for k, _ in fc], binding=b.get("binding"), limit_joint=b.get("limit_joint"),
                        normal_peak_bw=b.get("normal_peak_bw"), status=status, checks=checks,
                        evidence=[str(p.relative_to(U))], note="modelled constraints only; links unrated"))
    return out


def ladder():
    from ufall.control import rows
    v = _load(U / "fall" / "control" / "v51_0.001.json") or {}
    out = []
    for r in rows():
        o = _load(U / "fall" / "oracle_v3" / f"{r['id']}_opt.json")
        g = _load(U / "fall" / "decide" / f"{r['id']}_grid.json")
        e = dict(id=r["id"], start="settled stand, flat", push_impulse_ns=round(r["push"][0] * r["push"][1], 1),
                 direction=r["id"][1:-len(str(int(r["push"][0])))],
                 v51=v.get(r["id"], {}).get("ok"), v51_reason=v.get(r["id"], {}).get("reason"),
                 pd_oracle=None if not o else bool(o["best"]["ok"]),
                 decision_oracle=None if not g else dict(base_ok=g["base"]["ok"], n_plans=g["n_plans"], recovered_plans=g["n_ok"]),
                 evidence=[f"fall/oracle_v3/{r['id']}_opt.json"] + ([f"fall/decide/{r['id']}_grid.json"] if g else []))
        out.append(e)
    return out


def failures():
    out = []
    for p in sorted((U / "fall" / "decide").glob("D*_grid.json")):
        g = _load(p)
        out.append(dict(id=g["id"], kind=g["row"].get("kind"), push_impulse_ns=round(g["row"]["push"][0] * g["row"]["push"][1], 1),
                        base_ok=g["base"]["ok"], base_reason=g["base"]["reason"], n_plans=g["n_plans"], recovered_plans=g["n_ok"],
                        status="provisional" if g["n_ok"] else "no recovery found under this family and budget",
                        evidence=[str(p.relative_to(U))]))
    return out


def controllers():
    """Balance controllers evaluated under the frozen rule (results/unified/fall/v6/<flags>/<split>_<dt>.json)."""
    out = {}
    for d in sorted((U / "fall" / "v6").glob("*/")):
        for p in sorted(d.glob("*.json")):
            j = _load(p)
            if j and "ok" in j and "n" in j:
                out.setdefault(d.name, {})[p.stem] = f"{j['ok']}/{j['n']}"
    return out


def dataset():
    recs = [j for p in (U / "learn" / "push").glob("*.json") if (j := _load(p)) and "ok" in j]
    if not recs:
        return None
    by = defaultdict(list)
    for j in recs:
        by[j["row"]["kind"]].append(j["ok"])
    bins = defaultdict(list)
    for j in recs:
        imp = j["row"]["push"][0] * j["row"]["push"][1]
        bins[int(imp // 5) * 5].append(j["ok"])
    return dict(n=len(recs), recovered=sum(j["ok"] for j in recs), reasons=dict(Counter(j["reason"] for j in recs)),
                by_kind={k: f"{sum(v)}/{len(v)}" for k, v in by.items()},
                by_impulse_ns={f"{k}-{k+5}": f"{sum(v)}/{len(v)}" for k, v in sorted(bins.items())},
                label="v5.1 outcome (executor), not physical recoverability")


def main():
    atlas = dict(controllers=controllers(), falls=falls(), ladder=ladder(), failures=failures(), dataset=dataset(),
                 bodies=_load(U / "learn" / "bodies" / "summary.json"), affordance=_load(U / "learn" / "affordance" / "baselines.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "atlas.json").write_text(json.dumps(atlas, indent=1, default=str))
    L = ["# Movement-capability atlas (G1, simulation) — campaign 2026-11-03", "",
         "Every entry is an observation on disk with its verification status. 'validated' = passes the primary run and both",
         "timestep tests under the frozen evaluator; nothing here is a structural-safety statement (links and stops unrated).", "",
         "## Falls from commit states (k2 family)", "", "| fall | J 1 ms | same-state 0.5 | pipeline 0.5 | contact order | status |", "|---|---|---|---|---|---|"]
    for f in atlas["falls"]:
        L.append(f"| {f['id']} | {f['J_1ms']} | {f['J_same_05']} | {f['J_pipeline_05']} | {' → '.join(f['contact_order'][:4])} | {f['status']} |")
    cols = sorted({k for v in atlas["controllers"].values() for k in v})
    L += ["", "## Balance controllers (frozen rule; split_dt -> recovered/total)", "", "| controller | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for c, v in atlas["controllers"].items():
        L.append(f"| {c} | " + " | ".join(v.get(k, "") for k in cols) + " |")
    L += ["", "## Positive-control ladder (settled stand, flat)", "", "| rung | N·s | v5.1 | PD oracle | decision oracle (recovered plans / plans) |", "|---|---|---|---|---|"]
    for e in atlas["ladder"]:
        d = e["decision_oracle"]
        L.append(f"| {e['id']} | {e['push_impulse_ns']} | {e['v51']} ({e['v51_reason']}) | {e['pd_oracle']} | {'-' if not d else f'{d[chr(114)+chr(101)+chr(99)+chr(111)+chr(118)+chr(101)+chr(114)+chr(101)+chr(100)+chr(95)+chr(112)+chr(108)+chr(97)+chr(110)+chr(115)]}/{d[chr(110)+chr(95)+chr(112)+chr(108)+chr(97)+chr(110)+chr(115)]}'} |")
    L += ["", "## v5.1 dev failures under the decision oracle", "", "| row | kind | N·s | unmodified policy | recovered plans / plans | status |", "|---|---|---|---|---|---|"]
    for e in atlas["failures"]:
        L.append(f"| {e['id']} | {e['kind']} | {e['push_impulse_ns']} | {e['base_reason']} | {e['recovered_plans']}/{e['n_plans']} | {e['status']} |")
    if atlas["dataset"]:
        ds = atlas["dataset"]
        L += ["", "## Push dataset (executor outcomes)", "", f"{ds['n']} trials, {ds['recovered']} recovered; by kind {ds['by_kind']}; by impulse {ds['by_impulse_ns']}", f"Label: {ds['label']}"]
    if atlas["affordance"]:
        a = atlas["affordance"]
        L += ["", "## Affordance baselines (held-out trials, grouped CV)", "", "| model | acc | AUC | Brier | FNR | FPR |", "|---|---|---|---|---|---|"]
        for k in ("margin", "logistic", "gbt", "mlp_ens"):
            if k in a and a[k].get("all"):
                m = a[k]["all"]; L.append(f"| {k} | {m['acc']} | {m['auc']} | {m['brier']} | {m['fnr']} | {m['fpr']} |")
        L.append(f"Label provenance: {a.get('label_provenance')}")
    if atlas["bodies"]:
        L += ["", "## Body discovery (hidden-parameter plants)", "", "See learn/bodies/README.md; one-step residual RMSE on unseen bodies and parameter R² in summary.json."]
    (OUT / "atlas.md").write_text("\n".join(L) + "\n")
    print("atlas:", len(atlas["falls"]), "falls,", len(atlas["ladder"]), "rungs,", len(atlas["failures"]), "failure rows,",
          "dataset", None if not atlas["dataset"] else atlas["dataset"]["n"])


if __name__ == "__main__":
    main()
