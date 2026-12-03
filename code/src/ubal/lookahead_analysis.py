"""Analysis of the lookahead branches: do post-contact features discriminate eventual recovery, and how does the
margin ranking compare with the best branch per state. Groups = prefix states (one case file each); any learned
comparison must split by group.

Usage: PYTHONPATH=src python -m ubal.lookahead_analysis
"""
import json
import sys
from collections import defaultdict

import numpy as np

from movement_law.paths import RESULTS

OUT = RESULTS / "unified" / "fall" / "lookahead"


def load():
    cases = []
    for p in sorted(OUT.glob("*.json")):
        try:
            cases.append(json.loads(p.read_text()))
        except Exception:
            pass
    return cases


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.all() or (~y).all():
        return None
    pos, neg = s[y], s[~y]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    cases = load()
    print(f"{len(cases)} decision states, {sum(len(c['branches']) for c in cases)} branches")
    print("state                  hold-margin  policy-pick  best-branch(ok)   #ok/#br  earliest-ok-step-T  margin-pick-ok")
    rows = []
    for c in cases:
        br = c["branches"]
        v = next((b["view"] for b in br if b["view"]), None)
        oks = [b for b in br if b["ok"]]
        # the policy's own pick: the foot with the larger margin if > hold (gate), else hold
        pick = None
        if v:
            best_side = max(v["per_foot"], key=lambda k: (v["per_foot"][k]["m"] if v["per_foot"][k]["m"] is not None else -9))
            pick = "hold" if (v["per_foot"][best_side]["m"] is None or v["per_foot"][best_side]["m"] <= v["m_hold"] + 0.03) else best_side
        pick_ok = None
        if pick is not None:
            if pick == "hold":
                pick_ok = any(b["ok"] for b in br if b["override"]["action"] == "hold")
            else:
                pick_ok = any(b["ok"] for b in br if b["override"]["action"] == "step" and b["override"]["swing"] == pick and b["override"]["dx"] == 0 and b["override"]["dy"] == 0 and abs(b["override"]["T"] - 0.25) < 1e-6)
        def nm(b):
            o = b["override"]; return "hold" if o["action"] == "hold" else f"{o['swing'][0]} dx{o['dx']:+.1f} dy{o['dy']:+.1f} T{o['T']}"
        best = min(oks, key=lambda b: b["post"]["v"]) if oks else None
        print(f"{c['id']:9s} @{c['t_dec']:<5} {v and round(v['m_hold'], 3)!s:>10}  {str(pick):10s}  {nm(best) if best else '-':22s} {len(oks):2d}/{len(br):2d}   "
              f"{'-' if not oks else min((b['override']['T'] for b in oks if b['override']['action']=='step'), default='hold')}   {pick_ok}")
        for b in br:
            o = b["override"]; p = b["post"]
            rows.append(dict(group=f"{c['id']}_{c['t_dec']}", ok=b["ok"], action=o["action"], T=o.get("T", 0), v=p["v"], L=p["L"],
                             m_hold=p["m_hold"] if p["m_hold"] is not None else -1.0, up=p["up"], pz=p["pz"],
                             m_view=(c and next((bb["view"]["m_hold"] for bb in br if bb["view"]), None)),
                             stop=b["families"]["stop_over_rating"]))
    y = [r["ok"] for r in rows]
    print("\npost-contact feature → eventual recovery (AUC over all branches; sign: higher value = more likely ok)")
    for k, sgn in (("v", -1), ("L", -1), ("m_hold", +1), ("up", +1), ("pz", +1), ("stop", -1)):
        a = auc(y, [sgn * r[k] for r in rows]); print(f"   {k:7s} AUC {a if a is None else round(a, 3)}")
    # within-state (grouped) discrimination: mean AUC over states with both outcomes
    g = defaultdict(list)
    for r in rows: g[r["group"]].append(r)
    print("within-state AUC (mean over states with both outcomes):")
    for k, sgn in (("v", -1), ("L", -1), ("m_hold", +1), ("up", +1)):
        vals = [auc([r["ok"] for r in rs], [sgn * r[k] for r in rs]) for rs in g.values()]
        vals = [x for x in vals if x is not None]
        print(f"   {k:7s} {round(float(np.mean(vals)), 3) if vals else None}  (n states {len(vals)})")
    print("ok rate by action:", {a: f"{sum(r['ok'] for r in rows if r['action']==a)}/{sum(1 for r in rows if r['action']==a)}" for a in ("hold", "step")},
          "| by swing T:", {T: f"{sum(r['ok'] for r in rows if r['T']==T)}/{sum(1 for r in rows if r['T']==T)}" for T in (0.25, 0.4)})


if __name__ == "__main__":
    main()
