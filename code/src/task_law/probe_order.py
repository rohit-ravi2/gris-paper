"""Exploratory task-law probe. Abstract transitions, not a physical claim.

Hidden from every planner except through execution:
  surface rule: B contaminates the pad unless K is already there. F breaks if it
  arrives bundled with anything. W changes nothing.
  mechanism rule: the pad is unprepared unless B is already there when K arrives.
  F and W are unchanged.

Expert traces, on six training layouts, are always W, then K, then F, then B,
never bundled. Touching W is superfluous. The expert is a simulated policy with
the surface rule, not a human demonstration.

What is compared, on eight held-out layouts:
  coordinate imitation copies the first demo's pickup coordinates.
  order imitation copies the demo item order and retargets.
  rules-only searches a fixed library with no demos. Bundle plans come first
  because they are fewer trips.
  induction keeps only the demo regularities that survive an ablation.
  A body that cannot bundle may say so before a trip is spent.
"""
import itertools
import json
import os
import sys

import numpy as np

ITEMS = ("W", "K", "F", "B")
GOAL = ("K", "F", "B")
TRAIN_SEEDS = (0, 1, 2, 3, 4, 5)
TEST_SEEDS = tuple(range(100, 108))
EXPERT = ("W", "K", "F", "B")


def layout(seed):
    rng = np.random.default_rng(seed)
    pos = {name: rng.uniform(-1.0, 1.0, size=2) for name in ITEMS}
    pos["pad"] = np.zeros(2)
    return pos


def travel(seq, pos):
    here = pos["pad"].copy()
    cost = 0.0
    for item in seq:
        cost += float(np.linalg.norm(pos[item] - here))
        cost += float(np.linalg.norm(pos["pad"] - pos[item]))
        here = pos["pad"].copy()
    return cost


def execute(seq, pos, rule, bundle=frozenset(), can_bundle=True):
    """One world execution. seq is the arrival order. bundle arrives together, first."""
    if bundle:
        if not can_bundle:
            return dict(ok=False, reason="infeasible", cost=0.0, spent=True)
        if "F" in bundle and len(bundle) > 1:
            return dict(ok=False, reason="broken", cost=travel(tuple(bundle), pos), spent=True)
        arrival = [tuple(sorted(bundle))] + [(x,) for x in seq if x not in bundle]
    else:
        arrival = [(x,) for x in seq]
    on_pad = []
    for group in arrival:
        for item in group:
            if item == "W":
                continue
            already = set(on_pad)
            if rule == "k_before_b" and item == "B" and "K" not in already:
                return dict(ok=False, reason="contaminated", cost=travel(seq, pos), spent=True)
            if rule == "b_before_k" and item == "K" and "B" not in already:
                return dict(ok=False, reason="unprepared", cost=travel(seq, pos), spent=True)
            on_pad.append(item)
    if set(GOAL) - set(on_pad):
        return dict(ok=False, reason="incomplete", cost=travel(seq, pos), spent=True)
    return dict(ok=True, reason="ok", cost=travel(seq, pos), spent=True)


def rules_library():
    """Fewer trips first. Within a length, alphabetical. No W: the goal does not name it."""
    items = tuple(sorted(GOAL))
    plans = [("bundle_all", tuple(sorted(items)), frozenset(items))]
    for pair in itertools.combinations(items, 2):
        rest = tuple(x for x in items if x not in pair)
        plans.append(("bundle_pair", tuple(sorted(pair)) + rest, frozenset(pair)))
    for perm in itertools.permutations(items):
        plans.append(("order", perm, frozenset()))
    return plans


def search_rules(pos, rule, budget, can_bundle=True, assess=False):
    """Blind search. assess=True skips a bundle the body has already refused, at no execution."""
    tried = []
    found = None
    for kind, seq, bundle in rules_library():
        if len(tried) >= budget:
            break
        if bundle and not can_bundle and assess:
            continue
        result = execute(seq, pos, rule, bundle, can_bundle=can_bundle)
        tried.append(dict(kind=kind, seq=list(seq), reason=result["reason"]))
        if result["ok"]:
            found = (seq, bundle)
            break
    return found, tried


def induce(demos, pos, rule, budget, can_bundle=True):
    """Ablate demo regularities. A regularity that still succeeds is not kept."""
    seq = tuple(demos[0])
    calls = []

    def spend(plan, tag, bundle=frozenset()):
        if len(calls) >= budget:
            return None
        result = execute(plan, pos, rule, bundle, can_bundle=can_bundle)
        calls.append(dict(tag=tag, seq=list(plan), reason=result["reason"], cost=result["cost"]))
        return result

    base = spend(seq, "demo")
    goal = set(GOAL)
    for item in list(seq):
        if item in goal:
            continue
        trial = tuple(x for x in seq if x != item)
        result = spend(trial, f"drop_{item}")
        if result is not None and result["ok"]:
            seq = trial
    pairs = [(a, b) for i, a in enumerate(seq) for b in seq[i + 1 :]]
    necessary = []
    for a, b in pairs:
        if len(calls) >= budget:
            break
        swapped = list(seq)
        i, j = swapped.index(a), swapped.index(b)
        swapped[i], swapped[j] = swapped[j], swapped[i]
        result = spend(tuple(swapped), f"swap_{a}_{b}")
        if result is None:
            break
        if not result["ok"]:
            # A swap that also inverts a constraint already marked necessary
            # does not identify this pair. The failure can belong to the earlier one.
            confounded = False
            for x, y in necessary:
                if swapped.index(x) > swapped.index(y):
                    confounded = True
            if not confounded:
                necessary.append((a, b))
    return dict(plan=seq, necessary=necessary, calls=calls, demo_ok=bool(base and base["ok"]))


def revise(plan, necessary, pos, rule, budget):
    """Flip one kept ordering constraint after the frozen plan fails."""
    calls = []
    first = execute(plan, pos, rule)
    calls.append(dict(tag="frozen", seq=list(plan), reason=first["reason"]))
    if first["ok"] or budget < 2:
        return (plan if first["ok"] else None), calls
    found = None
    for a, b in necessary:
        if len(calls) >= budget:
            break
        swapped = list(plan)
        if a not in swapped or b not in swapped:
            continue
        i, j = swapped.index(a), swapped.index(b)
        swapped[i], swapped[j] = swapped[j], swapped[i]
        result = execute(tuple(swapped), pos, rule)
        calls.append(dict(tag=f"flip_{a}_{b}", seq=swapped, reason=result["reason"]))
        if result["ok"]:
            found = tuple(swapped)
            break
    return found, calls


def score_plan(seq, seeds, rule, can_bundle=True):
    rows = []
    for seed in seeds:
        result = execute(seq, layout(seed), rule, can_bundle=can_bundle)
        rows.append(dict(seed=seed, ok=result["ok"], reason=result["reason"], cost=round(result["cost"], 4)))
    return rows


def coord_hits(demo_pos, seeds, tol=0.15):
    hits = []
    for seed in seeds:
        pos = layout(seed)
        miss = [name for name in GOAL if float(np.linalg.norm(pos[name] - demo_pos[name])) > tol]
        hits.append(dict(seed=seed, ok=not miss, missed=miss))
    return hits


def run():
    train_pos = {s: layout(s) for s in TRAIN_SEEDS}
    for seed, pos in train_pos.items():
        result = execute(EXPERT, pos, "k_before_b")
        if not result["ok"]:
            raise RuntimeError(f"expert failed on its own rule at seed {seed}: {result}")
    demo_fail = execute(EXPERT, train_pos[0], "b_before_k")
    if demo_fail["ok"]:
        raise RuntimeError("expert plan also succeeds after the mechanism flip")

    surface_pos = layout(TEST_SEEDS[0])
    mech_pos = surface_pos
    library = [
        dict(kind=k, seq=list(seq), bundle=sorted(b)) for k, seq, b in rules_library()
    ]
    out = dict(
        expert=list(EXPERT),
        note="abstract order world; expert is a privileged simulated policy, not a human trace",
        library=library,
        train_induction=induce([EXPERT] * len(TRAIN_SEEDS), train_pos[0], "k_before_b", budget=8),
    )
    out["train_induction"]["plan"] = list(out["train_induction"]["plan"])
    out["train_induction"]["necessary"] = [list(p) for p in out["train_induction"]["necessary"]]

    frozen = tuple(out["train_induction"]["plan"])
    necessary = [tuple(p) for p in out["train_induction"]["necessary"]]
    revised, rev_calls = revise(frozen, necessary, mech_pos, "b_before_k", budget=4)
    out["revision"] = dict(found=None if revised is None else list(revised), calls=rev_calls)

    out["tests"] = {}
    policies = {
        "order_imitation": EXPERT,
        "induction_frozen": frozen,
        "induction_revised": revised,
    }
    for name, seq in policies.items():
        if seq is None:
            out["tests"][name] = None
            continue
        out["tests"][name] = dict(
            surface=score_plan(seq, TEST_SEEDS, "k_before_b"),
            mechanism=score_plan(seq, TEST_SEEDS, "b_before_k"),
        )

    out["tests"]["coordinate_imitation"] = dict(
        tol_m=0.15,
        surface=coord_hits(train_pos[0], TEST_SEEDS),
        mechanism=coord_hits(train_pos[0], TEST_SEEDS),
    )

    budgets = {}
    for budget in (4, 5, 8, 12):
        for assess, can_bundle, tag in (
            (False, True, "can_bundle"),
            (True, False, "body_refuses_bundle"),
        ):
            found_s, tried_s = search_rules(surface_pos, "k_before_b", budget, can_bundle=can_bundle, assess=assess)
            found_m, tried_m = search_rules(mech_pos, "b_before_k", budget, can_bundle=can_bundle, assess=assess)
            key = f"{tag}_budget_{budget}"
            budgets[key] = dict(
                surface=None if found_s is None else list(found_s[0]),
                surface_tries=len(tried_s),
                surface_reasons=[t["reason"] for t in tried_s],
                mechanism=None if found_m is None else list(found_m[0]),
                mechanism_tries=len(tried_m),
                mechanism_reasons=[t["reason"] for t in tried_m],
            )
    out["rules_only"] = budgets

    def pack(rows):
        if rows is None:
            return None
        return dict(n=len(rows), n_ok=sum(1 for r in rows if r["ok"]),
                    mean_cost=None if not any(r["ok"] for r in rows)
                    else round(sum(r["cost"] for r in rows if r["ok"]) / sum(1 for r in rows if r["ok"]), 4))

    summary = {}
    for name, block in out["tests"].items():
        if name == "coordinate_imitation":
            summary[name] = dict(
                surface=pack([dict(ok=r["ok"], cost=0.0) for r in block["surface"]]),
                mechanism=pack([dict(ok=r["ok"], cost=0.0) for r in block["mechanism"]]),
            )
        else:
            summary[name] = dict(surface=pack(block["surface"]), mechanism=pack(block["mechanism"]))
    summary["rules_only"] = {
        k: dict(surface=v["surface"], mechanism=v["mechanism"],
                surface_tries=v["surface_tries"], mechanism_tries=v["mechanism_tries"])
        for k, v in budgets.items()
    }
    out["summary"] = summary
    return out


def main():
    wide = len(sys.argv) > 1 and sys.argv[1] == "wide"
    if wide:
        global ITEMS, GOAL, EXPERT
        ITEMS = ("W", "K", "F", "B", "P", "Q")
        GOAL = ("K", "F", "B", "P", "Q")
        EXPERT = ("W", "K", "F", "B", "P", "Q")
    out = run()
    text = json.dumps(out, indent=1)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    dest = os.path.join(root, "results", "generalize_auto", "probe_order_wide.json" if wide else "probe_order.json")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w") as f:
        f.write(text + "\n")
    print(json.dumps(out["summary"], indent=1))
    print("induction", out["train_induction"]["plan"], "necessary", out["train_induction"]["necessary"],
          "calls", len(out["train_induction"]["calls"]))
    print("revision", out["revision"]["found"], [c["reason"] for c in out["revision"]["calls"]])
    print("wrote", dest)


if __name__ == "__main__":
    main()
