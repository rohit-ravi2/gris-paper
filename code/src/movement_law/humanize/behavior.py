"""BEHAVIOR-1K (Stanford SVL, MIT) activities -> the humanizing layer. An activity's BDDL :goal is a conjunction of ground literals
(with forall / exists / forn / forpairs quantifiers over object categories). Each literal is an EFFECT on the world; this maps it to
the framework's effect family and skill, the way human-demo-goal/v0 maps a demo's object displacement. Nothing reads a demonstration's
actuation; the body plans from its own spec.

Literal -> (family, skills, status):
  status SKILL       a registered skill produces this effect (the attempts ladder decides FULL / PARTIAL on a body)
  status PARTIAL     the motion is a registered skill but part of the effect is not modelled (stated in `note`)
  status PHYSICS_GAP the effect is a material state change the simulator does not model (cooking, freezing, slicing, fire, ...)
An activity is COMPOSABLE when every literal is SKILL, PARTIAL_ONLY when every literal is at least PARTIAL, else BLOCKED (listing
the gaps). Order of execution (e.g. open the cabinet before placing inside it, close it after) is derived from the literals.
Raw definitions stay outside the repo: /mnt/ssd4tb/behavior/src/b1k/bddl3/bddl/activity_definitions/<activity>/problem0.bddl."""
import os, re, glob, json, collections

SRC = "/mnt/ssd4tb/behavior/src/b1k/bddl3/bddl/activity_definitions"

# substances whose removal is a wipe (not covered ?x ?dust) vs. whose application is a transfer (covered ?x ?salt)
_DIRT = ("dust", "stain", "dirt", "mud", "debris", "grime", "mold", "rust", "crumb", "lint", "soot", "scum", "residue", "sand", "ash", "spot")
_GRANULAR = ("salt", "sugar", "flour", "pepper", "seed", "rice", "sand", "soil", "fertilizer", "powder", "cinnamon", "bean", "coffee", "grain",
             "chlorine", "chemical", "detergent", "mulch", "gravel", "cereal", "oat", "spice", "kibble", "food", "ice")
_LIQUID = ("water", "juice", "milk", "oil", "sauce", "wine", "paint", "soap", "liquid", "tea", "lemonade", "vinegar", "bleach", "syrup", "beer", "cola", "soda")

_MAP = {   # predicate -> (family, skills, status, note) for the POSITIVE literal; negatives below
    "ontop":    ("relocate:object", ("pick_place", "cage_pick_place"), "SKILL", ""),
    "nextto":   ("relocate:object", ("pick_place", "cage_pick_place"), "SKILL", ""),
    "under":    ("relocate:object", ("pick_place",), "SKILL", ""),
    "inside":   ("relocate:object:enclosure", ("shelf_place", "pick_place"), "SKILL", ""),
    "touching": ("relocate:object", ("pick_place", "push_object"), "SKILL", ""),
    "attached": ("assemble", ("ring_over_peg",), "PARTIAL", "attachment modelled as a ring-over-peg insertion"),
    "open":     ("constrained_rotation:door", ("open_door", "slide_rail"), "SKILL", ""),
    "toggled_on": ("actuate:button", ("press_button", "mm_press_button"), "SKILL", ""),
    "folded":   ("deform:cloth:fold", ("cloth_fold",), "PARTIAL", "cloth fold: physics probe only (mocap palms); no robot controller yet"),
    "unfolded": ("deform:cloth:unfold", ("cloth_fold",), "PARTIAL", "cloth unfold: not built"),
    "draped":   ("deform:cloth:drape", ("pick_place",), "PARTIAL", "drape as a cloth pick-place; drape shape not checked"),
    "overlaid": ("deform:cloth:drape", ("pick_place",), "PARTIAL", "overlay as a cloth pick-place"),
    "contains": ("transfer:granular", ("shovel_dig_cage", "scoop"), "SKILL", ""),
    "filled":   ("transfer:liquid", ("scoop",), "PARTIAL", "liquid modelled as grains (no fluid)"),
    "covered":  ("transfer:granular:apply", ("scoop", "shovel_dig_cage"), "PARTIAL", "applying a substance as grains"),
    "saturated": ("soak", (), "PHYSICS_GAP", "absorption not modelled"),
    "cooked":   ("state:thermal", (), "PHYSICS_GAP", "cooking"), "hot": ("state:thermal", (), "PHYSICS_GAP", "heating"),
    "frozen":   ("state:thermal", (), "PHYSICS_GAP", "freezing"), "on_fire": ("state:thermal", (), "PHYSICS_GAP", "fire"),
    "broken":   ("state:fracture", (), "PHYSICS_GAP", "fracture"), "sliced": ("state:cut", (), "PHYSICS_GAP", "slicing"),
    "diced":    ("state:cut", (), "PHYSICS_GAP", "dicing"), "real": None, "future": None,
}
_NEG = {   # NOT predicate -> mapping
    "open":       ("constrained_rotation:door:close", ("open_door", "slide_rail"), "SKILL", "close = the open motion reversed"),
    "toggled_on": ("actuate:button", ("press_button", "mm_press_button"), "SKILL", "switch off"),
    "inside":     ("relocate:object", ("pick_place", "pick_from_clutter"), "SKILL", "take out"),
    "ontop":      ("relocate:object", ("pick_place",), "SKILL", "take off"),
    "folded":     ("deform:cloth:unfold", ("cloth_fold",), "PARTIAL", "unfold: not built"),
    "attached":   ("separate", ("unstack", "unscrew_cap"), "PARTIAL", "detach as a lift-off / unscrew"),
    "contains":   ("transfer:granular", ("shovel_dig_cage", "scoop"), "SKILL", "empty out"),
    "filled":     ("transfer:liquid", ("scoop",), "PARTIAL", "empty (grains)"),
    "nextto":     ("relocate:object", ("pick_place",), "SKILL", "move apart"),
    "touching":   ("relocate:object", ("pick_place",), "SKILL", "move apart"),
    "under":      ("relocate:object", ("pick_place",), "SKILL", "take out from under"),
    "draped":     ("relocate:object", ("pick_place",), "SKILL", "take the cloth off"),
    "overlaid":   ("relocate:object", ("pick_place",), "SKILL", "take the cloth off"),
    "unfolded":   ("deform:cloth:fold", ("cloth_fold",), "PARTIAL", "fold: probe only"),
    "saturated":  ("dry", (), "PHYSICS_GAP", "drying"), "cooked": ("state:thermal", (), "PHYSICS_GAP", "un-cooking"),
    "frozen":     ("state:thermal", (), "PHYSICS_GAP", "thawing"), "hot": ("state:thermal", (), "PHYSICS_GAP", "cooling"),
    "broken":     ("state:fracture", (), "PHYSICS_GAP", "repair"), "on_fire": ("state:thermal", (), "PHYSICS_GAP", "extinguishing"),
}


def _tokens(s):
    return re.findall(r"\(|\)|[^\s()]+", re.sub(r";.*", "", s))


def _parse(tok, i=0):
    out = []
    while i < len(tok):
        t = tok[i]
        if t == "(":
            sub, i = _parse(tok, i + 1); out.append(sub)
        elif t == ")": return out, i + 1
        else: out.append(t); i += 1
    return out, i


def goal_of(path):
    tree, _ = _parse(_tokens(open(path).read()))
    def find(x):
        if isinstance(x, list):
            if x and x[0] == ":goal": return x[1] if len(x) > 1 else None
            for y in x:
                r = find(y)
                if r is not None: return r
        return None
    return find(tree)


def literals(expr, neg=False, quant=""):
    """Flatten the goal into (negated, predicate, args, quantifier context)."""
    if not isinstance(expr, list) or not expr: return []
    h = expr[0]
    if h in ("and", "or"): return [l for e in expr[1:] for l in literals(e, neg, quant)]
    if h == "not": return literals(expr[1], not neg, quant)
    if h in ("forall", "exists", "forn", "forpairs", "fornpairs"):
        body = expr[-1]; return literals(body, neg, quant or h)
    if h in ("imply",): return literals(expr[-1], neg, quant)
    if isinstance(h, str): return [(neg, h, [a for a in expr[1:] if isinstance(a, str)], quant)]
    return []


def _cat(arg): return re.sub(r"^\?|\.n\.\d+.*$", "", arg)


def map_literal(neg, pred, args):
    if pred in ("real", "future"): return None
    if pred == "covered" and len(args) >= 2:
        sub = _cat(args[1])
        if any(k in sub for k in _DIRT):
            return ("sustained_force:sliding", ("wipe",), "SKILL", f"remove {sub}") if neg else ("soil", (), "PHYSICS_GAP", f"apply {sub}")
        if any(k in sub for k in _LIQUID): return ("transfer:liquid", ("scoop",), "PARTIAL", f"{'remove' if neg else 'apply'} {sub} (liquid as grains)")
        if any(k in sub for k in _GRANULAR): return ("transfer:granular", ("shovel_dig_cage", "scoop"), "SKILL" if not neg else "PARTIAL", f"{'remove' if neg else 'apply'} {sub}")
        return ("transfer:granular:apply", ("scoop",), "PARTIAL", f"{'remove' if neg else 'apply'} {sub}")
    if neg: r = _NEG.get(pred)
    else: r = _MAP.get(pred)
    if r is None: return ("unmapped", (), "PHYSICS_GAP", f"{'not ' if neg else ''}{pred}: no mapping")
    return r


def activity(path):
    name = os.path.basename(os.path.dirname(path)); g = goal_of(path)
    rows = []
    for neg, pred, args, q in literals(g):
        r = map_literal(neg, pred, args)
        if r is None: continue
        fam, skills, st, note = r
        rows.append(dict(literal=("not " if neg else "") + pred, args=[_cat(a) for a in args], quant=q, family=fam, skills=list(skills), status=st, note=note))
    sts = {r["status"] for r in rows}
    status = "COMPOSABLE" if rows and sts == {"SKILL"} else "PARTIAL_ONLY" if rows and "PHYSICS_GAP" not in sts else "BLOCKED"
    # execution order: opening precedes placing inside, closing follows it
    order = sorted(range(len(rows)), key=lambda i: (0 if rows[i]["literal"] == "open" else 2 if rows[i]["literal"] == "not open" else 1))
    gaps = sorted({r["note"] or r["literal"] for r in rows if r["status"] == "PHYSICS_GAP"})
    if not rows: gaps = ["object transformation (the goal is new objects made by cutting / cooking / mixing)"]
    return dict(activity=name, status=status, steps=[rows[i] for i in order], gaps=gaps)


def coverage(src=SRC):
    acts = [activity(p) for p in sorted(glob.glob(f"{src}/*/problem0.bddl"))]
    c = collections.Counter(a["status"] for a in acts)
    lit = collections.Counter((s["literal"], s["status"]) for a in acts for s in a["steps"])
    gaps = collections.Counter(g for a in acts if a["status"] == "BLOCKED" for g in a["gaps"])
    fams = collections.Counter(s["family"] for a in acts for s in a["steps"])
    return dict(n=len(acts), status=dict(c), literal_status=[(k[0], k[1], v) for k, v in lit.most_common()], blocking_gaps=gaps.most_common(15),
                families=fams.most_common(), activities=acts)


if __name__ == "__main__":
    import sys
    r = coverage(); out = sys.argv[1] if len(sys.argv) > 1 else None
    if out: json.dump(r, open(out, "w"), indent=1)
    print(json.dumps({k: r[k] for k in ("n", "status", "blocking_gaps")}, indent=1))
