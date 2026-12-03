"""BEHAVIOR-1K activities -> G1 wide-table tasks (engine.task_wide), run and graded on the G1 (2026-11-29, BEHAVIOR campaign).

An activity's BDDL problem (Stanford SVL, MIT; read from SRC, never copied into the repo) gives objects, an initial state and a goal.
This module GROUNDS the goal (forall over the declared instances, exists / forn / or resolved to one concrete choice, recorded) and
TRANSLATES each ground literal onto the wide world's goals:
    ontop(A, B)   B a fixture (table, counter, shelf, floor, ...)  -> A stands on the table          (['table', A] / start spot)
                  B a movable support (plate, tray, book, ...)    -> ['on', A, B]   (B = a base proxy)
    inside(A, B)  B a container (box, bin, basket, cabinet, ...)   -> ['in', A, B]   (B = an open bin region proxy)
    nextto / touching(A, B)                                        -> ['near', A, B]
    not inside / not ontop (take out / off)                        -> ['table', A]   (A starts on B)
Anything else (cooking, wiping, filling, folding, doors, ...) is OUT of this module's scope and is reported with the literal, so the
coverage map shows which activities the wide engine covers today and what blocks the rest.

PROXIES (labelled on every record; Rohit 2026-11-29: labelled proxy objects are acceptable on the first pass):
  * every movable becomes a certified pinch kind (2-4.2 cm blocks / a 2.5 cm cylinder), chosen by a coarse size class of its category
    name. Real objects are larger; the task logic, ordering, walking, grasp, carry and set-down are physical, the object scale is not.
  * containers are open bin regions (no doors, lids or drawers); movable supports are 4 cm base cubes; the house is one 1.2 m table
    (fixtures and rooms collapse onto it); objects on the floor start on the table (no floor pick on the G1: stated substitution).
usage: python -m movement_law.humanize.b1k_wide plan OUT.json            (translate + plan every activity; fast, no physics)
       python -m movement_law.humanize.b1k_wide run NAME DT OUT_DIR       (one activity in physics on the G1)"""
import os, re, glob, json, itertools, collections
from . import behavior as B

SRC = B.SRC
CAP = 3                   # objects per wide-world region

# ------------------------------------------------------------------ category roles (by name; the BDDL synset minus .n.NN)
FIXTURE = ("floor", "table", "countertop", "counter", "shelf", "desk", "bed", "sofa", "chair", "stool", "bench", "carpet", "rug",
           "lawn", "driveway", "sidewalk", "ground", "stove", "range", "sink_top", "windowsill", "bookcase", "nightstand", "dresser",
           "coffee_table", "pool_table", "workbench", "bar", "island", "mantel", "deck", "patio", "porch", "garden", "yard", "room",
           "wall", "door", "window", "electric_refrigerator", "refrigerator", "dishwasher", "washer", "dryer", "oven", "microwave",
           "toilet", "bathtub", "shower", "car", "truck", "agent", "ceiling", "stairs", "staircase", "fence", "lamp_post", "tree",
           "grill", "hot_tub", "pool", "piano", "fireplace", "radiator", "cabinet", "wardrobe", "closet", "drawer", "chest_of_drawers")
CONTAINER = ("box", "bin", "basket", "bag", "bucket", "bowl", "pot", "pan", "jar", "crate", "case", "carton", "can__of", "tray_box",
             "hamper", "trash_can", "ashcan", "wastebasket", "recycling", "cabinet", "drawer", "refrigerator", "dishwasher", "oven",
             "microwave", "sink", "tub", "tote", "backpack", "suitcase", "purse", "wallet", "envelope", "folder", "cooler", "pitcher",
             "mug", "cup", "glass", "vase", "planter", "pot_plant", "kettle", "teapot", "saucepan", "frying_pan", "casserole", "wok",
             "colander", "packing", "package", "container", "tupperware", "chest", "trunk", "drawer", "closet", "wardrobe", "shelf_unit",
             "washer", "dryer", "toy_box", "bookbag", "lunchbox", "pencil_case", "cookie_jar", "mailbox", "cubby")
SUPPORT = ("plate", "tray", "platter", "saucer", "napkin", "placemat", "mat", "cutting_board", "chopping_board", "book", "notebook",
           "magazine", "board", "lid", "coaster", "towel", "dish", "pallet", "baking_sheet", "cookie_sheet")
TINY = ("pen", "pencil", "key", "coin", "pill", "battery", "ring", "earring", "button", "nail", "screw", "die", "dice", "chip", "bead",
        "stamp", "sticker", "eraser", "clip", "pin", "tack", "candy", "bean", "nut", "seed", "lipstick", "usb", "toothpick", "cork")
ROUND = ("bottle", "can", "jar", "cup", "mug", "glass", "candle", "vase", "tube", "roll", "cylinder", "flashlight", "spray", "thermos",
         "shaker", "canister", "tumbler", "lotion", "shampoo", "soda", "beer", "wine", "battery")
FLAT = ("book", "notebook", "phone", "remote", "wallet", "card", "magazine", "folder", "laptop", "tablet", "envelope", "box", "brick",
        "block", "sponge", "soap", "bar", "package", "carton", "dvd", "cd", "game", "puzzle")


def cat(sym):
    return re.sub(r"\.n\.\d+.*$", "", re.sub(r"^\?", "", sym))


def has(name, words):
    return any(w == name or name.startswith(w + "_") or name.endswith("_" + w) or f"_{w}_" in name or name == w + "s" for w in words)


def proxy_kind(name):
    """Coarse size class of a movable's category -> a certified pinch kind (labelled proxy)."""
    if has(name, TINY): return "cube2"
    if has(name, ROUND): return "cyl25"
    if has(name, FLAT): return "block42"
    return "cube25" if len(name) % 2 else "cube"           # unknown: a 2.5 or 3 cm cube, deterministic by name


# ------------------------------------------------------------------ BDDL parse + grounding
def parse(path):
    tree, _ = B._parse(B._tokens(open(path).read()))
    sec = {}
    def walk(x):
        if isinstance(x, list):
            if x and isinstance(x[0], str) and x[0] in (":objects", ":init", ":goal"): sec[x[0]] = x[1:]
            for y in x: walk(y)
    walk(tree)
    objs = {}; toks = sec.get(":objects", []); i = 0; pend = []
    while i < len(toks):
        t = toks[i]
        if t == "-": c = toks[i + 1]; [objs.__setitem__(p, c) for p in pend]; pend = []; i += 2
        else: pend.append(t); i += 1
    init = [l for l in sec.get(":init", []) if isinstance(l, list)]
    goal = sec.get(":goal", [None])[0]
    return objs, init, goal


class Unsupported(Exception):
    pass


def ground(expr, objs, env=None, choose=None):
    """Ground goal -> list of (neg, pred, [instances]). forall expands; exists / forn / or take the first choice that the translator
    can express (choose(cands) picks; default: the first). Returns the literals that must all hold."""
    env = env or {}
    if not isinstance(expr, list) or not expr: return []
    h = expr[0]
    inst = lambda c: sorted(k for k, v in objs.items() if v == c)
    if h == "and": return [l for e in expr[1:] for l in ground(e, objs, env)]
    if h == "not":
        inner = ground(expr[1], objs, env)
        if len(inner) != 1: raise Unsupported("negated conjunction")
        n, p, a = inner[0]; return [(not n, p, a)]
    if h == "or":
        errs = []
        for e in expr[1:]:
            try: return ground(e, objs, env)
            except Unsupported as ex: errs.append(str(ex))
        raise Unsupported("or: " + "; ".join(errs))
    if h in ("forall", "exists", "forn", "forpairs", "fornpairs"):
        if h in ("forall", "exists"): var, c = expr[1][0], expr[1][2]; xs = inst(c)
        if h == "forall": return [l for x in xs for l in ground(expr[2], objs, {**env, var: x})]
        if h == "exists":
            if not xs: raise Unsupported(f"exists over empty {c}")
            bound = set(env.values()); xs = [x for x in xs if x not in bound] or xs
            return ground(expr[2], objs, {**env, var: xs[0]})              # the first free instance: a stricter goal than exists
        if h == "forn":
            n = int(expr[1][0]); var, c = expr[2][0], expr[2][2]; xs = inst(c)[:n]
            return [l for x in xs for l in ground(expr[3], objs, {**env, var: x})]
        if h in ("forpairs", "fornpairs"):
            off = 1 if h == "forpairs" else 2; n = int(expr[1][0]) if h == "fornpairs" else None
            (v1, _, c1), (v2, _, c2) = expr[off], expr[off + 1]; a, b = inst(c1), inst(c2)
            pairs = list(zip(a, b))[: n or None]
            return [l for x, y in pairs for l in ground(expr[off + 2], objs, {**env, v1: x, v2: y})]
    if h == "imply": raise Unsupported("imply")
    args = [env.get(a, a[1:] if a.startswith("?") and a[1:] in objs else a) for a in expr[1:] if isinstance(a, str)]
    return [(False, h, args)]


# ------------------------------------------------------------------ translation onto the wide world
def roles(objs, init, lits):
    fixtures = {a[1] for a in init if a[0] == "inroom"} | {k for k, v in objs.items() if has(cat(v), ("floor", "agent"))}
    containers = {a[1] for n, p, a in lits if p == "inside" and len(a) == 2} | {a[2] for a in init if a[0] == "inside" and len(a) == 3}
    return fixtures, containers


RELOC = ("ontop", "inside", "nextto", "touching")


def translate(name, path=None, only_reloc=False, preds=RELOC, rewrite=None, part=None):
    """-> dict (the activity on the wide world's terms) or raise Unsupported(reason).
    Places: every fixture (furniture, floor, rooms) and container is a REGION on the one table (fixture: a flat 'target' region,
    container: an open 'bin' region); a movable support (plate, tray, ...) is a 4 cm base cube. A literal whose start and goal map to
    the same place holds at the start under this abstraction and is dropped (recorded as vacuous); an activity left with no literal is
    VACUOUS_UNDER_PROXY (counted apart, never a pass)."""
    path = path or f"{SRC}/{name}/problem0.bddl"; objs, init, goal = parse(path)
    lits = ground(goal, objs); subs = set(); vacuous = []; goals = []; rel = []; movers = set(); other = []
    if rewrite is not None: lits, extra_subs = rewrite(lits, objs, init); subs |= set(extra_subs)
    if only_reloc:                       # segment mode (b1k_segments): the other literals are returned, not refused
        other = [l for l in lits if not (l[1] in RELOC and len(l[2]) == 2) and l[1] not in ("real", "future")]
        lits = [l for l in lits if l[1] in preds and len(l[2]) == 2]
        if not lits: return dict(name=name, goals=[], other=other, objs=objs, init=init)
    fixtures, containers = roles(objs, init, lits)
    def is_fix(o): return o in fixtures or (has(cat(objs.get(o, o)), FIXTURE) and o not in containers)
    def is_cont(o): o = str(o).split("#")[0]; return o in containers or has(cat(objs.get(o, o)), CONTAINER)
    start = {}                                                    # mover -> its start place (instance)
    for l in init:
        if l[0] in ("ontop", "inside") and len(l) == 3: start.setdefault(l[1], l[2])
    for neg, p, a in lits:
        if p in ("real", "future"): continue
        if len(a) != 2: raise Unsupported(f"{'not ' if neg else ''}{p}: arity {len(a)} (state literal, not a relocation)")
        x, y = a
        if x == y: raise Unsupported(f"{p} of an object with itself")
        if p in ("ontop", "inside") and not neg:
            if start.get(x) == y:
                vacuous.append(f"{p}({x},{y})"); continue
            movers.add(x)
            if p == "inside" or is_cont(y): goals.append(["in", x, y]); subs.add("container_as_open_bin")
            elif is_fix(y): goals.append(["in", x, y]); subs.add("fixture_as_table_region")
            else: goals.append(["on", x, y])
        elif p in ("nextto", "touching") and not neg: rel.append(["near", x, y]); movers.add(x)
        elif p in ("inside", "ontop") and neg:
            if start.get(x) != y: vacuous.append(f"not {p}({x},{y})"); continue
            goals.append(["in", x, f"out_of:{y}"]); movers.add(x); subs.add("take_out_to_a_region")
        elif p in ("nextto", "touching") and neg: rel.append(["apart", x, y]); movers.add(x)
        else:
            m = B.map_literal(neg, p, a); raise Unsupported(f"{'not ' if neg else ''}{p} (outside the wide engine: {m[0] if m else p})")
    # 'next to' a fixture (checkout, counter, shelf), or to one anchor three or more objects must stand next to, has no spot on the
    # table at the 6 cm relation clearance (the planner refused 22 BEHAVIOR activities so): it becomes a placement in that place's
    # flat region beside the anchor; labelled nextto_as_region
    n_near = collections.Counter(r_[2] for r_ in rel if r_[0] == "near")
    keep = []
    for r_ in rel:
        if r_[0] == "near" and r_[2] not in movers and (is_fix(r_[2]) or n_near[r_[2]] >= 3):
            goals.append(["in", r_[1], r_[2]]); subs.add("nextto_as_region")
        else: keep.append(r_)
    rel = keep
    if part == "placement": rel = []; movers = {g[1] for g in goals}            # mixed activity, first segment: placements (incl. converted next-to)
    elif part == "relations": goals = []; movers = {r_[1] for r_ in rel}         # second segment: the remaining spatial relations
    if goals and rel: raise Unsupported("mixed relation and placement goals (the wide engine runs one or the other)")
    goals = goals or rel
    if not goals and part == "relations": raise Unsupported("no relocation goal")
    rk_extra = {}; multi_base_to_region(goals, rk_extra, subs)       # before the CAP split: a support receiving 6 becomes 2 regions
    # a container / place that receives more than CAP objects becomes ceil(n / CAP) adjacent regions (objects assigned in turn: a
    # stricter goal than 'anywhere in it'); labelled. CAP = 3, the most a 12 x 8 cm wide-world region takes (bin3, 'no free spot' at 4)
    load = {}
    for g in goals:
        if g[0] == "in": load.setdefault(g[2], []).append(g)
    for r_, gs in load.items():
        if len(gs) > CAP:
            for i, g in enumerate(gs): g[2] = f"{r_}#{i // CAP}"
            subs.add("large_place_as_several_regions")
    if not goals: raise Unsupported("VACUOUS_UNDER_PROXY: every literal holds at the start once places collapse onto the table" if vacuous else "no relocation goal")
    targets = {g[2] for g in goals if g[0] in ("in", "on", "near", "apart")}
    if movers & ({t for t in targets if is_cont(t) or str(t).startswith("out_of:")} | {str(g[2]).split("#")[0] for g in goals if g[0] == "in"}):
        raise Unsupported("a container is itself moved (bin regions are not graspable)")
    regions = sorted({g[2] for g in goals if g[0] == "in"})
    bases = sorted({g[2] for g in goals if g[0] == "on"} - movers)
    anchors = sorted({g[2] for g in goals if g[0] in ("near", "apart")} - movers)
    st = {}
    for m in movers:
        s0 = start.get(m)
        if s0 in movers or s0 in bases: st[m] = ("on", s0)
        elif s0 is not None and (is_cont(s0) or is_fix(s0)): st[m] = ("region", s0)
        else: st[m] = ("table", None)
    mv = sorted(movers)
    return dict(name=name, other=other, objs=objs, init=init, movers=mv, regions=regions, bases=bases, anchors=anchors, goals=goals, start=st, vacuous=vacuous,
                subs=sorted(subs), kinds={o: proxy_kind(cat(objs[o])) for o in mv + anchors if o in objs},
                categories={o: cat(objs.get(o.split("#")[0], o.split(":")[-1].split("#")[0])) for o in mv + regions + bases + anchors}, n_lits=len(lits),
                region_kind={r: rk_extra.get(r) or ("target" if str(r).startswith("out_of:") or not is_cont(r) else "bin") for r in regions} |
                {s0: ("bin" if is_cont(s0) else "target") for k_, s0 in st.values() if k_ == "region"})


def multi_base_to_region(goals, region_kind, subs):
    """A receptacle object that receives more than one object (two vegetables onto a cutting board) cannot be a 4 cm base cube (the
    second set-down lands on the first object): it becomes a flat target region; labelled receptacle_as_region. In place."""
    c = collections.Counter(g[2] for g in goals if g[0] == "on")
    for g in goals:
        if g[0] == "on" and c[g[2]] > 1: g[0] = "in"; region_kind[g[2]] = "target"; subs.add("receptacle_as_region")


def _place_stacked(t, ids, objs, nid):
    """Objects that start on another mover, in support order (a comic on a magazine on a magazine). In place."""
    todo = [(m, p) for m, (k, p) in t["start"].items() if k == "on"]
    while todo:
        ready = [(m, p) for m, p in todo if p in ids]
        if not ready: raise Unsupported(f"{todo[0][0]} starts on {todo[0][1]}, which has no place on the table")
        for m, p in ready: objs.append(dict(id=nid(m), kind=t["kinds"][m], on=ids[p]))
        todo = [x for x in todo if x not in ready]


def _stack_xy(objs):
    """An object that starts on another (a taco on a plate) stands at its support's xy (the engine stacks it in z). In place."""
    by = {o["id"]: o for o in objs}
    def xy(o):
        if o.get("xy") is None and o.get("on") in by: o["xy"] = list(xy(by[o["on"]]))
        return o.get("xy")
    for o in objs: xy(o)


def layout(t, X0=0.0):
    """Wide-table spots along y (carries go toward +y): start regions and movers first, then bases / anchors, then goal regions.
    A mover that starts in a place that is not a goal region stands on the table near the start; one that starts in a goal region
    (take-out) starts inside it."""
    from engine import task_wide as TW
    y = TW.Y_LO + 0.02; objs = []; ids = {}; extra_regions = []
    def nid(o): ids[o] = f"o{len(ids)}"; return ids[o]
    def bump(d):
        nonlocal y
        y += d
        if y > TW.Y_HI - 0.02: raise Unsupported(f"table capacity: {len(t['movers'])} movers, {len(t['regions'])} regions, {len(t['bases'])} bases do not fit 1.07 m")
    starts_in = {}
    for m, (k, p) in t["start"].items():
        if k == "region": starts_in.setdefault(p, []).append(m)
    for r, ms in sorted(starts_in.items()):                      # start regions (e.g. a cabinet the towels come out of)
        if any(g[0] == "in" and g[2] == f"out_of:{r}" for g in t["goals"]) or r in t["regions"]:
            bump(0.07); c = round(y, 3); objs.append(dict(id=nid(r), kind="bin" if t["region_kind"].get(r, "bin") == "bin" else "target", xy=[X0, c]))
            for i, m in enumerate(ms):
                if len(ms) > 3: raise Unsupported(f"{len(ms)} objects start in one region (more than 3 spots)")
                objs.append(dict(id=nid(m), kind=t["kinds"][m], xy=[X0 + (-0.02 if i % 2 else 0.02) * (i > 0), round(c - 0.03 + 0.03 * i, 3)]))
            bump(0.06)
    for m in t["movers"]:
        if m in ids or t["start"][m][0] == "on": continue
        objs.append(dict(id=nid(m), kind=t["kinds"][m], xy=[X0, round(y, 3)])); bump(0.07)
    for b in t["bases"] + t["anchors"]:
        if b in ids: continue
        objs.append(dict(id=nid(b), kind="cube4" if b in t["bases"] else t["kinds"].get(b, "cube"), xy=[X0, round(y, 3)])); bump(0.08)
    bump(0.04)
    for r in t["regions"]:
        if r in ids: continue
        objs.append(dict(id=nid(r), kind=t["region_kind"][r], xy=[X0, round(y, 3)])); bump(0.13)
    _place_stacked(t, ids, objs, nid)
    goal = [[g[0]] + [ids[a] for a in g[1:]] for g in t["goals"]]
    _stack_xy(objs)
    return dict(name=f"b1k_{t['name']}", shape="behavior", world="wide", scene=dict(objects=objs), goal=goal,
                b1k=dict(activity=t["name"], ids={v: k for k, v in ids.items()}, categories=t["categories"], proxies=t["kinds"],
                         substitutions=t["subs"] + ["proxy_scale", "house_as_one_table"], vacuous_literals=t["vacuous"]))


def layout_v2(t, X0=0.0, sp=0.07):
    """Layout v2 (2026-11-29): grouped by destination so carries are short and the table keeps free relay spots.
    For each destination in turn (goal regions, bases, relation anchors): its table-start movers 7 cm apart, a 5 cm gap, the
    destination, a 6 cm free gap. Relation anchors stand 20 cm past their movers (a 'near' that already holds at the start would be
    vacuous) with a free 14 cm after them for the solver. Start regions (take-outs) come first. v1 batches keep `layout`."""
    from engine import task_wide as TW
    y = TW.Y_LO + 0.02; objs = []; ids = {}
    def nid(o): ids[o] = f"o{len(ids)}"; return ids[o]
    def bump(d):
        nonlocal y
        y += d
        if y > TW.Y_HI - 0.02: raise Unsupported(f"table capacity: {len(t['movers'])} movers, {len(t['regions'])} regions, {len(t['bases'])} bases do not fit 1.07 m")
    starts_in = {}
    for m, (k, p) in t["start"].items():
        if k == "region": starts_in.setdefault(p, []).append(m)
    for r, ms in sorted(starts_in.items()):
        if any(g[0] == "in" and g[2] == f"out_of:{r}" for g in t["goals"]) or r in t["regions"]:
            if len(ms) > 3: raise Unsupported(f"{len(ms)} objects start in one region (more than 3 spots)")
            bump(0.07); c = round(y, 3); objs.append(dict(id=nid(r), kind="bin" if t["region_kind"].get(r, "bin") == "bin" else "target", xy=[X0, c]))
            for i, m in enumerate(ms):
                objs.append(dict(id=nid(m), kind=t["kinds"][m], xy=[X0 + (-0.02 if i % 2 else 0.02) * (i > 0), round(c - 0.03 + 0.03 * i, 3)]))
            bump(0.08)
    dest_of = {}
    for g in t["goals"]: dest_of.setdefault(g[2], []).append(g[1])
    order = [d for d in t["regions"] + t["bases"] + t["anchors"] if d in dest_of]
    for d in order:
        rel = d in t["anchors"]
        for m in dest_of[d]:
            if m in ids or t["start"][m][0] == "on": continue
            objs.append(dict(id=nid(m), kind=t["kinds"][m], xy=[X0, round(y, 3)])); bump(sp)
        if d in ids: continue
        bump(0.20 if rel else 0.05 + (0.04 if d in t["regions"] else 0.0))
        kind = t["region_kind"][d] if d in t["regions"] else ("cube4" if d in t["bases"] else t["kinds"].get(d, "cube"))
        objs.append(dict(id=nid(d), kind=kind, xy=[X0, round(y, 3)])); bump((0.14 if rel else 0.06) + (0.06 if d in t["regions"] else 0.0))
    for m in t["movers"]:                                           # movers whose destination is another mover (stacks)
        if m in ids or t["start"][m][0] == "on": continue
        objs.append(dict(id=nid(m), kind=t["kinds"][m], xy=[X0, round(y, 3)])); bump(0.07)
    _place_stacked(t, ids, objs, nid)
    missing = [a for g in t["goals"] for a in g[1:] if a not in ids]
    if missing: raise Unsupported(f"no place for {missing[:3]}")
    goal = [[g[0]] + [ids[a] for a in g[1:]] for g in t["goals"]]
    _stack_xy(objs)
    return dict(name=f"b1k_{t['name']}", shape="behavior", world="wide", scene=dict(objects=objs), goal=goal,
                b1k=dict(activity=t["name"], layout=f"v2 sp={sp}", ids={v: k for k, v in ids.items()}, categories=t["categories"], proxies=t["kinds"],
                         substitutions=t["subs"] + ["proxy_scale", "house_as_one_table"], vacuous_literals=t["vacuous"]))


def all_names():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{SRC}/*/problem0.bddl"))


def plan_all(out):
    from engine import task_wide as TW
    rows = []
    for n in all_names():
        r = dict(activity=n)
        try:
            t = translate(n); spec = layout(t); r.update(spec=spec)
            p = TW.run_wide(spec, plan_only=True, verbose=False)
            r["planned"] = not p.get("error") and bool(p.get("plan")) and all(c.get("ok") for c in p.get("checks", [{"ok": False}]))    # plan_only: checks on the expected landings
            bad = next((s_ for s_ in p.get("steps", []) if not s_.get("ok", True)), None)
            r["plan_error"] = p.get("error") or (bad and f"{bad['pred']}: {'; '.join(map(str, bad['reasons'][:2]))}"); r["n_steps"] = len(p.get("steps", []))
            r["planned"] = r["planned"] and bad is None
            r["status"] = "PLANNED" if r["planned"] else "PLAN_REFUSED"
        except Unsupported as ex: r.update(status="VACUOUS_UNDER_PROXY" if str(ex).startswith("VACUOUS") else "OUT_OF_SCOPE", reason=str(ex))
        except Exception as ex: r.update(status="ERROR", reason=repr(ex)[:300])
        rows.append(r)
    json.dump(rows, open(out, "w"), indent=1, default=float)
    import collections
    print(json.dumps(collections.Counter(r["status"] for r in rows)), flush=True)
    return rows


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "plan": plan_all(sys.argv[2])
    elif sys.argv[1] == "run":
        from engine import task_wide as TW
        from engine.task_ir import _drop_plant_cache
        import time
        n, dt, out = sys.argv[2], float(sys.argv[3]), sys.argv[4]; os.makedirs(out, exist_ok=True)
        t = translate(n); spec = layout(t); _drop_plant_cache(); t0 = time.time()
        try: r = TW.run_wide(spec, dt, seed=0, verbose=False)
        except Exception as ex: r = dict(ok=False, error=repr(ex)[:300])
        r.update(spec=spec, wall_s=round(time.time() - t0, 1)); json.dump(r, open(f"{out}/{n}_{dt:g}.json", "w"), default=float, indent=1)
        fail = next((s_ for s_ in r.get("steps", []) if not s_["ok"]), None)
        print("B1K", n, "ok", r.get("ok"), "steps", len(r.get("steps", [])), "wall", r["wall_s"], "fail", (fail and (fail["pred"], fail["reasons"][:2])) or r.get("error"), flush=True)
