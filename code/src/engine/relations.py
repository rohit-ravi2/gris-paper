"""Spatial-relation goals (2026-11-22, Mac session; RELATIONS_EXPECTATIONS.md). Relations between objects standing on the wide table,
compiled to set-down spots that the existing place executor reaches (a set-down onto a table spot, precision 2 cm), so execution,
recovery and the checks reuse the wide world unchanged. Coordinates: task_wide's table frame (x across, y along the table; the robot's
left is +y); at() takes (x, y) relative to the nominal pick spot, like the generators' xy.
  near(a, b, d=NEAR_D)        a's centre within d of b's (0.10; the solver aims inside 0.08)
  left_of(a, b, gap=GAP)      a at least gap further along +y than b, |dx| <= LR_DX      right_of: along -y
  row(a, b, c, ...)           a line along y in the order given, spacing ROW_GAP +- ROW_TOL, |dx| <= ROW_TOL of a's
  at(a, x, y)                 a within AT_TOL of nominal + (x, y)
  apart(a, b, d=APART_D)      centres at least d apart
Every relation also needs its objects standing on the table top. Movers: the first argument of near/left_of/right_of/at/apart, and
every row member after the first; anchors stay. solve() places movers one by one in dependency order on candidate spots (the plans' x
band, 1 cm grid along the usable table), each at the reachable spot nearest its current position that meets its relations with margins
and keeps CLEAR from every other object's final or current spot; a mover whose relations already hold stays put. Unsolvable sets are
refused with the reason, never relaxed."""
import numpy as np

RELATIONS = ("near", "left_of", "right_of", "row", "at", "apart")
NEAR_D, GAP, LR_DX, ROW_GAP, ROW_TOL, AT_TOL, APART_D = 0.10, 0.06, 0.04, 0.07, 0.01, 0.02, 0.15
Z_TOL = 0.01
CLEAR = 0.06            # m: a solved spot keeps this from every other object (task_ir.SPOT_GAP)
X_BAND = 0.02           # m: candidate spots within the plans' x band about the nominal line
MARGIN = dict(near=0.02, left_of=0.01, right_of=0.01, row=0.016, at=0.015, apart=0.02)     # solver margins (the check stays the stated rule)


def is_relational(spec):
    return any(g[0] in RELATIONS for g in spec.get("goal", []))


def _args(g):
    """(object ids, numbers) of a relation goal."""
    ids = [x for x in g[1:] if isinstance(x, str)]; nums = [float(x) for x in g[1:] if not isinstance(x, str)]
    return ids, nums


def validate(spec):
    ids = {o["id"] for o in spec["scene"]["objects"]}; errs = []
    for g in spec["goal"]:
        if g[0] not in RELATIONS: continue
        o, n = _args(g)
        need = dict(near=(2, (0, 1)), left_of=(2, (0, 1)), right_of=(2, (0, 1)), at=(1, (2,)), apart=(2, (0, 1)))
        if g[0] == "row":
            if len(o) < 2 or n: errs.append(f"{g}: row needs two or more objects and no numbers")
        elif len(o) != need[g[0]][0] or len(n) not in need[g[0]][1]: errs.append(f"{g}: expects {need[g[0]][0]} objects and {need[g[0]][1]} numbers")
        errs += [f"{g}: unknown object {x}" for x in o if x not in ids]
    return errs


def movers(g, row_free=False):
    """The objects g moves: the first argument, or every row member after the first (all of them when row_free: the row may be built
    anywhere, its first member moving too)."""
    o, _ = _args(g)
    return (o if row_free else o[1:]) if g[0] == "row" else o[:1]


def check(g, world, half, top, nom=None, margin=0.0):
    """The end-of-run rule of relation g on world {id: centre} (task frame). margin > 0 tightens it (the solver's targets)."""
    from engine import task_wide as TW
    nom = TW.nominal("right") if nom is None else nom; o, n = _args(g); P = {k: np.asarray(world[k], float) for k in o}
    on_t = all(abs(float(P[k][2]) - top - half(k)) < Z_TOL for k in o)
    if g[0] == "near":
        d = n[0] if n else NEAR_D; v = float(np.linalg.norm(P[o[0]][:2] - P[o[1]][:2])); ok = v <= d - margin; out = dict(dist_mm=round(1000*v, 1))
    elif g[0] in ("left_of", "right_of"):
        gap = n[0] if n else GAP; sg = 1.0 if g[0] == "left_of" else -1.0; dy = sg*float(P[o[0]][1] - P[o[1]][1]); dx = abs(float(P[o[0]][0] - P[o[1]][0]))
        ok = dy >= gap + margin and dx <= LR_DX - margin/2; out = dict(dy_mm=round(1000*dy, 1), dx_mm=round(1000*dx, 1))
    elif g[0] == "row":
        ys = [float(P[k][1]) for k in o]; xs = [float(P[k][0]) for k in o]; sp = np.diff(ys)
        ok = bool(np.all(np.abs(sp - ROW_GAP) <= ROW_TOL - margin/2)) and max(abs(x - xs[0]) for x in xs) <= ROW_TOL - margin/2
        out = dict(spacing_mm=np.round(1000*sp, 1).tolist())
    elif g[0] == "at":
        v = float(np.linalg.norm(P[o[0]][:2] - (np.asarray(nom, float) + np.array(n[:2])))); ok = v <= AT_TOL - margin; out = dict(off_mm=round(1000*v, 1))
    elif g[0] == "apart":
        d = n[0] if n else APART_D; v = float(np.linalg.norm(P[o[0]][:2] - P[o[1]][:2])); ok = v >= d + margin; out = dict(dist_mm=round(1000*v, 1))
    else: raise ValueError(g)
    return dict(pred=g, ok=bool(ok and on_t), on_table=on_t, **out)


def candidates(nom):
    from engine import task_wide as TW
    ys = np.arange(nom[1] + TW.TABLE_Y_REL[0] + 0.03, nom[1] + TW.TABLE_Y_REL[1] - 0.03 + 1e-9, 0.01)
    xs = [nom[0] + dx for dx in np.arange(-X_BAND, X_BAND + 1e-9, 0.01) if nom[0] + dx >= TW.TABLE_X_MIN]
    return np.array([[x, y] for y in ys for x in xs])


def solve(spec, nom, top=0.64, half=None, order=None, row_free=False):
    """dict(targets={mover: xy (task frame)}, order=[movers placed], why=None or the refusal). order: the movers' placement order
    (default: dependency, then nearest first); a row member is always placed after the members before it. row_free: rows move as a
    whole (their first member too)."""
    from engine import task_wide as TW
    half = half or (lambda k: TW.half_z(objs[k]["kind"]))
    objs = {o["id"]: o for o in spec["scene"]["objects"]}
    cur = {k: np.array([nom[0] + o["xy"][0], nom[1] + o["xy"][1], top + TW.half_z(o["kind"])]) for k, o in objs.items() if "size" in TW.CATALOG[o["kind"]]}
    goals = [g for g in spec["goal"] if g[0] in RELATIONS]
    mv = []
    for g in goals:
        for k in movers(g, row_free):
            if k not in mv: mv.append(k)
    rel_of = {k: [g for g in goals if k in movers(g, row_free)] for k in mv}
    def deps(k):     # other movers its relations refer to (their final spot is needed first)
        return {x for g in rel_of[k] for x in _args(g)[0] if x != k and x in mv and (g[0] != "row" or _args(g)[0].index(x) < _args(g)[0].index(k))}
    if order is None:
        order, left = [], list(mv)
        while left:
            ready = [k for k in left if deps(k) <= set(order)]
            if not ready: return dict(targets={}, order=[], why=f"cyclic relations among {left}")
            k = min(ready, key=lambda k: float(np.hypot(*objs[k]["xy"]))); order.append(k); left.remove(k)
    else:
        order = list(order)
        if sorted(order) != sorted(mv): return dict(targets={}, order=[], why=f"order {order} is not the movers {mv}")
        for g in goals:
            if g[0] == "row":
                o = [x for x in _args(g)[0] if x in mv]
                if [x for x in order if x in o] != o: return dict(targets={}, order=order, why=f"order {order} breaks the row {g}")
    fin = {k: v.copy() for k, v in cur.items()}; targets = {}; C = candidates(nom); fixed = set(cur) - set(mv)
    for k in order:
        if all(check(g, fin, half, top, nom, margin=MARGIN.get(g[0], 0.0))["ok"] for g in rel_of[k]): fixed.add(k); continue      # already holds
        others = [j for j in cur if j != k]; best = None
        exact = []       # a row member's exact spot: the member before it + ROW_GAP along y, on the first member's line
        for g in rel_of[k]:
            o = _args(g)[0]
            if g[0] == "row" and o.index(k) > 0 and all(x in fixed for x in o[:o.index(k)]): exact.append(np.array([fin[o[0]][0], fin[o[o.index(k) - 1]][1] + ROW_GAP]))
            if g[0] == "at": exact.append(np.asarray(nom, float)[:2] + np.array(_args(g)[1][:2]))
        for c in exact + sorted(C, key=lambda c: (float(np.linalg.norm(c - cur[k][:2])), abs(float(c[0] - nom[0])))):
            if any(float(np.linalg.norm(c - fin[j][:2])) < CLEAR for j in others): continue
            if any(float(np.linalg.norm(c - cur[j][:2])) < CLEAR for j in others if j not in fixed): continue     # an unplaced mover's start
            trial = dict(fin); trial[k] = np.array([c[0], c[1], top + half(k)])
            if all(check(h, trial, half, top, nom, margin=MARGIN.get(h[0], 0.0))["ok"] for h in (_partial(g, fixed, k) for g in rel_of[k]) if h is not None):
                best = c; break
        if best is None: return dict(targets=targets, order=order, why=f"no spot for {k} meets {rel_of[k]} with {CLEAR*100:.0f} cm clearance")
        targets[k] = [round(float(best[0]), 4), round(float(best[1]), 4)]; fin[k] = np.array([best[0], best[1], top + half(k)]); fixed.add(k)
    for g in goals:      # every relation must hold on the solved scene (a row's members are placed in turn)
        if not check(g, fin, half, top, nom)["ok"]: return dict(targets=targets, order=order, why=f"{g} does not hold on the solved spots")
    return dict(targets=targets, order=[k for k in order if k in targets], why=None)


def _partial(g, fixed, k):
    """The part of relation g that can be checked when k is placed: the whole relation once every other object in it is fixed; for a
    row, the members up to k when all before it are fixed (so each member is placed relative to the ones before); else None."""
    o, _ = _args(g)
    if g[0] == "row":
        i = o.index(k); pre = o[:i]
        return ["row"] + o[:i + 1] if pre and all(x in fixed for x in pre) else None
    return g if all(x in fixed or x == k for x in o) else None


MAX_SOLUTIONS = 12


def solutions(spec, nom, top=0.64):
    """Distinct (spots, execution order) pairs in preference order. Spots: the default solution (anchored rows), then rows moved as a
    whole. Orders of the same spots: the solver's, then far-first (the mover whose spot lies furthest along its carry first, so later
    ones stop short of objects already set down instead of passing them), then the rest; an order is kept only when no mover sets down
    within CLEAR of another mover's start before that one has left. The planner takes the first it can plan: a valid solution can still
    need a relay chain past objects it put in the way (row3: two set-down objects on the carry line). At most MAX_SOLUTIONS."""
    import itertools
    from engine import task_wide as TW
    objs = {o["id"]: o for o in spec["scene"]["objects"]}; out, seen = [], set()
    start = lambda k: np.array([nom[0] + objs[k]["xy"][0], nom[1] + objs[k]["xy"][1]])
    def valid(order, T):
        return all(float(np.linalg.norm(np.asarray(T[k]) - start(j))) >= CLEAR - 1e-9 for i, k in enumerate(order) for j in order[i + 1:])
    def ahead(k, T):        # the spot's position along the mover's own carry direction (+y carries: larger y is further ahead)
        sg = float(np.sign(np.asarray(T[k])[1] - start(k)[1])) or 1.0; return sg*float(T[k][1])
    for rf in (False, True):
        base = solve(spec, nom, top, row_free=rf)
        if base["why"] is not None: continue
        T = base["targets"]; mv = [k for k in base["order"] if k in T]
        far = sorted(mv, key=lambda k: -ahead(k, T))
        orders = [mv, far] + ([list(p) for p in itertools.permutations(mv)] if len(mv) <= 4 else [])
        for o in orders:
            key = (tuple(o), tuple(sorted((k, tuple(v)) for k, v in T.items())))
            if key in seen or not valid(o, T): continue
            seen.add(key); out.append(dict(base, order=list(o), row_free=rf))
            if len(out) >= MAX_SOLUTIONS: return out
    return out


def json_key(sol):
    return (tuple(sol.get("order", [])), tuple(sorted((k, tuple(v)) for k, v in sol.get("targets", {}).items())))


def compile_steps(spec, nom, top=0.64, i=0):
    """Place steps for the movers of solution i onto '@spot' at their solved spots (in its order), each carrying the first relation it
    serves as pred. Raises ValueError with the solver's reason when no solution exists (or i is past the last)."""
    errs = validate(spec)
    if errs: raise ValueError("; ".join(errs))
    sols = solutions(spec, nom, top)
    if not sols: raise ValueError(solve(spec, nom, top)["why"] or "no solution")
    if i >= len(sols): raise ValueError(f"relation solution {i} of {len(sols)}")
    sol = sols[i]; goals = [g for g in spec["goal"] if g[0] in RELATIONS]
    return [dict(executor="place", obj=k, onto="@spot", pred=list(next(g for g in goals if k in movers(g, sol["row_free"]))), _tgt=sol["targets"][k], spot=True)
            for k in sol["order"] if k in sol["targets"]]


# ------------------------------------------------------------------ generator wide5 (dev seeds; registered in task_wide.GENERATORS)
WIDE5_SHAPES = ("near_pair", "left_right", "row3", "at_spot", "apart", "chain")


def gen_task_wide5(k, seed=0):
    """A relation task never seen: shape, kinds and positions drawn from [seed, 7105, k]; objects 6 cm apart inside the x band."""
    from engine import task_wide as TW
    rng = np.random.default_rng([seed, 7105, k]); shape = WIDE5_SHAPES[k % len(WIDE5_SHAPES)]; kinds = ["cube", "cube25", "cube2"]; taken = []
    def draw(ylo, yhi):
        for _ in range(400):
            xy = [round(float(rng.uniform(-0.015, 0.015)), 3), round(float(rng.uniform(ylo, yhi)), 3)]
            if all((xy[0] - t[0])**2 + (xy[1] - t[1])**2 >= 0.06**2 for t in taken): taken.append(xy); return xy
        raise RuntimeError("no free spot")
    kind = lambda: str(rng.choice(kinds)); objs = []; goal = []
    if shape == "near_pair":
        objs = [dict(id="p0", kind=kind(), xy=draw(-0.40, -0.10)), dict(id="anchor", kind=kind(), xy=draw(0.10, 0.50))]; goal = [["near", "p0", "anchor"]]
    elif shape == "left_right":
        a = draw(0.0, 0.30); b = draw(-0.30, a[1] - 0.07)
        objs = [dict(id="p0", kind=kind(), xy=b), dict(id="p1", kind=kind(), xy=a)]; goal = [["left_of", "p0", "p1"]]
    elif shape == "row3":
        objs = [dict(id="a", kind=kind(), xy=draw(0.0, 0.25)), dict(id="b", kind=kind(), xy=draw(-0.40, -0.05)), dict(id="c", kind=kind(), xy=draw(-0.40, -0.05))]
        goal = [["row", "a", "b", "c"]]
    elif shape == "at_spot":
        p = draw(-0.40, -0.05); t = [0.0, round(float(rng.uniform(0.10, 0.50)), 2)]
        objs = [dict(id="p0", kind=kind(), xy=p), dict(id="other", kind=kind(), xy=draw(-0.40, 0.50))]
        while abs(objs[1]["xy"][1] - t[1]) < 0.08: taken.pop(); objs[1]["xy"] = draw(-0.40, 0.50)
        goal = [["at", "p0", t[0], t[1]]]
    elif shape == "apart":
        a = draw(-0.20, 0.20); b = draw(a[1] - 0.10, a[1] + 0.10)
        objs = [dict(id="p0", kind=kind(), xy=a), dict(id="p1", kind=kind(), xy=b)]; goal = [["apart", "p0", "p1", 0.25]]
    else:            # chain: near a far anchor, then the other to its left
        objs = [dict(id="p0", kind=kind(), xy=draw(-0.40, -0.15)), dict(id="anchor", kind=kind(), xy=draw(0.05, 0.35)), dict(id="p1", kind=kind(), xy=draw(-0.40, -0.15))]
        goal = [["near", "p0", "anchor"], ["left_of", "p1", "p0"]]
    return dict(name=f"wide5_{seed}_{k}", shape=shape, world="wide", scene=dict(objects=objs), goal=goal)
