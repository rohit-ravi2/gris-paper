"""SYMBOLIC REARRANGEMENT PLANNER (v1.0.1 dev, 2026-11-20 Mac session). Pure planning, no physics.

Why: every wide-world task so far starts with all objects on the table, and task_ir.compile_goal only orders 'on'/'in' goals bottom-up.
It cannot start from stacks, cannot unstack, and refuses any goal whose support is covered or whose object is buried. Such tasks need
moves that are in no goal: clear a blocker to a parking spot, then come back for it. This module plans those moves.

State: support of every movable object: another object id, a region id (bin/target), or TABLE. Start state from the scene
(object field 'on': <id>, default the table). Goal predicates:
  ['on', x, y]     x directly on object y          ['in', x, r]     x inside region r          ['table', x]    x standing on the table
Operator move(x, d): x is clear (nothing on it); d is TABLE (a parking or goal spot, chosen later by the geometry layer), a region, or
an object that is clear, is not x, has a top face (catalog 'size'), stands at most MAX_LEVEL - 1 high, and is not inside a region.
Search: uniform-cost (every move costs 1) over symbolic states, with an admissible heuristic (objects not yet at their goal support,
plus one for every object whose goal support is buried under something that must move). So the plan has the fewest moves.
Plans come back as wide-world steps: a move that achieves its object's goal carries the goal predicate; any other move is
['park', x] onto '@park' (a free table spot, task_wide picks it); a goal 'table' move goes to '@park' too.
Stated limits: one object on a top (no side-by-side on one support); regions hold any number; geometry (reach, clearance) is not
part of the symbolic search (the wide planner checks it per step afterwards, as for every other task)."""
import heapq, itertools
from collections import namedtuple

TABLE = "_table"
MAX_LEVEL = 4                 # the highest benched stack (level 4 = three objects under the placed one: tower4)
MAX_EXPANSIONS = 200000
Plan = namedtuple("Plan", "moves cost expanded")


def _catalog():
    from engine.task_ir import CATALOG
    return CATALOG


def pickable(spec):
    """Ids the hand can move: kinds with a certified pinch class (task_wide.PINCH_CLASS). Others (cube4 bases) stay where they stand."""
    from engine.task_wide import PINCH_CLASS
    return {o["id"] for o in spec["scene"]["objects"] if o["kind"] in PINCH_CLASS}


def is_rearrangement(spec):
    """A task this planner must order: some object starts on another, or some goal is 'table'."""
    return any("on" in o for o in spec["scene"]["objects"]) or any(g[0] == "table" for g in spec["goal"])


def start_state(spec):
    """Support map {id: support} for the movable objects (catalog 'size'); regions and other kinds are fixed."""
    C = _catalog(); objs = {o["id"]: o for o in spec["scene"]["objects"]}
    return {k: o.get("on", TABLE) for k, o in objs.items() if "size" in C[o["kind"]]}


def validate(spec):
    """Errors in a rearrangement spec: unknown supports, cycles, two objects on one top, stacks beyond MAX_LEVEL, goals that can never hold."""
    C = _catalog(); objs = {o["id"]: o for o in spec["scene"]["objects"]}; errs = []
    S = start_state(spec); regions = {k for k, o in objs.items() if C[o["kind"]].get("region")}
    for k, s in S.items():
        if s != TABLE and s not in S: errs.append(f"{k} starts on {s}, which is not a movable object with a top")
    tops = [s for s in S.values() if s != TABLE]
    for s in set(tops):
        if tops.count(s) > 1: errs.append(f"two objects start on {s}")
    for k in S:
        seen = {k}; y = S[k]
        while y != TABLE and y in S:
            if y in seen: errs.append(f"support cycle through {k}"); break
            seen.add(y); y = S[y]
    if not errs:
        for k in S:
            if level(S, k) > MAX_LEVEL: errs.append(f"{k} starts at level {level(S, k)} > {MAX_LEVEL}")
    gs = {}
    for g in spec["goal"]:
        if g[0] not in ("on", "in", "table"): errs.append(f"predicate {g[0]} is not a rearrangement goal"); continue
        x = g[1]
        if x not in S: errs.append(f"{g}: {x} is not movable"); continue
        if x in gs: errs.append(f"{x} has two goals"); continue
        if x not in pickable(spec): errs.append(f"{g}: no certified grasp for {x} ({objs[x]['kind']})"); continue
        if g[0] == "on" and (g[2] not in S or g[2] == x): errs.append(f"{g}: the support must be another movable object")
        if g[0] == "in" and g[2] not in regions: errs.append(f"{g}: {g[2]} is not a region")
        gs[x] = TABLE if g[0] == "table" else g[2]
    ons = [y for y in gs.values() if y in S]
    for y in set(ons):
        if ons.count(y) > 1: errs.append(f"two goals put objects on {y}")
    for x in gs:          # goal chains: no cycle, inside MAX_LEVEL
        seen = {x}; y = gs[x]
        while y in gs:
            if y in seen: errs.append(f"goal cycle through {x}"); break
            seen.add(y); y = gs[y]
    if not any("cycle" in e for e in errs):
        for x in gs:
            if goal_level(gs, S, x) > MAX_LEVEL: errs.append(f"{x}'s goal stack is {goal_level(gs, S, x)} high > {MAX_LEVEL}")
    return errs


def goals(spec):
    return {g[1]: (TABLE if g[0] == "table" else g[2]) for g in spec["goal"] if g[0] in ("on", "in", "table")}


def level(S, x):
    """1 = on the table or in a region; n = n - 1 objects under x."""
    n, y = 1, S[x]
    while y in S: n += 1; y = S[y]
    return n


def goal_level(G, S, x):
    """Height of x's goal stack: its goal chain, then (for a goal support with no goal of its own) where that support stands now."""
    n, y, seen = 1, G[x], {x}
    while y in G and y not in seen: seen.add(y); n += 1; y = G[y]
    while y in S and y not in seen: seen.add(y); n += 1; y = S[y]
    return n


def clear(S, x):
    return all(s != x for s in S.values())


def well_placed(S, G, x):
    """x sits on its goal support and everything under it is well placed (a goalless object under x counts if it never has to move)."""
    if x in G and S[x] != G[x]: return False
    y = S[x]
    return True if y not in S else well_placed(S, G, y)


def heuristic(S, G):
    """Admissible: every goal object not yet well placed needs at least one move; a goal support that is buried under an object
    which is not well placed needs that object moved first (counted once per blocker)."""
    h = sum(1 for x in G if not well_placed(S, G, x)); blockers = set()
    for x, y in G.items():
        if y in S and S[x] != y:
            above = [k for k, s in S.items() if s == y]
            for k in above:
                if k not in G and k != x: blockers.add(k)
    return h + len(blockers)


def successors(S, G, regions, has_top, movable=None):
    """(move, next state) for every legal move of a clear, movable object. Moves of goal objects to their goal support come first."""
    clear_objs = [x for x in S if clear(S, x)]; out = []
    for x in clear_objs:
        if movable is not None and x not in movable: continue
        dests = [TABLE] if S[x] != TABLE else []
        dests += [r for r in regions if S[x] != r]
        dests += [y for y in clear_objs if y != x and has_top(y) and S[y] not in regions and level(S, y) < MAX_LEVEL and S[x] != y]
        for d in dests:
            N = dict(S); N[x] = d; out.append(((x, d), N))
    out.sort(key=lambda mv: (G.get(mv[0][0]) != mv[0][1], mv[0][1] != TABLE))    # goal moves, then parks, then temporary stacks
    return out


def _key(S):
    return tuple(sorted(S.items()))


def satisfied(S, G):
    return all(S[x] == y for x, y in G.items())


def plan(spec):
    """Fewest-move plan, or raises ValueError (invalid spec, or no plan within MAX_EXPANSIONS)."""
    errs = validate(spec)
    if errs: raise ValueError("; ".join(errs))
    C = _catalog(); objs = {o["id"]: o for o in spec["scene"]["objects"]}
    regions = sorted(k for k, o in objs.items() if C[o["kind"]].get("region")); S0 = start_state(spec); G = goals(spec)
    has_top = lambda y: "size" in C[objs[y]["kind"]]; mov = pickable(spec)
    tie = itertools.count(); frontier = [(heuristic(S0, G), next(tie), 0, S0, ())]; best = {_key(S0): 0}; n = 0
    while frontier:
        f, _, g, S, moves = heapq.heappop(frontier); n += 1
        if satisfied(S, G): return Plan(list(moves), g, n)
        if n > MAX_EXPANSIONS: break
        for mv, N in successors(S, G, regions, has_top, mov):
            k = _key(N)
            if best.get(k, 1 << 30) <= g + 1: continue
            best[k] = g + 1; heapq.heappush(frontier, (g + 1 + heuristic(N, G), next(tie), g + 1, N, moves + (mv,)))
    raise ValueError(f"no rearrangement plan within {MAX_EXPANSIONS} expansions")


PLANS_LIMIT = 24
PLANS_EXPANSIONS = 50000


def plans(spec, limit=PLANS_LIMIT, slack=1):
    """Alternative move sequences for the geometric layer: the A* optimum first, then the other sequences of exactly the optimum length,
    then optimum + 1, ... up to optimum + slack (iterative deepening; depth-first in successors() order inside a length, no state
    repeated on a path, pruned by the admissible heuristic), at most `limit`. Why: the symbolic optimum can be geometrically infeasible while another order of the same length is not (wide4 rotate3:
    parking x first left the last target behind a column made tall by the second move; parking z first does not)."""
    p0 = plan(spec); bound = p0.cost + slack; out = [list(p0.moves)]
    C = _catalog(); objs = {o["id"]: o for o in spec["scene"]["objects"]}
    regions = sorted(k for k, o in objs.items() if C[o["kind"]].get("region")); S0 = start_state(spec); G = goals(spec)
    has_top = lambda y: "size" in C[objs[y]["kind"]]; mov = pickable(spec); n = [0]
    def dfs(S, path, seen, b):
        if len(out) >= limit or n[0] > PLANS_EXPANSIONS: return
        n[0] += 1
        if satisfied(S, G):
            if len(path) == b and path not in out: out.append(list(path))
            return
        if len(path) + heuristic(S, G) > b: return
        for mv, N in successors(S, G, regions, has_top, mov):
            k = _key(N)
            if k in seen: continue
            seen.add(k); path.append(mv); dfs(N, path, seen, b); path.pop(); seen.discard(k)
    for b in range(p0.cost, bound + 1): dfs(S0, [], {_key(S0)}, b)
    return out


def simulate(spec, moves):
    """Apply moves symbolically, checking every precondition; returns the final state (raises AssertionError on an illegal move)."""
    C = _catalog(); objs = {o["id"]: o for o in spec["scene"]["objects"]}; S = start_state(spec)
    regions = {k for k, o in objs.items() if C[o["kind"]].get("region")}
    mov = pickable(spec)
    for x, d in moves:
        assert x in S and clear(S, x) and x in mov, f"move {x}: not clear or not movable"
        if d in S: assert d != x and clear(S, d) and S[d] not in regions and level(S, d) < MAX_LEVEL, f"move {x} onto {d}: support not usable"
        else: assert d == TABLE or d in regions, f"move {x} to {d}: unknown destination"
        S[x] = d
    return S


def to_steps(spec, moves):
    """Wide-world executor steps: dict(executor='place', obj, onto, pred). A move that puts its object where its goal says carries
    the goal predicate (TABLE goals go to '@park'); every other move is a park move (['park', x] onto '@park') or, onto an object or
    region that is not its goal, an intermediate stack (['via', x, d])."""
    G = goals(spec); gp = {g[1]: g for g in spec["goal"] if g[0] in ("on", "in", "table")}; S = start_state(spec); out = []
    for i, (x, d) in enumerate(moves):
        S[x] = d; final = G.get(x) == d and all(m[0] != x for m in moves[i + 1:])
        if final: out.append(dict(executor="place", obj=x, onto=("@park" if d == TABLE else d), pred=list(gp[x])))
        elif d == TABLE: out.append(dict(executor="place", obj=x, onto="@park", pred=["park", x]))
        else: out.append(dict(executor="place", obj=x, onto=d, pred=["via", x, d]))
    return out


def raised_picks(spec, moves):
    """Moves whose object starts the move standing on another object (a pick from a raised support: not certified yet)."""
    S = start_state(spec); out = []
    for i, (x, d) in enumerate(moves):
        if S[x] in S: out.append((i + 1, x, S[x], level(S, x)))
        S[x] = d
    return out
