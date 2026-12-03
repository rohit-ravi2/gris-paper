"""GENERATOR 'wide4' (v1.0.1 dev, 2026-11-20 Mac session): rearrangement tasks on the wide table that START from stacks, so the goal
cannot be met by stacking bottom-up from the table: objects must be unstacked, buried objects dug out, occupied supports cleared,
towers reversed. Ordered by engine.blocks_plan (fewest moves, parks included), executed by task_wide.run_wide step by step.

Shapes (moves = blocks_plan optimum; raised = picks from on top of another object):
  unstack2      base cube4, p0 on it, p1 on p0             -> p1, p0 on the table                    2 moves, 2 raised
  reverse3      p0 on the table, p1 on p0, p2 on p1          -> p2 on the table, p1 on p2, p0 on p1    3 moves, 2 raised
  swap_tops     bases bA, bB; x on bA, y on bB              -> x on bB, y on bA                       3 moves (1 park), 2 raised
  dig_bin       p0 with p1 on it, a bin                      -> p0 in the bin                          2 moves (1 park), 1 raised
  move_stack    bA with p0 on it and p1 on p0; bB empty     -> p0 on bB, p1 on p0                     3 moves (1 park), 2 raised
  sussman       c on a; a, b on the table                   -> a on b, b on c                         3 moves (1 park), 1 raised
  rotate3       bases bA, bB, bC with x, y, z on them        -> x on bB, y on bC, z on bA (a cycle)    4 moves (1 park), 3 raised
Every raised pick is UNCERTIFIED until a raised-pick certification exists (task_wide refuses them in physics unless WIDE_RAISED_PICK=1):
the generator marks such tasks 'uncertified_raised' (dev data only, never a bench claim), as wide2 does for the left hand.
Layout: stacks are tall columns: kept TALL_CLEAR + 4 cm apart and from other objects; columns drawn in the lower part of the y range,
so every park (toward +y, inside one stance's carry) has table left. Stream [seed, 7141, k]."""
import numpy as np

from engine import task_wide as TW, wide_plan as WP

WIDE4_SHAPES = ("unstack2", "reverse3", "swap_tops", "dig_bin", "move_stack", "sussman", "rotate3")
TOPS_ANY = ("cube", "cube25", "cube2")          # right-hand certified kinds that are never a support in these shapes
PARK_ROOM = 0.25                                 # m: columns stand at least this far below Y_HI


def gen_task_wide4(k, seed=0):
    rng = np.random.default_rng([seed, 7141, k]); shape = WIDE4_SHAPES[k % len(WIDE4_SHAPES)]
    taken = []; objs = []; gap = WP.TALL_CLEAR + 0.04; ylo, yhi = TW.Y_LO, TW.Y_HI - PARK_ROOM
    def draw(lo, hi, sep):
        for _ in range(600):
            xy = [round(float(rng.uniform(TW.X_LO, TW.X_HI)), 3), round(float(rng.uniform(lo, hi)), 3)]
            if all((xy[0] - t[0])**2 + (xy[1] - t[1])**2 >= sep**2 for t in taken): taken.append(xy); return xy
        raise RuntimeError(f"no free spot in y {lo:.2f}..{hi:.2f}")
    tk = lambda: str(rng.choice(TW.TOWER_KINDS)); anyk = lambda: str(rng.choice(TOPS_ANY))
    def col(ids_kinds, xy, base_on=None):         # a column: [(id, kind)] bottom-up at xy; the first stands on base_on (or the table)
        below = base_on
        for i, kd in ids_kinds:
            objs.append(dict(id=i, kind=kd, xy=list(xy), **({"on": below} if below else {}))); below = i
    if shape == "unstack2":
        b = draw(ylo, yhi, gap); objs.append(dict(id="base", kind="cube4", xy=b)); col([("p0", tk()), ("p1", anyk())], b, "base")
        goal = [["table", "p1"], ["table", "p0"]]
    elif shape == "reverse3":
        c = draw(ylo, yhi, gap); col([("p0", tk()), ("p1", tk()), ("p2", tk())], c)
        goal = [["table", "p2"], ["on", "p1", "p2"], ["on", "p0", "p1"]]
    elif shape == "swap_tops":
        a = draw(ylo, yhi, gap); b = draw(ylo, yhi, gap)
        objs += [dict(id="bA", kind="cube4", xy=a), dict(id="bB", kind="cube4", xy=b)]; col([("x", anyk())], a, "bA"); col([("y", anyk())], b, "bB")
        goal = [["on", "x", "bB"], ["on", "y", "bA"]]
    elif shape == "dig_bin":
        c = draw(ylo, yhi, gap); col([("p0", tk()), ("p1", anyk())], c)
        bn = draw(c[1] + 0.15, TW.Y_HI, 0.12); objs.append(dict(id="bin", kind="bin", xy=bn)); goal = [["in", "p0", "bin"]]
    elif shape == "move_stack":
        a = draw(ylo, yhi, gap); b = draw(ylo, yhi, gap)
        objs += [dict(id="bA", kind="cube4", xy=a), dict(id="bB", kind="cube4", xy=b)]; col([("p0", tk()), ("p1", anyk())], a, "bA")
        goal = [["on", "p0", "bB"], ["on", "p1", "p0"]]
    elif shape == "rotate3":                       # a cyclic permutation of three tops: no move can be final first, one must park
        bs = [draw(ylo, yhi, gap) for _ in range(3)]
        for i, (bid, oid) in enumerate((("bA", "x"), ("bB", "y"), ("bC", "z"))): objs.append(dict(id=bid, kind="cube4", xy=bs[i])); col([(oid, anyk())], bs[i], bid)
        goal = [["on", "x", "bB"], ["on", "y", "bC"], ["on", "z", "bA"]]
    else:                                          # sussman: c on a, b on the table; goal a on b on c
        a = draw(ylo, yhi, gap); b = draw(ylo, yhi, gap); col([("a", tk()), ("c", tk())], a); col([("b", tk())], b)
        goal = [["on", "a", "b"], ["on", "b", "c"]]
    from engine import blocks_plan as BP
    spec = dict(name=f"wide4_{seed}_{k}", shape=shape, world="wide", scene=dict(objects=objs), goal=goal)
    raised = BP.raised_picks(spec, BP.plan(spec).moves)
    if raised: spec["uncertified_raised"] = True
    return spec


WIDE4R_SHAPES = ("unstack2", "reverse3", "dig_bin", "move_stack", "sussman")     # swap_tops and rotate3 always need a carry toward -y
WIDE4R_DRAWS = 40


def right_only(spec):
    """Planner v2 plans the task cleanly with every carry by the right hand (toward +y)."""
    import os
    old = os.environ.get("WIDE_PLAN"); os.environ["WIDE_PLAN"] = "2"
    try: r = TW.run_wide(spec, plan_only=True, verbose=False)
    finally:
        if old is None: os.environ.pop("WIDE_PLAN", None)
        else: os.environ["WIDE_PLAN"] = old
    st = [p for p in r["plan"] if "station" in p]
    return bool(st) and not WP.check_plan(r, spec, TW.nominal("right")) and all(p["hand"] == "right" for p in st)


def gen_task_wide4r(k, seed=0):
    """Generator 'wide4r' (dev): wide4 rearrangements that the RIGHT hand alone can do. The left hand is not certified, and 48/112
    wide4 tasks need it. Shapes WIDE4R_SHAPES; each draw is a wide4 draw of that shape from the stream [seed, 7161, k], redrawn
    (deterministically) until planner v2 plans it cleanly with right-hand carries only. Stated: the task distribution is selected by
    the planner (tasks the v2 planner cannot do right-handed are excluded), so a pass rate on wide4r is conditional on that selection."""
    shape = WIDE4R_SHAPES[k % len(WIDE4R_SHAPES)]; rng = np.random.default_rng([seed, 7161, k])
    for attempt in range(WIDE4R_DRAWS):
        kk = WIDE4_SHAPES.index(shape) + len(WIDE4_SHAPES)*int(rng.integers(0, 10**6)); s = gen_task_wide4(kk, seed)
        if right_only(s): return dict(s, name=f"wide4r_{seed}_{k}", draws=attempt + 1)
    raise RuntimeError(f"no right-only {shape} in {WIDE4R_DRAWS} draws")


TW.GENERATORS.setdefault("wide4", gen_task_wide4)
TW.GENERATORS.setdefault("wide4r", gen_task_wide4r)
