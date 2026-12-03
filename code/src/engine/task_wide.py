"""WIDE TABLE WORLD (v1.0.1 dev, 2026-11-20): table tasks across a 1.2 m table, with real stepping between stations instead of RE-STAND.

What is new against task_ir.run_ir (the v1 sequence executor, which stays as frozen):
  * the table is 1.2 m long (precision_pinch.TABLE_HY 0.60) and objects lie anywhere along it, not within a few cm of one pick spot;
  * a STATION PLANNER: before every pick the robot walks so that the pick sits where the certified grasp plans work (x within the plan's
    band, y at PICK_Y_REL from the nominal spot); every relocation is real stepping (engine.walk_to), split into segments of at most
    WALK_SEG, and the stance the next step starts from is the MEASURED one (stepping error propagates into the manipulation);
  * a HOP-CHAIN planner: a carry longer than one stance reaches (HOP_MAX) is split into hops through free relay spots on the table,
    each hop is a pick at its own station and a set-down; any number of hops (task_ir allowed one relay);
  * a wider generator (gen_task_wide): 2-4 movable objects and 2-5 goal predicates per task, bases, bins and targets anywhere along the
    table, carries of 0.05-0.9 m.
Stated limits: carries go toward +y (the robot's left, toward its centreline: the direction the grasp plans were certified for);
objects lie within the plans' x band; every walk segment starts settled on the G1 plant and the manipulation step starts settled on the
G1H plant at the measured stance (pose error carried, dynamic state not), as engine.walk_to states. No turning.
usage: python -m engine.task_wide bench <k0> <k1> <dt> <seed>      (REMOTE_OUT = output dir)
       python -m engine.task_wide plan <k> <seed>                  (print the plan only: stations, hops, walks)"""
import os, sys, json, time, shutil
import numpy as np

from engine import task_ir as TI
from engine.task_ir import CATALOG, PINCH_CLASS, compile_goal, _drop_plant_cache
from engine import catalog_ext as CX
from engine import wide_plan as WP, wide_iso as WI, stack_stab as SS, wide_recover as WR, drop_check as DC, release_check as RC, relations as RL
CX.register()          # extra kinds: geometry in the plant, half extents in the catalog; only CERTIFIED kinds are drawn below


def geom(kind):
    """(plant geometry kind, size) of a catalog kind: the pinch plant's own entry (boxes: half sizes; cylinders: radius, half height)."""
    from engine import precision_pinch as PP
    o = PP.OBJECTS.get(kind) or PP.OBJECTS.get(PINCH_CLASS.get(kind, ""), None)
    if o is not None: return o["kind"], tuple(o["size"])
    h = CATALOG[kind]["size"]/2; return "box", (h, h, h)


def half_z(kind):
    k, sz = geom(kind); return sz[2] if k == "box" else sz[1]

TABLE_HY, TABLE_CY = 0.60, 0.0          # m: wide table, half length and centre offset (table frame); task_ir's table is 0.30 / 0
PICK_Y_REL = -0.035                     # m: the pick's y relative to the nominal spot at its station (task_ir RE-STAND keeps it in -0.05..-0.02)
PICK_X_BAND = 0.02                      # m: the certified plans work for picks within +-2 cm of the nominal x
STATION_X_TOL = 0.008                   # m: step in x when the pick is further than this off the nominal x
PICK_X_OK = float(os.environ.get("WIDE_PICK_X_OK", "0.018"))   # m: after walking, correct only if the measured pick x offset is beyond this (certified band +-0.02;
                                                                 # 0.012 triggered an 8 mm corrective walk that tipped, wide pilot 2 k4)
WALK_MIN = 0.03                         # m: shortest walk inside the benched walk-to envelope (3-15 cm); a smaller correction is walked out-and-back
HOP_MAX = float(os.environ.get("WIDE_HOP_MAX", "0.17"))        # m: longest carry inside one stance (task_ir SPAN_MAX 0.18; set-down at most 0.17 out)
SETDOWN_Y_MAX = 0.17                    # m: set-down y relative to the nominal spot, at most (task_ir RE-STAND rule)
WALK_SEG = float(os.environ.get("WIDE_WALK_SEG", "0.75"))      # m: longest single walk_to call. Long-walk pilot 2026-11-20 (dev): 12/12 walks 0.20-0.72 m at both dt, err 1.0-9.6 mm
REGION_HALF = TI.REGION_HALF; SPOT_GAP = TI.SPOT_GAP; TABLE_X_MIN = TI.TABLE_X_MIN
# The wide table spans world y -0.15 +- TABLE_HY = -0.75..0.45, i.e. -0.51..+0.69 relative to the nominal pick spot (y -0.24).
# BUG FIXED 2026-11-20 (Mac session): Y_HI was 0.85, so 30/96 wide tasks (seeds 81, 88-90) placed a base or bin partly or wholly PAST the
# table end; such a base falls straight to the floor at the first step (xy unchanged), and the final set-down onto it fails (wide pilot 2
# tower4, err 382 mm; pilot 1 k2/k3 'descent ended 0.50-0.67 m above the planned pad height'). Centres now stay inside: Y_HI 7 cm short of the end
# (a bin region is +-4 cm along y and keeps its full spot grid; a 4 cm base +-2 cm).
TABLE_Y_REL = (-0.15 - TABLE_HY + 0.24, -0.15 + TABLE_HY + 0.24)      # table extent along y relative to the nominal spot: (-0.51, 0.69)
Y_LO, Y_HI = -0.45, round(TABLE_Y_REL[1] - 0.07, 3)                 # m: object centre y range relative to the nominal pick spot (Y_HI 0.62: a bin keeps its full spot grid)
X_LO, X_HI = -0.02, 0.02                # m: object x range relative to the nominal spot (the plans' band); bases and bins too (set-down reach)


# ------------------------------------------------------------------ generator v2 (held-out tasks across the wide table)
WIDE_SHAPES = ("carry_far", "tower3_far", "sort2", "tower4", "stack_bin_far", "bin3")
MIXED_SHAPES = ("carry_catch", "tower3_throw", "sort2_catch_throw")      # table work across the wide table, then the open-floor skills at the last stance


def _toss(rng):
    d_ = float(rng.uniform(2.0, 4.0)); b_ = float(rng.uniform(-0.5, 0.5))
    return dict(p0=[round(d_*np.cos(b_), 3), round(d_*np.sin(b_), 3), round(float(rng.uniform(-0.1, 0.4)), 3)], T=round(float(rng.uniform(0.6, 0.9)), 3))


def _target(rng):
    r_ = float(rng.uniform(4.0, 8.0)); a_ = np.radians(float(rng.uniform(-20.0, 20.0))); return [round(r_*np.cos(a_), 2), round(r_*np.sin(a_), 2)]


def gen_task_wide_mixed(k, seed=0):
    """Wide-table work followed by catch and/or throw at the robot's last stance (the table and every object stay in the scene)."""
    rng = np.random.default_rng([seed, 7102, k]); shape = MIXED_SHAPES[k % len(MIXED_SHAPES)]
    base = gen_task_wide({"carry_catch": 0, "tower3_throw": 1, "sort2_catch_throw": 2}[shape] + 6*int(rng.integers(0, 1000)), seed)
    objs, goal = list(base["scene"]["objects"]), list(base["goal"])
    if "catch" in shape or "throw" in shape: objs.append(dict(id="ball", kind="ball", xy=[0.6, 0.0], toss=_toss(rng)))
    if "catch" in shape: goal.append(["caught", "ball"])
    if "throw" in shape: objs.append(dict(id="t", kind="target", xy=_target(rng))); goal.append(["hit", "ball", "t"])
    return dict(name=f"widemix{seed}_{k}", shape=shape, world="wide", scene=dict(objects=objs), goal=goal)


def gen_task_wide(k, seed=0):
    """A wide-table task never seen: shape, kinds, positions drawn from [seed, 7101, k]. Movables in the left half of their carry
    (carries go toward +y), targets 0.05-0.9 m further along the table; 6 cm spacing; every spot on the table and inside the x band."""
    rng = np.random.default_rng([seed, 7101, k]); shape = WIDE_SHAPES[k % len(WIDE_SHAPES)]; pick = ["cube", "cube25", "cube2"] + sorted(CX.CERTIFIED)
    taken = []; objs = []; goal = []
    def draw(ylo, yhi, xlo=X_LO, xhi=X_HI):
        for _ in range(400):
            xy = [round(float(rng.uniform(xlo, xhi)), 3), round(float(rng.uniform(ylo, yhi)), 3)]
            if all((xy[0] - t[0])**2 + (xy[1] - t[1])**2 >= 0.06**2 for t in taken): taken.append(xy); return xy
        raise RuntimeError("no free spot")
    if shape == "carry_far":       # one cube to a base 0.25-0.9 m along the table
        p = draw(Y_LO, 0.0); objs += [dict(id="p0", kind=str(rng.choice(pick)), xy=p), dict(id="base", kind=str(rng.choice(["cube4", "cube"])), xy=draw(p[1] + 0.25, min(Y_HI, p[1] + 0.9)))]
        goal = [["on", "p0", "base"]]
    elif shape == "tower3_far":    # two cubes onto a far base, bottom-up
        p0 = draw(Y_LO, -0.1); p1 = draw(Y_LO, -0.1); b = draw(max(p0[1], p1[1]) + 0.2, Y_HI)
        objs += [dict(id="p0", kind=str(rng.choice(pick)), xy=p0), dict(id="p1", kind=str(rng.choice(pick)), xy=p1), dict(id="base", kind=str(rng.choice(["cube4", "cube"])), xy=b)]
        goal = [["on", "p1", "p0"], ["on", "p0", "base"]]
    elif shape == "sort2":         # two cubes into two different bins
        p0 = draw(Y_LO, 0.0); p1 = draw(Y_LO, 0.0); b0 = draw(max(p0[1], p1[1]) + 0.15, 0.45); b1 = draw(max(p0[1], p1[1]) + 0.15, Y_HI)
        objs += [dict(id="p0", kind=str(rng.choice(pick)), xy=p0), dict(id="p1", kind=str(rng.choice(pick)), xy=p1), dict(id="binA", kind="bin", xy=b0), dict(id="binB", kind="bin", xy=b1)]
        goal = [["in", "p0", "binA"], ["in", "p1", "binB"]]
    elif shape == "tower4":        # three cubes stacked on a base: four levels, three place steps
        ps = [draw(Y_LO, 0.05) for _ in range(3)]; b = draw(max(p[1] for p in ps) + 0.12, Y_HI)
        objs += [dict(id=f"p{i}", kind=str(rng.choice(["cube", "cube25"])), xy=ps[i]) for i in range(3)] + [dict(id="base", kind="cube4", xy=b)]
        goal = [["on", "p2", "p1"], ["on", "p1", "p0"], ["on", "p0", "base"]]
    elif shape == "stack_bin_far":
        p0 = draw(Y_LO, 0.0); p1 = draw(Y_LO, 0.0); b = draw(max(p0[1], p1[1]) + 0.12, 0.5); bn = draw(max(p0[1], p1[1]) + 0.12, Y_HI)
        objs += [dict(id="p0", kind=str(rng.choice(pick)), xy=p0), dict(id="p1", kind=str(rng.choice(pick)), xy=p1), dict(id="base", kind=str(rng.choice(["cube4", "cube"])), xy=b), dict(id="bin", kind="bin", xy=bn)]
        goal = [["on", "p0", "base"], ["in", "p1", "bin"]]
    else:                          # bin3: three cubes into one far bin
        ps = [draw(Y_LO, 0.1) for _ in range(3)]; bn = draw(max(p[1] for p in ps) + 0.12, Y_HI)
        objs += [dict(id=f"p{i}", kind=str(rng.choice(pick)), xy=ps[i]) for i in range(3)] + [dict(id="bin", kind="bin", xy=bn)]
        goal = [["in", f"p{i}", "bin"] for i in range(3)]
    yr = np.random.default_rng([seed, 7103, k])          # orientation: its own stream, so positions and kinds are unchanged by it
    for o in objs:
        if o["kind"] in CX.YAW_OK or (o["kind"] == "cube" and "cube" in CX.YAW_OK): o["yaw"] = round(float(yr.uniform(-CX.YAW_MAX_DEG, CX.YAW_MAX_DEG)), 1)
    return dict(name=f"wide{seed}_{k}", shape=shape, world="wide", scene=dict(objects=objs), goal=goal)


# ------------------------------------------------------------------ generator v3 (longer sequences: 3-5 place goals, 4-5 movables)
WIDE3_SHAPES = ("two_towers", "bin2x2", "sort3", "tower3_bin2", "carry_chain3", "stack_sort_far")
TOWER_KINDS = ("cube", "cube25")         # stacked ON: the kinds the tower shapes were benched with (tower3_far, tower4)
BIN_GAP_Y = 0.12                         # m: bin centres along the table (a bin region is 12 x 8 cm; REGION_HALF)


def gen_task_wide3(k, seed=0):
    """Generator v3 (dev, 2026-11-20): longer wide-table sequences, never seen. Same rules as gen_task_wide (carries toward +y, 6 cm
    spacing, x inside the plans' band, only certified kinds), plus: every movable starts at least TALL_CLEAR (wide_plan) + 4 cm short of
    any base that becomes a column, so no original pick has a tall neighbour; bins are BIN_GAP_Y apart. Stream [seed, 7111, k]."""
    rng = np.random.default_rng([seed, 7111, k]); shape = WIDE3_SHAPES[k % len(WIDE3_SHAPES)]; pick = ["cube", "cube25", "cube2"] + sorted(CX.CERTIFIED)
    taken = []; objs = []; goal = []; gap_tall = WP.TALL_CLEAR + 0.04
    def draw(ylo, yhi, xlo=X_LO, xhi=X_HI, sep=0.06):
        for _ in range(600):
            xy = [round(float(rng.uniform(xlo, xhi)), 3), round(float(rng.uniform(ylo, yhi)), 3)]
            if all((xy[0] - t[0])**2 + (xy[1] - t[1])**2 >= sep**2 for t in taken): taken.append(xy); return xy
        raise RuntimeError(f"no free spot in y {ylo:.2f}..{yhi:.2f}")
    def movables(n, yhi):
        return [draw(Y_LO, yhi) for _ in range(n)]
    def kinds(n, pool): return [str(rng.choice(pool)) for _ in range(n)]
    if shape == "two_towers":       # p1 on p0 on baseA, p2 on baseB: two columns at different far spots (3 place steps)
        ps = movables(3, 0.0); y0 = max(p[1] for p in ps) + gap_tall
        bA = draw(y0, 0.5); bB = draw(y0, Y_HI, sep=0.10)
        kk = kinds(3, TOWER_KINDS)
        objs += [dict(id=f"p{i}", kind=kk[i], xy=ps[i]) for i in range(3)] + [dict(id="baseA", kind="cube4", xy=bA), dict(id="baseB", kind=str(rng.choice(["cube4", "cube"])), xy=bB)]
        goal = [["on", "p1", "p0"], ["on", "p0", "baseA"], ["on", "p2", "baseB"]]
    elif shape == "bin2x2":         # four objects, two into each of two far bins (four spots in one bin do not fit the reachable x band)
        ps = movables(4, 0.1); y0 = max(p[1] for p in ps) + 0.12; bA = draw(y0, Y_HI - BIN_GAP_Y, sep=BIN_GAP_Y); bB = draw(bA[1] + BIN_GAP_Y, Y_HI, sep=BIN_GAP_Y)
        kk = kinds(4, pick); order = rng.permutation(4)
        objs += [dict(id=f"p{i}", kind=kk[i], xy=ps[i]) for i in range(4)] + [dict(id="binA", kind="bin", xy=bA), dict(id="binB", kind="bin", xy=bB)]
        goal = [["in", f"p{int(order[i])}", "binA" if i < 2 else "binB"] for i in range(4)]
    elif shape == "sort3":          # three objects, three bins along the table
        ps = movables(3, -0.05); y0 = max(p[1] for p in ps) + 0.15
        y_a = float(rng.uniform(y0, max(y0, Y_HI - 2*BIN_GAP_Y - 0.1))); bys = [y_a, y_a + BIN_GAP_Y + float(rng.uniform(0, 0.05))]
        bys.append(min(Y_HI, bys[1] + BIN_GAP_Y + float(rng.uniform(0, 0.05))))
        bins = [[round(float(rng.uniform(X_LO, X_HI)), 3), round(b, 3)] for b in bys]; taken += bins
        order = rng.permutation(3); kk = kinds(3, pick)
        objs += [dict(id=f"p{i}", kind=kk[i], xy=ps[i]) for i in range(3)] + [dict(id=f"bin{j}", kind="bin", xy=bins[j]) for j in range(3)]
        goal = [["in", f"p{i}", f"bin{int(order[i])}"] for i in range(3)]
    elif shape == "tower3_bin2":    # a three-level tower and two objects into a bin: four place steps
        ps = movables(4, -0.05); y0 = max(p[1] for p in ps) + gap_tall
        b = draw(y0, 0.45); bn = draw(y0, Y_HI, sep=0.12)
        kt = kinds(2, TOWER_KINDS); kb = kinds(2, pick)
        objs += [dict(id="p0", kind=kt[0], xy=ps[0]), dict(id="p1", kind=kt[1], xy=ps[1]), dict(id="q0", kind=kb[0], xy=ps[2]), dict(id="q1", kind=kb[1], xy=ps[3]),
                 dict(id="base", kind="cube4", xy=b), dict(id="bin", kind="bin", xy=bn)]
        goal = [["on", "p1", "p0"], ["on", "p0", "base"], ["in", "q0", "bin"], ["in", "q1", "bin"]]
    elif shape == "carry_chain3":   # three long carries, each object to its own base
        ps = movables(3, -0.1); y0 = max(p[1] for p in ps) + 0.2
        bs = [draw(y0, Y_HI, sep=0.10) for _ in range(3)]; kk = kinds(3, pick)
        # the object compiled first (nearest the nominal spot, compile_goal) goes to the farthest base, so no later carry passes a finished stack
        po = sorted(range(3), key=lambda i: ps[i][0]**2 + ps[i][1]**2); bo = sorted(range(3), key=lambda j: -bs[j][1])
        objs += [dict(id=f"p{i}", kind=kk[i], xy=ps[i]) for i in range(3)] + [dict(id=f"b{i}", kind=str(rng.choice(["cube4", "cube"])), xy=bs[i]) for i in range(3)]
        goal = [["on", f"p{po[r]}", f"b{bo[r]}"] for r in range(3)]
    else:                           # stack_sort_far: two stacked on a far base, two into two bins (four place steps)
        ps = movables(4, -0.05); y0 = max(p[1] for p in ps) + gap_tall
        b = draw(y0, 0.4); b0 = draw(y0, Y_HI, sep=0.12); b1 = draw(y0, Y_HI, sep=0.12)
        kt = kinds(2, TOWER_KINDS); kb = kinds(2, pick)
        objs += [dict(id="p0", kind=kt[0], xy=ps[0]), dict(id="p1", kind=kt[1], xy=ps[1]), dict(id="q0", kind=kb[0], xy=ps[2]), dict(id="q1", kind=kb[1], xy=ps[3]),
                 dict(id="base", kind="cube4", xy=b), dict(id="binA", kind="bin", xy=b0), dict(id="binB", kind="bin", xy=b1)]
        goal = [["on", "p1", "p0"], ["on", "p0", "base"], ["in", "q0", "binA"], ["in", "q1", "binB"]]
    yr = np.random.default_rng([seed, 7113, k])
    for o in objs:
        if o["kind"] in CX.YAW_OK: o["yaw"] = round(float(yr.uniform(-CX.YAW_MAX_DEG, CX.YAW_MAX_DEG)), 1)
    return dict(name=f"wide3_{seed}_{k}", shape=shape, world="wide", scene=dict(objects=objs), goal=goal)


# ------------------------------------------------------------------ generator "wide2": carries in BOTH directions (left hand for -y)
WIDE2_SHAPES = ("carry_back", "sort_ends", "tower_mid", "swap_ends", "bin_mid3", "relay_back_far")


def two_way_kinds():
    """Kinds certified for BOTH hands (catalog_ext CERTIFIED / CERTIFIED_LEFT; 'cube' is certified on the left as 'cube'). Empty until the
    left certification has run: then the generator draws 'cube' and marks the task uncertified_left (dev data only, never a bench claim)."""
    right = {"cube", "cube25", "cube2"} | set(CX.CERTIFIED)
    return sorted(right & set(CX.CERTIFIED_LEFT))


def gen_task_wide2(k, seed=0):
    """Generator 'wide2' (dev, 2026-11-20): wide-table tasks whose carries go both ways along the table: the right hand carries toward +y,
    the left toward -y (task_wide.carry_side picks the hand per step). Same spacing, band and tall-column rules as gen_task_wide3.
    Stream [seed, 7121, k]."""
    rng = np.random.default_rng([seed, 7121, k]); shape = WIDE2_SHAPES[k % len(WIDE2_SHAPES)]
    pool = two_way_kinds(); flag = not pool; pool = pool or ["cube"]
    taken = []; objs = []; goal = []; gap_tall = WP.TALL_CLEAR + 0.04; ymid = 0.5*(Y_LO + Y_HI)
    def draw(ylo, yhi, sep=0.06):
        for _ in range(600):
            xy = [round(float(rng.uniform(X_LO, X_HI)), 3), round(float(rng.uniform(ylo, yhi)), 3)]
            if all((xy[0] - t[0])**2 + (xy[1] - t[1])**2 >= sep**2 for t in taken): taken.append(xy); return xy
        raise RuntimeError(f"no free spot in y {ylo:.2f}..{yhi:.2f}")
    kind = lambda: str(rng.choice(pool))
    if shape == "carry_back":           # one object carried toward -y onto a base 0.25-0.9 m away
        p = draw(0.0, Y_HI); b = draw(max(Y_LO, p[1] - 0.9), p[1] - 0.25)
        objs += [dict(id="p0", kind=kind(), xy=p), dict(id="base", kind=str(rng.choice(["cube4", "cube"])), xy=b)]; goal = [["on", "p0", "base"]]
    elif shape == "sort_ends":          # two bins at the two ends, two objects in the middle, each to its own end
        bL = draw(Y_LO, Y_LO + 0.1, sep=0.12); bR = draw(Y_HI - 0.1, Y_HI, sep=0.12); ps = [draw(ymid - 0.2, ymid + 0.2) for _ in range(2)]
        objs += [dict(id=f"p{i}", kind=kind(), xy=ps[i]) for i in range(2)] + [dict(id="binL", kind="bin", xy=bL), dict(id="binR", kind="bin", xy=bR)]
        o = rng.permutation(2); goal = [["in", f"p{int(o[0])}", "binL"], ["in", f"p{int(o[1])}", "binR"]]
    elif shape == "tower_mid":          # a base in the middle, one cube from each side: p1 on p0 on base
        b = draw(ymid - 0.08, ymid + 0.08); pl = draw(Y_LO, b[1] - gap_tall); pr = draw(b[1] + gap_tall, Y_HI)
        pa, pb = (pl, pr) if rng.random() < 0.5 else (pr, pl)
        objs += [dict(id="p0", kind=str(rng.choice([k_ for k_ in pool if k_ in TOWER_KINDS] or ["cube"])), xy=pa), dict(id="p1", kind=str(rng.choice([k_ for k_ in pool if k_ in TOWER_KINDS] or ["cube"])), xy=pb),
                 dict(id="base", kind="cube4", xy=b)]
        goal = [["on", "p1", "p0"], ["on", "p0", "base"]]
    elif shape == "swap_ends":          # an object near each end carried to a base near the other end
        pA = draw(Y_LO, Y_LO + 0.2); pB = draw(Y_HI - 0.2, Y_HI); bA = draw(Y_HI - 0.35, Y_HI - 0.15, sep=0.08); bB = draw(Y_LO + 0.15, Y_LO + 0.35, sep=0.08)
        objs += [dict(id="pA", kind=kind(), xy=pA), dict(id="pB", kind=kind(), xy=pB), dict(id="bA", kind=str(rng.choice(["cube4", "cube"])), xy=bA), dict(id="bB", kind=str(rng.choice(["cube4", "cube"])), xy=bB)]
        goal = [["on", "pA", "bA"], ["on", "pB", "bB"]]
    elif shape == "bin_mid3":           # three objects from both sides into one bin in the middle
        bn = draw(ymid - 0.06, ymid + 0.06, sep=0.12)
        ps = [draw(Y_LO, bn[1] - 0.14), draw(bn[1] + 0.14, Y_HI), draw(*(((Y_LO, bn[1] - 0.14)) if rng.random() < 0.5 else (bn[1] + 0.14, Y_HI)))]
        objs += [dict(id=f"p{i}", kind=kind(), xy=ps[i]) for i in range(3)] + [dict(id="bin", kind="bin", xy=bn)]; goal = [["in", f"p{i}", "bin"] for i in range(3)]
    else:                               # relay_back_far: one object 0.6-0.9 m toward -y onto a base
        p = draw(Y_HI - 0.3, Y_HI); b = draw(max(Y_LO, p[1] - 0.9), p[1] - 0.6)
        objs += [dict(id="p0", kind=kind(), xy=p), dict(id="base", kind=str(rng.choice(["cube4", "cube"])), xy=b)]; goal = [["on", "p0", "base"]]
    yr = np.random.default_rng([seed, 7123, k])
    for o in objs:
        if o["kind"] in set(CX.YAW_OK) & set(CX.YAW_OK_LEFT): o["yaw"] = round(float(yr.uniform(-CX.YAW_MAX_DEG, CX.YAW_MAX_DEG)), 1)
    return dict(name=f"wide2_{seed}_{k}", shape=shape, world="wide", scene=dict(objects=objs), goal=goal, **({"uncertified_left": True} if flag else {}))


GENERATORS = {"wide": gen_task_wide, "widemix": gen_task_wide_mixed, "wide3": gen_task_wide3, "wide2": gen_task_wide2}
GENERATORS["wide5"] = lambda k, seed=0: RL.gen_task_wide5(k, seed)      # spatial-relation goals (engine.relations; 2026-11-22)


# ------------------------------------------------------------------ planner: stations, hop chains, segmented walks
def on_table(o):
    """Is a scene object's whole footprint on the wide table along y (relative frame)? Regions use their half extent REGION_HALF[1]."""
    k = CATALOG[o["kind"]]; hy = REGION_HALF[1] if k.get("region") else ((k.get("half") or [k.get("size", 0.0)/2]*3)[1])
    return TABLE_Y_REL[0] - 1e-9 <= o["xy"][1] - hy and o["xy"][1] + hy <= TABLE_Y_REL[1] + 1e-9


def y_window(kind=None, side="right"):
    """The pick's allowed y offset from the nominal spot: the kind's certified band when it has one narrower than the v1 window, else the
    v1 RE-STAND window -0.05..-0.02 (the window every v1 kind was benched in). Left hand: the left certificate's band, mirrored."""
    b = (CX.BAND if side == "right" else CX.BAND_LEFT).get(kind) if kind else None
    lo, hi = (max(b[0], -0.05), min(b[1], 0.0)) if (b and not (b[0] <= -0.05 and b[1] >= -0.02)) else (-0.05, -0.02)
    return (lo, hi) if side == "right" else (-hi, -lo)


def nominal(side="right"):
    """The nominal pick spot of a hand (robot frame at home): the right hand's (precision_pinch.OBJ_XY at PINCH_SIDE=right), mirrored in y
    for the left. Computed here, not read from precision_pinch, because one wide task can use both hands (each step in its own child)."""
    from engine import precision_pinch as PP
    x, y = PP.OBJ_XY; y = -abs(y)
    return np.array([x, y if side == "right" else -y])


def carry_side(pos, tgt):
    """Which hand carries pos -> tgt: the right hand carries toward +y (its certified set-down direction), the left toward -y."""
    return "left" if float(tgt[1]) < float(pos[1]) - 1e-6 else "right"


def station_for(pick_xy, nom, kind=None, side="right"):
    """The stance (table frame, robot displacement from home) that puts this pick at the certified spot: x centred (stepping when
    further than STATION_X_TOL off), y at the centre of the kind's pick window."""
    rel = np.asarray(pick_xy, float) - nom; lo, hi = y_window(kind, side)
    sx = float(rel[0]) if abs(rel[0]) > STATION_X_TOL else 0.0      # centre the pick in x (wide pilot: an off-centre pick plus 6.5 mm stepping error left it 2.25 cm out)
    return np.array([sx, float(rel[1] - 0.5*(lo + hi))])


def pick_ok(pick_xy, stance, nom, kind=None, side="right"):
    """Is the pick, seen from the MEASURED stance, inside the certified band? (x within PICK_X_OK, y inside the kind's window)"""
    rel = np.asarray(pick_xy, float) - nom - np.asarray(stance, float); lo, hi = y_window(kind, side)
    return abs(rel[0]) <= PICK_X_OK and lo <= rel[1] <= hi


def hop_chain(pos, tgt, nom, free_ok):
    """Relay spots from pos to tgt, greedy: from the current spot take the FARTHEST free spot toward the target that one stance
    reaches (<= HOP_MAX), on the nominal x line (+-1, +-2 cm) so the next pick is inside the plans' band; stop once the target is within
    HOP_MAX. free_ok(xy) says whether a spot is free (clear of every other object and every chosen set-down spot).
    Returns the list of relay spots (empty for a single-stance carry) or None if no chain exists."""
    pos, tgt = np.asarray(pos, float), np.asarray(tgt, float); cur = pos.copy(); hops = []
    for _ in range(40):
        if np.linalg.norm(tgt - cur) <= HOP_MAX + 1e-9: return hops
        best = None
        for reach in np.arange(HOP_MAX, 0.059, -0.01):
            for side in (0.0, 0.01, -0.01, 0.02, -0.02):
                y = cur[1] + reach*np.sign(tgt[1] - cur[1]) if abs(tgt[1] - cur[1]) > 1e-9 else cur[1]
                c = np.array([nom[0] + side, y])
                if np.linalg.norm(c - cur) <= HOP_MAX + 1e-9 and c[0] >= TABLE_X_MIN and free_ok(c) and all(np.linalg.norm(c - h) >= SPOT_GAP for h in hops):
                    best = c; break
            if best is not None: break
        if best is None: return None
        hops.append(best); cur = best
    return None


def landing_offset_for(yaw_deg, geom_, kind, sg, first=True, side="right"):
    """Expected landing - spot (xy) of a set-down carried along sg (+1: +y): the hand's landing offset, plus, on a first hop from an
    unaligned pick at yaw, the extra offset a rotated pick lands with (wide_plan.expected_offset beyond OFFSET_NOMINAL) along the carry."""
    off = np.asarray(WP.landing_offset(side), float).copy()
    if first and not yaw_align_for(kind, yaw_deg, side): off[1] += sg*max(0.0, WP.expected_offset(WP.fold_yaw_deg(yaw_deg, geom_)) - WP.OFFSET_NOMINAL)
    return off


def hop_chain_search(pos, tgt, nom, free_ok, hop_max=None, xs=None):
    """Relay spots from pos to tgt (xy) when the greedy hop_chain finds none: a shortest-path search over the spots hop_chain may use
    (every 1 cm along the carry from pos, x offsets xs = wide_plan.X_SIDES from the nominal line, x >= TABLE_X_MIN, free_ok), hops of
    HOP_MIN..hop_max that never go back along the carry. Cost, in order: relays, the summed |x offset|, the path length. Returns the
    relay list ([] when tgt is within one carry) or None."""
    import heapq
    hop_max = HOP_MAX if hop_max is None else hop_max; xs = WP.X_SIDES if xs is None else xs
    pos, tgt = np.asarray(pos, float), np.asarray(tgt, float)
    if np.linalg.norm(tgt - pos) <= hop_max + 1e-9: return []
    sg = 1.0 if tgt[1] >= pos[1] else -1.0; n_y = int(np.floor(abs(tgt[1] - pos[1])/0.01 + 1e-9))
    P = [np.array([nom[0] + sx, pos[1] + sg*0.01*j]) for j in range(1, n_y + 1) for sx in xs]
    P = [c for c in P if c[0] >= TABLE_X_MIN and free_ok(c)]
    if not P: return None
    P = np.array(P); dx = np.abs(P[:, 0] - nom[0]); goal = np.linalg.norm(tgt - P, axis=1) <= hop_max + 1e-9
    def nbrs(cur):
        d = np.linalg.norm(P - cur, axis=1)
        return np.nonzero((d >= WP.HOP_MIN - 1e-9) & (d <= hop_max + 1e-9) & ((P[:, 1] - cur[1])*sg > 1e-9))[0], d
    best = {}; prev = {}; pq = [((0, 0.0, 0.0), -1)]
    while pq:
        c, i = heapq.heappop(pq)
        if i >= 0 and best.get(i) != c: continue
        if i >= 0 and goal[i]:
            out = []
            while i >= 0: out.append(P[i].copy()); i = prev[i]
            return out[::-1]
        js, d = nbrs(pos if i < 0 else P[i])
        for j in js:
            cj = (c[0] + 1, round(c[1] + float(dx[j]), 6), c[2] + float(d[j]))
            if j not in best or cj < best[j]: best[j] = cj; prev[j] = i; heapq.heappush(pq, (cj, int(j)))
    return None


# GRID_TOL (2026-11-20, opt-in until the planner A/B has run): region grid points that lie ON a bound (x = TABLE_X_MIN, |x - nominal|
# = 0.04) compute ~1e-17 outside it and are dropped, so a bin whose valid strip is 6 cm wide can lose every 3-spot set (corner4 bin3).
# The tolerance changes 4 of the 72 queued A/B plans (wide94_11, wide3_96_9; both arms), so it stays off until those runs are done.
GRID_TOL = os.environ.get("WIDE_GRID_TOL", "0") == "1"


def region_spots(c0, n, nom):
    """n set-down spots inside a region, planned together (farthest-point sampling over the valid grid, starting from the spot nearest
    the approach side, low y), so a third object still finds a spot SPOT_GAP from the first two. Valid: on the table (x >= TABLE_X_MIN),
    inside the set-down x reach (|x - nominal| <= 0.04). Returns up to n spots in placement order (approach side first)."""
    c0 = np.asarray(c0, float)
    grid = [c0 + np.array([gx, gy]) for gx in np.arange(-REGION_HALF[0], REGION_HALF[0] + 1e-9, 0.01) for gy in np.arange(-REGION_HALF[1], REGION_HALF[1] + 1e-9, 0.01)]
    e = 1e-9 if GRID_TOL else 0.0
    grid = [g for g in grid if g[0] >= TABLE_X_MIN - e and abs(g[0] - nom[0]) <= 0.04 + e and TABLE_Y_REL[0] + 0.02 - e <= g[1] - nom[1] <= TABLE_Y_REL[1] - 0.02 + e]   # on the table along y too
    if not grid: return []
    if 1 < n <= 3:         # exact: the set with the largest minimum spacing (ties: nearer the approach side)
        import itertools
        best = None
        for comb in itertools.combinations(range(len(grid)), n):
            P = [grid[i] for i in comb]; dmin = min(np.linalg.norm(P[i] - P[j]) for i in range(n) for j in range(i + 1, n))
            if dmin < SPOT_GAP - 1e-9: continue         # tolerance: on the 1 cm grid, 6 cm computes as 0.0599999 (corner4 bin3: a 6 cm wide valid strip had no 3-spot set)
            key = (round(dmin, 3), -sum(q[1] for q in P))
            if best is None or key > best[0]: best = (key, P)
        if best is not None: return sorted(best[1], key=lambda g: g[1])
        return []
    out = [min(grid, key=lambda g: (g[1], abs(g[0] - nom[0])))]
    while len(out) < n:
        cand = [g for g in grid if all(np.linalg.norm(g - o) >= SPOT_GAP - 1e-9 for o in out)]
        if not cand: break
        out.append(max(cand, key=lambda g: min(np.linalg.norm(g - o) for o in out)))
    return sorted(out, key=lambda g: g[1])


def walk_plan(D):
    """Split a stance displacement into walk_to segments of at most WALK_SEG (equal parts). Displacements under 1 cm are not walked
    (the pick band absorbs them); 1-3 cm ones are walked out-and-back so every walk stays inside the benched envelope (>= WALK_MIN)."""
    D = np.asarray(D, float); L = float(np.linalg.norm(D))
    if L < 0.01: return []
    if L < WALK_MIN: u = D/L; return [D + 0.04*u, -0.04*u]
    n = int(np.ceil(L/WALK_SEG - 1e-9)); return [D/n]*n


# ------------------------------------------------------------------ executor
RAISED_CERT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "v101", "grasp", "raised_cert.json")
RAISED_CERT_LEFT = os.path.join(CX.LEFT_CATALOG, "raised_cert_left.json") if CX.LEFT_ON else None      # the left hand's: the versioned left catalog, with WIDE_LEFT_CERT=1 only
# LEFT CERTIFICATE GATE (2026-11-23, opt-in until the left certification has run; LEFT_PREREG.md): WIDE_LEFT_CERT=1 refuses in physics a
# left-hand step whose kind the left certification (catalog_ext CERTIFIED_LEFT, CERTIFIED_left.json) does not certify, as an uncertified
# raised pick is refused. Off: left-hand steps run uncertified (dev), as before.
LEFT_CERT = os.environ.get("WIDE_LEFT_CERT") == "1"


def left_catalog(on):
    """WIDE_LEFT_CERT in this process, switched (the A/B's arm switch in its parent; step children read the environment at import): the
    left catalog (catalog_ext.use_left), the left-step gate and the left raised-pick certificate. The environment is not touched."""
    global LEFT_CERT, RAISED_CERT_LEFT
    CX.use_left(on); LEFT_CERT = bool(on); RAISED_CERT_LEFT = os.path.join(CX.LEFT_CATALOG, "raised_cert_left.json") if on else None


# COLUMN AIM (2026-11-20; the DEFAULT since 2026-11-21, after its pre-registered wide A/B: AB_COLUMN_PREREG.md, seeds 97 + 98, pooled
# passes 4 -> 8, every seed x dt cell col1 >= col0, 0 losses; Rohit adopted it): set-downs land at the target + a constant offset (+0.8, +8.0 mm, the same at every level: 8.0 mm
# onto level 1, 7.7 onto level 2, in the records), so on a stack the offsets accumulate (3-stack tops 13.8 mm off the base). Aiming
# every set-down onto an object at the axis of the column's BASE instead of the immediate support puts every object at base + offset:
# each level above the first lands centred on its support (full top margin; the s88 class was level 3 on 2 cm tops) and nothing
# accumulates. A target choice only: the hand command and the executor are unchanged. Not combined with PLACE_AIM (which centres
# everything by moving the hand command): with PLACE_AIM=1 the default is off, and asking for both is refused.
# WIDE_COLUMN_AIM=0 restores the old target (the immediate support's centre); a set-down onto an object on the table is the same either way.
def column_aim_default(env=None):
    env = os.environ if env is None else env
    ca = env.get("WIDE_COLUMN_AIM")
    on = (ca == "1") if ca is not None else env.get("PLACE_AIM") != "1"
    assert not (on and env.get("PLACE_AIM") == "1"), "WIDE_COLUMN_AIM=1 and PLACE_AIM=1 are never combined"
    return on


COLUMN_AIM = column_aim_default()


def raised_certified(kind, level, path=None, side="right"):
    """A pick of `kind` standing at `level` (2 = on one object) is certified when the raised-pick probe (results/v101/grasp/raised_probe.py)
    certified every combination it ran for that kind at that level (and ran at least one). No certificate file: nothing is certified.
    side: the hand that makes the pick; its own certificate (2026-11-23: the left hand's is raised_cert_left.json, never the right's)."""
    path = path or (RAISED_CERT if side == "right" else RAISED_CERT_LEFT)
    if not path or not os.path.exists(path): return False
    c = [v for v in json.load(open(path))["combos"].values() if v["kind"] == kind and v["level"] == level]
    return bool(c) and all(v["certified"] for v in c)


# YAW ALIGN (2026-11-21, opt-in): WIDE_YAW_ALIGN=1 makes a step's pick an ALIGNED pick (object_path PICK_YAW_ALIGN=1: the grasp turned
# by the object's folded yaw) when the kind's aligned-pick certificate covers the object's yaw at that step (catalog_ext
# yaw_align_certified); otherwise the step picks unturned, as v1.0.1 does. WIDE_YAW_ALIGN_DEV=1 aligns uncertified yaws too (dev only).
# Below YAW_ALIGN_MIN_DEG the grasp does not turn anyway (object_path.YAW_ALIGN_MIN).
YAW_ALIGN_MIN_DEG = 5.0


def yaw_align_for(kind, yaw_deg, side="right", path=None):
    """Should this step pick `kind`, standing at yaw `yaw_deg` (deg), with the aligned grasp?"""
    if os.environ.get("WIDE_YAW_ALIGN") != "1" or abs(float(yaw_deg)) <= YAW_ALIGN_MIN_DEG: return False
    return os.environ.get("WIDE_YAW_ALIGN_DEV") == "1" or CX.yaw_align_certified(kind, yaw_deg, side, path)


# LOOSE RELAYS (2026-11-21, opt-in, WIDE_RELAY_LOOSE=1): a set-down onto a table spot the PLANNER chose (a relay hop, a blocker
# cleared, a park, a 'table' goal) has no precision goal of its own: the task's success is judged only by its goal predicates on the
# final world, and the next pick perceives the object where it actually stands. Yet the step aborted the task on the executor's 2 cm
# place rule. Column A/B seeds 97+98: 10 of the 20 failing runs stopped at exactly such a relay, 20.1-21.7 mm off, upright, reason
# place_err>=2cm only (first moves picked at 35-41 deg: the rotated pick sets a ~+20 mm carry offset; yaw set-down probe). With the
# flag such a set-down is accepted when its ONLY failed check is the distance, it is at most RELAY_SLACK from the spot, it stands on the
# table top (not on another object), inside the table, and it keeps the plan's clearance from every other object and reserved spot.
# A relay hop accepted this way re-plans the rest of its object's chain from where it landed (the pending relay spots were chosen
# from the planned spot; from the landing a different chain may be shorter or the old one out of reach). Precision set-downs (onto an
# object; regions keep BIN_REGION) and every other failure (tipped, dropped, not on support, hand not free) are unchanged.
RELAY_LOOSE = os.environ.get("WIDE_RELAY_LOOSE", "0") == "1"
# SQUARE-UP (opt-in, WIDE_SQUARE_UP=1, needs WIDE_RELAY_LOOSE=1; wide_plan.square_up_spot): a precision set-down (onto an object) that
# one carry would reach from a rotated pick (folded yaw > wide_plan.YAW_PLACE_MAX_DEG, unaligned) gets one short relay first.
SQUARE_UP = os.environ.get("WIDE_SQUARE_UP", "0") == "1"
assert not (SQUARE_UP and not RELAY_LOOSE), "WIDE_SQUARE_UP=1 needs WIDE_RELAY_LOOSE=1 (the square-up relay lands ~2 cm off by design)"
# STACK CHECK (2026-11-22, opt-in, WIDE_STACK_CHECK=1; engine.stack_stab): the planner checks every set-down onto an object for
# quasi-static stability (the combined COM above each contact inside its contact polygon, over the expected landing and its spread) and
# re-aims it by up to stack_stab.AIM_MAX when that restores the margin, else refuses it ("unstable stack"); the hand's approach and
# retreat must keep stack_stab.DISTURB_MIN from every neighbour, else the set-down is refused ("approach disturbs"); relay spots must keep
# it for their descent and retreat (free_ok), so chains route around columns; a loose landing too close to a neighbour for its later
# pick is refused. Off by default; the guarded rerun (GUARD_PREREG.md) runs with it unset.
STACK_CHECK = os.environ.get("WIDE_STACK_CHECK", "0") == "1"
# RECOVERY (2026-11-22, opt-in, WIDE_RECOVER=1; engine.wide_recover): executed runs read the measured scene after every step, pick a goal
# set-down that missed its support (distance only, upright on the table) again, re-queue goals an earlier step reached and a later one
# knocked off (upright, free, bottom-up), and stop at once on a broken goal nothing would mend. Bounded per object and per run. Executed
# runs only (plan-only plans are unchanged); not for rearrangements. Off by default.
RECOVER = os.environ.get("WIDE_RECOVER", "0") == "1"
# RECOVERY FOR REARRANGEMENTS (2026-11-22, opt-in, WIDE_RECOVER_REARR=1 with WIDE_RECOVER=1): blocks_plan sequences (park / table / via /
# on / in steps) get the retries: a place step that dropped or missed its object, which then lies upright on the table, is queued
# again (a park spot is chosen again). Goal repairs and early stops stay off for them: a rearrangement breaks goals on purpose
# mid-sequence (the Sussman anomaly). A separate flag so WIDE_RECOVER keeps the meaning the COMBO A/B pinned. Off by default.
RECOVER_REARR = os.environ.get("WIDE_RECOVER_REARR", "0") == "1"
# RE-SEAT (2026-11-22, opt-in, WIDE_RESEAT=1 with WIDE_RECOVER=1 and WIDE_STACK_CHECK=1): an executed set-down onto an object that the
# stack check refuses as unstable, where the support itself stands on another object, upright and carrying nothing else, first re-seats
# the support (picks it and sets it down again, aimed at its column's axis), then plans the step again. Counted in the recovery budget.
# The re-seat is a raised pick (certified per raised_cert.json, or WIDE_RAISED_PICK=1 as dev). Corner world on the stand-in: 6 of the
# 11 failures left with every flag on were such refusals. Off by default.
RESEAT = os.environ.get("WIDE_RESEAT", "0") == "1"
# CHAIN SEARCH (2026-11-22, opt-in, WIDE_CHAIN_SEARCH=1; planner v1 only): 10 of the 96 dev tasks (9 bin steps) fail planning with 'no
# relay chain'. The greedy hop_chain takes the longest free reach and never looks ahead: a pick 1 mm off the nominal line makes the
# 17 cm reach 17.0003 cm, the 16 cm one leaves the spot 17.07 cm away, and every spot past it is blocked (wide98_5). With the flag, a
# chain the greedy search cannot find is searched exhaustively (hop_chain_search: fewest relays, then the smallest x offsets, then
# the shortest path, on the same spots and offsets), and a task whose default goal order still cannot be planned tries the other
# goal orders (wide_plan.search_order with this planner; far-first first); a rearrangement whose first blocks_plan sequence cannot be
# planned takes the cheapest clean one (as planner v2 does). All act only where the default plan fails, so every plan v1 already
# makes is unchanged.
CHAIN_SEARCH = os.environ.get("WIDE_CHAIN_SEARCH", "0") == "1"
# LANDING CLEARANCE (2026-11-22, opt-in, WIDE_LANDING_CLEAR=1; stack_stab.landing_gap): a relay spot must also keep LAND_GAP between the
# object's footprint at its EXPECTED LANDING (spot + the hand's landing offset, + a rotated unaligned pick's extra along the carry on a
# first hop; squared, grown by stack_stab.LAND_R) and every neighbour's footprint. The 5 cm centre rule ignores footprints and the
# 8-16 mm landing shift: on the kinematic stand-in 21 of the 22 remaining tips (chain+recover) were relays whose spot sat at the rule's
# edge before a 4 cm base and whose landing came down on its edge. Where no chain keeps it, the plain chain is used, flagged
# (landing_fallback), so it never plans less. Off by default.
LANDING_CLEAR = os.environ.get("WIDE_LANDING_CLEAR", "0") == "1"
LAND_GAP = 0.004                        # m: footprint gap kept at the expected landing (beyond the LAND_R spread)
# DYNAMIC SET-DOWN CHECK (2026-11-22, opt-in, WIDE_DROP_CHECK=1; engine.drop_check): every set-down onto an object is drop-tested
# (MuJoCo, the column and its neighbours only, no robot): the object released at its expected landing must leave the column standing
# at lateral release speeds up to drop_check.V_REF along and across the carry. Otherwise the smallest re-aim (<= stack_stab.AIM_MAX,
# inside the goal and the quasi-static margin) that passes is applied, else the set-down is refused ("dynamic: ..."). The wide92_3
# diagnostic's tower fell at a set-down the quasi-static check passed; V_REF (0.15 m/s) is conservative and does not catch that fall
# (the release alone needed ~0.26 m/s there; the hand's own contact is the likelier cause). Every margin is recorded. Off by default.
DROP_CHECK = os.environ.get("WIDE_DROP_CHECK", "0") == "1"
# RELEASE CHECK (2026-11-22, opt-in, WIDE_RELEASE_CHECK=1; engine.release_check): the fingers' low points hang ~1.5 mm above the carried
# object's bottom, out to ~3 cm along the pinch axis; on a set-down onto a FRAGILE column (the support itself stands on an object) they
# sit just above any top reaching past the object's faces. The set-down is re-aimed (<= stack_stab.AIM_MAX, goal and quasi-static
# margin kept) to the landing where they reach least over such tops. Record-first: never refuses (uncalibrated: one recorded fall);
# every onto-object set-down records `release` (depth over tops, fragile, aim). Off by default.
RELEASE_CHECK = os.environ.get("WIDE_RELEASE_CHECK", "0") == "1"
RELAY_SLACK = 0.04                      # m: twice the place rule; a landing further off is a mis-grasp, not a relay offset
# CLEARANCE GUARD (2026-11-22, Rohit): an accepted landing must keep RELAY_CLEAR_MIN beyond the plan's clearance (the margin clear_fn or
# the v1 rule returns: distance minus CLEAR_BASE / TALL_CLEAR / SPOT_GAP), not merely >= 0. Loose A/B seed 92: wide92_3 accepted its
# step-3 relay 4.6 and 2.8 mm inside that rule's edge at both dt and the tower ended on the table both times; the other 5 accepted
# landings kept 57.8-276.3 mm. WIDE_RELAY_CLEAR_MIN=0 restores the unguarded rule (the A/B's), recorded per run.
RELAY_CLEAR_MIN = float(os.environ.get("WIDE_RELAY_CLEAR_MIN", "0.010"))
DISTURB_TOL = 0.005                     # m: an object other than the moved one that a step shifted by more than this (xy or z) is recorded
LOOSE_PREDS = ("relay", "clear", "park", "table")


def loose_margin(xy, others, taken):
    """The v1 clearance margin a loose landing at xy keeps: 5 cm from every other object centre, SPOT_GAP from every reserved spot."""
    xy = np.asarray(xy, float)[:2]
    return min([float(np.linalg.norm(xy - np.asarray(p, float)[:2])) - 0.05 for p in others.values()] + [float(np.linalg.norm(xy - np.asarray(t, float)[:2])) - SPOT_GAP for t in taken] + [np.inf])


def relay_accept(st, reasons, landing, tgt, others, half_a, taken, nom, clear_fn=None, top=None):
    """Is this failed set-down an acceptable loose relay? Pure. st: the step; reasons: the executor's failed checks; landing: the object's
    measured centre (x, y, z, task frame); tgt: the planned spot (xy); others: {id: centre} of the other objects; half_a: the moved
    object's half height; taken: reserved spots other than tgt; clear_fn(xy) -> clearance margin (planner v2), else the v1 rule
    (5 cm from every object, SPOT_GAP from every reserved spot). Returns (accepted, detail)."""
    from engine import precision_pinch as PP
    top = PP.TOP if top is None else top
    if st.get("onto") not in ("@relay", "@park") or st["pred"][0] not in LOOSE_PREDS: return False, dict(refused="not a planner-chosen table spot")
    if not reasons or set(reasons) != {"place_err>=2cm"}: return False, dict(refused=f"failed checks {sorted(set(reasons or []))}, not the distance alone")
    xy = np.asarray(landing[:2], float); off = float(np.linalg.norm(xy - np.asarray(tgt, float)))
    if off > RELAY_SLACK: return False, dict(refused=f"{1000*off:.1f} mm from the spot > {1000*RELAY_SLACK:.0f}", off_mm=round(1000*off, 1))
    if abs(float(landing[2]) - (top + half_a)) >= 0.01: return False, dict(refused="not standing on the table top", off_mm=round(1000*off, 1))
    y_lo, y_hi = nom[1] + TABLE_Y_REL[0] + 0.02, nom[1] + TABLE_Y_REL[1] - 0.02
    if xy[0] < TABLE_X_MIN or not y_lo <= xy[1] <= y_hi: return False, dict(refused="off the table's usable area", off_mm=round(1000*off, 1))
    if clear_fn is not None: m = float(clear_fn(xy))
    else: m = loose_margin(xy, others, taken)
    if m < RELAY_CLEAR_MIN: return False, dict(refused=f"clearance {1000*m:.1f} mm < {1000*RELAY_CLEAR_MIN:.0f}", off_mm=round(1000*off, 1), clear_mm=(round(1000*m, 1) if np.isfinite(m) else None))
    return True, dict(off_mm=round(1000*off, 1), clear_mm=(round(1000*m, 1) if np.isfinite(m) else None))


def scene_poses(w, a, others, sh):
    """Every object's measured pose after a step, task frame: {id: [x, y, z, yaw_deg]} from the child's world (obj = the moved object a,
    extra_j = others[j]); sh: the stance shift the child's table frame carries. Record only."""
    out = {}
    for k, e in [(a, w["obj"])] + [(k, w[f"extra_{j}"]) for j, k in enumerate(others)]:
        p = np.array(e["pos"], float) - sh; out[k] = [round(float(v), 4) for v in p[:3]] + [round(float(e.get("yaw_deg", 0.0)), 2)]
    return out


def disturbed(before, scene, a, tol=None):
    """Objects other than the moved one a that this step shifted by more than tol (xy or z): {id: [dxy_mm, dz_mm]}. before: {id: centre}
    (the run's world before the step); scene: scene_poses after it. Pure. Record only: the step that knocks a stack over shows here."""
    tol = DISTURB_TOL if tol is None else tol; out = {}
    for k, p in scene.items():
        if k == a or k not in before: continue
        b = np.asarray(before[k], float); dxy = float(np.linalg.norm(np.asarray(p[:2]) - b[:2])); dz = float(p[2] - b[2])
        if dxy > tol or abs(dz) > tol: out[k] = [round(1000*dxy, 1), round(1000*dz, 1)]
    return out


def pending_relays(queue, a):
    """How many steps at the front of the queue are relay hops of object a (the rest of the chain a loose relay re-plans)."""
    j = 0
    while j < len(queue) and queue[j].get("obj") == a and queue[j].get("onto") == "@relay" and queue[j]["pred"][0] == "relay": j += 1
    return j


def run_wide(spec, dt=1e-3, seed=0, verbose=True, record=None, plan_only=False, order=None, stance0=None, extra_tables=None, bound=None):
    """stance0: the robot's starting stance in this table's frame (corner world: the measured end of the transit walk; default home).
    bound: plan_only order search (wide_plan.search_order with prune): stop once wide_plan.partial_cost reaches it (result error 'pruned').
    extra_tables(stance) -> list of other table tops in the robot frame at that stance (precision_pinch.EXTRA_TABLES), or None."""
    from engine import precision_pinch as PP, object_path as OP, precision_pinch_edge as PE
    if STACK_CHECK and SS.FAST and order is None and bound is None: SS.reset_scenes()      # a new task: its order search fills the cache again
    if "cube25" not in PP.OBJECTS: PP.OBJECTS["cube25"] = dict(kind="box", size=(0.0125, 0.0125, 0.0125), mass=0.040, h=0.025, width=0.025)
    TOP = PP.TOP; nom = nominal("right")      # the task frame: the right hand's nominal spot at home (both hands)
    from engine import blocks_plan as BP
    rearr = BP.is_rearrangement(spec)         # stacked starts / 'table' goals: the symbolic planner orders every move, parks included (fixed order)
    if rearr:
        try: cands = BP.plans(spec)
        except ValueError as ex: return dict(task=spec.get("name"), dt=dt, world="wide", plan=[], steps=[dict(step=0, pred=["valid"], ok=False, reasons=[str(ex)[:200]])], walks=[], ok=False, error=str(ex)[:200])
        pick, tried = 0, 1
        if isinstance(order, tuple) and order[0] == "sym": pick = order[1]
        elif WP.enabled() and len(cands) > 1:      # planner v2: the first symbolic sequence (fewest moves first) whose geometric plan is clean
            best = None
            for i in range(len(cands)):
                c = WP.plan_cost(run_wide(spec, dt, seed, verbose=False, plan_only=True, order=("sym", i))); c = (c[0], c[1], len(cands[i]), c[2], c[3]); tried = i + 1
                if best is None or c < best[1]: best = (i, c)
                if c[0] == 0 and c[1] == 0: break
            pick = best[0]
        elif CHAIN_SEARCH and order is None and len(cands) > 1:     # v1: the first sequence, unless it cannot be planned (then v2's choice)
            c0 = WP.plan_cost(run_wide(spec, dt, seed, verbose=False, plan_only=True, order=("sym", 0)))
            if c0[0]:
                best = None
                for i in range(1, len(cands)):
                    c = WP.plan_cost(run_wide(spec, dt, seed, verbose=False, plan_only=True, order=("sym", i))); c = (c[0], c[1], len(cands[i]), c[2], c[3]); tried = i + 1
                    if best is None or c < best[1]: best = (i, c)
                    if c[0] == 0 and c[1] == 0: break
                if best is not None and not best[1][0]: pick = best[0]
        steps = BP.to_steps(spec, cands[pick])
    elif RL.is_relational(spec):     # spatial relations: one place step per mover onto its solved table spot (engine.relations)
        ri = order[1] if isinstance(order, tuple) and order[0] == "rel" else 0; rtried = 1
        if order is None:            # the first solution the planner can plan (a valid one may need a chain past objects it put in the way)
            for i_ in range(RL.MAX_SOLUTIONS):
                r_ = run_wide(spec, dt, seed, verbose=False, plan_only=True, order=("rel", i_), stance0=stance0, extra_tables=extra_tables)
                if str(r_.get("error", "")).startswith("relation solution"): break        # past the last solution
                rtried = i_ + 1
                if WP.plan_cost(r_)[0] == 0: ri = i_; break
        try: steps = RL.compile_steps(spec, nom, TOP, ri)
        except ValueError as ex: return dict(task=spec.get("name"), dt=dt, world="wide", plan=[], steps=[dict(step=0, pred=["relations"], ok=False, reasons=[str(ex)[:200]])], walks=[], ok=False, error=str(ex)[:200])
        rel_seq = dict(order="relations", solution=ri, tried=rtried)
    else: steps = compile_goal(spec)
    rel = RL.is_relational(spec)
    objs = {o["id"]: o for o in spec["scene"]["objects"]}
    seq = dict(order="symbolic", moves=[list(m) for m in cands[pick]], cost=len(cands[pick]), candidate=pick, candidates=len(cands), tried=tried,
               **({"chain_search": "symbolic"} if CHAIN_SEARCH and not WP.enabled() and pick else {})) if rearr else None
    if rel: seq = rel_seq
    if WP.enabled() and not rearr and not rel:        # planner v2: sequence search over goal orders (plan_only, no physics); far-first is the first candidate
        if order is None:
            prune = STACK_CHECK and SS.FAST
            order, cost, n_tried = WP.search_order(steps, objs, lambda o, b=None: run_wide(spec, dt, seed, verbose=False, plan_only=True, order=o, bound=b), prune=prune)
            seq = dict(order=order, cost=list(cost), orders_tried=n_tried)
        steps = WP.apply_order(steps, order)
    elif CHAIN_SEARCH and not rearr and not rel:      # planner v1: other goal orders only where the default order cannot be planned
        if order is None:
            dflt = [s_["obj"] for s_ in steps if s_["executor"] == "place"]
            pf = lambda o: run_wide(spec, dt, seed, verbose=False, plan_only=True, order=o, stance0=stance0, extra_tables=extra_tables)
            r0 = pf(dflt)
            if WP.plan_cost(r0)[0]:
                o_, c_, n_ = WP.search_order(steps, objs, pf)
                if not c_[0] and o_ != dflt: steps = WP.apply_order(steps, o_); seq = dict(order=o_, default_order=dflt, cost=list(c_), orders_tried=n_, chain_search="order")
            elif any(p_.get("chain_search") for p_ in r0["plan"]): seq = dict(order=dflt, default_order=dflt, chain_search="chain")
        else: steps = WP.apply_order(steps, order)
    def half(k): return half_z(objs[k]["kind"])
    def z_start(k):         # an object that starts on another stands on that object's top (blocks_plan validated the chain)
        on = objs[k].get("on"); return TOP + half(k) if on is None else z_start(on) + half(on) + half(k)
    world = {k: np.array([nom[0] + o["xy"][0], nom[1] + o["xy"][1], z_start(k)]) for k, o in objs.items() if "size" in CATALOG[o["kind"]]}
    regions = {k: nom + np.array(o["xy"]) for k, o in objs.items() if CATALOG[o["kind"]].get("region")}
    off = [k for k, o in objs.items() if ("size" in CATALOG[o["kind"]] or CATALOG[o["kind"]].get("region")) and not on_table(o)]
    if off:      # a task with an object off the table end is invalid, not a manipulation failure (2026-11-20 generator bug)
        return dict(task=spec.get("name"), dt=dt, world="wide", plan=[], steps=[dict(step=0, pred=["valid"], ok=False, reasons=[f"objects off the table: {off}"])], walks=[], ok=False, error=f"objects off the table: {off}")
    stance = np.zeros(2) if stance0 is None else np.asarray(stance0, float).copy(); taken = []; cleared = {}
    sup = {k: objs[k].get("on") for k in world}          # what each object stands on (None = the table or a region): raised-pick levels
    yaw = {k: float(o.get("yaw", 0.0)) for k, o in objs.items()}      # deg, table frame; updated from the measured world after every step
    res = dict(task=spec.get("name"), dt=dt, world="wide", plan=[], steps=[], walks=[], **({"sequence": seq} if seq else {}))
    def bodies(at=None):        # the scene for engine.stack_stab: every object as it stands now (measured during execution); at: {id: centre} overrides
        P = world if at is None else dict(world, **at)
        return [dict(id=k, xy=np.asarray(P[k][:2], float).copy(), zc=float(P[k][2]), hz=half(k), shape=geom(objs[k]["kind"])[0], size=geom(objs[k]["kind"])[1],
                     yaw_deg=yaw[k], mass=float(CATALOG[objs[k]["kind"]]["mass"])) for k in world]

    stack_spots = [True]        # cleared while a fallback chain is planned without the stack spot margin
    rec_on = RECOVER and not plan_only and (not rearr or RECOVER_REARR)      # RECOVER: what the run has reached, and the recoveries it has spent
    goal_of = {g[1]: list(g) for g in spec["goal"] if len(g) > 1}; reached = set(); rec_n = {}; up = {}
    def foot(k): return WR.foot_r(geom(objs[k]["kind"])[1], geom(objs[k]["kind"])[0])
    def stack_spot_ok(c, moving):       # STACK_CHECK: the descent onto c, the retreat and the later pick keep DISTURB_MIN from every neighbour
        return not STACK_CHECK or not stack_spots[0] or moving is None or SS.spot_margin(bodies(), moving, c, TOP) >= 0

    def free_ok(c, moving=None):
        if WP.enabled(): return WP.clearance(c, world, half, moving, taken, SPOT_GAP) >= 0 and stack_spot_ok(c, moving)      # planner v2: tall neighbours keep TALL_CLEAR
        return all(np.linalg.norm(c - world[k][:2]) >= 0.05 for k in world if k != moving) and all(np.linalg.norm(c - t) >= SPOT_GAP for t in taken) and stack_spot_ok(c, moving)

    def walk(target_stance):
        segs = walk_plan(np.asarray(target_stance) - stance); out = []
        for D in segs:
            res.setdefault("walk_plan", []).append(np.round(D, 4).tolist())
            if plan_only: stance[:] = stance + D; out.append(dict(plan=D.round(4).tolist())); continue
            r_ = WI.walk_to(float(D[0]), float(D[1]), dt); out.append(r_); res["walks"].append(r_)
            if r_["reason"] is not None: return out, f"walk: {r_['reason']}"
            stance[:] = stance + np.asarray(r_["measured"])     # the measured stance, not the requested one
        return out, None
    need = {}
    for st_ in steps:       # spots per region from the steps, not the goals: a rearrangement may also park objects in a bin
        if st_.get("onto") in regions: need[st_["onto"]] = need.get(st_["onto"], 0) + 1
    spots = {r: region_spots(regions[r], n, nom) for r, n in need.items()}
    PP.TABLE_HY, PP.TABLE_CY = TABLE_HY, TABLE_CY
    try:
        queue = []
        for st in steps:
            if st["executor"] not in ("place", "catch", "throw"): res.update(ok=False, error=f"wide world runs place, catch and throw steps, got {st['executor']}"); return res
            queue.append(st)
        si = -1
        while queue:
            if bound is not None and plan_only and WP.partial_cost(res) >= tuple(bound):
                SS.STATS["pruned"] += 1; res.update(ok=False, error="pruned"); return res
            _drop_plant_cache(); st = queue.pop(0); si += 1; a = st["obj"]
            if st["executor"] in ("catch", "throw"):
                # open-floor skill at the robot's MEASURED stance: the wide table and every object on it are in the scene (shared_world),
                # as free bodies in the robot frame; the skill's own pass rule decides the predicate; disturbance of the table world is audited
                from engine import shared_world as SW
                if plan_only: res["plan"].append(dict(step=si + 1, executor=st["executor"], stance=np.round(stance, 4).tolist())); continue
                SW.WORLD = dict(table_dx=round(float(-stance[0]), 4), table_dy=round(float(-stance[1]), 4), table_hy=TABLE_HY, table_cy=TABLE_CY,
                                boxes=[dict(name=k, kind=geom(objs[k]["kind"])[0], size=list(geom(objs[k]["kind"])[1]), half=list(geom(objs[k]["kind"])[1]) if geom(objs[k]["kind"])[0] == "box" else [geom(objs[k]["kind"])[1][0]]*2 + [geom(objs[k]["kind"])[1][1]],
                                            pos=[float(p_[0] - stance[0]), float(p_[1] - stance[1]), float(p_[2])], mass=float(CATALOG[objs[k]["kind"]]["mass"]),
                                            **({"yaw": round(float(np.radians(yaw[k])), 4)} if abs(yaw[k]) > 0.05 else {})) for k, p_ in world.items()])
                try: r = TI._run_other(st, objs, dt, si)
                finally: SW.WORLD = None
                res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=r["ok"], reasons=r.get("reasons", []), stance=np.round(stance, 4).tolist(), detail={k_: v for k_, v in r.items() if k_ not in ("cfg", "z", "trace")}))
                if verbose: print(f"WIDE step {si + 1} {st['pred']} stance {np.round(stance, 3).tolist()}: ok {r['ok']} {r.get('reasons')}", flush=True)
                if not r["ok"]: res["ok"] = False; return res
                continue
            cls = PINCH_CLASS.get(objs[a]["kind"])
            if cls is None: res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=[f"no certified grasp for kind {objs[a]['kind']}"])); res["ok"] = False; return res
            pos = world[a].copy()
            if st["onto"] == "@relay": tgt = np.array(st["relay_xy"])
            elif st["onto"] == "@park":         # a free table spot inside one stance's carry, chosen on the world as it stands now
                later = [world[q["onto"]][:2] for q in queue if q.get("onto") in world] + [p_ for r_ in spots.values() for p_ in r_]
                ends = lambda q: world[q["onto"]][:2] if q.get("onto") in world else (regions[q["onto"]] if q.get("onto") in regions else None)
                corr = [(min(world[q["obj"]][1], e_[1]), max(world[q["obj"]][1], e_[1])) for q in queue if q.get("obj") in world and q["obj"] != a and (e_ := ends(q)) is not None]
                tgt = WP.park_spot(pos[:2], world, half, a, taken, nom, HOP_MAX, (nom[1] + TABLE_Y_REL[0] + 0.03, nom[1] + TABLE_Y_REL[1] - 0.03), TABLE_X_MIN, SPOT_GAP, avoid=later, corridors=corr)
                if tgt is None: res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=["no park spot in reach"])); res["ok"] = False; return res
                taken.append(tgt)
            elif "_tgt" in st: tgt = np.array(st["_tgt"])        # a hopped step keeps the set-down spot chosen before its relays
            elif st["onto"] in world:
                col_ = st["onto"]
                if COLUMN_AIM:          # aim at the column's base axis: every level above the first then lands centred on its support
                    while sup.get(col_) is not None: col_ = sup[col_]
                tgt = world[col_][:2].copy()
            else:      # region: the next of the spots planned for this region up front (region_spots)
                if not spots.get(st["onto"]): res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=["no free spot in region"])); res["ok"] = False; return res
                tgt = spots[st["onto"]].pop(0); taken.append(tgt)
            if st["onto"] not in ("@relay", "@park"):
                fallback = False
                # offset-aware first hop (loose relays): an unaligned pick at yaw lands wp.expected_offset further along the carry (8 mm
                # unrotated, ~21 mm past 37.5 deg), so a relay spot one stance from the pick must also be clear where it will land, or the
                # loose rule refuses the landing (A/B s97/s98 replays: -15 to -19 mm) or the object meets a neighbour. Checked when > 10 mm.
                eo = WP.expected_offset(WP.fold_yaw_deg(yaw[a], geom(objs[a]["kind"])))
                rot = RELAY_LOOSE and eo > 0.010 and not yaw_align_for(objs[a]["kind"], yaw[a], carry_side(pos[:2], tgt))
                ov = np.array([0.0, eo*(1.0 if tgt[1] >= pos[1] else -1.0)])
                def aware(fn, p0=pos[:2].copy()):
                    return lambda c: min(fn(c), fn(np.asarray(c) + ov)) if np.linalg.norm(np.asarray(c) - p0) <= HOP_MAX + 1e-9 else fn(c)
                la = None
                if LANDING_CLEAR:       # the footprint gap at each relay's expected landing (first hops carry a rotated pick's extra offset)
                    bs_, sg_, hs_, p0_ = bodies(), (1.0 if tgt[1] >= pos[1] else -1.0), carry_side(pos[:2], tgt), pos[:2].copy()
                    def la(c, bs_=bs_, sg_=sg_, hs_=hs_, p0_=p0_):
                        c = np.asarray(c, float); first = float(np.linalg.norm(c - p0_)) <= HOP_MAX + 1e-9
                        return SS.landing_gap(bs_, a, c + landing_offset_for(yaw[a], geom(objs[a]["kind"]), objs[a]["kind"], sg_, first, hs_)) - LAND_GAP
                if WP.enabled():
                    cl = lambda c: WP.clearance(c, world, half, a, taken, SPOT_GAP) if not (STACK_CHECK and stack_spots[0]) else min(WP.clearance(c, world, half, a, taken, SPOT_GAP), SS.spot_margin(bodies(), a, c, TOP))
                    if la is not None: cl0 = cl; cl = lambda c: min(cl0(c), la(c))
                    hops = WP.hop_chain2(pos[:2], tgt, nom, aware(cl), HOP_MAX, raised=st["onto"] in world, x_min=TABLE_X_MIN) if rot else None
                    if hops is None: hops = WP.hop_chain2(pos[:2], tgt, nom, cl, HOP_MAX, raised=st["onto"] in world, x_min=TABLE_X_MIN)
                    elif hops: res["plan"].append(dict(obj=a, offset_aware=True))
                    if hops is None and la is not None:       # no chain keeps the landing gap: the chain without it, flagged
                        hops = WP.hop_chain2(pos[:2], tgt, nom, cl0, HOP_MAX, raised=st["onto"] in world, x_min=TABLE_X_MIN)
                        if hops is not None: res["plan"].append(dict(obj=a, landing_fallback=True))
                    if hops is None:        # no chain keeps every v2 clearance: the v1 chain (5 cm rule), flagged, so v2 never plans less than v1
                        fallback = True; hops = hop_chain(pos[:2], tgt, nom, lambda c: all(np.linalg.norm(c - world[k][:2]) >= 0.05 for k in world if k != a) and all(np.linalg.norm(c - t) >= SPOT_GAP for t in taken))
                    if hops is None and not rearr:        # still blocked: move the nearest unmoved blocker forward one stance, then plan this carry again
                        fin = {q["obj"]: q for q in queue if q["executor"] == "place" and q["onto"] != "@relay"}; fin[a] = st
                        def final_xy(k, seen=()):       # where k's stack finally stands: follow 'onto' through supports that still move
                            q = fin[k]
                            if q.get("_tgt"): return np.asarray(q["_tgt"])
                            if q["onto"] in fin and q["onto"] not in seen: return final_xy(q["onto"], seen + (k,))
                            return world[q["onto"]][:2] if q["onto"] in world else regions[q["onto"]]
                        gy = {k: float(final_xy(k)[1]) for k in fin if k != a}
                        bm = WP.blocker_move(pos[:2], tgt, a, world, half, nom, taken, gy, cleared, HOP_MAX, TABLE_X_MIN, SPOT_GAP)
                        if bm is not None:
                            b_, c_ = bm; cleared[b_] = cleared.get(b_, 0) + 1
                            queue.insert(0, dict(st, _tgt=[float(tgt[0]), float(tgt[1])]) if st["onto"] not in world and "_tgt" not in st else st)
                            queue.insert(0, dict(executor="place", obj=b_, onto="@relay", relay_xy=[float(c_[0]), float(c_[1])], pred=["clear", b_]))
                            res["plan"].append(dict(obj=a, onto=st["onto"], blocked_by=b_, clear_to=np.round(c_, 3).tolist())); si -= 1; continue
                else:
                    fa = (lambda c: free_ok(c, a)) if la is None else (lambda c: free_ok(c, a) and la(c) >= 0)
                    fo = lambda c: 1.0 if fa(c) else -1.0
                    hops = hop_chain(pos[:2], tgt, nom, lambda c: aware(fo)(c) >= 0) if rot else None
                    if hops is None: hops = hop_chain(pos[:2], tgt, nom, fa)
                    elif hops: res["plan"].append(dict(obj=a, offset_aware=True))
                    if hops is None and CHAIN_SEARCH:     # the greedy chain found none: search every chain on the same spots
                        hops = hop_chain_search(pos[:2], tgt, nom, fa)
                        if hops is not None: res["plan"].append(dict(obj=a, chain_search=True))
                    if hops is None and la is not None:       # no chain keeps the landing gap: the chain without it, flagged (never plans less)
                        hops = hop_chain(pos[:2], tgt, nom, lambda c: free_ok(c, a))
                        if hops is None and CHAIN_SEARCH: hops = hop_chain_search(pos[:2], tgt, nom, lambda c: free_ok(c, a))
                        if hops is not None: res["plan"].append(dict(obj=a, landing_fallback=True))
                    if hops is None and STACK_CHECK:     # no chain keeps the column margin: the plain chain, flagged (the check never plans less)
                        stack_spots[0] = False
                        try: hops = hop_chain(pos[:2], tgt, nom, lambda c: free_ok(c, a))
                        finally: stack_spots[0] = True
                        if hops is not None: res["plan"].append(dict(obj=a, stack_fallback=True))
                if hops is None: res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=["no relay chain"])); res["ok"] = False; return res
                if SQUARE_UP and not hops and st["onto"] in world and not st.get("_squared"):
                    yf = WP.fold_yaw_deg(yaw[a], geom(objs[a]["kind"]))
                    if abs(yf) > WP.YAW_PLACE_MAX_DEG and not yaw_align_for(objs[a]["kind"], yaw[a], carry_side(pos[:2], tgt)):
                        lf = (lambda c: WP.clearance(c, world, half, a, taken, SPOT_GAP)) if WP.enabled() else (lambda c: loose_margin(c, {k: p_ for k, p_ in world.items() if k != a}, taken))
                        c_ = WP.square_up_spot(pos[:2], tgt, nom, (lambda c: WP.clearance(c, world, half, a, taken, SPOT_GAP)) if WP.enabled() else (lambda c: 1.0 if free_ok(c, a) else -1.0), HOP_MAX, TABLE_X_MIN,
                                               land_fn=lf, land_min=RELAY_CLEAR_MIN)
                        res["plan"].append(dict(obj=a, onto=st["onto"], square_up=(None if c_ is None else np.round(c_, 3).tolist()), yaw_fold=round(yf, 1)))
                        if c_ is not None:
                            queue.insert(0, dict(st, _squared=True)); queue.insert(0, dict(executor="place", obj=a, onto="@relay", relay_xy=[float(c_[0]), float(c_[1])], pred=["relay", a], square_up=True)); si -= 1; continue
                if hops:
                    for h in reversed(hops): queue.insert(0, dict(executor="place", obj=a, onto="@relay", relay_xy=[float(h[0]), float(h[1])], pred=["relay", a]))
                    queue.insert(len(hops), dict(st, _hopped=True, _tgt=[float(tgt[0]), float(tgt[1])])); si -= 1
                    res["plan"].append(dict(obj=a, onto=st["onto"], hops=[np.round(h, 3).tolist() for h in hops], fallback_v1=fallback)); continue
            # station: walk so the pick is at the certified spot of the hand that carries this way; the set-down must then be inside reach
            hs = carry_side(pos[:2], tgt); nm_s = nominal(hs); sg = 1.0 if hs == "right" else -1.0
            z0 = round(float(pos[2] - half(a) - TOP), 4); raised = sup.get(a) is not None      # the object stands on another one: a raised pick
            lvl = 1; y_ = sup.get(a)
            while y_ is not None: lvl += 1; y_ = sup.get(y_)
            stk = None; land_exp = None
            spot_aim = None
            if st.get("spot") and st["onto"] == "@spot":     # a relation spot: aim so the expected landing (hand bias + a rotated pick's extra) is the spot
                offs = np.asarray(WP.landing_offset(hs), float)      # the measured hand bias only (the rotated-pick extra over-corrects on the stand-in)
                land_exp = tgt.copy(); tgt = tgt - offs; spot_aim = np.round(-offs, 4).tolist()
            if STACK_CHECK:
                bs = bodies(); kind_a = objs[a]["kind"]
                off_ = np.asarray(WP.landing_offset(hs), float).copy()      # expected landing - target: the hand's bias, plus a rotated pick's extra
                if not yaw_align_for(kind_a, yaw[a], hs):
                    off_[1] += np.sign(tgt[1] - pos[1])*max(0.0, WP.expected_offset(WP.fold_yaw_deg(yaw[a], geom(kind_a))) - WP.OFFSET_NOMINAL)
                if st["onto"] in world:
                    ba = SS.best_aim(bs, a, st["onto"], tgt, off_, TOP)
                    land = tgt + np.asarray(ba["d"] if ba["d"] is not None else [0.0, 0.0]) + off_
                    pm = SS.path_margin(bs, a, pos[:2], land, float(world[st["onto"]][2] + half(st["onto"])), float(pos[2] - half(a)), top=TOP)
                    stk = dict(margin=ba["margin"], nominal=ba["nominal"], aim=ba["d"], worst=(ba["worst"] or {}).get("id"), path=pm["margin"], path_id=pm["id"], path_phase=pm["phase"])
                    why = (None if ba["ok"] else f"unstable stack: worst COM margin {1000*ba['margin']:.1f} mm at {(ba['worst'] or {}).get('id')} (< {1000*SS.STAB_MIN:.0f})") \
                        or (None if pm["margin"] >= 0 else f"approach disturbs {pm['id']} ({pm['phase']}: {1000*(pm['margin'] + SS.DISTURB_MIN):.1f} mm < {1000*SS.DISTURB_MIN:.0f})")
                    rot_x = abs(off_[1] - float(np.asarray(WP.landing_offset(hs))[1])) > 1e-9
                    if why and not ba["ok"] and rot_x and RELAY_LOOSE and not st.get("_squared"):
                        # re-plan: a rotated pick's extra offset is what topples the column; a square-up relay first (the pinch squares the object)
                        lf = lambda c: loose_margin(c, {k: p_ for k, p_ in world.items() if k != a}, taken)
                        c_ = WP.square_up_spot(pos[:2], tgt, nom, lambda c: 1.0 if free_ok(c, a) else -1.0, HOP_MAX, TABLE_X_MIN, land_fn=lf, land_min=RELAY_CLEAR_MIN)
                        if c_ is not None:
                            res["plan"].append(dict(obj=a, onto=st["onto"], square_up=np.round(c_, 3).tolist(), yaw_fold=round(WP.fold_yaw_deg(yaw[a], geom(kind_a)), 1), stack=stk))
                            queue.insert(0, dict(st, _squared=True)); queue.insert(0, dict(executor="place", obj=a, onto="@relay", relay_xy=[float(c_[0]), float(c_[1])], pred=["relay", a], square_up=True)); si -= 1; continue
                    s_, u_ = st["onto"], sup.get(st["onto"])
                    if why and not ba["ok"] and RESEAT and rec_on and u_ is not None and (up.get(s_) is None or up[s_] >= WR.UP_MIN) \
                            and not any(sup.get(k) == s_ for k in world if k not in (a, s_)) and rec_n.get(s_, 0) < WR.MAX_PER_OBJ and sum(rec_n.values()) < WR.MAX_TOTAL:
                        # re-seat: the support stands off-centre on its own support; set it down again on the column's axis, then this step again
                        rec_n[s_] = rec_n.get(s_, 0) + 1; g_ = goal_of.get(s_)
                        queue.insert(0, {k_: v for k_, v in st.items() if k_ not in ("_hopped", "_squared")})
                        queue.insert(0, dict(executor="place", obj=s_, onto=u_, pred=(g_ if g_ == ["on", s_, u_] else ["via", s_, u_]), recover="reseat"))
                        res.setdefault("recover", []).append(dict(step=si + 1, kind="reseat", obj=s_, onto=u_, for_obj=a, margin=ba["margin"], worst=(ba["worst"] or {}).get("id")))
                        res["plan"].append(dict(step=si + 1, obj=a, onto=s_, stack=stk, reseat=s_)); si -= 1; continue
                    if why: res["plan"].append(dict(step=si + 1, obj=a, onto=st["onto"], stack=stk)); res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=[why], stack=stk)); res["ok"] = False; return res
                    if any(abs(v) > 1e-9 for v in ba["d"]): tgt = tgt + np.asarray(ba["d"])       # re-aimed: the column keeps its margin
                    land_exp = tgt + off_
                else:       # a table spot: record what the hand passes (the spot itself was chosen with stack_spot_ok where the planner chose it)
                    pm = SS.path_margin(bs, a, pos[:2], tgt + off_, TOP, float(pos[2] - half(a)), top=TOP)
                    stk = dict(spot=SS.spot_margin(bs, a, tgt, TOP), path=pm["margin"], path_id=pm["id"], path_phase=pm["phase"])
            if DROP_CHECK and st["onto"] in world:     # dynamic: the column must survive the release at V_REF (re-aim, else refuse)
                kind_a = objs[a]["kind"]; sgc = 1.0 if tgt[1] >= pos[1] else -1.0
                offd = (land_exp - tgt) if land_exp is not None else landing_offset_for(yaw[a], geom(kind_a), kind_a, sgc, True, hs)
                bsd = bodies(); dr = DC.aim(bsd, a, tgt, offd, st["onto"], TOP, carry=(0.0, sgc), yaw_a=0.0)
                drp = dict(ok=dr["ok"], aim=dr["d"], nominal_ok=dr["nominal_ok"], v_ref=dr["v_ref"], fails=len(dr["fails"]))
                if dr["ok"]: drp["margin"] = DC.margin(bsd, a, tgt + np.asarray(dr["d"]) + offd, st["onto"], TOP, carry=(0.0, sgc))     # record: the A/B sets V_REF
                if not dr["ok"]:
                    why = f"dynamic: the set-down knocks the column (drop test at {dr['v_ref']:.2f} m/s, no aim within {1000*SS.AIM_MAX:.0f} mm holds it)"
                    res["plan"].append(dict(step=si + 1, obj=a, onto=st["onto"], drop=drp)); res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=[why], drop=drp)); res["ok"] = False; return res
                if any(abs(v) > 1e-9 for v in dr["d"]): tgt = tgt + np.asarray(dr["d"])
                land_exp = tgt + offd
            if RELEASE_CHECK and st["onto"] in world:      # the fingers at release: re-aim on fragile columns to keep them off reaching tops
                kind_a = objs[a]["kind"]; sgc = 1.0 if tgt[1] >= pos[1] else -1.0
                offr = (land_exp - tgt) if land_exp is not None else landing_offset_for(yaw[a], geom(kind_a), kind_a, sgc, True, hs)
                bsr = bodies(); fragile = sup.get(st["onto"]) is not None
                if fragile: rr = RC.aim(bsr, a, cls, hs, tgt, offr, 0.0, st["onto"], TOP)
                else:
                    r0_ = RC.depth(bsr, a, cls, hs, tgt + offr, 0.0, st["onto"]) or {}; rr = dict(d=[0.0, 0.0], nominal=r0_.get("depth"), depth=r0_.get("depth"), id=r0_.get("id"))
                rel = dict(fragile=fragile, aim=rr["d"], nominal=rr["nominal"], depth=rr["depth"], id=rr["id"])
                if any(abs(v) > 1e-9 for v in rr["d"]): tgt = tgt + np.asarray(rr["d"])
                land_exp = tgt + offr
            if hs == "left" and LEFT_CERT and not plan_only and objs[a]["kind"] not in CX.CERTIFIED_LEFT:
                res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=[f"left hand not certified for {objs[a]['kind']} (CERTIFIED_left.json; WIDE_LEFT_CERT=1 refuses it)"])); res["ok"] = False; return res
            if raised and not plan_only and os.environ.get("WIDE_RAISED_PICK") != "1" and not raised_certified(objs[a]["kind"], lvl, side=hs):
                res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=[f"raised pick not certified ({objs[a]['kind']} at level {lvl}{', left hand' if hs == 'left' else ''}; WIDE_RAISED_PICK=1 runs it as dev)"])); res["ok"] = False; return res
            if hs == "left" and not plan_only and not WI.enabled():
                res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=["a left-hand step needs WIDE_ISOLATE=1 (one hand side per process)"])); res["ok"] = False; return res
            S_t = station_for(pos[:2], nm_s, objs[a]["kind"], hs)
            if sg*float(tgt[1] - nm_s[1] - S_t[1]) > SETDOWN_Y_MAX + 1e-6:      # cannot happen after the hop chain unless the pick drifted; report
                res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=["set-down out of reach from the station"])); res["ok"] = False; return res
            wl, why = walk(S_t)
            if why: res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=[why], walks=wl)); res["ok"] = False; return res
            if not plan_only and not pick_ok(pos[:2], stance, nm_s, objs[a]["kind"], hs):     # closed-loop stationing: one corrective walk on the measured residual
                R_ = S_t - stance; L_ = float(np.linalg.norm(R_))
                if L_ >= 0.005:
                    # every walk stays inside the benched envelope (>= WALK_MIN): a short correction is walked out 4 cm past it, then back
                    u_ = R_/L_; legs = [R_] if L_ >= WALK_MIN else [R_ + 0.04*u_, -0.04*u_]
                    for D_ in legs:
                        r_ = WI.walk_to(float(D_[0]), float(D_[1]), dt); wl.append(dict(r_, corrective=True)); res["walks"].append(r_)
                        if r_["reason"] is not None: res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=[f"walk: {r_['reason']}"], walks=wl)); res["ok"] = False; return res
                        stance[:] = stance + np.asarray(r_["measured"])
            res["plan"].append(dict(step=si + 1, obj=a, onto=st["onto"], station=np.round(S_t, 3).tolist(), stance=np.round(stance, 4).tolist(), walk_segments=len(wl), hand=hs,
                                    pick=np.round(pos[:2], 4).tolist(), setdown=np.round(tgt, 4).tolist(),
                                    clear=(round(WP.clearance(tgt, world, half, a, [t_ for t_ in taken if np.linalg.norm(t_ - tgt) > 1e-6], SPOT_GAP), 4) if st["onto"] in ("@relay", "@park") else None),
                                    **({"raised_pick": z0, "raised_level": lvl, "raised_certified": raised_certified(objs[a]["kind"], lvl, side=hs)} if raised else {}),
                                    top_margin=(round(WP.top_margin(objs[st["onto"]]["kind"], hs), 4) if st["onto"] in world else None),
                                    **({"stack": stk} if stk else {}), **({"spot_aim": spot_aim} if spot_aim is not None else {}), **({"drop": drp} if DROP_CHECK and st["onto"] in world else {}), **({"release": rel} if RELEASE_CHECK and st["onto"] in world else {}), final_raised=bool(st["onto"] in world), final_hop=(round(float(np.linalg.norm(tgt - pos[:2])), 4) if st["onto"] != "@relay" else None)))
            sup[a] = st["onto"] if st["onto"] in world else None
            if plan_only:
                world[a] = np.array([tgt[0], tgt[1], world[st["onto"]][2] + half(st["onto"]) + half(a) if st["onto"] in world else TOP + half(a)])
                if land_exp is not None: world[a][:2] = land_exp        # STACK_CHECK: where it is expected to land (execution measures it), so the next level is checked on that
                if (RELAY_LOOSE or STACK_CHECK or DROP_CHECK or RELEASE_CHECK) and not yaw_align_for(objs[a]["kind"], yaw[a], hs): yaw[a] = 0.0     # the pinch squares the object (yaw probe: |end yaw| <= ~19 deg); execution measures it
                continue
            sh = np.array([-stance[0], -stance[1], 0.0]); PP.TABLE_DX, PP.TABLE_DY = round(float(sh[0]), 4), round(float(sh[1]), 4)
            PP.EXTRA_TABLES = extra_tables(stance.copy()) if extra_tables else []
            others = [k for k in world if k != a]; name = f"wd_{spec.get('name', 'task')}_s{si}_{seed}_{PP.TABLE_DX:+.4f}_{PP.TABLE_DY:+.4f}"
            PP.OBJECTS[name] = dict(PP.OBJECTS[cls], **({"z0": z0} if raised else {}), extras=[dict(kind=geom(objs[k]["kind"])[0], size=geom(objs[k]["kind"])[1], mass=CATALOG[objs[k]["kind"]]["mass"], dxy=tuple(np.round(world[k][:2] - pos[:2], 4)), z=round(float(world[k][2] - TOP), 4),
                                                           **({"yaw": round(float(np.radians(yaw[k])), 4)} if abs(yaw[k]) > 0.05 else {})) for k in others])
            sfx = "" if hs == "right" else "_left"       # a left-hand plan is derived in the child on first use (object_path.load_plan)
            if os.path.exists(f"{OP.OUT}/plan_{cls}{sfx}.json") and not os.path.exists(f"{OP.OUT}/plan_{name}{sfx}.json"): shutil.copy(f"{OP.OUT}/plan_{cls}{sfx}.json", f"{OP.OUT}/plan_{name}{sfx}.json")
            P = OP.load_plan(name) if hs == "right" else None; dxy = tgt - pos[:2]; os.environ["PLACE"] = f"{dxy[0]:.4f},{dxy[1]:.4f}"
            pert = dict(dx=round(float(pos[0] - nm_s[0] + sh[0]), 4), dy=round(float(pos[1] - nm_s[1] + sh[1]), 4), yaw=round(float(np.radians(yaw[a])), 4))
            align = yaw_align_for(objs[a]["kind"], yaw[a], hs)
            if align: os.environ["PICK_YAW_ALIGN"] = "1"
            try: r = WI.place(name, P, dt, seed, pert, (None if record is None else f"{record}_s{si + 1}.npz"), side=hs, cls=cls)
            finally:
                PP.TABLE_DX = 0.0; PP.TABLE_DY = 0.0; PP.EXTRA_TABLES = []
                if align: os.environ.pop("PICK_YAW_ALIGN", None)
            w = r.get("world")
            res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=r["ok"], reasons=r["reasons"], stance=np.round(stance, 4).tolist(), pert=pert, place_dxy=np.round(dxy, 4).tolist(),
                                     place=r.get("place"), child_peak_mib=r.get("child_peak_mib"), **({"yaw_align": True, "yaw_turn_deg": (r.get("node") or {}).get("yaw_turn_deg")} if align else {}), walks=[{k_: x.get(k_) for k_ in ("ok", "reason", "request", "measured", "err_mm", "upright_min")} for x in wl]))
            if w is not None:       # record only: the whole scene after every executed step, and what the step moved besides its object
                sc = scene_poses(w, a, others, sh); res["steps"][-1].update(scene=sc, disturbed=disturbed(world, sc, a))
            if TI.BIN_REGION and w is not None and not r["ok"] and st["onto"] in regions and r.get("reasons") and set(r["reasons"]) <= {"place_err>=2cm", "tipped"}:
                pa = np.array(w["obj"]["pos"]) - sh; off = np.abs(pa[:2] - regions[st["onto"]])
                if np.all(off < np.array(REGION_HALF) + 0.02) and pa[2] > TOP:
                    s_ = res["steps"][-1]; s_.update(ok=True, gate_reasons=s_["reasons"], reasons=[]); r = dict(r, ok=True)
            replan = False
            if RELAY_LOOSE and w is not None and not r["ok"] and st["onto"] in ("@relay", "@park"):
                pa = np.array(w["obj"]["pos"]) - sh; oth = {k: np.array(w[f"extra_{j}"]["pos"]) - sh for j, k in enumerate(others)}
                tk = [t_ for t_ in taken if np.linalg.norm(np.asarray(t_) - tgt) > 1e-6]
                cf = (lambda c: WP.clearance(c, dict(oth, **{a: pa}), half, a, tk, SPOT_GAP)) if WP.enabled() else None
                acc, det = relay_accept(st, r.get("reasons"), pa, tgt, oth, half(a), tk, nom, cf)
                s_ = res["steps"][-1]; s_["relay_loose"] = det
                if acc and STACK_CHECK and SS.spot_margin(bodies(dict(oth, **{a: pa})), a, pa[:2], TOP) < 0:      # the later pick from it would disturb a neighbour
                    acc = False; s_["relay_loose"] = dict(det, refused=f"a pick from the landing would pass within {1000*SS.DISTURB_MIN:.0f} mm of a neighbour")
                if acc:
                    s_.update(ok=True, gate_reasons=s_["reasons"], reasons=[]); r = dict(r, ok=True); replan = st["pred"][0] == "relay"
                    if st["onto"] == "@park": taken[:] = tk + [pa[:2].copy()]       # the park reserves where the object stands, not the missed spot
            retry = False
            if rec_on and w is not None and not r["ok"] and (st["onto"] in ("@relay", "@park") or list(st["pred"]) == goal_of.get(a) or (rearr and st["executor"] == "place") or st.get("spot")):
                pa = np.array(w["obj"]["pos"]) - sh; s_ = res["steps"][-1]
                ok_, why_ = WR.retryable(r.get("reasons"), pa, w["obj"].get("up"), half(a), TOP, TABLE_X_MIN, nom[1] + TABLE_Y_REL[0], nom[1] + TABLE_Y_REL[1])
                if ok_ and rec_n.get(a, 0) >= WR.MAX_PER_OBJ: ok_, why_ = False, f"{WR.MAX_PER_OBJ} recoveries of {a} already"
                if ok_ and sum(rec_n.values()) >= WR.MAX_TOTAL: ok_, why_ = False, f"recovery budget spent ({WR.MAX_TOTAL})"
                if ok_: s_.update(ok=True, gate_reasons=s_["reasons"], reasons=[], recover="retry"); r = dict(r, ok=True); retry = True
                else: s_["recover"] = dict(refused=why_)
            if verbose: print(f"WIDE step {si + 1} {st['pred']} stance {np.round(stance, 3).tolist()}: ok {r['ok']} {r['reasons']}", flush=True)
            if w is None or not r["ok"]: res["ok"] = False; return res
            if replan and (n_ := pending_relays(queue, a)):        # the rest of this object's chain is planned again from where it landed
                res["plan"].append(dict(obj=a, replan_from=np.round(np.array(w["obj"]["pos"])[:2] - sh[:2], 4).tolist(), dropped_relays=[q["relay_xy"] for q in queue[:n_]]))
                del queue[:n_]
            world[a] = np.array(w["obj"]["pos"]) - sh
            for j, k in enumerate(others): world[k] = np.array(w[f"extra_{j}"]["pos"]) - sh
            yaw[a] = float(w["obj"].get("yaw_deg", yaw[a]))
            for j, k in enumerate(others): yaw[k] = float(w[f"extra_{j}"].get("yaw_deg", yaw[k]))
            if rec_on:      # read the measured scene: what stands where, which goals hold, and what to do about the ones that broke
                up[a] = w["obj"].get("up")
                for j, k in enumerate(others): up[k] = w[f"extra_{j}"].get("up")
                sup.update({k: v for k, v in WR.supports(world, half, foot, TOP).items() if v != "?"})
                if retry:       # a relay hop: the rest of the chain is planned again from where the object lies; any other step goes again
                    rec_n[a] = rec_n.get(a, 0) + 1
                    if st["onto"] == "@relay" and st["pred"][0] == "relay": del queue[:pending_relays(queue, a)]
                    else:
                        if st["onto"] == "@park": taken[:] = [t_ for t_ in taken if np.linalg.norm(np.asarray(t_) - tgt) > 1e-6]      # chosen again
                        q_ = {k_: v for k_, v in st.items() if k_ not in ("_hopped", "_squared", "_tgt")}
                        if st["onto"] in regions: q_["_tgt"] = [float(tgt[0]), float(tgt[1])]       # the region spot it was given
                        if st.get("spot"): q_["_tgt"] = list(st["_tgt"])      # the relation's solved spot (tgt here is the aimed point)
                        queue.insert(0, dict(q_, recover="retry"))
                    res.setdefault("recover", []).append(dict(step=si + 1, kind="retry", obj=a, landing=np.round(world[a][:3], 4).tolist()))
                elif list(st["pred"]) == goal_of.get(a) and (WR.goal_check(st["pred"], world, half, regions, TOP, REGION_HALF) or {}).get("ok"): reached.add(a)
                pend = {q["obj"] for q in queue if "obj" in q}
                if rearr: continue        # rearrangements: retries only (goals are broken on purpose mid-sequence)
                fix, broken, why = WR.repairs(spec["goal"], reached, world, up, half, foot, TOP, rec_n, sum(rec_n.values()), pend, regions, REGION_HALF)
                if why:
                    res.setdefault("recover", []).append(dict(step=si + 1, kind="stop", broken=broken, why=why))
                    res["steps"].append(dict(step=si + 1, pred=["recover"], ok=False, reasons=[why], broken=broken)); res["ok"] = False; return res
                if fix:
                    for q in reversed(fix): queue.insert(0, q)
                    for q in fix: rec_n[q["obj"]] = rec_n.get(q["obj"], 0) + 1; reached.discard(q["obj"])
                    res.setdefault("recover", []).append(dict(step=si + 1, kind="repair", objs=[q["obj"] for q in fix], broken=broken, disturbed=res["steps"][-1].get("disturbed")))
    finally:
        PP.TABLE_HY, PP.TABLE_CY = 0.30, 0.0
        res["stance_end"] = np.round(stance, 4).tolist()
        res["walk_m"] = round(float(sum(np.linalg.norm(x["measured"]) for x in res["walks"] if x.get("measured"))), 3)
        res["n_place_steps"] = sum(1 for x in res["steps"] if x["pred"][0] in ("on", "in", "relay", "clear", "park", "via", "table"))
    if not plan_only: res.update(relay_clear_min=(RELAY_CLEAR_MIN if RELAY_LOOSE else None), scene_end={k: [round(float(v), 4) for v in p_[:3]] for k, p_ in world.items()})
    checks = [dict(pred=x["pred"], ok=x["ok"]) for x in res["steps"] if x["pred"][0] in ("hit", "caught")]
    for g in spec["goal"]:      # 'on' (within 2 cm, on its top), 'table' (standing on the table top itself), 'in' (inside the region)
        c = WR.goal_check(g, world, half, regions, TOP, REGION_HALF)
        if c is not None: checks.append(c)
    res["checks"] = checks; res["ok"] = bool(all(c["ok"] for c in checks)) and not plan_only
    return res


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "plan":
    spec = GENERATORS[os.environ.get("WIDE_GEN", "wide")](int(sys.argv[2]), int(sys.argv[3])); r = run_wide(spec, plan_only=True, verbose=False)
    print(json.dumps(dict(spec=spec, plan=r["plan"], error=r.get("error"), steps=r["steps"]), default=float, indent=1))

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "bench":
    k0, k1, dt, seed = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]); out = os.environ.get("REMOTE_OUT", "."); os.makedirs(out, exist_ok=True)
    for k in range(k0, k1):
        _drop_plant_cache(); spec = GENERATORS["widemix" if os.environ.get("WIDE_MIXED") == "1" else os.environ.get("WIDE_GEN", "wide")](k, seed); t0 = time.time()
        try: r = run_wide(spec, dt, seed=k, verbose=False)
        except Exception as ex: r = dict(ok=False, error=repr(ex)[:300])
        r.update(spec=spec, wall_s=round(time.time() - t0, 1)); json.dump(r, open(f"{out}/wide_{spec['name']}_{dt:g}.json", "w"), default=float, indent=1)
        fail = next((s_ for s_ in r.get("steps", []) if not s_["ok"]), None)
        print("WIDE", spec["name"], spec["shape"], "ok", r.get("ok"), "steps", len(r.get("steps", [])), "walk_m", r.get("walk_m"), "wall", r["wall_s"], "fail", (fail and (fail["pred"], fail["reasons"][:2])) or r.get("error"), flush=True)
