"""WIDE PLANNER v2 (v1.0.1 dev, 2026-11-20 Mac session): geometry-aware relay planning for the wide table world. Pure planning, no physics.

Why (dev evidence, wide88 + wide pilot 2): every relay pick and set-down on the open table passed except two classes the greedy hop chain
(task_wide.hop_chain) walks into:
  * TALL NEIGHBOUR: tower4 wide88_3 relayed its last cube to 4.4 cm (y) / 4.5 cm (x) from a 3-high stack; that pick then failed at both dt
    (1 ms: pads touching nothing at close; 0.5 ms: descent ended early). The free-spot rule only kept 5 cm between centres, whatever the
    neighbour's height. Every other relay pick in the s88 bench (25+) had no tall neighbour.
  * (withdrawn 2026-11-20) tower4 pilot2 k3 was first read as a far-corner set-down onto a raised support; it was a base generated past
    the table end (task_wide Y_HI bug), lying on the floor. The final-hop rule below stays available (WIDE_FINAL_RULE=1) but is off.
What v2 changes (all switchable, WIDE_PLAN=2; WIDE_PLAN=1 or unset keeps the v1.0.1 greedy chain):
  1. clearance(): a spot keeps CLEAR_BASE from every object centre and TALL_CLEAR from every column whose top stands more than TALL_DZ
     above the top of the object being handled (the hand's fingers come down around the object; a tall neighbour is in their way);
  2. hop_chain2(): shortest relay chain by Dijkstra over a grid of candidate spots (x on the plan band, 1 cm in y), lexicographic cost:
     fewest hops, then the final hop onto a RAISED support at most FINAL_HOP_MAX long and x-aligned with the support, then the largest
     clearance margin; the greedy chain is the special case that ignores the last two terms;
  4. plan_risks() (2026-11-20): set-downs onto an object whose top face leaves less than TOP_MARGIN_MIN around the expected landing
     offset (the s88 top-of-stack class); with object_path PLACE_AIM=1 the offset is corrected and the margin is the top's half extent;
  3. check_plan(): an independent checker of a planned task (plan_only run): every carry inside one stance's reach, every pick inside
     the kind's certified band as seen from its station, every relay spot clear by the rules above, every walk inside the benched
     envelope. Used by the tests and printed by `python -m engine.wide_plan check <seed> [n]`.
Stated limits: carries still go toward +y; the clearance radius is a rule from two dev failures and the hand's size, not a swept-volume
collision check; heights come from the planned (plan_only) or measured world."""
import heapq, os
import numpy as np

CLEAR_BASE = 0.05            # m: centre distance to any other object (task_wide.free_ok, unchanged)
TALL_CLEAR = float(os.environ.get("WIDE_TALL_CLEAR", "0.08"))     # m: centre distance to a column standing taller than the handled object (wide88_3 failed at 6.3 cm)
TALL_DZ = 0.025              # m: a column counts as tall when its top is more than this above the handled object's top (a bare 4 cm base next
                             # to a 2-2.5 cm cube is not: 1.5-2 cm; the wide88_3 stack stood 7 cm above its neighbour)
FINAL_RULE = os.environ.get("WIDE_FINAL_RULE", "0") == "1"   # final-hop rule OFF by default: its only evidence (pilot2 k3) turned out to be a
                                                               # base generated past the table end (fell to the floor), not a far set-down
FINAL_HOP_MAX = float(os.environ.get("WIDE_FINAL_HOP", "0.13"))  # m: longest final carry onto a raised support when FINAL_RULE is on
FINAL_X_TOL = 0.006          # m: the final relay sits within this of the support's x (pilot2 k3: 1.8 cm off)
GRID_DY = 0.01               # m: candidate spacing along the table
HOP_MIN = 0.06               # m: shortest relay hop (task_wide.hop_chain's shortest reach): a shorter one costs a pick and set-down for nothing
MARGIN_CAP = 0.03            # m: clearance beyond this buys nothing; capping it lets ties fall to the earliest-found (longest-reach) spots
X_SIDES = (0.0, 0.01, -0.01, 0.02, -0.02)     # m: relay x offsets from the nominal line (inside the plans' +-2 cm band)


def enabled():
    return os.environ.get("WIDE_PLAN", "1") == "2"


def column_tops(world, half):
    """Top height (z of the upper face) of every object in the world: {id: z_top}. world[k] = centre (x, y, z)."""
    return {k: float(p[2] + half(k)) for k, p in world.items()}


def tall_columns(world, half, moving):
    """Objects whose top stands more than TALL_DZ above the moving object's top as it would sit on the table (the hand reaches down to
    the table there), excluding the moving object itself."""
    from engine import precision_pinch as PP
    ref = PP.TOP + 2*half(moving) + TALL_DZ; tops = column_tops(world, half)
    return [k for k, z in tops.items() if k != moving and z > ref]


def clearance(c, world, half, moving, taken=(), spot_gap=0.06):
    """Signed clearance margin of spot c (xy) for the object `moving`: min over neighbours of (distance - required distance). >= 0 is free.
    Required: CLEAR_BASE from every other object, TALL_CLEAR from tall columns, spot_gap from every chosen set-down spot (taken)."""
    c = np.asarray(c, float); tall = set(tall_columns(world, half, moving)); m = np.inf
    for k, p in world.items():
        if k == moving: continue
        m = min(m, float(np.linalg.norm(c - p[:2])) - (TALL_CLEAR if k in tall else CLEAR_BASE))
    for t in taken: m = min(m, float(np.linalg.norm(c - np.asarray(t, float))) - spot_gap)
    return m


def hop_chain2(pos, tgt, nom, clear_fn, hop_max, raised=False, x_min=-np.inf, extra_hops=1):
    """Relay spots from pos to tgt (xy): layered dynamic programme over grid spots (layer h = spots reachable in h hops, each keeping the
    clearest path to it). clear_fn(xy) -> clearance margin (>= 0 free). raised: the target is a support standing above the table (a base
    or a stack): the final hop should be x-aligned with it (FINAL_X_TOL) and at most FINAL_HOP_MAX long.
    Choice: the fewest-hop chains, scored by (final-hop penalty, -min clearance margin); if the best of them still breaks the final-hop
    rule, up to `extra_hops` more hops are allowed when that removes the penalty entirely (a relay costs one pick and set-down, so only
    then). Returns the relay list (empty for one stance) or None if no chain exists."""
    pos, tgt = np.asarray(pos, float), np.asarray(tgt, float); sgn = np.sign(tgt[1] - pos[1]) or 1.0
    def final_pen(a):
        if not raised or not FINAL_RULE: return 0.0
        d = tgt - a; return round(max(0.0, abs(float(d[0])) - FINAL_X_TOL)*10 + max(0.0, float(np.linalg.norm(d)) - FINAL_HOP_MAX), 6)
    ylo, yhi = min(pos[1], tgt[1]) - 0.02, max(pos[1], tgt[1]) + 1e-9
    nodes = [pos]; margins = [np.inf]
    xs = X_SIDES + ((round(float(tgt[0] - nom[0]), 4),) if raised and abs(tgt[0] - nom[0]) <= 0.02 else ())
    for y in np.arange(ylo, yhi, GRID_DY):
        for sx in xs:
            c = np.array([nom[0] + sx, y])
            if c[0] < x_min - 1e-9 or np.linalg.norm(c - tgt) < 1e-6: continue
            mg = clear_fn(c)
            if mg >= 0: nodes.append(c); margins.append(mg)
    P = np.array(nodes); mg = np.minimum(np.array(margins), MARGIN_CAP); n = len(P)
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    adj = (D <= hop_max + 1e-9) & (D >= HOP_MIN - 1e-9) & (((P[None, :, 1] - P[:, None, 1])*sgn) >= -1e-9); adj[:, 0] = False
    at_goal = np.linalg.norm(tgt - P, axis=1) <= hop_max + 1e-9
    pens = np.array([final_pen(p) for p in P])
    M = np.full(n, -np.inf); M[0] = np.inf; prevs = []; found = None
    for h in range(0, 41):
        if h > 0:
            C = np.where(adj, M[:, None], -np.inf); arg = np.argmax(C, axis=0); best = C[arg, np.arange(n)]
            M = np.minimum(best, mg); prevs.append(arg)       # unreachable stays -inf (best is -inf there)
        ok = np.nonzero(at_goal & (M > -np.inf))[0]
        if len(ok):
            i = int(min(ok, key=lambda i: (pens[i], -M[i])))
            if found is None: found = (h, i, pens[i])
            elif pens[i] == 0.0 and found[2] > 0.0: found = (h, i, 0.0)
            if found[2] == 0.0 or h >= found[0] + extra_hops: break
        if not (M > -np.inf).any(): break
    if found is None: return None
    h, i, _ = found; out = []
    for lay in range(h, 0, -1):
        out.append(P[i]); i = int(prevs[lay - 1][i])
    return list(reversed(out))


def blocker_move(pos, tgt, a, world, half, nom, taken, goal_y, cleared, hop_max, x_min=-np.inf, spot_gap=0.06, max_clears=2):
    """Obstruction clearing (v2): when no relay chain exists for `a` (pos -> tgt), the line is blocked by objects still waiting for their
    own move (wide dev seed 90 k21: two unmoved picks 8.7 cm apart on the 4 cm relay line leave no spot 5 cm from both). Pick the blocker
    nearest the carry's start among the movables between pos and tgt (goal_y: id -> the y of that movable's own final target; only
    movables are listed), and move it FORWARD along the carry direction to the farthest clear spot inside one stance that does not pass
    its own target. Each object is cleared at most max_clears times per task (no loops). Returns (blocker id, spot) or None."""
    pos, tgt = np.asarray(pos, float), np.asarray(tgt, float); sgn = np.sign(tgt[1] - pos[1]) or 1.0
    cand = [b for b in goal_y if b != a and cleared.get(b, 0) < max_clears and (world[b][1] - pos[1])*sgn > 0 and (tgt[1] - world[b][1])*sgn > -0.05]
    for b in sorted(cand, key=lambda b: abs(world[b][1] - pos[1])):
        pb = world[b][:2]
        for reach in np.arange(hop_max, 0.059, -0.01):
            y = pb[1] + sgn*reach
            if (goal_y[b] - y)*sgn < -1e-9: continue           # never past its own target (carries only go one way)
            for sx in X_SIDES:
                c = np.array([nom[0] + sx, y])
                if c[0] < x_min - 1e-9 or np.linalg.norm(c - pb) > hop_max + 1e-9: continue
                if clearance(c, world, half, b, taken, spot_gap) >= 0: return b, c
    # two-way tables (generator wide2): a blocker whose own target lies the OTHER way is moved toward it (by the other hand), to the
    # farthest clear spot inside one stance that leaves the corridor between pos and tgt (else it would block again)
    lo_c, hi_c = min(pos[1], tgt[1]) - CLEAR_BASE, max(pos[1], tgt[1]) + CLEAR_BASE
    for b in sorted([b for b in goal_y if b != a and cleared.get(b, 0) < max_clears and lo_c < world[b][1] < hi_c and (goal_y[b] - world[b][1])*sgn < 0],
                    key=lambda b: abs(world[b][1] - pos[1])):
        pb = world[b][:2]; sb = -sgn
        for reach in np.arange(hop_max, 0.059, -0.01):
            y = pb[1] + sb*reach
            if (goal_y[b] - y)*sb < -1e-9 or lo_c < y < hi_c: continue
            for sx in X_SIDES:
                c = np.array([nom[0] + sx, y])
                if c[0] < x_min - 1e-9 or np.linalg.norm(c - pb) > hop_max + 1e-9: continue
                if clearance(c, world, half, b, taken, spot_gap) >= 0: return b, c
    return None


def order_far_first(steps, objs):
    """Sequence planning (v2): place steps in an order where the targets farthest along the carry direction (+y) are completed first, so
    no later carry has to pass a finished column or a filled bin (the relay line is only the plans' 4 cm x band wide: it cannot route
    around them; wide3 dev seeds 88/89: every 'no relay chain' plan was a carry past finished work). Stacking dependencies are kept
    (an 'on' whose support is itself moved waits for that move); ties go to the object nearest the nominal spot (compile_goal's rule).
    Steps of other executors keep their order after the place steps. objs: id -> scene object (xy in the nominal frame)."""
    place = [s for s in steps if s["executor"] == "place"]; rest = [s for s in steps if s["executor"] != "place"]
    onto = {s["obj"]: s["onto"] for s in place}
    def final_y(k, seen=()):
        if k in onto and k not in seen: return final_y(onto[k], seen + (k,))
        return float(objs[k]["xy"][1])
    moved = set(onto); done = set(); out = []
    while place:
        ready = [s for s in place if s["onto"] not in moved or s["onto"] in done]
        if not ready: raise ValueError("cyclic stacking goal")
        s = max(ready, key=lambda s: (final_y(s["onto"]), -(objs[s["obj"]]["xy"][0]**2 + objs[s["obj"]]["xy"][1]**2)))
        place.remove(s); done.add(s["obj"]); out.append(s)
    return out + rest


def topo_orders(steps, limit=120):
    """Every order of the place steps that keeps stacking dependencies (an 'on' whose support is moved waits for that move), in the
    preference order of order_far_first's key (far targets first), at most `limit`. Returns lists of object ids."""
    place = [s for s in steps if s["executor"] == "place"]; onto = {s["obj"]: s["onto"] for s in place}; moved = set(onto); out = []
    def rec(done, rest):
        if len(out) >= limit: return
        if not rest: out.append([s["obj"] for s in done]); return
        for s in rest:
            if s["onto"] in moved and s["onto"] not in {d["obj"] for d in done}: continue
            rec(done + [s], [r for r in rest if r is not s])
    rec([], place)
    return out


def apply_order(steps, order):
    """The compiled steps with the place steps in `order` (object ids); other executors keep their order after them."""
    by = {s["obj"]: s for s in steps if s["executor"] == "place"}
    return [by[o] for o in order] + [s for s in steps if s["executor"] != "place"]


def plan_cost(r):
    """Score of a plan_only run (lower is better): planning failure, then v1-fallback chains, then place steps, then blocker moves."""
    failed = any(not x.get("ok", True) for x in r.get("steps", [])) or bool(r.get("error"))
    fb = sum(1 for p in r.get("plan", []) if p.get("fallback_v1")); nb = sum(1 for p in r.get("plan", []) if "blocked_by" in p)
    n = sum(1 for p in r.get("plan", []) if "station" in p)
    return (int(failed), fb, n, nb)


def partial_cost(r):
    """plan_cost of a plan still being built, as if it ended well: every component only grows as the plan goes on (a failure sets
    the first), so a final cost is never below its partial cost."""
    return (0,) + plan_cost(dict(r, steps=[], error=None))[1:]


def search_order(steps, objs, plan_fn, limit=120, prune=False):
    """Sequence search (v2): plan every dependency-consistent order (no physics) and keep the cheapest by plan_cost; far-first is tried
    first and wins ties. plan_fn(order) -> plan_only result. Returns (order, cost, n_orders_tried).
    prune: plan_fn(order, bound) may stop an order once its partial_cost reaches the best cost so far (a candidate replaces the best
    only when strictly cheaper, and its final cost >= its partial cost), so the chosen order and cost are unchanged."""
    first = [s["obj"] for s in order_far_first(steps, objs) if s["executor"] == "place"]
    cands = [first] + [o for o in topo_orders(steps, limit) if o != first]
    best = None
    for o in cands:
        c = plan_cost(plan_fn(o, None if best is None else best[1]) if prune else plan_fn(o))
        if best is None or c < best[1]: best = (o, c)
        if c[0] == 0 and c[1] == 0 and c[2] == sum(1 for s in steps if s["executor"] == "place"): break      # no relay at all: cannot improve
    return best[0], best[1], len(cands)


# PARK (2026-11-20, rearrangement from stacked starts, engine.blocks_plan): a move that is in no goal (clear a blocker, unstack)
# or a 'table' goal puts the object on a free table spot inside ONE stance's carry: a single relay-like set-down, no hop chain.
PARK_TWO_WAY = os.environ.get("WIDE_PARK_TWO_WAY", "0") == "1"     # also park toward -y (the left hand carries; needs its certification)


CORRIDOR_PAD = 0.03          # m: a park spot within this of a later carry's y span counts as in its corridor


def park_spot(pos, world, half, moving, taken, nom, hop_max, y_lim, x_min=-np.inf, spot_gap=0.06, avoid=(), two_way=None, corridors=()):
    """Free table spot (xy) for parking `moving` from pos: candidates on the plan band (X_SIDES) every GRID_DY along the carry direction
    (+y; also -y when two_way) at HOP_MIN..hop_max from pos, inside y_lim (absolute y bounds) and x >= x_min, keeping clearance() >= 0 and
    spot_gap from every `avoid` point (reserved region spots, later set-down targets). Choice, in order: outside every later carry's
    corridor (y spans in `corridors`, padded by CORRIDOR_PAD: wide4 move_stack parked the top cube where the next carry needed its
    relay), the largest clearance up to MARGIN_CAP, then the FARTHEST carry (wide4 unstack2: parking the first object near left the
    second, from the same column, no spot; parks fill from the far end). None if no spot qualifies."""
    pos = np.asarray(pos, float); two_way = PARK_TWO_WAY if two_way is None else two_way; best = None
    for sg in ((1.0, -1.0) if two_way else (1.0,)):
        for dy in np.arange(0.0, hop_max + 1e-9, GRID_DY):
            for sx in X_SIDES:
                c = np.array([nom[0] + sx, pos[1] + sg*dy]); L = float(np.linalg.norm(c - pos))
                if not (HOP_MIN - 1e-9 <= L <= hop_max + 1e-9) or c[0] < x_min - 1e-9 or not (y_lim[0] <= c[1] <= y_lim[1]): continue
                if any(np.linalg.norm(c - np.asarray(a, float)) < spot_gap for a in avoid): continue
                m = clearance(c, world, half, moving, taken, spot_gap)
                if m < 0: continue
                inc = any(lo - CORRIDOR_PAD <= c[1] <= hi + CORRIDOR_PAD for lo, hi in corridors)
                key = (inc, -min(m, MARGIN_CAP), -round(L, 4), sg < 0)
                if best is None or key < best[0]: best = (key, c)
    return None if best is None else best[1]


# TOP MARGIN (2026-11-20): set-downs land at the destination plus a constant bias (object_path.AIM_BIAS, +0.8/+8.0 mm, sd 3 mm, 902
# successful set-downs). A set-down onto an object tips when the placed object's centre leaves the support's top face, so its margin is
# the top's half extent minus the expected offset, per axis. Benched level-3 set-downs (onto a 2-stack) by support top, uncorrected:
# cube2 (margin 2 mm) 8/30 failed, cube25 (4.5 mm) 2/30, cube (7 mm) 1/34; level 2 onto cube / cube4 (7 / 12 mm) 2/387.
TOP_MARGIN_MIN = 0.005       # m: below this a set-down onto an object is a RISK (reported by plan_risks, not a plan violation)


def top_half(kind):
    """Half extents (x, y) of a kind's top face, as it stands (yaw 0)."""
    from engine import task_wide as TW
    k, sz = TW.geom(kind); return (sz[0], sz[0]) if k == "cylinder" else (sz[0], sz[1])


def landing_offset(side="right"):
    """Expected set-down offset (obj - destination, scene frame): the measured bias, or what is left of it under PLACE_AIM."""
    from engine import object_path as OP
    if os.environ.get("PLACE_AIM") == "1": return np.zeros(2)
    return OP.aim_bias(side)


def top_margin(kind, side="right"):
    """m: how far the placed object's centre may stray, beyond the expected offset, before it leaves the top of a `kind` support."""
    h = np.asarray(top_half(kind)); e = np.abs(landing_offset(side)); return float(np.min(h - e))


def plan_risks(res, spec):
    """Set-downs onto an object whose top margin is under TOP_MARGIN_MIN (the plan is valid; execution is at risk). [(step, onto kind, margin)]"""
    if column_aim(): return top_risks(res, spec)        # column aim: the offset relative to the support depends on the column
    objs = {o["id"]: o for o in spec["scene"]["objects"]}; out = []
    for p in res.get("plan", []):
        if "station" not in p or p.get("onto") not in objs: continue
        from engine.task_wide import CATALOG
        if "size" not in CATALOG.get(objs[p["onto"]]["kind"], {}): continue          # bins and regions: no top face to fall off
        m = top_margin(objs[p["onto"]]["kind"], p.get("hand", "right"))
        if m < TOP_MARGIN_MIN: out.append((p["step"], objs[p["onto"]]["kind"], round(m, 4)))
    return out


# YAW SET-DOWN (2026-11-21): the yaw certificate covers picks only; the place stage was certified at yaw 0. Column A/B seed 97: first moves
# picked at 37-41 deg landed +16-22 mm along the carry (2 of 3 failed), vs ~+8 mm below 33 deg; the object turns ~45 deg in the hand.
# Provisional boundary until the yaw set-down probe (results/v101/wide/YAW_PLACE_PREREG.md) measures it per kind and carry.
YAW_PLACE_MAX_DEG = 33.0
YAW_CARRY_MIN = 0.10         # m: the failing carries were 13-16 cm


def yaw_risks(res, spec, max_deg=YAW_PLACE_MAX_DEG, carry_min=YAW_CARRY_MIN, aligned=None, loose=None):
    """First moves of objects whose start yaw is outside the place-certified range, carried >= carry_min: [(step, kind, yaw deg, carry m)].
    A move the executor will pick with the aligned grasp (aligned(kind, yaw, hand) true; default task_wide.yaw_align_for) is not a risk.
    loose (default task_wide.RELAY_LOOSE): a first move onto a planner-chosen table spot (@relay/@park) is not a risk either: the loose
    relay rule accepts its offset landing (up to RELAY_SLACK) and the next pick starts from where it stands (squared by the pinch)."""
    if aligned is None:
        from engine.task_wide import yaw_align_for as aligned
    if loose is None:
        from engine.task_wide import RELAY_LOOSE as loose
    objs = {o["id"]: o for o in spec["scene"]["objects"]}; seen = set(); out = []
    for p in res.get("plan", []):
        if "station" not in p or p["obj"] in seen: continue
        seen.add(p["obj"]); y = float(objs.get(p["obj"], {}).get("yaw", 0.0))
        if "pick" not in p or "setdown" not in p: continue
        if loose and p.get("onto") in ("@relay", "@park"): continue
        L = float(np.hypot(p["setdown"][0] - p["pick"][0], p["setdown"][1] - p["pick"][1]))
        if abs(y) > max_deg and L >= carry_min and not aligned(objs[p["obj"]]["kind"], y, p.get("hand", "right")): out.append((p["step"], objs[p["obj"]]["kind"], y, round(L, 3)))
    return out


# SQUARE-UP HOP (2026-11-21, opt-in, task_wide WIDE_SQUARE_UP=1 with WIDE_RELAY_LOOSE=1): a rotated pick (folded yaw > 33 deg) sets a
# ~+20 mm offset along the carry that does not shrink with the carry's length (yaw set-down probe: 6 cm and 16 cm carries alike), and
# the pinch leaves the object near yaw 0 (blocks; cubes from +-45 end ~ -18 deg). A precision set-down (onto an object) reached in one
# carry from such a pick therefore lands ~2 cm off; the planner instead puts one short relay first. That relay takes the offset (the
# loose rule accepts it), and the precision hop then picks the object squared.
SQUARE_OFFSET = 0.021        # m: the landing offset along the carry a rotated pick sets (probe: +17 to +22 mm); the spot must stay clear with it


OFFSET_NOMINAL = 0.008       # m: the landing offset along the carry of an unrotated pick (902 benched set-downs: +8.0 mm)
OFFSET_RAMP = (15.0, 37.5)   # deg: the yaw probe's offset grows from the nominal (0 deg: 4-8 mm) to SQUARE_OFFSET (37.5-45 deg: 17-22 mm); cube2/cube25 sit at 15 mm by 30 deg


def expected_offset(fold_deg):
    """Expected landing offset along the carry (m) of an unaligned pick at folded yaw fold_deg: the nominal up to 15 deg, rising linearly to
    SQUARE_OFFSET at 37.5 deg, flat beyond. Conservative for the kinds that stay near nominal at 30 deg (cube, cube35, blocks: 5-7 mm)."""
    t = float(np.clip((abs(float(fold_deg)) - OFFSET_RAMP[0])/(OFFSET_RAMP[1] - OFFSET_RAMP[0]), 0.0, 1.0))
    return OFFSET_NOMINAL + t*(SQUARE_OFFSET - OFFSET_NOMINAL)


def fold_yaw_deg(yaw_deg, geom_):
    """Yaw folded by the top's symmetry into (-sym/2, sym/2] (deg): 90 for square tops, 180 for rectangles, 0 for round kinds."""
    shape, size = geom_
    if shape != "box": return 0.0
    sym = 90.0 if abs(size[0] - size[1]) < 1e-9 else 180.0
    return float((float(yaw_deg) + sym/2) % sym - sym/2)


def square_up_spot(pos, tgt, nom, clear_fn, hop_max, x_min=-np.inf, offset=SQUARE_OFFSET, land_fn=None, land_min=0.0):
    """A relay spot c for a square-up hop from pos (xy) toward tgt (xy) along +y: HOP_MIN <= |c - pos| <= hop_max, HOP_MIN <= |tgt - c| <=
    hop_max (neither hop shorter than a relay hop may be), pos.y < c.y <= tgt.y, on the relay grid (nominal x + X_SIDES), with clearance >= 0 both at c and where the offset landing will stand
    (c + offset along the carry). land_fn(xy) -> the margin the loose acceptance will apply at the landing (default clear_fn); it must
    be >= land_min (task_wide.RELAY_CLEAR_MIN), else the square-up relay would be refused by design.
    Best: the largest such clearance (capped at MARGIN_CAP), then the spot nearest the target. None if none."""
    pos, tgt = np.asarray(pos, float), np.asarray(tgt, float)
    if tgt[1] - pos[1] < 2*HOP_MIN - 1e-9: return None
    best = None
    for y in np.arange(pos[1] + HOP_MIN, tgt[1] + 1e-9, GRID_DY):
        for sx in X_SIDES:
            c = np.array([nom[0] + sx, y])
            if c[0] < x_min - 1e-9: continue
            d0, d1 = float(np.linalg.norm(c - pos)), float(np.linalg.norm(tgt - c))
            if not (HOP_MIN - 1e-9 <= d0 <= hop_max + 1e-9 and HOP_MIN - 1e-9 <= d1 <= hop_max + 1e-9): continue
            land = c + np.array([0.0, offset]); m = min(float(clear_fn(c)), float(clear_fn(land)))
            if m < 0 or (land_fn is not None and float(land_fn(land)) < land_min - 1e-9): continue
            key = (min(m, MARGIN_CAP), float(c[1]))
            if best is None or key > best[0]: best = (key, c)
    return None if best is None else best[1]


# STACK COM (2026-11-20): every set-down lands at its support's measured position + the landing offset, so offsets ACCUMULATE up a
# stack: the 4th of four equal cubes sits ~24 mm off the base centre with the bias uncorrected. A lower support holds when the combined
# centre of mass of everything above it stays over its top face. plan_risks covers only the immediate support (the placed object's own
# centre); stack_risks covers every level below it.

def column_aim():
    from engine import task_wide as TW
    return TW.COLUMN_AIM          # resolved at import from WIDE_COLUMN_AIM / PLACE_AIM (task_wide.column_aim_default); runners that switch it set both


def replay_landings(res, spec, side_default="right", col_aim=None):
    """Replay the plan's set-downs on the spec's start stacks (stacked starts: centred) with the expected landing offset of the hand that
    makes each one (landing_offset: zero under PLACE_AIM). Target: the immediate support's centre, or under column aim the column
    base's axis. Yields, after each set-down onto an object: (plan entry, chain bottom-up... as [a, support, ..., base], positions
    relative to the base {id: xy}, masses {id: kg}, kinds {id: kind})."""
    from engine.task_wide import CATALOG
    col_aim = column_aim() if col_aim is None else col_aim
    objs = {o["id"]: o for o in spec["scene"]["objects"]}; body = {k for k, o in objs.items() if "size" in CATALOG[o["kind"]]}
    sup = {k: objs[k].get("on") for k in body}; off = {k: np.zeros(2) for k in body}
    mass = {k: float(CATALOG[objs[k]["kind"]]["mass"]) for k in body}; kinds = {k: objs[k]["kind"] for k in body}
    def chain_of(k):
        c = [k]
        while sup[c[-1]] is not None: c.append(sup[c[-1]])
        return c
    def positions(c):
        pos = {c[-1]: np.zeros(2)}
        for k in reversed(c[:-1]): pos[k] = pos[sup[k]] + off[k]
        return pos
    for p in res.get("plan", []):
        if "station" not in p: continue
        a = p["obj"]
        if p.get("onto") in body:
            bias = np.asarray(landing_offset(p.get("hand", side_default)), float)
            sc = chain_of(p["onto"]); ps = positions(sc)
            off[a] = bias - ps[p["onto"]] if col_aim else bias          # column aim: base axis + bias, relative to the support
            sup[a] = p["onto"]; c = [a] + sc; yield p, c, positions(c), mass, kinds
        else: sup[a] = None; off[a] = np.zeros(2)


def stack_risks(res, spec, side_default="right", col_aim=None):
    """For each support BELOW the immediate one (the immediate one is plan_risks'), after every set-down onto an object: the margin of
    the combined centre of mass above it to the edge of its top face. Returns [(step, support id, kind, margin m)] under TOP_MARGIN_MIN."""
    out = []
    for p, c, pos, mass, kinds in replay_landings(res, spec, side_default, col_aim):
        for j in range(2, len(c)):
            s_ = c[j]; above = c[:j]; M = sum(mass[k] for k in above); com = sum(mass[k]*pos[k] for k in above)/M
            m = float(np.min(np.asarray(top_half(kinds[s_])) - np.abs(com - pos[s_])))
            if m < TOP_MARGIN_MIN: out.append((p["step"], s_, kinds[s_], round(m, 4)))
    return out


def top_risks(res, spec, side_default="right", col_aim=None):
    """plan_risks with the replayed offsets (column aim aware): [(step, onto kind, margin m)] of the placed object's centre to the edge of
    its immediate support's top, under TOP_MARGIN_MIN."""
    out = []
    for p, c, pos, mass, kinds in replay_landings(res, spec, side_default, col_aim):
        m = float(np.min(np.asarray(top_half(kinds[c[1]])) - np.abs(pos[c[0]] - pos[c[1]])))
        if m < TOP_MARGIN_MIN: out.append((p["step"], kinds[c[1]], round(m, 4)))
    return out


def check_plan(res, spec, nom):
    """Independent checks of a plan_only run of task_wide.run_wide. Returns a list of violations (empty = the plan is inside every rule)."""
    from engine import task_wide as TW
    bad = []
    objs = {o["id"]: o for o in spec["scene"]["objects"]}
    for s in res.get("steps", []):
        if not s.get("ok", True): bad.append(f"step {s.get('step')} failed at planning: {s.get('reasons')}")
    for p in res.get("plan", []):
        if "station" not in p: continue          # chain and blocker records (their steps are checked one by one)
        st = np.asarray(p["stance"]); S = np.asarray(p["station"]); hs = p.get("hand", "right"); nm_s = TW.nominal(hs); sg = 1.0 if hs == "right" else -1.0
        if np.linalg.norm(st - S) > 0.012: bad.append(f"step {p['step']}: planned stance {st.tolist()} off its station {S.tolist()}")
        if "pick" in p and not TW.pick_ok(p["pick"], st, nm_s, objs[p["obj"]]["kind"], hs): bad.append(f"step {p['step']}: pick {p['pick']} outside the {hs}-hand band from {st.tolist()}")
        if "setdown" in p:
            if hs != TW.carry_side(p["pick"], p["setdown"]): bad.append(f"step {p['step']}: {hs} hand carries the wrong way")
            dy = sg*(p["setdown"][1] - nm_s[1] - st[1])
            if dy > TW.SETDOWN_Y_MAX + 1e-6: bad.append(f"step {p['step']}: set-down {dy:.3f} m beyond the nominal spot (> {TW.SETDOWN_Y_MAX})")
            if np.linalg.norm(np.asarray(p["setdown"]) - np.asarray(p["pick"])) > TW.HOP_MAX + 0.02: bad.append(f"step {p['step']}: carry longer than one stance")
        if p.get("clear") is not None and p["clear"] < -1e-9: bad.append(f"step {p['step']}: relay spot not clear (margin {p['clear']:.3f} m)")
        if p.get("final_raised") and p.get("final_hop") is not None and enabled() and FINAL_RULE:
            if p["final_hop"] > FINAL_HOP_MAX + 0.012: bad.append(f"step {p['step']}: final hop onto a raised support {p['final_hop']:.3f} m (> {FINAL_HOP_MAX})")
    for w in res.get("walk_plan", []):
        L = float(np.linalg.norm(w))
        if L > 1e-9 and not (TW.WALK_MIN - 1e-9 <= L <= TW.WALK_SEG + 1e-9): bad.append(f"walk {np.round(w, 3).tolist()} outside the envelope")
    return bad


if __name__ == "__main__":
    import sys, json
    from engine import task_wide as TW, precision_pinch as PP
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        from engine import task_rearrange  # noqa: F401  (registers wide4)
        seed = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 24; gen = TW.GENERATORS[os.environ.get("WIDE_GEN", "wide")]
        nom = np.array(PP.OBJ_XY[:2]); nbad = nrisk = nstack = nyaw = 0
        for k in range(n):
            spec = gen(k, seed); r = TW.run_wide(spec, plan_only=True, verbose=False); bad = check_plan(r, spec, nom); nbad += bool(bad)
            rk = plan_risks(r, spec); nrisk += bool(rk); sk = stack_risks(r, spec); nstack += bool(sk); yk = yaw_risks(r, spec); nyaw += bool(yk)
            print(spec["name"], spec["shape"], "place steps", sum(1 for p in r["plan"] if "station" in p), "OK" if not bad else bad, *(["RISK", rk] if rk else []), *(["STACK", sk] if sk else []), *(["YAW", yk] if yk else []), flush=True)
        print(json.dumps(dict(seed=seed, n=n, plans_with_violations=nbad, plans_with_top_risk=nrisk, plans_with_stack_risk=nstack, plans_with_yaw_risk=nyaw, plan_version=2 if enabled() else 1, place_aim=os.environ.get("PLACE_AIM", "0"))))
