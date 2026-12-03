"""CORNER WORLD (v1.0.1 dev, 2026-11-20 Mac session): an L-shaped counter of two wide tables; a task has work on both, and the robot walks
and TURNS (engine.walk_turn) from one table to the other. Plan level and executor; physics only through the same step executors.

Layout 'L1' (world frame = the robot's home frame, robot faces +x):
  * table A = the wide table (task_wide): x 0.25..0.65, y -0.75..0.45; worked facing +x from its west side;
  * table B = the same wide table placed by the pose (x -0.50, y 0.25, heading +90 deg): x -0.95..0.25, y 0.50..0.90, its long axis along
    x; worked facing +y from its south side. A's north end and B's east end meet at the inner corner (0.25, 0.45-0.50).
  The robot works both from the INNER side of the L (x < 0.25, y < 0.50), so moving from A to B is a short walk with a 90 deg turn.
Each table is the standard wide table seen from its own frame (task_wide coordinates: xy relative to the nominal pick spot), so every
place step on a table runs task_wide.run_wide unchanged in that table's frame; the other table enters the pinch scene as a static extra
table top (precision_pinch.EXTRA_TABLES) so arm and object contacts with it are simulated.
Footprint rule: the robot occupies a rectangle (ROBOT_HALF + MARGIN) around its stance in its heading; every planned stance and every pose
along a transit walk must be clear of both table tops.
Stated limit (geometry, found while building this, 2026-11-20): objects do NOT move between the tables. With the pinch reach fixed at
0.30 +- 0.02 m forward and each hand carrying one way, no spot on either table is both settable from one heading and pickable from the
other without the robot standing inside a table (checked for inner and outer L placements; shared_spot() below reports it). Moving
objects across needs carrying while walking (not built). A corner task is therefore two table tasks joined by a turning walk.
usage: [CORNER_GEN=corner4] python -m engine.task_corner check <seed> [n]       (plan-level checks of generated corner tasks)"""
import os, sys, json
import numpy as np

from engine import task_wide as TW

STD_TABLE = dict(c=(0.45, -0.15), half=(0.20, TW.TABLE_HY))      # the wide table in its own frame (precision_pinch table body, task_wide HY)
LAYOUTS = {"L1": dict(A=(0.0, 0.0, 0.0), B=(-0.50, 0.25, np.pi/2))}
ROBOT_HALF = (0.15, 0.25)          # m: robot footprint half depth (along its heading) and half width
MARGIN = 0.03                      # m: footprint clearance to a table top
TRANSIT_SEG = 0.25                 # m: longest translation per walk_pose leg (walk_turn piloted to 0.25 m with 30-45 deg)
TRANSIT_TURN = 45.0                # deg: largest heading change per walk_pose leg


def R2(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s], [s, c]])


def to_world(pose, p):
    return np.asarray(pose[:2], float) + R2(pose[2]) @ np.asarray(p, float)


def to_frame(pose, p):
    return R2(-pose[2]) @ (np.asarray(p, float) - np.asarray(pose[:2], float))


def table_rect(layout, t):
    """World rectangle of table t: (centre, half extents, yaw)."""
    pose = LAYOUTS[layout][t]; return to_world(pose, STD_TABLE["c"]), np.array(STD_TABLE["half"]), float(pose[2])


def _corners(c, half, yaw):
    R = R2(yaw); return [c + R @ np.array([sx*half[0], sy*half[1]]) for sx in (-1, 1) for sy in (-1, 1)]


def rects_overlap(r1, r2):
    """Separating-axis test for two oriented rectangles (centre, half, yaw)."""
    P1, P2 = _corners(*r1), _corners(*r2)
    for yaw in (r1[2], r2[2]):
        for ax in (R2(yaw) @ np.array([1.0, 0.0]), R2(yaw) @ np.array([0.0, 1.0])):
            a = [float(p @ ax) for p in P1]; b = [float(p @ ax) for p in P2]
            if max(a) < min(b) or max(b) < min(a): return False
    return True


def footprint(pose_world):
    return np.asarray(pose_world[:2], float), np.array(ROBOT_HALF) + MARGIN, float(pose_world[2])


def pose_clear(layout, pose_world):
    """Is a robot pose (x, y, heading) clear of every table top of the layout?"""
    fp = footprint(pose_world); return not any(rects_overlap(fp, table_rect(layout, t)) for t in LAYOUTS[layout])


def stance_world(layout, t, stance):
    """World pose of the robot standing at `stance` (table-t frame displacement from that table's home)."""
    pose = LAYOUTS[layout][t]; return np.array([*to_world(pose, stance), pose[2]])


def extra_tables_fn(layout, t):
    """For run_wide: the OTHER tables in the robot frame at a stance on table t (precision_pinch.EXTRA_TABLES entries)."""
    pose = LAYOUTS[layout][t]
    def fn(stance):
        out = []
        for u in LAYOUTS[layout]:
            if u == t: continue
            c, half, yaw = table_rect(layout, u)
            out.append(dict(pos=(to_frame(pose, c) - np.asarray(stance)).round(4).tolist(), half=half.tolist(), yaw=round(float(yaw - pose[2]), 4)))
        return out
    return fn


def transit_plan(layout, p_from, p_to):
    """The first clear transit among: turn and translate together; translate, then turn in place; turn in place, then translate (a turn
    near a table swings the 0.5 m wide footprint into it). Returns (legs, clear) as _transit_legs; if none is clear, the simultaneous one."""
    p_from, p_to = np.asarray(p_from, float), np.asarray(p_to, float); mid1 = np.array([*p_to[:2], p_from[2]]); mid2 = np.array([*p_from[:2], p_to[2]])
    tries = [[(p_from, p_to)], [(p_from, mid1), (mid1, p_to)], [(p_from, mid2), (mid2, p_to)]]
    def run(segs):
        legs, clear = [], True
        for a_, b_ in segs:
            if np.allclose(a_, b_): continue
            lg, cl = _transit_legs(layout, a_, b_); legs += lg; clear = clear and cl
            if not clear: break
        return legs, clear
    first = None
    for segs in tries:
        legs, clear = run(segs); first = first or (legs, clear)
        if clear: return legs, True
    # waypoint search (inner corner: turning in place next to either table clips it): through one clear pose, each half by the
    # simultaneous strategy, nearest waypoints first
    W = [np.array([x, y, h]) for x in np.arange(-0.9, 0.11, 0.05) for y in np.arange(-0.6, 0.31, 0.05) for h in (p_from[2], p_to[2], 0.5*(p_from[2] + p_to[2]))]
    W = sorted((w for w in W if pose_clear(layout, w)), key=lambda w: np.linalg.norm(w[:2] - p_from[:2]) + np.linalg.norm(p_to[:2] - w[:2]))
    for w in W[:300]:
        legs, clear = run([(p_from, w), (w, p_to)])
        if clear: return legs, True
    return first


def _transit_legs(layout, p_from, p_to):
    """walk_pose legs (each in the robot frame at its start: dx, dy, dpsi_deg) from world pose p_from to p_to: turn and translation split
    into legs of at most TRANSIT_SEG / TRANSIT_TURN, interpolated linearly in (x, y, heading). Returns (legs, clear) where clear says
    every pose along the path (every 1 cm / 2 deg) keeps the footprint off the tables."""
    p_from, p_to = np.asarray(p_from, float), np.asarray(p_to, float)
    dpsi = float(np.degrees((p_to[2] - p_from[2] + np.pi) % (2*np.pi) - np.pi)); L = float(np.linalg.norm(p_to[:2] - p_from[:2]))
    n = max(1, int(np.ceil(L/TRANSIT_SEG - 1e-9)), int(np.ceil(abs(dpsi)/TRANSIT_TURN - 1e-9)))
    legs = []; cur = p_from.copy(); clear = True
    for i in range(1, n + 1):
        nxt = np.array([*(p_from[:2] + (p_to[:2] - p_from[:2])*i/n), p_from[2] + np.radians(dpsi)*i/n])
        d = R2(-cur[2]) @ (nxt[:2] - cur[:2]); legs.append([round(float(d[0]), 4), round(float(d[1]), 4), round(float(np.degrees(nxt[2] - cur[2])), 2)])
        m = max(2, int(np.ceil(max(np.linalg.norm(nxt[:2] - cur[:2])/0.01, abs(np.degrees(nxt[2] - cur[2]))/2.0))))
        for j in range(m + 1):
            q = cur + (nxt - cur)*j/m
            if not pose_clear(layout, q): clear = False
        cur = nxt
    return legs, clear


def shared_spot(layout="L1", step=0.01):
    """The geometric limit stated above, computed: table spots that one table's robot can SET DOWN on (right hand: +y reach up to
    SETDOWN_Y_MAX beyond the nominal spot; left hand mirrored) and the other's can PICK (inside a pick window), from clear stances.
    Returns the list of such (table_from, table_to, world spot); empty for L1."""
    out = []
    for ta in LAYOUTS[layout]:
        for tb in LAYOUTS[layout]:
            if ta == tb: continue
            c, half, yaw = table_rect(layout, tb)
            for u in np.arange(-half[0], half[0] + 1e-9, step*4):
                for v in np.arange(-half[1], half[1] + 1e-9, step*4):
                    w = c + R2(yaw) @ np.array([u, v]); pa = to_frame(LAYOUTS[layout][ta], w); pb = to_frame(LAYOUTS[layout][tb], w)
                    ok_a = ok_b = False
                    for side in ("right", "left"):
                        nm = TW.nominal(side); sg = 1.0 if side == "right" else -1.0
                        # setter on ta: spot = nominal + stance + d with d along the hand's carry direction 0.02..0.17
                        for dset in np.arange(0.02, TW.SETDOWN_Y_MAX + 1e-9, 0.03):
                            st = np.array([pa[0] - nm[0], pa[1] - nm[1] - sg*dset])
                            if abs(st[0]) <= 0.02 and pose_clear(layout, stance_world(layout, ta, st)): ok_a = True
                        lo, hi = TW.y_window(None, side); st = np.array([pb[0] - nm[0], pb[1] - nm[1] - 0.5*(lo + hi)])
                        if abs(st[0]) <= 0.02 and pose_clear(layout, stance_world(layout, tb, st)): ok_b = True
                    if ok_a and ok_b: out.append((ta, tb, np.round(w, 3).tolist()))
    return out


# ------------------------------------------------------------------ generator
CORNER_PAIRS = (("carry_far", "sort2"), ("tower3_far", "bin3"), ("sort2", "carry_far"), ("stack_bin_far", "tower3_far"), ("bin3", "carry_far"), ("tower4", "sort2"))


def subtask_clear(layout, t, spec):
    """Planner-independent check that every stance this sub-task can need is clear of the tables: stances lie between the stations of its
    objects (right-hand window centre) along the table, x within the plans' band; sampled every 1 cm."""
    lo, hi = TW.y_window(None, "right"); ys = [o["xy"][1] - 0.5*(lo + hi) for o in spec["scene"]["objects"]]
    for sy in np.arange(min(ys) - 0.02, max(ys) + 0.06, 0.01):
        for sx in (-0.02, 0.0, 0.02):
            if not pose_clear(layout, stance_world(layout, t, np.array([sx, sy]))): return False
    return True


def gen_task_corner(k, seed=0, layout="L1"):
    """A corner task never seen: a wide-table task on A, then one on B (shapes from CORNER_PAIRS), each drawn from task_wide.gen_task_wide
    with its own stream and kept only if every stance it can need is clear of both tables (redrawn deterministically otherwise)."""
    sa, sb = CORNER_PAIRS[k % len(CORNER_PAIRS)]; parts = []
    for t, shp in (("A", sa), ("B", sb)):
        rng = np.random.default_rng([seed, 7131, k, ord(t)])
        for attempt in range(200):
            kk = TW.WIDE_SHAPES.index(shp) + len(TW.WIDE_SHAPES)*int(rng.integers(0, 10**6)); sub = TW.gen_task_wide(kk, seed)
            if subtask_clear(layout, t, sub): break
        else: raise RuntimeError(f"no clear {shp} sub-task on table {t}")
        sub = dict(sub, name=f"corner{seed}_{k}_{t}"); parts.append(dict(table=t, spec=sub))
    objs = [dict(o, id=f"{p['table']}.{o['id']}", table=p["table"]) for p in parts for o in p["spec"]["scene"]["objects"]]
    goal = [[g[0]] + [f"{p['table']}.{x}" for x in g[1:]] for p in parts for g in p["spec"]["goal"]]
    return dict(name=f"corner{seed}_{k}", shape=f"{sa}+{sb}", world="corner", layout=layout, parts=parts, scene=dict(objects=objs), goal=goal)


CORNER4_PAIRS = (("unstack2", "sort2"), ("carry_far", "reverse3"), ("swap_tops", "tower3_far"), ("dig_bin", "move_stack"), ("sussman", "bin3"), ("rotate3", "carry_far"))


def subtask_clear4(layout, t, spec):
    """subtask_clear, plus: every region has a spot for each object it receives (task_wide.region_spots), and, for rearrangements, stations of BOTH hands (a move toward -y is carried by the left hand, whose station
    sits ~0.48 m lower in y than the right hand's for the same object: corner4 move_stack on B stood on table A), and the parks (up to
    HOP_MAX beyond an object along +y). Every stance in that band, sampled every 1 cm at x -2/0/+2 cm, must be clear of the tables."""
    from engine import blocks_plan as BP
    if not subtask_clear(layout, t, spec): return False
    nr = TW.nominal("right"); objs = {o["id"]: o for o in spec["scene"]["objects"]}; need = {}
    for g in spec["goal"]:
        if g[0] == "in": need[g[2]] = need.get(g[2], 0) + 1
    if any(len(TW.region_spots(nr + np.asarray(objs[r]["xy"], float), n, nr)) < n for r, n in need.items()): return False     # every region seats its objects
    if not BP.is_rearrangement(spec): return True
    ys = []
    for o in spec["scene"]["objects"]:
        for side in ("right", "left"):
            ys.append(float(TW.station_for(nr + np.asarray(o["xy"], float), TW.nominal(side), None, side)[1]))
    for sy in np.arange(min(ys) - 0.02, max(ys) + TW.HOP_MAX + 0.06, 0.01):
        for sx in (-0.02, 0.0, 0.02):
            if not pose_clear(layout, stance_world(layout, t, np.array([sx, sy]))): return False
    return True


def gen_task_corner4(k, seed=0, layout="L1"):
    """Generator 'corner4' (dev): a corner task whose parts mix wide shapes and wide4 rearrangements (stacked starts, parks) on either
    table. Same construction and clearance rule as gen_task_corner; wide4 parts drawn from engine.task_rearrange with their own stream.
    In the combined scene listing, the stacked-start 'on' references carry the table prefix like the ids."""
    from engine import task_rearrange as TR
    sa, sb = CORNER4_PAIRS[k % len(CORNER4_PAIRS)]; parts = []
    for t, shp in (("A", sa), ("B", sb)):
        rng = np.random.default_rng([seed, 7151, k, ord(t)])
        for attempt in range(200):
            if shp in TR.WIDE4_SHAPES: kk = TR.WIDE4_SHAPES.index(shp) + len(TR.WIDE4_SHAPES)*int(rng.integers(0, 10**6)); sub = TR.gen_task_wide4(kk, seed)
            else: kk = TW.WIDE_SHAPES.index(shp) + len(TW.WIDE_SHAPES)*int(rng.integers(0, 10**6)); sub = TW.gen_task_wide(kk, seed)
            if subtask_clear4(layout, t, sub): break
        else: raise RuntimeError(f"no clear {shp} sub-task on table {t}")
        sub = dict(sub, name=f"corner4_{seed}_{k}_{t}"); parts.append(dict(table=t, spec=sub))
    objs = [dict(o, id=f"{p['table']}.{o['id']}", table=p["table"], **({"on": f"{p['table']}.{o['on']}"} if "on" in o else {})) for p in parts for o in p["spec"]["scene"]["objects"]]
    goal = [[g[0]] + [f"{p['table']}.{x}" for x in g[1:]] for p in parts for g in p["spec"]["goal"]]
    flags = {f: True for f in ("uncertified_raised",) if any(p["spec"].get(f) for p in parts)}
    return dict(name=f"corner4_{seed}_{k}", shape=f"{sa}+{sb}", world="corner", layout=layout, parts=parts, scene=dict(objects=objs), goal=goal, **flags)


# ------------------------------------------------------------------ executor
def run_corner(spec, dt=1e-3, seed=0, verbose=True, plan_only=False):
    """Work the parts in order; between parts walk (engine.walk_turn, isolated child when WIDE_ISOLATE=1) from the measured end pose to the
    next table's home pose, then run that part with the measured residual as its start stance. Pass = every part passes and every
    transit leg is ok; plan_only reports the plans, the transits and every footprint check."""
    from engine import wide_iso as WI
    layout = spec["layout"]; res = dict(task=spec["name"], dt=dt, world="corner", parts=[], transits=[], footprint_violations=[])
    pose = np.array([0.0, 0.0, 0.0]); cur_t = "A"; cur_stance = np.zeros(2)
    for i, part in enumerate(spec["parts"]):
        t = part["table"]; home = np.array(LAYOUTS[layout][t], float)
        if i > 0 or t != "A":
            p_from = stance_world(layout, cur_t, cur_stance); legs, clear = transit_plan(layout, p_from, home)
            tr = dict(to=t, legs=legs, clear=clear, walks=[])
            if not clear: res["footprint_violations"].append(f"transit to {t} crosses a table")
            p_end = home.copy()
            if not plan_only:
                q = p_from.copy()
                for lg in legs:
                    r_ = WI.walk_pose(*lg, dt); tr["walks"].append(r_)
                    if r_.get("reason") is not None or not r_.get("ok"): tr["ok"] = False; break
                    q = np.array([*(q[:2] + R2(q[2]) @ np.asarray(r_["measured"])), q[2] + np.radians(r_["dyaw_deg"])])
                p_end = q
            tr.setdefault("ok", True); res["transits"].append(tr)
            if not tr["ok"]: res["ok"] = False; return res
            stance0 = to_frame(home, p_end[:2])            # residual position in the new table's frame (heading residual reported, not carried)
            tr["head_residual_deg"] = round(float(np.degrees(p_end[2] - home[2])), 2)
        else: stance0 = np.zeros(2)
        r = TW.run_wide(part["spec"], dt, seed=seed, verbose=verbose, plan_only=plan_only, stance0=stance0, extra_tables=extra_tables_fn(layout, t))
        for p in r.get("plan", []):
            if "stance" in p and not pose_clear(layout, stance_world(layout, t, p["stance"])): res["footprint_violations"].append(f"{t} step {p['step']}: stance {p['stance']} on a table")
        res["parts"].append(dict(table=t, ok=r.get("ok"), plan=r.get("plan"), steps=r.get("steps"), checks=r.get("checks"), error=r.get("error"), stance_end=r.get("stance_end")))
        cur_t, cur_stance = t, np.asarray(r.get("stance_end", [0.0, 0.0]))
        if not plan_only and not r.get("ok"): res["ok"] = False; return res
    planned = all(not [x for x in p["steps"] or [] if not x["ok"]] and not p.get("error") for p in res["parts"])
    res["ok"] = (planned and not res["footprint_violations"]) if plan_only else all(p["ok"] for p in res["parts"])
    return res


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "check":
    seed = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 12; bad = 0; G4 = os.environ.get("CORNER_GEN") == "corner4"
    for k in range(n):
        spec = (gen_task_corner4 if G4 else gen_task_corner)(k, seed); r = run_corner(spec, plan_only=True, verbose=False)
        nst = sum(1 for p in r["parts"] for q in p["plan"] or [] if "station" in q); bad += not r["ok"]
        print(spec["name"], spec["shape"], "place steps", nst, "transit legs", [len(t["legs"]) for t in r["transits"]], "OK" if r["ok"] else (r["footprint_violations"], [p["steps"] for p in r["parts"] if p["steps"] and not all(x["ok"] for x in p["steps"])]), flush=True)
    print(json.dumps(dict(seed=seed, n=n, failed_plans=bad, shared_spots=len(shared_spot()))))
