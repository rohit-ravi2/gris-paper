"""Quasi-static stack stability and neighbour-disturbance margins for the wide-world planner (2026-11-22, Rohit; opt-in through
task_wide.STACK_CHECK, WIDE_STACK_CHECK=1). Pure geometry, no plant.

Why: the kinematic stand-in (engine.wide_kin) cannot model a tower falling, and the planner's stack checks (wide_plan.stack_risks /
top_risks) only REPORT the replayed offsets. Loose A/B seed 92, wide92_3: every set-down landed within 7 mm, yet the 4-high tower ended on
the table at both dt. This module gives the planner two margins it can act on:

1. STABILITY: every object k resting on supports S stays up while the combined centre of mass of k and everything resting (directly or
   through others) on k projects inside the contact polygon of k on S (the convex hull of the overlaps of k's bottom face with each
   support's top face; on the table: k's own footprint). The margin is the signed distance of that projection to the polygon's edge
   (> 0 inside). A planned set-down is checked over the landing it will actually make: the commanded target + the expected landing
   offset, and a ring of LAND_R around it (the set-down's spread); the worst margin over the ring must reach STAB_MIN.
2. DISTURBANCE: the hand sweeps the carried object (fingers: FINGER_PAD around its footprint, palm above it) from the pick to above the
   target at the carry height, descends to the landing, opens (OPEN_PAD more) and lifts, then backs off RETREAT_L toward the pick.
   Every other object whose height range meets a phase's swept volume must keep clear of it: a COLUMN member (an object resting on
   another, or carrying one) DISTURB_MIN from the open-finger volumes, since a brush can topple it; a lone object on the table only
   from the closed-finger volumes (need 0: a brushed lone object shifts and the next pick perceives it; the planner's own spacing,
   CLEAR_BASE / TALL_CLEAR, still holds). A relay spot is scored by its descent and retreat (the later pick from it is the same).

Bodies: dicts id, xy (2), zc (centre height), hz (half height), shape ('box' | 'cylinder'), size (box half sizes (hx, hy, hz); cylinder
(r, hz)), yaw_deg, mass. Polygons: (N, 2) arrays, counter-clockwise, convex."""
import numpy as np

STAB_MIN = 0.003        # m: the worst-case COM margin a planned set-down must keep at every level of its column
LAND_R = 0.006          # m: the set-down's spread around its expected landing (902 benched set-downs: sd ~2-3 mm per axis; ~2 sd)
DISTURB_MIN = 0.008     # m: horizontal clearance the hand (and carried object) keeps from any object it passes beside
FINGER_PAD = 0.012      # m: the closed pinch's fingertips and pads beyond the carried object's footprint
OPEN_PAD = 0.015        # m: more when the fingers open to release (and before they close on a pick)
PALM_R = 0.045          # m: palm/wrist radius about the grasp axis, above the object's top
PALM_DZ = 0.02          # m: the palm starts this far above the carried object's top
CARRY_LIFT = 0.10       # m: the carry lifts the object's bottom this far above its pick height (precision_pinch.LIFT)
HOVER = 0.03            # m: the carry passes at least this far above the landing's bottom before descending
RETREAT_L = 0.06        # m: the hand backs off this far toward the pick after lifting from the release
Z_EPS = 0.002           # m: height ranges that merely touch do not overlap (a support's top under the landing)
CONTACT_TOL = 0.004     # m: a face rests on a top within this height
CYL_N = 16              # polygon sides for a cylinder's footprint
AIM_MAX = 0.012         # m: the largest aim correction the planner may apply to a set-down onto an object
AIM_STEP = 0.002        # m: aim search grid
GOAL_TOL = 0.02         # m: the 'on' goal predicate's xy tolerance (task_wide checks dd < 2 cm)


# ---------------------------------------------------------------- polygons
def footprint(b, pad=0.0, inner=False, xy=None):
    """Convex footprint of body b (CCW), grown by pad. Cylinders: an inscribed (inner) or circumscribed CYL_N-gon."""
    c = np.asarray(b["xy"] if xy is None else xy, float)
    if b["shape"] == "cylinder":
        r = b["size"][0] + pad; r = r if inner else r/np.cos(np.pi/CYL_N)
        t = np.arange(CYL_N)*2*np.pi/CYL_N; return c + r*np.stack([np.cos(t), np.sin(t)], 1)
    hx, hy = b["size"][0] + pad, b["size"][1] + pad; th = np.radians(b.get("yaw_deg", 0.0)); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return c + np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) @ R.T


def _cross(u, v): return float(u[0]*v[1] - u[1]*v[0])


def convex_hull(pts):
    """Andrew's monotone chain; CCW, no repeated last point."""
    P = sorted(set(map(tuple, np.round(np.asarray(pts, float), 12))))
    if len(P) <= 2: return np.array(P, float)
    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and _cross(np.subtract(h[-1], h[-2]), np.subtract(p, h[-2])) <= 1e-15: h.pop()
            h.append(p)
        return h
    lo, up = half(P), half(P[::-1]); return np.array(lo[:-1] + up[:-1], float)


def area(poly):
    if len(poly) < 3: return 0.0
    x, y = poly[:, 0], poly[:, 1]; return 0.5*float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clip(subject, clipper):
    """Sutherland-Hodgman: subject (convex, CCW) intersected with clipper (convex, CCW). Empty array when disjoint."""
    out = np.asarray(subject, float)
    for i in range(len(clipper)):
        if len(out) == 0: break
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]; e = b - a
        inside = lambda p: e[0]*(p[1] - a[1]) - e[1]*(p[0] - a[0]) >= -1e-12
        inp, new = out, []
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]; ip, iq = inside(p), inside(q)
            if ip: new.append(p)
            if ip != iq:
                d = q - p; den = e[0]*d[1] - e[1]*d[0]
                if abs(den) > 1e-15: t = -(e[0]*(p[1] - a[1]) - e[1]*(p[0] - a[0]))/den; new.append(p + t*d)      # where p->q crosses the edge line
        out = np.array(new, float) if new else np.zeros((0, 2))
    return out


def _seg_dist(p, a, b):
    ab = b - a; t = 0.0 if not ab.any() else float(np.clip(np.dot(p - a, ab)/np.dot(ab, ab), 0.0, 1.0)); return float(np.linalg.norm(p - (a + t*ab)))


def signed_inside(p, poly):
    """Signed distance of point p to convex polygon poly: > 0 inside (distance to the nearest edge), < 0 outside (distance to it)."""
    p = np.asarray(p, float); n = len(poly)
    if n < 3: return -min([_seg_dist(p, poly[i], poly[(i + 1) % n]) for i in range(n)] + [np.inf]) if n else -np.inf
    d_in = np.inf; outside = False
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]; e = b - a; L = float(np.linalg.norm(e))
        if L < 1e-15: continue
        s = (e[0]*(p[1] - a[1]) - e[1]*(p[0] - a[0]))/L       # > 0 left of the edge = inside for CCW
        if s < 0: outside = True
        d_in = min(d_in, s)
    if not outside: return float(d_in)
    return -min(_seg_dist(p, poly[i], poly[(i + 1) % n]) for i in range(n))


def poly_dist(P, Q):
    """Distance between convex polygons: > 0 the gap, < 0 the penetration depth (separating-axis minimum overlap)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float); best = -np.inf
    for poly in (P, Q):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]; L = float(np.linalg.norm(e))
            if L < 1e-15: continue
            n = np.array([e[1], -e[0]])/L; pp, qq = P @ n, Q @ n
            best = max(best, max(qq.min() - pp.max(), pp.min() - qq.max()))
    if best <= 0: return float(best)
    d = np.inf
    for A, B in ((P, Q), (Q, P)):
        for p in A:
            for i in range(len(B)): d = min(d, _seg_dist(p, B[i], B[(i + 1) % len(B)]))
    return float(d)


# ---------------------------------------------------------------- stability
def supports(bodies, top):
    """{id: [support ids]} ([] = the table); an object resting on nothing (in the air, mid-fall) maps to None."""
    out = {}
    for b in bodies:
        bot = b["zc"] - b["hz"]
        if abs(bot - top) < CONTACT_TOL: out[b["id"]] = []; continue
        fb = footprint(b, inner=True)
        s = [o["id"] for o in bodies if o is not b and abs(o["zc"] + o["hz"] - bot) < CONTACT_TOL and area(clip(fb, footprint(o, inner=True))) > 1e-7]
        out[b["id"]] = s or None
    return out


def loads(sup):
    """{id: set of ids resting on it, directly or through others}."""
    on = {k: set() for k in sup}
    for k, s in sup.items():
        for x in s or []: on.setdefault(x, set()).add(k)
    def above(k, seen):
        for j in on.get(k, ()):
            if j not in seen: seen.add(j); above(j, seen)
        return seen
    return {k: above(k, set()) for k in sup}


def contact_polygon(b, sup_ids, by_id):
    fb = footprint(b, inner=True)
    if not sup_ids: return fb
    pts = [p for s in sup_ids for p in clip(fb, footprint(by_id[s], inner=True))]
    return convex_hull(pts) if len(pts) >= 3 else np.zeros((0, 2))


def stability(bodies, top):
    """Per object standing on another object: dict(id, on, margin m). An object resting on nothing gets margin -inf. Objects on the
    table are included only when something rests on them (a whole column tipping over its base's edge)."""
    by_id = {b["id"]: b for b in bodies}; sup = supports(bodies, top); ld = loads({k: v for k, v in sup.items() if v is not None}); out = []
    for b in bodies:
        s = sup[b["id"]]
        if s is None: out.append(dict(id=b["id"], on=None, margin=-np.inf)); continue
        if not s and not ld.get(b["id"]): continue
        grp = [b] + [by_id[j] for j in ld.get(b["id"], ())]; M = sum(g["mass"] for g in grp)
        com = sum(g["mass"]*np.asarray(g["xy"], float) for g in grp)/M
        out.append(dict(id=b["id"], on=list(s), margin=round(signed_inside(com, contact_polygon(b, s, by_id)), 5)))
    return out


def min_margin(st):
    return min([x["margin"] for x in st] + [np.inf])


def placed(bodies, a, xy, onto, top, yaw_deg=None):
    """The scene with body a moved to xy, standing on `onto` (None: the table)."""
    by_id = {b["id"]: b for b in bodies}; b0 = by_id[a]
    zc = (by_id[onto]["zc"] + by_id[onto]["hz"] if onto is not None else top) + b0["hz"]
    nb = dict(b0, xy=np.asarray(xy, float).copy(), zc=zc, **({} if yaw_deg is None else {"yaw_deg": yaw_deg}))
    return [nb if b["id"] == a else b for b in bodies]


def landing_gap(bodies, a, land, pad=None):
    """Footprint gap (m) of the moved object a set down at `land` (xy, its expected landing): a lands squared (yaw 0: the pinch squares
    it), grown by the landing spread pad (LAND_R), against every other body's footprint (with its yaw). < 0: the landing's footprint
    meets a neighbour (on a base's edge it tips). inf with nothing else in the scene."""
    pad = LAND_R if pad is None else pad; me = next(b for b in bodies if b["id"] == a)
    A = footprint(dict(me, yaw_deg=0.0), pad=pad, xy=land); g = np.inf
    for b in bodies:
        if b["id"] != a: g = min(g, poly_dist_fast(A, footprint(b)))
    return g


def ring(c, r, n=8):
    c = np.asarray(c, float); t = np.arange(n)*2*np.pi/n
    return [c] + ([c + r*np.array([np.cos(x), np.sin(x)]) for x in t] if r > 0 else [])


def place_margin_ref(bodies, a, land, onto, top, r=LAND_R, yaw_deg=None):
    """Worst stability margin over the landing ring (the column under `onto` and everything else in the scene), and the worst sample."""
    worst = (np.inf, None, None)
    for p in ring(land, r):
        st = stability(placed(bodies, a, p, onto, top, yaw_deg), top); m = min_margin(st)
        if m < worst[0]: worst = (m, p, min(st, key=lambda x: x["margin"]) if st else None)
    return worst


def best_aim(bodies, a, onto, tgt, offset, top, r=LAND_R, need=STAB_MIN, aim_max=AIM_MAX, step=AIM_STEP, goal_tol=GOAL_TOL, yaw_deg=None):
    """Aim correction d for a set-down of a onto `onto` commanded at tgt that lands at tgt + d + offset. Keeps d = 0 when that already
    keeps `need`; else the smallest |d| (grid `step`, |d_i| <= aim_max) whose worst ring margin keeps `need` and whose expected landing
    stays within goal_tol - r of the support's centre (the goal predicate). Returns dict(ok, d, margin, nominal margin, worst level)."""
    tgt, offset = np.asarray(tgt, float), np.asarray(offset, float); sup_xy = np.asarray({b["id"]: b for b in bodies}[onto]["xy"], float)
    pmf = place_margin_fast if FAST else place_margin_ref
    m0, _, w0 = pmf(bodies, a, tgt + offset, onto, top, r, yaw_deg)
    if m0 >= need: return dict(ok=True, d=[0.0, 0.0], margin=round(m0, 5), nominal=round(m0, 5), worst=w0)
    best = None; g = np.arange(-aim_max, aim_max + 1e-9, step)
    cands = sorted(((float(np.hypot(dx, dy)), dx, dy) for dx in g for dy in g if np.hypot(dx, dy) > 1e-9), key=lambda t: t[0])
    for L, dx, dy in cands:
        land = tgt + np.array([dx, dy]) + offset
        if np.linalg.norm(land - sup_xy) > goal_tol - r: continue
        if best is not None and best[0] >= need and L > best[1] + 1e-9: break        # the smallest correction that holds is found
        m, _, w = pmf(bodies, a, land, onto, top, r, yaw_deg)
        if best is None or (m >= need and (best[0] < need or L < best[1])) or (best[0] < need and m > best[0]): best = (m, L, [dx, dy], w)
    if best is None or best[0] < need:      # refused: the best reachable margin (the nominal one when no correction keeps the goal)
        return dict(ok=False, d=None if best is None else [round(v, 4) for v in best[2]], margin=round(m0 if best is None else max(best[0], m0), 5), nominal=round(m0, 5), worst=w0 if best is None else best[3])
    return dict(ok=True, d=[round(v, 4) for v in best[2]], margin=round(best[0], 5), nominal=round(m0, 5), worst=best[3])


# ---------------------------------------------------------------- disturbance
def _zr(b): return (b["zc"] - b["hz"], b["zc"] + b["hz"])


def _hits(b, lo, hi): z0, z1 = _zr(b); return z1 > lo + Z_EPS and z0 < hi - Z_EPS


def swept(poly, d):
    """The area a convex polygon covers translating by d: hull of it and its translate."""
    return convex_hull(np.vstack([poly, poly + np.asarray(d, float)]))


def column_members(bodies, top):
    """Ids that stand on another object or carry one (the ones a brush can topple)."""
    sup = supports(bodies, top); out = set()
    for k, s in sup.items():
        if s: out.add(k); out.update(s)
    return out


def path_margin(bodies, a, pick, land, land_bottom, pick_bottom=None, phases=("carry", "descent", "retreat"), need=DISTURB_MIN, top=None):
    """Smallest (horizontal clearance - need) between the hand's swept volumes and every other object their height ranges meet (column
    members: need, all volumes incl. open fingers; lone objects: 0, closed-finger volumes). top: the table height (default: the lowest
    bottom in the scene).
    pick, land: xy; land_bottom: the carried object's bottom height at the landing; pick_bottom: at the pick (carry height reference).
    Returns dict(margin, id, phase) of the tightest neighbour (margin +inf when nothing is near any phase)."""
    by_id = {b["id"]: b for b in bodies}; A = by_id[a]; h2 = 2*A["hz"]; pick, land = np.asarray(pick, float), np.asarray(land, float)
    cb = max((pick_bottom if pick_bottom is not None else land_bottom) + CARRY_LIFT, land_bottom + HOVER)
    palm = lambda c: footprint(dict(shape="cylinder", size=(PALM_R, 0.0), xy=c))
    vols = []       # (phase, polygon, z low, z high, open fingers)
    if "carry" in phases and np.linalg.norm(land - pick) > 1e-9:
        f = footprint(A, FINGER_PAD, xy=pick); vols.append(("carry", swept(f, land - pick), cb, cb + h2 + PALM_DZ, False))
        vols.append(("carry", swept(palm(pick), land - pick), cb + h2 + PALM_DZ, np.inf, False))
    if "descent" in phases:
        vols.append(("descent", footprint(A, FINGER_PAD, xy=land), land_bottom, cb + h2 + PALM_DZ, False)); vols.append(("descent", palm(land), land_bottom + h2 + PALM_DZ, np.inf, False))
    if "retreat" in phases:
        back = pick - land; L = float(np.linalg.norm(back)); back = back/L*RETREAT_L if L > 1e-9 else np.array([0.0, -RETREAT_L])
        fo = footprint(A, FINGER_PAD + OPEN_PAD, xy=land)
        vols.append(("retreat", fo, land_bottom, cb + h2 + PALM_DZ, True)); vols.append(("retreat", swept(fo, back), cb, cb + h2 + PALM_DZ, True))
    top = min(b["zc"] - b["hz"] for b in bodies) if top is None else top
    col = column_members([b for b in bodies if b["id"] != a], top)
    best = dict(margin=np.inf, id=None, phase=None)
    for b in bodies:
        if b["id"] == a: continue
        fb = footprint(b); nb = need if b["id"] in col else 0.0
        for ph, poly, lo, hi, opn in vols:
            if (opn and b["id"] not in col) or not _hits(b, lo, hi): continue
            m = poly_dist(poly, fb) - nb
            if m < best["margin"]: best = dict(margin=round(m, 5), id=b["id"], phase=ph)
    return best


def spot_margin(bodies, a, c, top, need=DISTURB_MIN):
    """Routed: the cached fast path when FAST, else the reference."""
    return spot_margin_fast(bodies, a, c, top, need) if FAST else spot_margin_ref(bodies, a, c, top, need)


def place_margin(bodies, a, land, onto, top, r=LAND_R, yaw_deg=None):
    """Routed: the incremental fast path when FAST, else the reference."""
    return place_margin_fast(bodies, a, land, onto, top, r, yaw_deg) if FAST else place_margin_ref(bodies, a, land, onto, top, r, yaw_deg)


def spot_margin_ref(bodies, a, c, top, need=DISTURB_MIN):
    """A table spot c for a: the descent onto it and the retreat (and the later pick, the same with open fingers). Margin, +inf if free."""
    sc = [dict(b, xy=np.asarray(c, float), zc=top + b["hz"]) if b["id"] == a else b for b in bodies]
    return path_margin(sc, a, c, c, top, phases=("descent", "retreat"), need=need, top=top)["margin"]


# ---------------------------------------------------------------- fast path (2026-11-22, Rohit: cheap enough for planner v2's order search)
# WIDE_STACK_FAST=1 (default): the same margins, computed with caches keyed on the exact partial scene (orders sharing a prefix reuse
# them), neighbour data precomputed once per scene, bounding-circle lower bounds to skip neighbours that cannot be the tightest,
# vectorised polygon distances, and stability checked incrementally on the target column (cached contact polygons and loads). Anything
# the incremental form cannot reproduce exactly (a landing that would also rest on a second object, a multi-support column) falls back
# to the reference functions. tests/test_stack_fast.py checks value equality; the plan equivalence over 96 tasks is in PROGRESS.
import os as _os
FAST = _os.environ.get("WIDE_STACK_FAST", "1") == "1"
CACHE_MAX = 200000
_cache = {}
STATS = dict(spot_hit=0, spot_miss=0, place_fast=0, place_full=0, pruned=0)


def _key(bodies):
    return tuple((b["id"], float(b["xy"][0]), float(b["xy"][1]), float(b["zc"]), float(b["hz"]), b["shape"], tuple(float(v) for v in b["size"]),
                  float(b.get("yaw_deg", 0.0)), float(b["mass"])) for b in bodies)


def _get(k, fn):
    v = _cache.get(k)
    if v is None:
        if len(_cache) > CACHE_MAX: _cache.clear()
        v = _cache[k] = fn()
    return v


def reset_scenes():
    """Drop the cached scenes (kept within one task's order search, where orders share prefixes; task_wide calls this per task)."""
    _cache.clear()


def clear_cache():
    _cache.clear()
    for k in STATS: STATS[k] = 0


def poly_dist_fast(P, Q):
    """poly_dist, vectorised (the same formulas)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float); best = -np.inf
    for poly in (P, Q):
        E = np.roll(poly, -1, 0) - poly; L = np.hypot(E[:, 0], E[:, 1]); ok = L >= 1e-15
        N = np.stack([E[ok, 1], -E[ok, 0]], 1)/L[ok, None]; pp, qq = P @ N.T, Q @ N.T
        best = max(best, float(np.max(np.maximum(qq.min(0) - pp.max(0), pp.min(0) - qq.max(0)))))
    if best <= 0: return float(best)
    d = np.inf
    for A, B in ((P, Q), (Q, P)):
        a0 = B; ab = np.roll(B, -1, 0) - B; den = (ab*ab).sum(1)
        ap = A[:, None, :] - a0[None, :, :]
        t = np.where(den > 0, np.clip((ap*ab[None]).sum(2)/np.where(den > 0, den, 1.0), 0.0, 1.0), 0.0)
        diff = A[:, None, :] - (a0[None] + t[..., None]*ab[None]); d = min(d, float(np.sqrt((diff*diff).sum(2)).min()))
    return float(d)


def _neighbours(bodies, a, top):
    """Per scene: (id, footprint, z0, z1, centre, bounding radius, column member) of every object but a."""
    others = [b for b in bodies if b["id"] != a]; col = column_members(others, top); out = []
    for b in others:
        fb = footprint(b); c = fb.mean(0); out.append((b["id"], fb, b["zc"] - b["hz"], b["zc"] + b["hz"], c, float(np.max(np.hypot(*(fb - c).T))), b["id"] in col))
    return out


def spot_margin_fast(bodies, a, c, top, need=DISTURB_MIN):
    """spot_margin through the cache: the same value."""
    key = ("spot", _key(bodies), a, float(c[0]), float(c[1]), float(top), float(need))
    v = _cache.get(key)
    if v is not None: STATS["spot_hit"] += 1; return v
    STATS["spot_miss"] += 1
    nb = _get(("nb", _key([b for b in bodies if b["id"] != a]), {b["id"]: b for b in bodies}[a]["hz"], float(top)), lambda: _neighbours(bodies, a, top))
    A = {b["id"]: b for b in bodies}[a]; c = np.asarray(c, float); h2 = 2*A["hz"]; cb = max(top + CARRY_LIFT, top + HOVER)
    back = np.array([0.0, -RETREAT_L]); fo = footprint(A, FINGER_PAD + OPEN_PAD, xy=c)
    palm = footprint(dict(shape="cylinder", size=(PALM_R, 0.0), xy=c))
    vols = [(footprint(A, FINGER_PAD, xy=c), top, cb + h2 + PALM_DZ, False), (palm, top + h2 + PALM_DZ, np.inf, False),
            (fo, top, cb + h2 + PALM_DZ, True), (swept(fo, back), cb, cb + h2 + PALM_DZ, True)]
    vb = []
    for poly, lo, hi, opn in vols:
        cc = poly.mean(0); vb.append((poly, lo, hi, opn, cc, float(np.max(np.hypot(*(poly - cc).T)))))
    cands = []
    for nid, fb, z0, z1, cn, rn, iscol in nb:
        req = need if iscol else 0.0
        for poly, lo, hi, opn, cc, rv in vb:
            if (opn and not iscol) or not (z1 > lo + Z_EPS and z0 < hi - Z_EPS): continue
            cands.append((float(np.hypot(*(cn - cc))) - rn - rv - req, poly, fb, req))
    best = np.inf
    for lb, poly, fb, req in sorted(cands, key=lambda t: t[0]):
        if lb >= best: break           # a lower bound no smaller than the best: neither it nor any later one can be the minimum
        best = min(best, round(poly_dist_fast(poly, fb) - req, 5))
    _cache[key] = best
    return best


def _column(bodies_wo, onto, top):
    """Per scene without a: the single-support chain under onto, with contact polygons, group mass and mass moment per level, and the
    base stability rows. None when a level has several supports or none (the reference function then decides)."""
    sup = supports(bodies_wo, top); by = {b["id"]: b for b in bodies_wo}
    if sup.get(onto) is None: return None
    chain = [onto]
    while sup[chain[-1]]:
        if len(sup[chain[-1]]) != 1: return None
        chain.append(sup[chain[-1]][0])
    ld = loads({k: v for k, v in sup.items() if v is not None}); lev = {}
    for k in chain:
        grp = [by[k]] + [by[j] for j in ld.get(k, ())]
        lev[k] = (contact_polygon(by[k], sup[k], by), sum(g["mass"] for g in grp), sum(g["mass"]*np.asarray(g["xy"], float) for g in grp), list(sup[k]))
    rows = {x["id"]: x for x in stability(bodies_wo, top)}
    return chain, lev, rows


def place_margin_fast(bodies, a, land, onto, top, r=LAND_R, yaw_deg=None):
    """place_margin with the target column's polygons and loads cached: only a's own contact and the loads' new COMs per sample."""
    by = {b["id"]: b for b in bodies}; A = dict(by[a], **({} if yaw_deg is None else {"yaw_deg": yaw_deg}))
    wo = [b for b in bodies if b["id"] != a]; zc = by[onto]["zc"] + by[onto]["hz"] + A["hz"]; bot = zc - A["hz"]
    # exactness: a landing that would also rest on a second object (same top height) is left to the reference function
    if any(b["id"] != onto and abs(b["zc"] + b["hz"] - bot) < CONTACT_TOL for b in wo) or abs(bot - top) < CONTACT_TOL \
            or any(abs(b["zc"] - b["hz"] - (zc + A["hz"])) < CONTACT_TOL for b in wo):        # ... or that something could rest on
        STATS["place_full"] += 1; return place_margin_ref(bodies, a, land, onto, top, r, yaw_deg)
    col = _get(("col", _key(wo), onto, float(top)), lambda: _column(wo, onto, top))
    if col is None: STATS["place_full"] += 1; return place_margin_ref(bodies, a, land, onto, top, r, yaw_deg)
    STATS["place_fast"] += 1; chain, lev, rows = col; ma = float(A["mass"]); onto_in = footprint(by[onto], inner=True)
    worst = (np.inf, None, None)
    for p in ring(land, r):
        new = {}
        ov = clip(footprint(A, inner=True, xy=p), onto_in)
        if area(ov) > 1e-7:
            pts = list(ov); cp = convex_hull(pts) if len(pts) >= 3 else np.zeros((0, 2))
            new[a] = dict(id=a, on=[onto], margin=round(signed_inside(p, cp), 5))
            for k in chain:
                cpk, M, S, s_ = lev[k]; com = (S + ma*p)/(M + ma); new[k] = dict(id=k, on=s_, margin=round(signed_inside(com, cpk), 5))
        else: new[a] = dict(id=a, on=None, margin=-np.inf)        # a would rest on nothing; its column's rows stay as they were
        st = []
        for b in bodies:        # the reference order: the scene's body order, a in its own place
            x = new.get(b["id"]) or rows.get(b["id"])
            if x is not None: st.append(x)
        m = min_margin(st)
        if m < worst[0]: worst = (m, p, min(st, key=lambda x: x["margin"]) if st else None)
    return worst
