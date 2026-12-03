"""U3: the step part of the recoverability program, shared by the predictor (ubal.capture) and the executor
(ubal.stepper), so prediction and execution use the same footholds, timings and capture test.

Given the current stance polygons (world xy, per foot), the effective DCM ξ (tilt and delay already applied), ω,
leg-kinematic reach offsets per foot and a placement frame (where each foot's reach set is anchored), find:
  1-step   swing foot a, stance b: CoP at b's point nearest ξ, ξ_T = p + (ξ − p)e^{ωT_a}; foothold from a's reach
           with ξ_T inside hull(b ∪ a'), largest margin.
  2-step   if no 1-step: first foothold a' (5 cm subsampled), then b swings with the CoP at a''s point nearest ξ_T;
           ξ_T2 = p' + (ξ_T − p')e^{ωT_b}; b's reach shifted by a's displacement; capture inside hull(a' ∪ b').
Footholds must lie on one support region (floor, strip, stair tread; no edge straddling).
Swing times come from the body's leg torque–speed limits (balance_law.law._step_time). No crossing: the swing foot
stays ≥ 6 cm on its own side of the stance foot along the lateral axis.
"""
import numpy as np

from balance_law import geom as G
from balance_law.law import _step_time

NO_CROSS = 0.06
# Counterfactual switches for core diagnostics only (ubal.diagnose); defaults are the real core.
CF = dict(dilate=None, tscale=1.0)
STATS = {}   # rejection counts of the last plan_n call (diagnostics)


def regions_from(facts):
    """Support surfaces as axis-aligned rectangles (x0, x1, y0, y1, top_z) from the situation the plant was built in.
    Narrow strip: the floor is disabled, so the strip is the only surface. Stair: tread at its height plus the floor
    off the tread. Otherwise: the floor (unbounded)."""
    big = 1e3
    if facts.get("bar_rect") is not None:
        x0, x1, y0, y1 = facts["bar_rect"]
        return [(x0, x1, y0, y1, 0.0)]
    regs = [(-big, big, -big, big, 0.0)]
    if facts.get("stair_rect") is not None:
        x0, x1, y0, y1, h = facts["stair_rect"]
        regs.insert(0, (x0, x1, y0, y1, h))
    return regs


def on_one_region(pts, regions):
    """True if every contact point of the placed foot lies on one surface. A foot straddling the stair edge is not
    supported: points both on and off the tread are rejected (the tread is listed first and wins only if all fit)."""
    for i, (x0, x1, y0, y1, _h) in enumerate(regions):
        inside = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        if inside.all():
            if i == 0 or not any(((pts[:, 0] >= r[0]) & (pts[:, 0] <= r[1]) & (pts[:, 1] >= r[2]) & (pts[:, 1] <= r[3])).any()
                                 for r in regions[:i]):
                return True
    return False


def poly(pts):
    h = G.hull(pts)
    if h is None:
        c = pts.mean(axis=0)
        h = G.hull(np.vstack([pts, pts + 0.005, pts - 0.005, c + [0.005, -0.005], c + [-0.005, 0.005]]))
    if CF["dilate"] is not None and h is not None:
        h = G.dilate(h, *CF["dilate"])
    return h


def _times(facts, dist):
    return float(np.clip(CF["tscale"] * _step_time(facts, dist)["total"], 0.25 * CF["tscale"], 0.7))


def _cands(anchor, offs, stance_c, lat, side, sub=1):
    out = []
    for o in offs[::sub]:
        c = anchor + o
        if side * np.dot(c - stance_c, lat) >= NO_CROSS:
            out.append(c)
    return out


def ankle_boxes(facts, gz=9.81):
    """Single-support actuation limit (U2, corrected): with the whole weight on one foot the stance ankle holds the
    CoP within τ_pitch/(m g) fore-aft and τ_roll/(m g) sideways of the ankle (no roll joint: not ankle-limited).
    Returns {foot body: (ankle offset from the settled sole centre (2,), rx, ry)}."""
    mg = facts["mass"] * gz
    out = {}
    for f in facts["feet"]:
        rx = float(f["tau_pitch"]) / mg if f.get("tau_pitch") else 10.0
        ry = float(f["tau_roll"]) / mg if f.get("has_roll") and f.get("tau_roll") else 10.0
        out[int(f["body"])] = (np.asarray(f["ankle_xy"], float) - np.asarray(f["center"], float), rx, ry)
    return out


def stance_region(pts, box):
    """Foot polygon clipped to the ankle box (placed relative to the foot's current sole centre)."""
    h = poly(pts)
    if box is None:
        return h
    off, rx, ry = box
    a = pts.mean(axis=0) + off
    c = G.intersect(h, G.rect(a[0] - rx, a[0] + rx, a[1] - ry, a[1] + ry))
    return c if c is not None else h


def plan(feet, xi, w, facts, anchors, reach, lat, fric=lambda p: True, two_step=True, regions=None, boxes=None):
    """feet: {body: (n,2) world pts} for the two stance feet. anchors: {body: world xy of that foot's reach origin}.
    reach: {body: (k,2) offsets}. lat: unit lateral axis (world). Returns dict(n, swing, target, T, margin[, second])
    or None. n = 0 when ξ is already capturable in place (caller checks friction for that case)."""
    regions = regions if regions is not None else regions_from(facts)
    boxes = boxes if boxes is not None else ankle_boxes(facts)
    allp = poly(np.vstack(list(feet.values())))
    if G.inside(allp, xi):
        return dict(n=0)
    best1 = None
    best2 = None
    bodies = list(feet)
    for a in bodies:
        b = [x for x in bodies if x != a][0]
        pb = stance_region(feet[b], boxes.get(b))   # single support: the ankle-realisable CoP region
        p = G.closest(pb, xi)
        if not fric(p):
            continue
        ca, cb = feet[a].mean(axis=0), feet[b].mean(axis=0)
        side = np.sign(np.dot(ca - cb, lat)) or 1.0
        Ta = _times(facts, float(np.linalg.norm(xi - ca)))
        xi_T = p + (xi - p) * np.exp(w * Ta)
        loc_a = feet[a] - ca
        for c in _cands(anchors[a], reach[a], cb, lat, side):
            if not on_one_region(loc_a + c, regions):
                continue
            h = poly(np.vstack([feet[b], loc_a + c]))
            if G.inside(h, xi_T):
                mg = G.inradius(h, xi_T)
                if best1 is None or mg > best1["margin"]:
                    best1 = dict(n=1, swing=a, target=c, T=Ta, margin=mg, cop=p.copy(), xi_T=xi_T.copy())
        if best1 is not None or not two_step:
            continue
        loc_b = feet[b] - cb
        for c in _cands(anchors[a], reach[a], cb, lat, side, sub=2):
            if not on_one_region(loc_a + c, regions):
                continue
            pa = stance_region(loc_a + c, boxes.get(a))
            p2 = G.closest(pa, xi_T)
            if not fric(p2):
                continue
            Tb = _times(facts, float(np.linalg.norm(xi_T - cb)))
            xi_T2 = p2 + (xi_T - p2) * np.exp(w * Tb)
            shift = c - ca
            for c2 in _cands(anchors[b] + shift, reach[b], c, lat, -side, sub=2):
                if not on_one_region(loc_b + c2, regions):
                    continue
                h = poly(np.vstack([loc_a + c, loc_b + c2]))
                if G.inside(h, xi_T2):
                    mg = G.inradius(h, xi_T2)
                    if best2 is None or mg > best2["margin"]:
                        best2 = dict(n=2, swing=a, target=c, T=Ta, margin=mg, cop=p.copy(), xi_T=xi_T.copy(), second=dict(swing=b, target=c2, T=Tb))
    return best1 or best2


def ray_exit(h, c, u):
    """Distance along unit direction u from c to the boundary of convex hull h (c inside); 0 if c is outside."""
    if h is None or not G.inside(h, c):
        return 0.0
    eq = h["eq"]
    nu = eq[:, :2] @ u
    val = -(eq[:, :2] @ c + eq[:, 2])
    s = [val[i] / nu[i] for i in range(len(nu)) if nu[i] > 1e-12]
    return float(min(s)) if s else 1e3


def brake_ok(h, c, v, w, gz, mu, g_xy=np.zeros(2), dt=1e-3, T=3.0):
    """Exact 0-step test for the LIPM with a friction-bounded CoP (U4, corrected). Along the motion direction u the
    contact can decelerate the COM by at most min(μ g_z, ω²·(e − x)), e = distance to the support's leading edge
    (the CoP cannot pass it), against the gravity component g_u. Recoverable iff the COM stops before the edge."""
    speed = float(np.linalg.norm(v))
    g_u0 = float(np.dot(g_xy, v / speed)) if speed > 1e-9 else 0.0
    if speed < 1e-9 and abs(g_u0) < 1e-9:
        return G.inside(h, c)
    u = v / speed if speed > 1e-9 else g_xy / max(np.linalg.norm(g_xy), 1e-12)
    e = ray_exit(h, c, u)
    g_u = float(np.dot(g_xy, u))
    x, vv = 0.0, float(np.dot(v, u))
    for _ in range(int(T / dt)):
        dec = min(mu * gz, w**2 * max(e - x, 0.0))
        vv += (g_u - dec) * dt
        x += vv * dt
        if x > e:
            return False
        if vv <= 0 and dec >= g_u - 1e-9:
            return True
    return False


def plan_n(feet, xi, w, facts, anchors, reach, lat, fric=lambda p: True, n_max=4, beam=6, regions=None, boxes=None):
    """N-step capture by beam search (U3 generalised). State: stance foot pts, swing foot pts, ξ, anchors. Each depth
    swings the non-stance foot: CoP at the stance's ankle-realisable point nearest ξ, ξ_T after the body-derived swing
    time, foothold from that leg's reach (anchored at its home shifted by the feet's mean displacement), on a support
    region, no crossing. Captured when ξ_T is inside hull(stance ∪ placed). Returns the first step of the best plan."""
    regions = regions if regions is not None else regions_from(facts)
    boxes = boxes if boxes is not None else ankle_boxes(facts)
    STATS.clear()
    STATS.update(fric=0, region=0, capture_fail=0, cands=0, best_gap=np.inf)
    allp = poly(np.vstack(list(feet.values())))
    if G.inside(allp, xi):
        return dict(n=0)
    bodies = list(feet)
    frontier = []
    for a in bodies:
        b = [x for x in bodies if x != a][0]
        frontier.append(dict(swing=a, stance=b, pts={a: feet[a], b: feet[b]}, xi=xi, shift=np.zeros(2), first=None))
    best = None
    for depth in range(1, n_max + 1):
        nxt = []
        for st in frontier:
            a, b = st["swing"], st["stance"]
            pb = stance_region(st["pts"][b], boxes.get(b))
            p = G.closest(pb, st["xi"])
            if not fric(p):
                STATS["fric"] += 1
                continue
            ca, cb = st["pts"][a].mean(axis=0), st["pts"][b].mean(axis=0)
            side = np.sign(np.dot(ca - cb, lat)) or 1.0
            Ta = _times(facts, float(np.linalg.norm(st["xi"] - ca)))
            xi_T = p + (st["xi"] - p) * np.exp(w * Ta)
            loc = st["pts"][a] - ca
            for c in _cands(anchors[a] + st["shift"], reach[a], cb, lat, side, sub=1 if depth == 1 else 2):
                placed = loc + c
                STATS["cands"] += 1
                if not on_one_region(placed, regions):
                    STATS["region"] += 1
                    continue
                h = poly(np.vstack([st["pts"][b], placed]))
                first = st["first"] or dict(swing=a, target=c, T=Ta, cop=p.copy(), xi_T=xi_T.copy())
                if G.inside(h, xi_T):
                    mg = G.inradius(h, xi_T)
                    if best is None or (depth, -mg) < (best["n"], -best["margin"]):
                        best = dict(first, n=depth, margin=mg)
                    continue
                gap = float(np.linalg.norm(G.closest(h, xi_T) - xi_T))
                STATS["capture_fail"] += 1
                STATS["best_gap"] = min(STATS["best_gap"], gap)
                nxt.append((gap, dict(swing=b, stance=a, pts={a: placed, b: st["pts"][b]}, xi=xi_T,
                                      shift=st["shift"] + 0.5 * (c - ca), first=first)))
        if best is not None:
            return best
        nxt.sort(key=lambda z: z[0])
        frontier = [z[1] for z in nxt[:beam]]
        if not frontier:
            break
    return best
