"""The fingers at release (2026-11-22, Mac session; opt-in through task_wide WIDE_RELEASE_CHECK=1). The pinch holds a cube 7-8 mm above
its bottom, so the fingers' lowest points hang ~1.5 mm above the object's bottom, out to ~3 cm along the pinch axis
(results/v101/grasp/fingertips.json, from the certified plans and the hand's collision mesh). On a set-down onto a column those points
sit ~1.5 mm above any top that reaches past the carried object's faces (a wider support, a yawed or offset one), where opening and
retreating can press it. depth(): how far the low finger points reach over such tops (> 0: over a top). aim(): the smallest re-aim
(<= stack_stab.AIM_MAX, inside the goal and the quasi-static margin) that most reduces it. Record-first: nothing is refused, because
on the 10 recorded set-downs it does not separate the one fall (0.8 mm) from those that stood (up to 4.0 mm onto an equal cube);
the A/B's per-step scenes are what can calibrate it. Pure (numpy), reads one small JSON."""
import json, os
import numpy as np

_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(_R, "results", "v101", "grasp", "fingertips.json")
BELOW = 0.004           # m: tops this far below the carried object's bottom still count (the fingers come down with it)
_F = {}


def footprints(path=PATH):
    if path not in _F: _F[path] = json.load(open(path))["classes"]
    return _F[path]


def tips(cls, side, land, yaw_deg):
    """The low finger points (xy, task frame) of a class's grasp with the object's centre at land and its yaw yaw_deg; None if unknown.
    Left hand: the right hand's points mirrored in y (object_path derives left plans by mirroring)."""
    f = footprints().get(cls)
    if f is None: return None
    P = np.array(f["points"], float)
    if side == "left": P = P*np.array([1.0, -1.0])
    t = np.radians(yaw_deg); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return np.asarray(land, float)[:2] + P @ R.T


def depth(bodies, a, cls, side, land, yaw_deg, onto):
    """dict(depth, id): the largest signed reach of the low finger points over the top of any body (not a) whose top lies within BELOW
    under to the fingers' lowest height above the landing bottom (onto's top); depth < 0: the nearest such top's clearance. None when
    the class has no footprint."""
    from engine import stack_stab as SS
    T = tips(cls, side, land, yaw_deg)
    if T is None: return None
    by = {b["id"]: b for b in bodies}; bot = by[onto]["zc"] + by[onto]["hz"]; low = footprints()[cls]["lowest_mm"]/1000
    best = dict(depth=-np.inf, id=None)
    for b in bodies:
        if b["id"] == a: continue
        top = b["zc"] + b["hz"]
        if not (bot - BELOW - 1e-9 <= top <= bot + low + 1e-9): continue
        poly = SS.footprint(b); d = max(SS.signed_inside(p, poly) for p in T)
        if d > best["depth"]: best = dict(depth=round(float(d), 5), id=b["id"])
    return best


def aim(bodies, a, cls, side, tgt, off, yaw_deg, onto, top, aim_max=None, step=None, place_ok=None):
    """The re-aim d (|d| <= aim_max, grid step, nearest first) whose landing tgt + d + off has the smallest depth, kept only when it is
    strictly smaller than the nominal one; candidates keep the goal (as drop_check.aim) and the quasi-static margin. Returns dict(d,
    nominal, depth, id)."""
    from engine import stack_stab as SS
    aim_max = SS.AIM_MAX if aim_max is None else aim_max; step = SS.AIM_STEP*2 if step is None else step
    tgt, off = np.asarray(tgt, float), np.asarray(off, float); c0 = np.asarray(next(b for b in bodies if b["id"] == onto)["xy"], float)
    place_ok = place_ok or (lambda land: SS.place_margin(bodies, a, land, onto, top)[0] >= SS.STAB_MIN)
    r0 = depth(bodies, a, cls, side, tgt + off, yaw_deg, onto)
    if r0 is None: return dict(d=[0.0, 0.0], nominal=None, depth=None, id=None)
    best = dict(d=[0.0, 0.0], nominal=r0["depth"], depth=r0["depth"], id=r0["id"])
    if r0["depth"] <= 0: return best
    lim = max(SS.GOAL_TOL - SS.LAND_R, float(np.linalg.norm(tgt + off - c0)))
    g = np.arange(-aim_max, aim_max + 1e-9, step)
    for _, _, x, y in sorted(((float(np.hypot(x, y)), float(np.arctan2(y, x)), x, y) for x in g for y in g if 1e-9 < np.hypot(x, y) <= aim_max + 1e-9)):
        land = tgt + [x, y] + off
        if float(np.linalg.norm(land - c0)) > lim + 1e-9: continue
        r = depth(bodies, a, cls, side, land, yaw_deg, onto)
        if r["depth"] < best["depth"] - 1e-6 and place_ok(land): best = dict(d=[round(float(x), 4), round(float(y), 4)], nominal=r0["depth"], depth=r["depth"], id=r["id"])
    return best
