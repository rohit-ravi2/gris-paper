"""Full-link swept clearance. No object names and no MuJoCo.

A configuration is a tuple of spheres ``(name, center, radius)``. A path is a
list of configurations. Between waypoints each center is assumed to move in a
straight line; the swept solid is the capsule of that segment. The destination
is checked separately from the approach. Intended contacts may enter a declared
allowance only on the final configuration.

The search budget is a count of candidates, fixed by the caller. Exhausting it
is ``NO_PATH_FOUND_WITHIN_BUDGET``. A destination that itself collides outside
the intended allowance is ``INFEASIBLE``. A hook class is not given a pinch path.
"""

import math

STATUSES = (
    "INFEASIBLE",
    "NO_PATH_FOUND_WITHIN_BUDGET",
    "VALID_APPROACH",
    "UNSUPPORTED_CONTACT_CLASS",
)
CLEARANCE_M = 0.003
CONTACT_ALLOW_M = 0.001
# Same 4 mm acquisition band as the pad step. Intended links may enter it.
# Every other link keeps the clearance through the destination.
ACQUISITION_M = 0.004


def _v(p):
    if len(p) != 3:
        raise ValueError("a point must have three coordinates")
    return (float(p[0]), float(p[1]), float(p[2]))


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _dist_point_segment(p, a, b):
    ab = _sub(b, a)
    den = _dot(ab, ab)
    if den <= 1e-18:
        return _norm(_sub(p, a))
    t = min(1.0, max(0.0, _dot(_sub(p, a), ab) / den))
    return _norm(_sub(p, _add(a, _scale(ab, t))))


def _closest_point_aabb(p, lo, hi):
    return (
        min(max(p[0], lo[0]), hi[0]),
        min(max(p[1], lo[1]), hi[1]),
        min(max(p[2], lo[2]), hi[2]),
    )


def _dist_point_aabb(p, lo, hi):
    return _norm(_sub(p, _closest_point_aabb(p, lo, hi)))


def _dist_segment_aabb(a, b, lo, hi, spacing):
    """Minimum distance from a segment to an axis-aligned box.

    Samples are spaced by ``spacing`` metres, and both endpoints are included.
    A feature thinner than the spacing can be missed. Callers that need a thin
    edge pass a spacing below that thickness.
    """
    if spacing <= 0.0:
        raise ValueError("sample spacing must be positive")
    length = _norm(_sub(b, a))
    n = max(1, int(math.ceil(length / spacing)))
    best = min(_dist_point_aabb(a, lo, hi), _dist_point_aabb(b, lo, hi))
    for i in range(1, n):
        p = _add(a, _scale(_sub(b, a), i / n))
        best = min(best, _dist_point_aabb(p, lo, hi))
    return best


def _rot_t(R, p):
    # R is row-major 3x3, world from box. Return R^T p.
    return (
        R[0] * p[0] + R[3] * p[1] + R[6] * p[2],
        R[1] * p[0] + R[4] * p[1] + R[7] * p[2],
        R[2] * p[0] + R[5] * p[1] + R[8] * p[2],
    )


def link_clearance(center, radius, obstacles, spacing):
    """Gap outside ``radius``. Negative means the sphere penetrates."""
    if radius < 0.0:
        raise ValueError("radius must be non-negative")
    c = _v(center)
    gap = math.inf
    hit = None
    for obs in obstacles:
        kind = obs["kind"]
        if kind == "sphere":
            dist = _norm(_sub(c, _v(obs["center"]))) - float(obs["radius"]) - radius
        elif kind == "aabb":
            dist = _dist_point_aabb(c, _v(obs["lo"]), _v(obs["hi"])) - radius
        elif kind == "obb":
            local = _rot_t(obs["R"], _sub(c, _v(obs["center"])))
            half = _v(obs["half"])
            dist = _dist_point_aabb(local, _scale(half, -1.0), half) - radius
        else:
            raise ValueError(f"unsupported obstacle {kind}")
        if dist < gap:
            gap = dist
            hit = obs["name"]
    return gap, hit


def sweep_clearance(start, end, obstacles, spacing):
    """Clearance of the capsule swept by one sphere between two centers."""
    name, a, radius = start[0], _v(start[1]), float(start[2])
    b = _v(end[1])
    if end[0] != name or abs(float(end[2]) - radius) > 1e-12:
        raise ValueError("a swept link keeps its name and radius")
    gap = math.inf
    hit = None
    length = _norm(_sub(b, a))
    n = max(1, int(math.ceil(length / spacing))) if length > 0.0 else 1
    for i in range(n + 1):
        p = _add(a, _scale(_sub(b, a), i / n))
        g, h = link_clearance(p, radius, obstacles, spacing)
        if g < gap:
            gap, hit = g, h
    # Segment-to-sphere is exact and replaces the sample when it is tighter.
    for obs in obstacles:
        if obs["kind"] != "sphere":
            continue
        dist = _dist_point_segment(_v(obs["center"]), a, b) - float(obs["radius"]) - radius
        if dist < gap:
            gap, hit = dist, obs["name"]
    return gap, hit


def _by_name(config):
    return {s[0]: s for s in config}


def _limit(name, point, final_center, intended, clearance, allow, acquisition):
    if name in intended and _norm(_sub(point, final_center)) <= acquisition:
        return -allow
    return clearance


def _closest_on_segment(p, a, b):
    ab = _sub(b, a)
    den = _dot(ab, ab)
    if den <= 1e-18:
        return a
    t = min(1.0, max(0.0, _dot(_sub(p, a), ab) / den))
    return _add(a, _scale(ab, t))


def _samples(a, b, spacing):
    length = _norm(_sub(b, a))
    n = 1 if length <= 1e-12 else max(1, int(math.ceil(length / spacing)))
    return [_add(a, _scale(_sub(b, a), i / n)) for i in range(n + 1)]


def evaluate_configuration(config, obstacles, intended, spacing=0.0002, clearance=CLEARANCE_M,
                           allow=CONTACT_ALLOW_M):
    """Terminal rule only. Intended links may sink by ``allow``. Others may not."""
    worst = math.inf
    first = None
    where = None
    for name, center, radius in config:
        gap, hit = link_clearance(center, radius, obstacles, spacing)
        limit = -allow if name in intended else clearance
        if gap < worst:
            worst, first, where = gap, hit, name
        if gap < limit:
            return dict(clear=False, destination_blocked=True, min_clearance_m=gap,
                        first_hit=hit, link=name, segment=None, status_hint="destination")
    return dict(clear=True, destination_blocked=False, min_clearance_m=worst,
                first_hit=first, link=where, segment=None, status_hint="clear")


def evaluate_path(path, obstacles, intended, spacing=0.0002, clearance=CLEARANCE_M,
                  allow=CONTACT_ALLOW_M, acquisition=ACQUISITION_M):
    """Clearance along every link sweep, then the destination rule.

    An intended link may come inside ``clearance`` only within ``acquisition``
    metres of its own destination center, and even then not past ``allow``.
    Every other link keeps ``clearance`` on the whole path, including the
    destination. Sphere obstacles use the exact segment distance. Boxes are
    sampled at ``spacing``; a feature thinner than that spacing can be missed.
    """
    if len(path) < 2:
        raise ValueError("a path has at least two configurations")
    if spacing <= 0.0 or acquisition < 0.0:
        raise ValueError("spacing must be positive and acquisition non-negative")
    names = {s[0] for s in path[0]}
    if any({s[0] for s in cfg} != names for cfg in path):
        raise ValueError("every configuration carries the same links")
    final = _by_name(path[-1])
    worst = math.inf
    first = None
    where = None
    for i in range(len(path) - 1):
        a = _by_name(path[i])
        b = _by_name(path[i + 1])
        for name in sorted(names):
            start, end = a[name], b[name]
            radius = float(start[2])
            for point in _samples(_v(start[1]), _v(end[1]), spacing):
                gap, hit = link_clearance(point, radius, obstacles, spacing)
                limit = _limit(name, point, _v(final[name][1]), intended, clearance, allow, acquisition)
                if gap < worst:
                    worst, first, where = gap, hit, name
                if gap < limit:
                    return dict(clear=False, destination_blocked=False, min_clearance_m=gap,
                                first_hit=hit, link=name, segment=i, status_hint="blocked")
            for obs in obstacles:
                if obs["kind"] != "sphere":
                    continue
                closest = _closest_on_segment(_v(obs["center"]), _v(start[1]), _v(end[1]))
                gap = _norm(_sub(closest, _v(obs["center"]))) - float(obs["radius"]) - radius
                limit = _limit(name, closest, _v(final[name][1]), intended, clearance, allow, acquisition)
                if gap < worst:
                    worst, first, where = gap, obs["name"], name
                if gap < limit:
                    return dict(clear=False, destination_blocked=False, min_clearance_m=gap,
                                first_hit=obs["name"], link=name, segment=i, status_hint="blocked")
    dest = evaluate_configuration(path[-1], obstacles, intended, spacing, clearance, allow)
    if not dest["clear"]:
        return dest
    return dict(clear=True, destination_blocked=False, min_clearance_m=worst,
                first_hit=first, link=where, segment=None, status_hint="clear")


def search_approaches(destination, candidates, obstacles, intended, budget, contact_class="pinch",
                      spacing=0.0002):
    """Bounded search. ``candidates`` are paths that end on ``destination``.

    The destination is judged once, with the terminal rule. A blocked
    destination is ``INFEASIBLE`` and does not consume the approach budget.
    ``budget`` limits how many paths are evaluated. Exhausting the list is
    still ``NO_PATH_FOUND_WITHIN_BUDGET``: a finite grid is not a proof that
    every curve collides. A hook is not given a pinch path.
    """
    if contact_class == "hook":
        return dict(status="UNSUPPORTED_CONTACT_CLASS", evaluated=0, path=None,
                    report=None, reason="a hook is not a pinch approach")
    if contact_class != "pinch":
        raise ValueError(f"unsupported contact class {contact_class}")
    if budget < 0:
        raise ValueError("budget must be non-negative")
    dest = evaluate_configuration(destination, obstacles, intended, spacing=spacing)
    if dest["destination_blocked"] or not dest["clear"]:
        return dict(status="INFEASIBLE", evaluated=0, path=None, report=dest,
                    reason="the requested final configuration collides")
    evaluated = 0
    last = None
    for path in candidates:
        if evaluated >= budget:
            return dict(status="NO_PATH_FOUND_WITHIN_BUDGET", evaluated=evaluated, path=None,
                        report=last, reason="the budget ended before a clear path")
        if _by_name(path[-1]) != _by_name(destination):
            raise ValueError("every candidate ends on the requested destination")
        evaluated += 1
        last = evaluate_path(path, obstacles, intended, spacing=spacing)
        if last["clear"]:
            return dict(status="VALID_APPROACH", evaluated=evaluated, path=path, report=last,
                        reason="a candidate stayed outside the clearance")
    return dict(status="NO_PATH_FOUND_WITHIN_BUDGET", evaluated=evaluated, path=None, report=last,
                reason="every evaluated candidate collides before the destination")
