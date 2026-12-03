"""Convex polygons in the ground plane. Used by the capturable set."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def hull(pts):
    """Convex hull of an (N, 2) array. None if the points do not span an area."""
    p = np.asarray(pts, float)
    if p.ndim != 2 or p.shape[0] < 3 or p.shape[1] != 2:
        return None
    p = np.unique(np.round(p, 6), axis=0)
    if len(p) < 3:
        return None
    try:
        h = ConvexHull(p)
    except QhullError:
        return None
    eq = np.asarray(h.equations, float)
    # 2-D hull equations are (nx, ny, c) with nx x + ny y + c <= 0 inside.
    if eq.shape[1] != 3:
        return None
    return dict(pts=p[h.vertices].copy(), eq=eq.copy())


def inside(h, point, slack=1e-8):
    if h is None:
        return False
    p = np.asarray(point, float)
    return bool(np.all(h["eq"][:, :2] @ p + h["eq"][:, 2] <= slack))


def area(h):
    if h is None:
        return 0.0
    p = h["pts"]
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def closest(h, point):
    """Closest point of a convex hull to `point`. The point itself when it is inside."""
    p = np.asarray(point, float)
    if h is None:
        return p.copy()
    if inside(h, p):
        return p.copy()
    pts = h["pts"]
    best, bd = None, 1e9
    for i, a in enumerate(pts):
        b = pts[(i + 1) % len(pts)]
        ab = b - a
        denom = float(np.dot(ab, ab))
        t = 0.0 if denom < 1e-16 else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
        q = a + t * ab
        d = float(np.linalg.norm(q - p))
        if d < bd:
            bd, best = d, q
    return best


def _clip_half(pts, n, c):
    """Keep n·x + c <= 0."""
    if len(pts) == 0:
        return []
    out = []
    for i, a in enumerate(pts):
        b = pts[(i + 1) % len(pts)]
        fa = float(n @ a + c)
        fb = float(n @ b + c)
        if fa <= 1e-12:
            out.append(a)
        if fa * fb < 0:
            t = fa / (fa - fb)
            out.append(a + t * (b - a))
    return out


def intersect(h1, h2):
    if h1 is None or h2 is None:
        return None
    pts = [p.copy() for p in h1["pts"]]
    for eq in h2["eq"]:
        pts = _clip_half(pts, eq[:2], eq[2])
        if len(pts) < 3:
            return None
    return hull(np.asarray(pts, float))


def dilate(h, dx, dy):
    """Minkowski sum with the rectangle [-dx, dx] x [-dy, dy]."""
    if h is None:
        return None
    dx, dy = abs(float(dx)), abs(float(dy))
    if dx < 1e-8 and dy < 1e-8:
        return h
    pts = []
    for p in h["pts"]:
        for sx in (-dx, dx):
            for sy in (-dy, dy):
                pts.append(p + np.array([sx, sy]))
    return hull(np.asarray(pts, float))


def dilate_gens(h, vecs):
    """Minkowski sum with the zonotope of symmetric generators.

    Each generator is a shift the body can apply in either direction. The rectangle
    dilation is the special case of axis-aligned generators, and it credits corners
    a single joint group cannot reach.
    """
    if h is None:
        return None
    acc = [np.zeros(2)]
    for v in vecs:
        v = np.asarray(v, float)
        if np.linalg.norm(v) < 1e-8:
            continue
        acc = [a + s * v for a in acc for s in (-1.0, 1.0)]
    if len(acc) == 1:
        return h
    pts = [np.asarray(p, float) + a for p in h["pts"] for a in acc]
    return hull(np.asarray(pts, float))


def disk(center, radius, n=16):
    """Inscribed n-gon of a disk. Inside the disk, so a conservative friction set."""
    if radius <= 1e-6:
        return None
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = np.asarray(center, float)
    pts = c + float(radius) * np.stack([np.cos(a), np.sin(a)], 1)
    return hull(pts)


def rect(x0, x1, y0, y1):
    return hull(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float))


def inradius(h, center):
    if h is None:
        return 0.0
    eq = h["eq"]
    nrm = np.linalg.norm(eq[:, :2], axis=1)
    dist = -(eq[:, :2] @ np.asarray(center, float) + eq[:, 2]) / np.maximum(nrm, 1e-12)
    return float(np.min(dist))
