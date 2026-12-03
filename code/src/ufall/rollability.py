"""Rollability of a whole-body posture (intrinsic, geometric). For a rolling axis a (unit, world), the collision
geometry of every contact link is sampled to surface points and projected onto the plane perpendicular to a; the 2-D
convex hull is the body's rolling profile. As the body turns through 360° about a, the point touching the ground is the
hull support point in direction −g. The support map records which link holds the contact over which arc. Sharp hull
vertices (large exterior angle) are pivots: the body tips over them and hits the next support with an impact instead of
rolling onto it.
Scores per posture and axis:
  arc_by_link   share of the 360° arc each link supports
  weak_arc      share supported by links with derived capacity (down) below 1 BW (hands, wrists, elbows, shoulders)
  max_corner    largest exterior angle at a hull vertex (deg); ~0 for a wheel, 90 for a box
  radius        mean distance from the COM to the profile (m): the size of the wheel
Usage: PYTHONPATH=src python -m ufall.rollability
"""
import json

import numpy as np
import mujoco

from movement_law.paths import RESULTS
from ufall.intrinsic import contact_links
from ufall.harness import head_geom


def surface_points(m, d, g, n=24):
    t = m.geom_type[g]
    R = d.geom_xmat[g].reshape(3, 3)
    c = d.geom_xpos[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        return c + m.mesh_vert[v0:v0 + nv] @ R.T
    u = np.random.default_rng(0).normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    s = m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return c + s[0] * u
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        ends = [c + R[:, 2] * s[1], c - R[:, 2] * s[1]]
        return np.vstack([e + s[0] * u for e in ends])
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * s[:3]
        return c + corners @ R.T
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1) * s[0]
        return np.vstack([c + (ring + [0, 0, z]) @ R.T for z in (-s[1], s[1])])
    return c[None] + m.geom_rbound[g] * u


def hull2(P):
    """Andrew monotone chain; returns vertex indices counter-clockwise."""
    idx = np.lexsort((P[:, 1], P[:, 0]))
    def cross(o, a, b):
        return (P[a, 0] - P[o, 0]) * (P[b, 1] - P[o, 1]) - (P[a, 1] - P[o, 1]) * (P[b, 0] - P[o, 0])
    lo, up = [], []
    for i in idx:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], i) <= 0:
            lo.pop()
        lo.append(i)
    for i in idx[::-1]:
        while len(up) >= 2 and cross(up[-2], up[-1], i) <= 0:
            up.pop()
        up.append(i)
    return lo[:-1] + up[:-1]


def profile(S, q, axis, cap_down):
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    pts, own = [], []
    links = contact_links(m)
    hg = head_geom(m)
    for bid in links:
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g] or
                                            any(m.pair_geom1[i] == g or m.pair_geom2[i] == g for i in range(m.npair))):
                P = surface_points(m, d, g)
                pts.append(P)
                own += [-1 if g == hg else bid] * len(P)
    P = np.vstack(pts)
    own = np.array(own)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = np.cross(a, [0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    com = d.subtree_com[0]
    Q = np.stack([(P - com) @ e1, (P - com) @ e2], 1)
    H = hull2(Q)
    V = Q[H]
    # exterior angle at each hull vertex
    ext = []
    for k in range(len(V)):
        p0, p1, p2 = V[k - 1], V[k], V[(k + 1) % len(V)]
        u, w = p1 - p0, p2 - p1
        ang = np.degrees(np.arccos(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-12), -1, 1)))
        ext.append(ang)
    # support map over 360 deg: lowest point in direction (cos θ, sin θ)
    arc = {}
    ths = np.radians(np.arange(0, 360, 1.0))
    for th in ths:
        dvec = np.array([np.cos(th), np.sin(th)])
        k = H[int(np.argmax(Q[H] @ dvec))]
        nm = "head" if own[k] == -1 else mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(own[k]))
        arc[nm] = arc.get(nm, 0) + 1
    tot = sum(arc.values())
    arc = {k: round(v / tot, 3) for k, v in sorted(arc.items(), key=lambda x: -x[1])}
    # weak = takes a hit worse than the trunk does: impact vulnerability m_eff/C above the torso's (cap_down holds
    # vulnerability when built by vuln_map, else capacity with the old < 1 BW rule)
    if isinstance(cap_down, dict) and cap_down.get("__vuln__"):
        ref = cap_down["torso_link"]
        weak = sum(v for k, v in arc.items() if k != "head" and cap_down.get(k, 99) > ref)
    else:
        weak = sum(v for k, v in arc.items() if k != "head" and cap_down.get(k, 0) < 1.0)
    return dict(arc_by_link=arc, head_arc=arc.get("head", 0.0), weak_arc=round(weak, 3), max_corner=round(float(max(ext)), 1),
                n_vertices=len(H), radius=round(float(np.mean(np.linalg.norm(V, axis=1))), 3))


def vuln_map(I):
    """Impact vulnerability per link, m_eff/C straight down (lower takes a hit better); torso is the reference."""
    v = {l["body"]: l["m_eff_kg"]["down(-z)"] / max(l["capacity_bw"]["down(-z)"] or 1e-6, 1e-6) for l in I}
    v["__vuln__"] = True
    return v


def main(postures=None):
    from wbc.model import build
    S, f, R = build("G1", 1e-3)
    I = json.loads((RESULTS / "unified" / "fall" / "intrinsic.json").read_text())[0]["links"]
    cap_down = {l["body"]: l["capacity_bw"]["down(-z)"] or 99 for l in I}
    m = S["m"]
    postures = postures or {"stand": S["q_settled"].copy()}
    out = {}
    for name, q in postures.items():
        out[name] = {ax: profile(S, q, v, cap_down) for ax, v in
                     (("pitch(roll fwd/back, axis y)", [0, 1, 0]), ("roll(side, axis x)", [1, 0, 0]))}
        for ax, r in out[name].items():
            print(name, ax, json.dumps(r))
    return out


if __name__ == "__main__":
    main()
