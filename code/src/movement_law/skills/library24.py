"""Generic skills, twenty-fourth set (step 5, widened forms; aerial). New path.
  fly_through_window  relocate:base:aperture  thrust  fly through a window in a wall, sized from the body plus a clearance,
                                                      without touching the frame, and hold position beyond it
The opening is the body's own extent (robot collision-geom bounding boxes about the COM, lateral and vertical) plus `clear` on
every side; the wall is wide and tall enough that the only short route is through the opening. The path aligns on the window's
axis before the wall and crosses slowly along the normal."""
import numpy as np
from movement_law.scene import Scene
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .library import _key_id, _mj, make_init
from .library2 import _aerial_base
from .library4 import _takeoff, _seg


def _extent(m, d, body, c, lat):
    """Half-extent of the robot's collidable geoms along `lat` (horizontal) about c, and their reach above / below c."""
    S8 = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float); L = U = D = 0.0
    for g in body.robot_geoms(m):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        R = d.geom_xmat[g].reshape(3, 3); P = d.geom_xpos[g] + (m.geom_aabb[g][:3] + S8 * m.geom_aabb[g][3:]) @ R.T - c
        L = max(L, float(np.max(np.abs(P[:, :2] @ lat)))); U = max(U, float(np.max(P[:, 2]))); D = max(D, float(np.max(-P[:, 2])))
    return L, U, D


def build_window(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert); mj = _mj()
    m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0)
    n = np.array([1.0, 0.0, 0.0]); lat = np.array([0.0, 1.0]); L, U, Dn = _extent(m0, d0, body, start, lat)
    cl = p["clear"]; hw = L + cl; zc = start[2] + p["height"]; z_lo = zc - Dn - cl; z_hi = zc + U + cl
    cy = start[1] + float(p["_dxy"][1]); xw = start[0] + p["dist"]; t = p["wall_t"] / 2; W, H = p["wall_half_w"], p["wall_h"]
    def scene():
        sc = Scene(body)
        sc.add_wall("win_left", (xw, cy + (hw + W) / 2, H / 2), (t, (W - hw) / 2, H / 2))
        sc.add_wall("win_right", (xw, cy - (hw + W) / 2, H / 2), (t, (W - hw) / 2, H / 2))
        sc.add_wall("win_bottom", (xw, cy, z_lo / 2), (t, hw, z_lo / 2))
        return sc.add_wall("win_top", (xw, cy, (z_hi + H) / 2), (t, hw, (H - z_hi) / 2))
    zr = zc if p.get("route", "through") == "through" else H + 0.3     # tests: route="over" flies above the wall (must fail)
    hov = np.array([start[0], start[1], zr]); a = np.array([xw - p["approach"], cy, zr]); b = np.array([xw + p["approach"], cy, zr])
    to = _takeoff(start, hov); t1 = 2.5; s1 = _seg(hov, a, t1, p["move_s"]); t2 = t1 + p["move_s"] + p["align_s"]; Tp = 2 * p["approach"] / p["v_pass"]
    s2 = _seg(a, b, t2, Tp)
    def target(tt):
        if tt < t1: return to(tt)
        if tt < t2: return s1(tt)
        return s2(tt)
    T = t2 + Tp + p["hold_s"] + p["settle_s"]
    goal = G.ThroughAperture(prefix="win_", o=(xw, cy, zc), n=tuple(n), lat=(0.0, 1.0, 0.0), hw=hw, z_lo=z_lo, z_hi=z_hi, target=tuple(b), tol=p["tol"], hold_s=p["hold_s"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(lambda m, d: AerialController(body, m, d, target)), goal, T,
                   info=dict(window_half_w=hw, window_z=(z_lo, z_hi), body_half_lat=L, body_up=U, body_down=Dn))


register(Skill("fly_through_window", "relocate:base:aperture", "thrust", frozenset({"aerial"}), build_window,
               "fly through a window in a wall, only `clear` wider than the body on each side, without touching the frame, and hold position beyond it",
               "flying through doorways, windows and gaps in structures",
               defaults=dict(height=0.6, clear=0.06, dist=1.2, wall_t=0.04, wall_half_w=1.5, wall_h=2.5, approach=0.6, move_s=3.0, align_s=1.0,
                             v_pass=0.2, tol=0.1, hold_s=1.0, settle_s=3.0, offset_m=0.02, route="through"),
               perturbations=("nominal", "offset"), ranges=dict(clear=(0.05, 0.08), dist=(1.0, 1.4))))
