"""Generic skills, fifteenth set (step 5): flip batch.
  flip_object  reorient:object:flip  push  turn a thick plate upside down by pushing its near face around a fixed stop
The stop pins the plate's far bottom edge; the fingertip follows the arc of the near face about that edge past vertical, so the
plate falls over onto its top. All geometry from the model (IK reachability of the arc, measured effector lead)."""
import numpy as np
from movement_law.scene import Scene
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner
from .library11 import task_spot, effector_lead, _table
from .library12 import _yawq


def _arc(spot, u, z0, hx, hz, lead, tip, th_end, n=9, bite=0.004):
    """fingertip path: a point on the near face (mid height) rotated about the far bottom edge, pushed back along the face normal
    by the effector lead minus a small bite, at fingertip height (point z = contact z + tip - 0.005)."""
    piv = spot + u * hx; out = []
    for th in np.linspace(0.0, th_end, n):
        c, s_ = np.cos(th), np.sin(th)
        x, z = -2 * hx * c + hz * s_, 2 * hx * s_ + hz * c                      # R(th) (-2hx, hz) in (along u, up)
        nx, nz = -c, s_                                                          # near-face outward normal
        back = lead - bite
        xy = piv + u * (x + nx * back); zz = z0 + z + nz * back + tip - 0.005
        out.append((xy, zz))
    return out



def build_flip(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); hx, hy, hz, sh = p["half_x"], p["half_y"], p["half_z"], p["stop_h"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    th_end = np.radians(p["turn_deg"])
    def path(xy, u, z0):
        pts = _arc(xy, u, z0, hx, hz, 0.01, mp0.tip, th_end, 5)
        a = pts[0]; return [(*(a[0] - u * 0.04), a[1] + 0.1), (*(a[0] - u * 0.04), a[1])] + [(*q, z) for q, z in pts] + [(*pts[-1][0], pts[-1][1] + 0.08)]
    surface = lambda xy, u: (xy - u * (hx + 0.05), xy + u * (3 * hx + 0.03), hy + 0.03)
    r = task_spot(mp0, d0, path, surface, z_min=p["z_min"], radii=(0.45, 0.5, 0.4, 0.55))
    if r is None: raise RuntimeError("no reachable flip spot")
    z0, spot, u = r; obj = spot + p["_dxy"]; sc_ = spot + u * (hx + 0.004 + p["stop_gap"])
    def scene():
        sc = _table(Scene(body), "table", z0, spot - u * (hx + 0.05), spot + u * (3 * hx + 0.03), hy + 0.03)
        sc.add_wall("stop", (sc_[0], sc_[1], z0 + sh / 2), (0.004, hy + 0.02, sh / 2), quat=_yawq(u))
        sc.add_box("plate", (obj[0], obj[1], z0 + hz), (hx, hy, hz), mass=p["mass"] * p["_mass_scale"], friction=(0.8, 0.02, 0.001))
        return sc
    mp1, m1, d1 = _probe_manip(body, scene)
    lead = effector_lead(mp1, d1, (*(spot - u * (hx + 0.04)), z0 + hz + mp1.tip), u, z_max=z0 + 2 * hz)
    pts = _arc(spot, u, z0, hx, hz, lead, mp1.tip, th_end, p["n_arc"])
    a0 = pts[0]
    wps = [(1.2, (*(a0[0] - u * 0.04), a0[1] + 0.1), "close", "above"), (0.8, (*(a0[0] - u * 0.04), a0[1]), "close", "lower"),
           (0.5, (*a0[0], a0[1]), "close", "contact")]
    wps += [(p["turn_s"] / (len(pts) - 1), (*q, z), "close", f"turn {i}") for i, (q, z) in enumerate(pts[1:], 1)]
    wps += [(0.6, (*(pts[-1][0] - u * 0.03), pts[-1][1] + 0.08), "close", "withdraw")]
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.Flipped(obj="plate", angle_deg=p["angle_deg"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 1.2, objects=("plate",), info=dict(spot=spot.tolist(), ik_err=worst, surface_z=z0, lead=lead))


register(Skill("flip_object", "reorient:object:flip", "push", frozenset({"arm", "stable_base"}), build_flip,
               "turn a thick plate upside down by pushing its near face around a fixed stop that pins its far edge",
               "turning over books, boards, food and parts that cannot be regrasped",
               defaults=dict(half_x=0.03, half_y=0.03, half_z=0.012, stop_h=0.008, stop_gap=0.0, mass=0.05, turn_deg=135.0, n_arc=10,
                             turn_s=2.5, angle_deg=150.0, z_min=0.0, offset_m=0.003, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(half_x=(0.025, 0.035), mass=(0.03, 0.08))))
