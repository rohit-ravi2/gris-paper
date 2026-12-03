"""Generic skills, set 43 (2026-11-28): ring_over_peg (assemble: a ring-shaped part slid down over a fixed peg). MIT licence.

  ring_over_peg  assemble:ring_over_peg  grasp  pick a square nut (a ring with a handle tab) by its tab, carry it over a fixed
                 peg with the ring clear of the peg top, lower it until it rests on the table around the peg.

The effect behind robomimic's NutAssemblySquare demos (absorbed through the humanizing layer: the demo supplies only the nut's
start and the peg's position, as a task-frame displacement placed rigidly in the body's reachable workspace). Clearance 6 mm per
side (ring inner half 16 mm, peg half 10 mm). Goal: the ring's centre within the clearance of the peg axis AND resting at table
height (engaged around the peg, not perched on its top). Nothing is welded; the peg is static scene geometry."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .library import make_init, perturb, _probe_manip, _ik_plan, work_surface, _grasp_z, _find_frame, _reach_ok, PlanRunner
from .manip import Manip


def _mj():
    import mujoco
    return mujoco


class _NutPegScene(Scene):
    def __init__(self, body, N, peg, z0, spots):
        super().__init__(body); self._N = N; self._peg = peg; self._z0 = z0; self._spots = spots

    def spec(self):
        mj = _mj(); s = super().spec(); N = self._N; a, c, t, tab = N["a"], N["c"], N["t"], N["tab"]
        y = N["yaw"]; q = [np.cos(y / 2), 0, 0, np.sin(y / 2)]
        b = s.worldbody.add_body(name="nut", pos=list(N["pos"])); b.quat = q; b.add_freejoint(name="nut_free")
        w = (a - c) / 2; m_side = N["mass"] * 0.2
        parts = [((0, c + w, 0), (a, w, t)), ((0, -(c + w), 0), (a, w, t)), ((c + w, 0, 0), (w, c, t)), ((-(c + w), 0, 0), (w, c, t)),
                 ((a + tab / 2, 0, 0), (tab / 2, N["tab_half_w"], t))]
        for i, (p, h) in enumerate(parts):
            g = b.add_geom(name=f"nut_{i}", type=mj.mjtGeom.mjGEOM_BOX, size=list(h), pos=list(p), mass=m_side, friction=[1.0, 0.02, 0.001],
                           rgba=[0.75, 0.6, 0.25, 1])
            g.condim = 4
        for nm, (c_, hf) in self._spots:                                # stands: narrow under the nut (the gripped bar overhangs), wide under the peg
            sb = s.worldbody.add_body(name=nm, pos=[c_[0], c_[1], self._z0 / 2])
            sb.add_geom(name=nm, type=mj.mjtGeom.mjGEOM_BOX, size=[hf, hf, self._z0 / 2], rgba=[0.5, 0.5, 0.52, 1])
        pb = s.worldbody.add_body(name="peg", pos=list(self._peg["pos"]))
        pb.add_geom(name="peg", type=mj.mjtGeom.mjGEOM_BOX, size=list(self._peg["half"]), rgba=[0.4, 0.4, 0.45, 1], friction=[0.6, 0.02, 0.001])
        for key in s.keys:
            key.qpos = list(key.qpos) + list(N["pos"]) + q
        return s


def build_ring_over_peg(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    a, c, t, tab = p["ring_out"], p["ring_in"], p["thick"] / 2, p["tab_len"]; ph = p["peg_half"]; H = p["peg_h"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    # the part sits on stands at z0: high enough that the fingertips reach below the gripped bar (thin part, long fingers)
    z0 = max(work_surface(mp0, d0, _grasp_z(mp0, t)), mp0.tip + 0.01); b = mp0.base_xy(d0); qc0 = mp0.chain_q(d0); cl = p["clear"]
    zg = t; z_over = zg + (2 * H + t + p["over"])              # carry with the ring bottom above the peg top
    w_bar = (a - c) / 2
    def tab_dir(xy):                                                            # tab points toward the robot base
        u = b - np.asarray(xy, float); return u / max(np.linalg.norm(u), 1e-9)
    # grasp: the ring's near bar (lever to the COM ~1.3 cm) rather than the tab end (5.7 cm): the weak-jaw body limit (Franka
    # 0.016 N m pivot capacity on the model) let a tab grasp pivot out during the carry (peg_diag: dropped 4.3 cm short)
    g_at = p.get("grasp_at", "bar")
    def tab_off(xy): return tab_dir(xy) * ((c + w_bar) if g_at == "bar" else (a + tab / 2))
    if p.get("start") is not None and p.get("target") is not None:
        vec = np.asarray(p["target"], float)[:2] - np.asarray(p["start"], float)[:2]
    else:
        vec = np.array([0.0, p.get("distance", 0.15)])
    def ok(s_, t_, z0_):
        off = tab_off(s_)
        return all(_reach_ok(mp0, qc0, np.array([*(xy + off), z0_ + z])) for xy, zs in ((s_, (zg, zg + cl)), (t_, (zg, z_over))) for z in zs)
    # MOB-01 (as topple / strike): the derived surface first (bodies that reach there are unchanged), then higher stands: the G1's
    # work_surface (0.55 m) is out of its top-down reach; it reaches from ~0.72 m (g1_notes/exp/peg_reach.py)
    fr = _find_frame(mp0, d0, vec, ok, z0s=(z0,) + tuple(z for z in (0.72, 0.78, 0.84, 0.90) if z > z0 + 0.02))
    if fr is None: raise RuntimeError("no reachable placement of the nut / peg layout")
    _, s_xy, t_xy = fr
    s_xy = np.asarray(s_xy, float) + p["_dxy"]; t_xy = np.asarray(t_xy, float); off = tab_off(s_xy)
    yaw = float(np.arctan2(off[1], off[0]))
    N = dict(pos=(s_xy[0], s_xy[1], z0 + t + 0.0005), yaw=yaw, a=a, c=c, t=t, tab=tab, tab_half_w=p["tab_half_w"], mass=p["mass"] * p["_mass_scale"])
    peg = dict(pos=(t_xy[0], t_xy[1], z0 + H), half=(ph, ph, H))
    stands = (("stand_nut", (s_xy, p["stand_half"])), ("stand_peg", (t_xy, 0.06)))
    scene = lambda: _NutPegScene(body, N, peg, z0, stands)
    mp1, m1, d1 = _probe_manip(body, scene)
    ud = tab_dir(s_xy); vd = np.array([-ud[1], ud[0]])
    side_off = vd * (p["tab_half_w"] + p["finger_clear"]) if g_at == "bar" else 0.0   # along the bar, clear of the tab (the outer jaw lands beside it)
    gs = s_xy + off + side_off; gt = t_xy + off + side_off; kk = dict(grip_dir=(float(ud[0]), float(ud[1]), 0.0))   # jaws across the bar
    wps = [(1.2, (*gs, z0 + zg + cl), "open", "pre-grasp over the near bar", kk), (0.8, (*gs, z0 + zg), "open", "descend", kk),
           (0.6, None, "close", "close on the bar"), (0.8, (*gs, z0 + z_over), "close", "lift clear of the peg top", kk),
           (1.4, (*gt, z0 + z_over), "close", "carry: ring centred over the peg", kk),
           (1.2, (*gt, z0 + zg + p["place_dz"]), "close", "lower: the ring slides down the peg", kk),
           (0.5, None, "open", "release"), (0.6, (*gt, z0 + z_over), "open", "retreat", kk)]
    plan, worst = _ik_plan(mp1, d1, wps)
    if worst > 3e-3: raise RuntimeError(f"IK misses the plan by {worst:.3f} m")
    def ctl(m, d): return PlanRunner(Manip(body, m, d), plan)
    goal = G.ObjectAt(obj="nut", target=(t_xy[0], t_xy[1], z0 + t), tol=p["tol"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, plan.duration + p["settle_s"],
                   objects=("nut",), info=dict(start=s_xy.tolist(), peg=t_xy.tolist(), surface_z=z0, ik_err=worst, clearance=c - ph))


register(Skill("ring_over_peg", "assemble:ring_over_peg", "grasp", frozenset({"arm", "grasp", "stable_base"}), build_ring_over_peg,
               "pick a ring-shaped part (a square nut with a handle tab) by its tab and slide it down over a fixed peg",
               "assembly: nuts, washers, collars and rings onto posts or pegs",
               defaults=dict(ring_out=0.032, ring_in=0.016, thick=0.012, tab_len=0.05, tab_half_w=0.012, finger_clear=0.010, peg_half=0.010, peg_h=0.04,
                             mass=0.04, over=0.02, stand_half=0.02, clear=0.10, place_dz=0.004, tol=0.006, settle_s=1.0,
                             offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(mass=(0.03, 0.05))))
