"""Generic skills, twenty-second set (step 5; legged whole-body, engineering only: no gait, no P-B2 overlap). New path.
  jump  impulse:base  flight  crouch, extend all four legs fast enough to leave the ground, land and stand again
All from the body: the crouch is crouch_frac of the settled base height; the extension is the largest ext_frac (searched down from
ext_max in ext_step steps) whose feet-fixed posture the legs can actually reach (posture_q IK error <= 5 mm); the landing target is
the settled stance itself under the same compliant Stance controller (library7 schedule)."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .library import perturb, make_init


def _mj():
    import mujoco
    return mujoco


def build_jump(body, p, dt, seed, pert):
    from movement_law.construct.stance import posture_q
    from .library7 import _settle, _schedule_ctl
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0, d0 = _settle(body, p); q_set = np.array(d0.qpos); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body); zb = float(q_set[2])
    q_c, e1 = posture_q(body, m0, q_set, dz=-p["crouch_frac"] * zb)
    if e1 > 5e-3: raise RuntimeError(f"the legs cannot crouch by {p['crouch_frac']:.2f} of the base height (IK err {e1:.4f})")
    q_e = None; ext = p["ext_max"]
    while ext >= p["ext_min"] - 1e-9:
        q, e2 = posture_q(body, m0, q_set, dz=ext * zb)
        if e2 <= 5e-3: q_e = q; break
        ext -= p["ext_step"]
    if q_e is None: raise RuntimeError(f"the legs cannot extend by {p['ext_min']:.2f} of the base height with the feet fixed")
    t1 = p["t_move"] + p["crouch_s"] + p["dwell_s"]
    S = [(p["t_move"], p["crouch_s"], q_c, None, None), (t1, p["push_s"], q_e, None, None), (t1 + p["push_s"] + p["tuck_after_s"], p["land_s"], q_set, None, None)]
    goal = G.AllOf(G.Jumped(flight_min=p["flight_min"], rise_min=p["rise_min"], hold_s=p["hold_s"], z_tol=p["z_tol_frac"] * zb), G.NoForbiddenContact())
    T = t1 + p["push_s"] + p["tuck_after_s"] + p["land_s"] + p["hold_s"] + p["settle_s"]
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, p["_noise"]), Lazy(_schedule_ctl(body, p, S, root)), goal, T,
                   info=dict(ext_frac=ext, crouch_frac=p["crouch_frac"], base_h=zb))


register(Skill("jump", "impulse:base", "flight", frozenset({"legged", "legs:4", "statically_stable_stance"}), build_jump,
               "crouch, then extend all four legs fast enough that every foot leaves the ground and the base rises, land and stand again",
               "hopping onto or over a small obstacle, clearing debris, dynamic recovery",
               defaults=dict(crouch_frac=0.3, ext_max=0.25, ext_min=0.1, ext_step=0.025, t_move=0.3, crouch_s=1.0, dwell_s=0.3, push_s=0.06,
                             tuck_after_s=0.05, land_s=0.6, hold_s=1.0, settle_s=1.0, flight_min=0.06, rise_min=0.04, z_tol_frac=0.15,
                             compliance=0.15, offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "init_noise"),
               ranges=dict(crouch_frac=(0.25, 0.33), push_s=(0.05, 0.07))))
