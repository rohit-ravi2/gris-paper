"""Generic skills, twenty-third set (step 5, widened forms; aerial). New path.
  land_moving_pad  absorb_momentum:moving_pad  thrust_contact  take off, rendezvous with a pad translating at constant velocity,
                                                              match its velocity, descend onto it and ride it at rest
The pad's motion is part of the task statement ("the deck moves at v along u from c0"), so the target is feed-forward from it, as
throw/catch use their known launch; no pad state is read by the controller. Thrust is cut on the first pad contact (as perch)."""
import numpy as np
from movement_law.scene import Scene
from movement_law.construct.traj import minjerk, minjerk_d
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .library import make_init, _key_id, _mj, _lowest_point, _floor_z
from .library2 import _aerial_base
from .library4 import _takeoff


def build_land_moving(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    from movement_law.goals.base import contacts_between
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert); mj = _mj()
    m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0); rest = start[2] - _lowest_point(m0, d0, body) + _floor_z(m0, body)
    top = p["pad_h"]; hp = p["pad_half"]; c0 = start[:2] + np.array(p["pad_xy"]) + p["_dxy"]
    ang = float(p["pad_dir_deg"]) * np.pi / 180; u = np.array([np.cos(ang), np.sin(ang)]); v = p["pad_v"]
    scene = lambda: Scene(body).add_slider("move_pad", (c0[0], c0[1], top / 2), (hp, hp, top / 2), axis=(u[0], u[1], 0.0), damping=0.0, travel=p["travel"], mass=50.0, lo=-0.01)
    va = v if p.get("assume_v") is None else float(p["assume_v"])      # the controller's belief (tests: a wrong belief must fail)
    padxy = lambda t: c0 + u * va * t; land_z = top + rest; zc = land_z + p["clear"]
    hov = np.array([start[0], start[1], zc]); to = _takeoff(start, hov); t_r = 2.5; T_r = p["move_s"]; t_d = t_r + T_r + p["track_s"]; vd = p["v_descend"]
    vp3 = np.array([u[0] * va, u[1] * va, 0.0])
    def target(t):
        if t < t_r: return to(t)
        above = np.r_[padxy(t), zc]
        if t < t_r + T_r:                                             # blend hover -> the moving point above the pad (min-jerk weight)
            s = minjerk((t - t_r) / T_r); ds = minjerk_d((t - t_r) / T_r, T_r)
            return hov + (above - hov) * s, vp3 * s + (above - hov) * ds
        if t < t_d: return above, vp3                                 # ride along above it
        z = max(land_z - 0.05, zc - vd * (t - t_d)); return np.r_[padxy(t), z], np.r_[vp3[:2], -vd if z > land_z - 0.05 else 0.0]
    def ctl(m, d):
        c_ = AerialController(body, m, d, target); st = dict(down=False); pg = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "move_pad"); rg = body.robot_geoms(m)
        def f(m_, d_):
            if not st["down"] and d_.time > t_d and contacts_between(m_, d_, rg, {pg})[1]: st["down"] = True
            if st["down"]: d_.ctrl[:] = 0.0
            else: c_(m_, d_)
        return f
    def drive(m, d):                                                  # the environment moves the pad (prescribed, constant velocity)
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "move_pad_slide"); a = int(m.jnt_qposadr[j]); dv = int(m.jnt_dofadr[j])
        d.qpos[a] = v * float(d.time); d.qvel[dv] = v
    T = t_d + (zc - land_z + 0.05) / vd + p["settle_s"]
    if v * T > p["travel"]: raise RuntimeError("pad travel too short for the episode")
    goal = G.MovingPadLanded(pad="move_pad", v_touch=p["v_touch"], vh_touch=p["vh_touch"], hold_s=p["hold_s"], air_h=0.5 * p["clear"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, T, events=(drive,),
                   info=dict(pad_start=c0.tolist(), pad_dir=u.tolist(), pad_v=v, land_z=land_z))


register(Skill("land_moving_pad", "absorb_momentum:moving_pad", "thrust_contact", frozenset({"aerial"}), build_land_moving,
               "take off, rendezvous with a pad moving at constant velocity, match its velocity, touch down on it gently and ride it at rest",
               "landing on a moving vehicle, ship deck or conveyor",
               defaults=dict(height=0.6, pad_h=0.1, pad_half=0.25, pad_xy=(0.6, -0.4), pad_dir_deg=90.0, pad_v=0.15, travel=3.0, clear=0.4, move_s=3.0,
                             track_s=1.0, v_descend=0.25, v_touch=0.4, vh_touch=0.15, hold_s=1.0, settle_s=2.0, offset_m=0.05, assume_v=None),
               perturbations=("nominal", "offset"), ranges=dict(pad_v=(0.1, 0.2), pad_dir_deg=(60.0, 120.0))))
