"""Generic skills, twentieth set (step 5, dynamic capture; arm form). Same batch layout (builder + register with generator
ranges + tests/test_mlaw_library20.py).
  catch_object  absorb_momentum:object  grasp  the environment tosses a cube up off a pad at a scheduled time; the arm waits with
                open jaws at the toss apex and closes on the cube in flight, then holds it (it never lands)
The toss is part of the task statement (launch time, pad, apex: "on three, I throw it to here"), so the controller is
feed-forward from it: it pre-positions the jaws at the apex and starts closing early by the jaws' own closing time (measured in a
rehearsal on the robot's model against a static pillar of the cube's width) plus `close_lead_s`. No object state is
read by the controller. The apex is the cube's slowest point, where a jaw closure of tens of ms still finds it between the jaws."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner, _mj, _grasp_z

GRAV = 9.81


class SnapRunner(PlanRunner):
    """PlanRunner whose jaw commands switch in ramp_s (a catch closes in one servo time constant, not a slow squeeze ramp)."""
    def __init__(self, mp, plan, ramp_s=0.0):
        super().__init__(mp, plan); self.ramp = ramp_s

    def __call__(self, m, d):
        q, qd, g, _ = self.plan.at(d.time - self.t0)
        self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd))
        if self.mp.fingers: self.mp.grip(d, g or "open", ramp_s=self.ramp)


def _slot_dir(mp, d, C):
    """At the top-down pose that puts the working point at C: the horizontal unit direction along the slot between the open jaws
    (perpendicular to the world jaw axis), and that jaw axis. Body-derived; falls back to the base-to-C direction."""
    mj = _mj(); q, ep, _ = mp.solve_robust(mp.chain_q(d), np.asarray(C, float))
    if ep > 2e-3: raise RuntimeError(f"catch point not reachable top-down (ik {ep:.4f})")
    b = mp.base_xy(d); u = (np.asarray(C[:2]) - b) / np.linalg.norm(np.asarray(C[:2]) - b); ga_l = mp.grip_axis
    if ga_l is None: return u, np.array([-u[1], u[0]])
    dd = mj.MjData(mp.m); dd.qpos[:] = d.qpos
    for j, v in zip(mp.joints, q): dd.qpos[mp.m.jnt_qposadr[j]] = v
    mj.mj_kinematics(mp.m, dd)
    R = dd.site_xmat[mp.point[1]].reshape(3, 3) if mp.point[0] == "site" else dd.xmat[mp.point[1]].reshape(3, 3)
    ga = (R @ ga_l)[:2]; ga = ga / np.linalg.norm(ga); return np.array([-ga[1], ga[0]]), ga


def _close_time(body, spot, zo, h, q, dt, settle_s=0.4, t_max=0.6):
    """Rehearsal on the robot's own model: a static pillar with the cube's cross-section, its top at the cube-apex top, under
    the catch pose; hold the pose with open jaws, snap them shut and time the first robot-pillar contact. That is how long the
    jaws take to reach the cube from open (servo and actuator limits included). No rollout state is used."""
    from movement_law.construct.traj import Plan
    mj = _mj(); sc = Scene(body); sc.add_table("probe_pillar", (spot[0], spot[1], 0.0), top=zo + h, half=(h, h)); m = sc.compile(dt)
    d = mj.MjData(m); mp = Manip(body, m, d)
    for j, v in zip(mp.joints, q): d.qpos[m.jnt_qposadr[j]] = v
    mj.mj_forward(m, d); pl = Plan(np.asarray(q, float), grip0="open"); pl.add(settle_s, q, "open", "settle"); pl.add(t_max, q, "close", "close")
    run = SnapRunner(mp, pl); robot = body.robot_geoms(m); P = {_mj().mj_name2id(m, _mj().mjtObj.mjOBJ_GEOM, "probe_pillar")}
    while d.time < settle_s + t_max:
        run(m, d); mj.mj_step(m, d)
        if d.time > settle_s and any((int(c.geom1) in robot and int(c.geom2) in P) or (int(c.geom2) in robot and int(c.geom1) in P) for c in d.contact[:d.ncon]):
            return float(d.time) - settle_s
    raise RuntimeError("jaws never reached the cube width in the closing rehearsal")


def _build_pitch(body, p, dt, seed, pert, rng):
    """catch_object, pitched instance (pitch_v > 0): a ball (radius ball_r, mass ball_m; default a baseball) is launched by the
    environment at t_launch from a launcher pitch_dist back along the jaw slot, on a symmetric ballistic arc that arrives at the
    jaw centre moving along the slot at ~pitch_v. Same feed-forward controller as the toss (wait open, close early by the jaws'
    rehearsed closing time + close_lead_s), same Caught goal: caught in free flight, never touching the world, held above its
    launch height. Doing nothing lets it fly through and land (the null)."""
    r = p["ball_r"]; mass = p["ball_m"] * p["_mass_scale"]; v = p["pitch_v"]; Dp = p["pitch_dist"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zc = p["z_catch"]; spot = mp0.find_spot(d0, zc)
    if spot is None: raise RuntimeError("no top-down reachable catch point")
    C = (float(spot[0]), float(spot[1]), zc); w, ga = _slot_dir(mp0, d0, C)
    zo = zc - (_grasp_z(mp0, r) - r); tf = Dp / v; vz0 = GRAV * tf / 2; P0 = np.asarray(spot) - Dp * w + p["_dxy"]
    def scene():
        sc = Scene(body); sc.add_table("launcher", (P0[0], P0[1], 0.0), top=zo - r, half=(p["pad_half"], p["pad_half"]))
        return sc.add_ball("ball", (P0[0], P0[1], zo), r, mass=mass, friction=(1.2, 0.02, 0.001))
    mp1, m1, d1 = _probe_manip(body, scene)
    qc, _, _ = mp1.solve_robust(mp1.chain_q(d1), np.asarray(C, float)); tj = _close_time(body, spot, zo, r, qc, dt)
    tl = p["t_launch"]; t_arr = tl + tf; t_close = t_arr - tj - p["close_lead_s"]
    if t_close < p["reach_s"] + 0.2: raise RuntimeError("launch too early for the reach")
    wps = [(p["reach_s"], C, "open", "wait at the catch point"), (t_close - p["reach_s"], None, "open", "hold open"),
           (0.4, None, "close", "close on the ball"), (0.6, (C[0], C[1], zc + p["lift_up"]), "close", "lift"), (p["hold_s"] + 0.6, None, "close", "hold")]
    plan, worst = _ik_plan(mp1, d1, wps)
    mj = _mj(); v0 = np.array([v * w[0], v * w[1], vz0]); fired = [False]
    def launch(m, d):
        if fired[0] or d.time < tl: return
        j = int(m.body_jntadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "ball")]); a = int(m.jnt_dofadr[j])
        d.qvel[a:a + 3] = v0; d.qvel[a + 3:a + 6] = 0.0; fired[0] = True
    goal = G.Caught(obj="ball", t_launch=tl, lift=p["pitch_lift"], hold_s=p["hold_s"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: SnapRunner(Manip(body, m, d), plan, p["close_ramp_s"])), goal,
                   plan.duration + 0.2, objects=("ball",), events=(launch,),
                   info=dict(mode="pitch", spot=spot.tolist(), catch_point=list(C), ball_z=zo, jaw_close_s=tj, t_launch=tl, t_arrive=t_arr, flight_s=tf,
                             launch_v=v0.tolist(), arrive_speed=float(np.hypot(v, vz0)), ik_err=worst))


def build_catch(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]; mass = p["mass"] * p["_mass_scale"]
    if p.get("pitch_v", 0.0) > 0: return _build_pitch(body, p, dt, seed, pert, rng)
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zc = p["z_catch"]; spot = mp0.find_spot(d0, zc)
    if spot is None: raise RuntimeError("no top-down reachable catch point")
    C = (float(spot[0]), float(spot[1]), zc); w, ga = _slot_dir(mp0, d0, C)                     # the cube drifts along the slot between the jaws
    zo = zc - (_grasp_z(mp0, h) - h)                       # cube-centre apex: where a top-down grasp at C holds a cube (between the pads, below the palm)
    rise = p["rise"]; zl = zo - rise - h; D = p["drift"]; pad = spot - D * w + p["_dxy"]          # pad top zl; the cube drifts +w by D
    t_up = float(np.sqrt(2 * rise / GRAV)); vz = GRAV * t_up; vh = D / t_up
    yaw = float(np.arctan2(ga[1], ga[0]))                                                       # cube faces square to the jaws
    def scene():
        sc = Scene(body); sc.add_table("pad", (pad[0], pad[1], 0.0), top=zl, half=(p["pad_half"], p["pad_half"]))
        return sc.add_box("cube", (pad[0], pad[1], zl + h), h, mass=mass, friction=(1.2, 0.02, 0.001), quat=(np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)))
    mp1, m1, d1 = _probe_manip(body, scene)
    qc, _, _ = mp1.solve_robust(mp1.chain_q(d1), np.asarray(C, float)); tj = _close_time(body, spot, zo, h, qc, dt)
    tl = p["t_launch"]; t_close = tl + t_up - tj - p["close_lead_s"]                    # jaws meet the cube at the apex, close_lead_s early
    wps = [(p["reach_s"], C, "open", "wait at the apex"), (t_close - p["reach_s"], None, "open", "hold open"),
           (0.4, None, "close", "close in flight"), (0.6, (C[0], C[1], zc + p["lift_up"]), "close", "lift"), (p["hold_s"] + 0.6, None, "close", "hold")]
    plan, worst = _ik_plan(mp1, d1, wps)
    mj = _mj(); v0 = np.array([vh * w[0], vh * w[1], vz]); fired = [False]
    def toss(m, d):
        if fired[0] or d.time < tl: return
        j = int(m.body_jntadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "cube")]); a = int(m.jnt_dofadr[j])
        d.qvel[a:a + 3] = v0; d.qvel[a + 3:a + 6] = 0.0; fired[0] = True
    goal = G.Caught(obj="cube", t_launch=tl, lift=0.5 * rise, hold_s=p["hold_s"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: SnapRunner(Manip(body, m, d), plan, p["close_ramp_s"])), goal,
                   plan.duration + 0.2, objects=("cube",), events=(toss,),
                   info=dict(spot=spot.tolist(), apex=list(C), cube_apex_z=zo, jaw_close_s=tj, t_launch=tl, t_apex=tl + t_up, launch_v=v0.tolist(), ik_err=worst))


register(Skill("catch_object", "absorb_momentum:object", "grasp", frozenset({"arm", "grasp", "stable_base"}), build_catch,
               "a cube is tossed up off a pad at a scheduled time; wait with open jaws at the apex, close on it in flight and hold it without it ever landing",
               "catching a tossed part or tool; receiving an item thrown by a person",
               defaults=dict(half=0.018, mass=0.04, z_catch=0.3, rise=0.15, drift=0.03, pad_half=0.03, t_launch=2.5, reach_s=1.8, close_lead_s=0.01, close_ramp_s=0.0,
                             lift_up=0.05, hold_s=1.0, offset_m=0.004, noise_rad=0.01, mass_frac=0.3,
                             pitch_v=0.0, pitch_dist=1.5, ball_r=0.037, ball_m=0.145, pitch_lift=0.02),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(rise=(0.12, 0.18), drift=(0.0, 0.04), mass=(0.03, 0.05))))
