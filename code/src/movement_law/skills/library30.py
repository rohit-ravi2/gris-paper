"""Generic skills, thirtieth set (widened forms, toward 150 distinct behaviours). New path. MIT licence.

Each row is a NEW (effect, contact mode) pair; distinctness against the nearest existing rows:
  face_target     reorient:base:tracking           thrust        heading follows a MOVING bearing at a fixed position. turn_in_place /
                                                                 glide_turn reach a fixed angle; orbit moves the base, heading free.
  terrain_follow  relocate:base:terrain            thrust        clearance band above the ground BELOW, which changes along the route
                                                                 (step tables). climb/hover/fly_to hold altitude or reach a point.
  square_to_wall  reorient:object:contact_align    push          object yaw fixed by contact with a fence, not by a grasp (rotate_object
                                                                 grasps; push_object only relocates, yaw unconstrained).
  brake_at_mark   absorb_momentum:brake            rolling       must PASS a gate fast, then stop at a mark: a stopping-distance task.
                                                                 drive_to / park approach slowly and are passed by a GoTo controller.
  body_track      support:posture:tracking         stance        COM height follows a time-varying reference with feet planted.
                                                                 crouch / stand_tall are static setpoints; no stepping (not a gait).
  carry_loaded    transfer:object:loose_payload    tool          an UNGRASPED payload rides in a held tool during base motion and must
                                                                 never spill. deliver grasps the object; scoop loads, arm-only.
  glide_orbit     relocate:base_path:orbit_facing  planar_joint  translation and rotation coupled throughout (holonomic only).
                                                                 glide_path ignores heading; glide_turn does not translate.
Vacuity: both do-nothing nulls (ctrl0, hold) fail every row on its verified bodies (FRAMEWORK_BUILD_LOG, tests/test_mlaw_library30.py)."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .library import make_init
from .library2 import _aerial_base
from .library4 import _takeoff
from movement_law.construct.traj import minjerk


def build_face_target(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert)
    A, P, t0, Tt = p["amplitude"], p["period_s"], 3.0, p["track_s"]; w = 2 * np.pi / P; to = _takeoff(start, hover)
    def bearing(t):                                             # the point circles the vehicle at radius r, sweeping +-A about yaw0
        if t < t0: return yaw0
        rr = minjerk(min((t - t0) / 1.0, 1.0)); return yaw0 + A * rr * np.sin(w * (t - t0))
    def target(t): return to(t) if t < t0 else (hover, np.zeros(3))
    times = np.arange(t0 + 1.0, t0 + Tt + 1e-9, 0.02); bs = [float(bearing(t)) for t in times]
    goal = G.BaseBearing(times=times.tolist(), bearings=bs, t_start=t0 + 1.0, t_end=t0 + Tt, tol_rms=p["tol_rms"], tol_max=p["tol_max"],
                         center=hover.tolist(), max_drift=p["max_drift"], up_min=0.8)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(lambda m, d: AerialController(body, m, d, target, yaw=bearing)), goal,
                   t0 + Tt + 0.2, info=dict(hover=hover.tolist(), peak_bearing_rate=float(A * w)))


register(Skill("face_target", "reorient:base:tracking", "thrust", frozenset({"aerial"}), build_face_target,
               "take off and hold position while turning to keep the heading on a known point that sweeps around the vehicle (bearing within an RMS and a peak bound)",
               "pointing a camera or antenna at a moving subject while hovering",
               defaults=dict(height=1.0, amplitude=1.0, period_s=8.0, track_s=9.0, tol_rms=0.06, tol_max=0.15, max_drift=0.1, offset_m=0.1),
               perturbations=("nominal", "offset"), ranges=dict(amplitude=(0.8, 1.2), period_s=(7.0, 10.0))))


def build_terrain_follow(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert)
    c = p["clearance"]; hover = np.array([hover[0], hover[1], c])           # hover at the mid-band clearance over the bare floor
    u = np.array([np.cos(yaw0), np.sin(yaw0)]); L = p["step_len"]; tops = list(p["tops"]); x0 = p["lead_in"]
    blocks = []                                                            # step blocks along the heading (axis-aligned when yaw0 ~ 0)
    for i, h in enumerate(tops):
        cx = hover[:2] + u * (x0 + L * (i + 0.5)); blocks.append((cx, h))
    if abs(u[1]) > 1e-6: raise RuntimeError("terrain_follow lays its steps along the start heading; needs yaw0 = 0")
    steps = [(float(cx[0] - L / 2), float(cx[0] + L / 2), float(cx[1] - p["step_w"]), float(cx[1] + p["step_w"]), float(h)) for cx, h in blocks]
    end2 = hover[:2] + u * (x0 + L * len(tops) + p["lead_out"]); end = np.array([end2[0], end2[1], c])
    def scene():
        sc = Scene(body)
        for i, (cx, h) in enumerate(blocks): sc.add_table(f"step{i}", (cx[0], cx[1], 0.0), top=h, half=(L / 2, p["step_w"]))
        return sc
    t0, T = 3.0, p["cross_s"]; to = _takeoff(start, hover); D = float(np.linalg.norm(end2 - hover[:2])); w = p["ramp"]
    edges = [(x0 + L * i, (tops[i] - (tops[i - 1] if i else 0.0))) for i in range(len(tops))] + [(x0 + L * len(tops), -tops[-1])]
    def prof(s):                                                           # planned floor profile: each edge ramped (min-jerk) over +-w/2
        return sum(dh * minjerk(float(np.clip((s - e + w / 2) / w, 0.0, 1.0))) for e, dh in edges)
    def target(t):
        if t < t0: return to(t)
        k = minjerk(float(np.clip((t - t0) / T, 0, 1))); s = D * k
        pos = np.array([*(hover[:2] + u * s), c + prof(s)]); eps = 1e-3
        k2 = minjerk(float(np.clip((t + eps - t0) / T, 0, 1))); s2 = D * k2; pos2 = np.array([*(hover[:2] + u * s2), c + prof(s2)])
        return pos, (pos2 - pos) / eps
    goal = G.TerrainClearance(steps=steps, c_lo=p["c_lo"], c_hi=p["c_hi"], t_start=t0, end=end.tolist(), tol_end=p["tol_end"], v_end=0.1, up_min=0.8)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(lambda m, d: AerialController(body, m, d, target)), goal,
                   t0 + T + p["settle_s"], info=dict(steps=steps, end=end.tolist()))


register(Skill("terrain_follow", "relocate:base:terrain", "thrust", frozenset({"aerial"}), build_terrain_follow,
               "fly across a stepped floor keeping the clearance above the ground directly below inside a band narrower than the steps' height range, then hold at the far end",
               "low-level survey and crop spraying over uneven ground, inspection runs over roofs and steps",
               defaults=dict(height=0.6, clearance=0.65, c_lo=0.35, c_hi=0.95, tops=(0.3, 0.6, 0.3), step_len=0.5, step_w=0.4, lead_in=0.4, lead_out=0.4, ramp=0.3,
                             cross_s=8.0, settle_s=2.0, tol_end=0.1, offset_m=0.05),
               perturbations=("nominal", "offset"), ranges=dict(clearance=(0.6, 0.7), step_len=(0.45, 0.6))))


def build_square_to_wall(body, p, dt, seed, pert):
    from .library import _probe_manip, _ik_plan, PlanRunner, push_spot, path_surface, perturb
    from .manip import Manip
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); hx, hy = p["half_x"], p["half_y"]; hz = p["half_z"]; psi = p["yaw0"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    ext0 = abs(np.cos(psi)) * hx + abs(np.sin(psi)) * hy                  # the yawed box's extent along the push direction
    travel = p["gap"] + ext0 - hx                                          # centre travel until the face is flush
    zrel = max(hz, 0.004 + mp0.tip) + 0.002; back = ext0 + 0.04
    path = lambda xy, u, z0: [(*(xy - u * back), z0 + zrel), (*(xy - u * back), z0 + zrel + 0.1), (*(xy + u * (travel - hx + p["press"])), z0 + zrel),
                              (*(xy + u * (travel - hx + p["press"])), z0 + zrel + 0.1)]
    z0, spot = push_spot(mp0, d0, hz + 0.03, path=path, surface=(0.0, travel + hx + 0.03, max(hx, hy) + 0.03), radii=(0.45, 0.5, 0.4), angles=(0.0,))
    if spot is None: raise RuntimeError("no reachable push spot")
    b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); yu = float(np.arctan2(u[1], u[0])); obj = spot + p["_dxy"]
    face = float(spot @ u + ext0 + p["gap"]); wt = 0.02; wc = spot + u * (ext0 + p["gap"] + wt)
    def scene():
        sc = Scene(body)
        path_surface(sc, z0, spot - u * (ext0 + 0.01), spot + u * (travel + hx + 0.03), max(hx, hy) + 0.04)
        fh = p["fence_frac"] * 2 * hz                                      # a fence lower than the box: what rides above the box top passes over it
        sc.add_wall("wall", (wc[0], wc[1], z0 + fh / 2), (wt, p["wall_w"], fh / 2), quat=(np.cos(yu / 2), 0, 0, np.sin(yu / 2)))
        y = yu + psi
        return sc.add_box("box", (obj[0], obj[1], z0 + hz), (hx, hy, hz), mass=p["mass"] * p["_mass_scale"], friction=(0.5, 0.02, 0.001), quat=(np.cos(y / 2), 0, 0, np.sin(y / 2)))
    from .library11 import effector_lead
    from .library17 import _palm_room
    mp1, m1, d1 = _probe_manip(body, scene)
    palm = _palm_room(mp1, d1, z0 + 2 * hz + 0.05)                        # palm height above the point (Franka: -7 cm, hangs below it)
    zc = z0 + max(hz, 0.004 + mp1.tip, 2 * hz + p["palm_clear"] - palm) + 0.002   # the palm clears the box top: a palm on it presses it down
    lead = effector_lead(mp1, d1, (*(spot - u * back), zc), u, z_max=z0 + 2 * hz)   # (free-yaw pose; the plan below may turn the jaw)   # the effector's front face ahead of its point (below the box top)
    behind = spot - u * (back + max(lead, 0.0)); end = spot + u * (travel - hx - lead + p["press"])
    wps = [(1.2, (*behind, zc + 0.1), "close", "above"), (0.8, (*behind, zc), "close", "lower"), (0.6, (*behind, zc), "close", "dwell"),
           (p["push_s"], (*end, zc), "close", "push into the wall"), (0.6, (*end, zc), "close", "press"), (0.6, (*(end - u * 0.025), zc), "close", "back off"),
           (0.5, (*(end - u * 0.025), zc + 0.1), "close", "lift"), (0.6, (*(end - u * 0.06), zc + 0.1), "close", "withdraw")]   # back off level first: lifting while pinned drags the box
    n = np.array([-u[1], u[0], 0.0]); kw = dict(grip_dir=tuple(n))           # jaw closing axis across the push: both fingers' faces lead together
    wk = [w[:4] + (kw,) if w[1] is not None else w for w in wps]
    plan, worst = _ik_plan(mp1, d1, wk) if mp1.grip_axis is not None else (None, np.inf)
    if worst > 2e-3: plan, worst = _ik_plan(mp1, d1, wps)                    # unreachable with that jaw yaw: free yaw (as before)
    goal = G.ContactAligned(obj="box", u=u.tolist(), wall_face=face, half_xy=(hx, hy), yaw_tol=p["yaw_tol"], gap_tol=p["gap_tol"], min_start=0.25)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.8, objects=("box",), info=dict(spot=spot.tolist(), wall_face=face, ik_err=worst, surface_z=z0))


register(Skill("square_to_wall", "reorient:object:contact_align", "push", frozenset({"arm", "stable_base"}), build_square_to_wall,
               "push a box that sits yawed in front of a low fence into it until one face lies flush against it (the wall's reaction turns it), then let go",
               "squaring parts against a fence or fixture before machining, aligning boxes against a shelf back or pallet edge",
               defaults=dict(half_x=0.02, half_y=0.035, half_z=0.02, yaw0=0.4, gap=0.03, press=0.004, fence_frac=0.75, wall_w=0.12, push_s=2.5, mass=0.08, palm_clear=0.01,
                             yaw_tol=0.05, gap_tol=0.004, offset_m=0.003, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(yaw0=(0.3, 0.5), half_y=(0.03, 0.04), mass=(0.05, 0.12))))


def build_brake_at_mark(body, p, dt, seed, pert):
    from movement_law.construct.wheeled import DiffDrive
    from .library2 import _wheeled_base
    rng, p, m0, d0, root, start, yaw0 = _wheeled_base(body, p, seed, pert)
    u = np.array([np.cos(yaw0), np.sin(yaw0)]); nrm = np.array([-u[1], u[0]]); o = start[:2] + p["_dxy"] * 0.0
    vmax = DiffDrive(body, m0, d0).vmax; vc = p["frac"] * vmax; v_min = p["gate_frac"] * vc
    s_gate = p["run"]; s_mark = s_gate + p["brake_len"]; a_b = vc ** 2 / (2 * p["plan_frac"] * p["brake_len"])   # brake hard enough to stop short of the band
    def ctl(m, d):
        dd = DiffDrive(body, m, d); t0 = [None]
        def f(m_, d_):
            if t0[0] is None: t0[0] = float(d_.time)
            c = np.array(d_.subtree_com[root][:2]) - o; s = float(c @ u); e = float(c @ nrm); _, yaw = dd.pose(d_)
            ey = float((yaw0 - yaw + np.pi) % (2 * np.pi) - np.pi)
            v = min(vc, vc * (float(d_.time) - t0[0]) / p["accel_s"], np.sqrt(2 * a_b * max(s_mark - s, 0.0)))
            dd.command(m_, d_, float(v), float(3.0 * ey - 4.0 * e))
        return f
    goal = G.BrakedAtMark(origin=o.tolist(), u=u.tolist(), s_gate=s_gate, v_min=v_min, s_mark=s_mark, tol=p["tol"], lat_tol=p["lat_tol"], v_end=0.02, up_min=0.85)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, p["horizon_s"],
                   info=dict(v_cruise=vc, v_min=v_min, s_gate=s_gate, s_mark=s_mark, brake_decel=a_b))


register(Skill("brake_at_mark", "absorb_momentum:brake", "rolling", frozenset({"wheeled"}), build_brake_at_mark,
               "drive straight, cross a gate line at speed (>= gate_frac of the cruise speed the wheels allow) and brake to rest on a mark a short distance past it",
               "stopping a fast cart at a station or crossing, precision stops at speed",
               defaults=dict(frac=0.6, gate_frac=0.8, run=0.8, brake_len=0.15, plan_frac=0.85, accel_s=1.0, tol=0.03, lat_tol=0.05, horizon_s=6.0),
               perturbations=("nominal",), ranges=dict(run=(0.6, 1.0), brake_len=(0.12, 0.2))))


def build_body_track(body, p, dt, seed, pert):
    from movement_law.construct.stance import Stance, posture_q
    from .library import perturb, _key_id, _mj
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0); st0 = Stance(body, m0, d0, compliance=p["compliance"])
    for _ in range(int(0.5 / m0.opt.timestep)): st0(m0, d0); mj.mj_step(m0, d0)
    q_set = np.array(d0.qpos); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body); z0 = float(d0.subtree_com[root][2])
    q_low, worst = posture_q(body, m0, q_set, dz=-p["drop_frac"] * z0)
    if worst > 5e-3: raise RuntimeError(f"feet cannot hold their positions in the low posture (IK error {worst:.4f} m)")
    R0 = d0.xmat[mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.attitude_body)].reshape(3, 3)
    pitch0 = float(np.arcsin(np.clip(-R0[2, 0], -1, 1))); roll0 = float(np.arctan2(R0[2, 1], R0[2, 2]))
    t0, Tt, P = p["t_move"], p["cycles"] * p["period_s"], p["period_s"]; w = 2 * np.pi / P
    lam = lambda t: 0.5 * (1.0 - np.cos(w * max(t - t0, 0.0))) if t <= t0 + Tt else 0.0      # 0 = standing, 1 = low posture
    dg = mj.MjData(m0)
    def com_z(l):
        dg.qpos[:] = q_set + (q_low - q_set) * l; mj.mj_forward(m0, dg); return float(dg.subtree_com[root][2])
    times = np.arange(t0 + 0.5 * P, t0 + Tt + 1e-9, 0.01); zr = [com_z(lam(t)) for t in times]; swing = float(max(zr) - min(zr))
    def ctl(m, d):
        st = Stance(body, m, d, compliance=p["compliance"]); qa = st.qadr; qs, ql = q_set[qa], q_low[qa]
        def f(m_, d_): st.q_des = qs + (ql - qs) * lam(float(d_.time)); st(m_, d_)
        return f
    goal = G.PostureTracking(times=times.tolist(), z_ref=zr, t_start=t0 + 0.5 * P, t_end=t0 + Tt, tol_rms=p["rms_frac"] * swing, tol_max=p["max_frac"] * swing,
                             att_tol=p["att_tol"], pitch0=pitch0, roll0=roll0)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, t0 + Tt + 0.3,
                   info=dict(com_z0=z0, swing_m=swing, ik_err=worst))


register(Skill("body_track", "support:posture:tracking", "stance", frozenset({"legged", "statically_stable_stance"}), build_body_track,
               "with every foot in place, move the body up and down through several cycles so the COM height follows a known reference (errors bounded by fractions of the swing)",
               "periodic lowering and raising (scanning under and over a line of sight, rhythmic loading), compliant posture tracking",
               defaults=dict(drop_frac=0.12, t_move=0.5, period_s=2.0, cycles=3, rms_frac=0.15, max_frac=0.3, att_tol=0.08, compliance=0.15, noise_rad=0.01),
               perturbations=("nominal", "init_noise"), ranges=dict(drop_frac=(0.08, 0.14), period_s=(1.6, 2.4))))


def build_carry_loaded(body, p, dt, seed, pert):
    from .library6 import _split, _frame, _arm_reach, _ep, MMG
    from .library17 import _palm_room
    from .library14 import _pitched
    from .library import _ik_plan, _probe_manip, perturb
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); D, W, t, r = p["depth"], p["width"], 0.003, p["radius"]
    wh = max(p["wall_h"], 2 * r + 0.006)
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body)); base, arm = _split(mp0, body); b, u, n, L = _frame(mp0, d0); La = _arm_reach(mp0, d0, arm)
    zg = t + wh + 0.006 + mp0.tip; ph = zg + min(0.012, _palm_room(mp0, d0, zg) - p["palm_clear"])
    arm0 = np.array(d0.xanchor[mp0.joints[arm[0]]][:2]); spot = arm0 + p["src_frac"] * La * u + p["_dxy"]
    dst = spot + u * p["distance"] + n * p["lateral"]; post = lambda xy: xy - u * (D / 2 + 0.008)
    yaw = float(np.arctan2(u[1], u[0])); ball = spot + u * (-D / 2 + r + 0.006)
    def scene():
        sc = Scene(body).add_scoop("scoop", (spot[0], spot[1], 0.0), depth=D, width=W, wall_h=wh, t=t, post_h=ph, mass=p["tool_mass"], yaw=yaw)
        return sc.add_ball("ball", (ball[0], ball[1], t + r), r, mass=p["mass"] * p["_mass_scale"], friction=(0.8, 0.02, 0.0005))
    mp1, m1, d1 = _probe_manip(body, scene); P0, P1 = post(spot), post(dst); tilt = dict(approach=_pitched(u, p["tilt_deg"]))
    wps = [(1.2, (*P0, zg + 0.1), "open", "pre-grasp"), (0.8, (*P0, zg), "open", "descend"), (0.6, None, "close", "grasp handle"),
           (1.0, (*P0, zg + p["lift"]), "close", "lift + tilt", tilt), (p["carry_s"], (*P1, zg + p["lift"]), "close", "carry", tilt),
           (1.0, (*P1, zg + 0.002), "close", "set down"), (0.5, None, "open", "release"), (0.8, (*P1, zg + 0.1), "open", "retreat")]
    plan, worst = _ik_plan(mp1, d1, wps)
    if worst > 2e-3: raise RuntimeError(f"whole-body IK misses a waypoint by {worst:.3f} m")
    goal = G.CarriedLoaded(obj="ball", tool="scoop", target=(dst[0], dst[1]), tol=p["tol"], min_base=0.5 * p["distance"])
    return _ep(body, scene, plan, goal, rng, p, dt, objects=("ball", "scoop"), info=dict(src=spot.tolist(), dst=dst.tolist(), ik_err=worst), extra=0.6)


register(Skill("carry_loaded", "transfer:object:loose_payload", "tool", frozenset({"arm", "grasp", "mobile_base", "planar_base"}), build_carry_loaded,
               "grasp an open tool holding a loose ball by its handle, carry it `distance` m across the floor and set it down without the ball ever touching the robot or the world",
               "carrying trays, pans and bins of loose items, serving",
               defaults=dict(depth=0.07, width=0.07, wall_h=0.02, radius=0.015, mass=0.02, tool_mass=0.04, src_frac=0.5, distance=1.0, lateral=0.2, carry_s=4.0,
                             lift=0.06, tilt_deg=8.0, palm_clear=0.006, tol=0.03, offset_m=0.01, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(distance=(0.8, 1.4), lateral=(-0.3, 0.3))))


def build_glide_orbit(body, p, dt, seed, pert):
    from .library3 import _planar_setup, _planar_axes, _planar_ctl
    from movement_law.construct.traj import minjerk_d
    rng, p, m0, d0, root = _planar_setup(body, p, seed, pert); ax = _planar_axes(body, m0)
    if not {"x", "y", "yaw"} <= set(ax): raise RuntimeError("needs a holonomic base: x and y slides and a yaw hinge")
    Rm = d0.xmat[root].reshape(3, 3); psi0 = float(np.arctan2(Rm[1, 0], Rm[0, 0])); p0 = np.array(d0.xpos[root][:2]); R = p["radius"]
    c = p0 + R * np.array([np.cos(psi0), np.sin(psi0)]) + p["_dxy"] * 0; th0 = psi0 + np.pi; S, T = p["sweep"], p["move_s"]
    def plan(t, qp0):
        s = float(np.clip(t / T, 0, 1)); a = S * minjerk(s); ad = S * (minjerk_d(s, T) if t < T else 0.0); th = th0 + a
        pos = c + R * np.array([np.cos(th), np.sin(th)]) - p0; vel = R * ad * np.array([-np.sin(th), np.cos(th)])
        q = qp0.copy(); qd = np.zeros_like(qp0)
        for k, j in (("x", 0), ("y", 1)):
            i, sg = ax[k]; q[i] = qp0[i] + sg * pos[j]; qd[i] = sg * vel[j]
        q[ax["yaw"]] = qp0[ax["yaw"]] + a; qd[ax["yaw"]] = ad; return q, qd
    goal = G.OrbitFacing(centre=c.tolist(), radius=R, tol_r=p["tol_r"], tol_yaw=p["tol_yaw"], sweep_min=p["sweep_frac"] * S, v_end=0.05)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(_planar_ctl(body, plan)), goal, T + p["settle_s"],
                   info=dict(centre=c.tolist(), radius=R))


register(Skill("glide_orbit", "relocate:base_path:orbit_facing", "planar_joint", frozenset({"planar_base"}), build_glide_orbit,
               "circle a point at a radius with a holonomic base while always facing it (translation and rotation coupled throughout)",
               "inspecting an object from all sides, photographing, working around a fixture",
               defaults=dict(radius=0.5, sweep=2 * np.pi, move_s=10.0, settle_s=1.5, tol_r=0.04, tol_yaw=0.08, sweep_frac=0.95, offset_m=0.0),
               perturbations=("nominal",), ranges=dict(radius=(0.35, 0.7), move_s=(8.0, 12.0))))
