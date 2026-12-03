"""Generic skills, fourth set: aerial (track_point, hover_gust, carry_payload, perch, push_wall), wheeled (park, follow_line,
dock, climb_ramp) and planar base (glide_park, glide_dock, glide_push). Declared constants live in each skill's defaults (part
of its version); amplitudes that depend on the body are derived from the model (mass, extents, controller gains)."""
import numpy as np
from movement_law.scene import Scene
from movement_law.construct.traj import minjerk, minjerk_d
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .library import perturb, make_init, _key_id, _mj, _lowest_point, _floor_z, _robot_bodies
from .library2 import _aerial_base, _wheeled_base
from .library3 import _planar_setup, _planar_ctl, _planar_axes


def _takeoff(start, hover):
    def f(t):
        u = min(t / 2.0, 1.0); return start + (hover - start) * minjerk(u), (hover - start) * (minjerk_d(u, 2.0) if t < 2.0 else 0.0)
    return f


def _seg(a, b, t0, T):
    """min-jerk segment a -> b over [t0, t0 + T]; returns f(t) -> (p, v) or None outside."""
    def f(t):
        u = float(np.clip((t - t0) / T, 0, 1)); return a + (b - a) * minjerk(u), (b - a) * (minjerk_d(u, T) if 0 < u < 1 else 0.0)
    return f


def _robot_mass(m, body): return float(sum(m.body_mass[b] for b in _robot_bodies(m, body)))


def _front_extent(body, m, d, start_xy, fwd, z_band=None):
    """front extent of the robot's collidable geoms along a floor direction (bounding boxes), from the model. z_band=(lo, hi):
    only geoms whose bounding box overlaps that height band (what can meet a low dock or box; an arm held above it passes over),
    and a mesh geom by its vertices inside the band (a round base's box overstates its front)."""
    ext = 0.0; signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    for g in body.robot_geoms(m):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        cc = np.asarray(m.geom_aabb[g][:3]); hh = np.asarray(m.geom_aabb[g][3:]); R = d.geom_xmat[g].reshape(3, 3)
        P = d.geom_xpos[g] + (cc + signs * hh) @ R.T
        if z_band is not None:
            if P[:, 2].max() < z_band[0] or P[:, 2].min() > z_band[1]: continue
            if int(m.geom_type[g]) == 7 and int(m.geom_dataid[g]) >= 0:        # mesh: its own vertices inside the band, not the box
                k = int(m.geom_dataid[g]); a0 = int(m.mesh_vertadr[k]); V = d.geom_xpos[g] + m.mesh_vert[a0:a0 + int(m.mesh_vertnum[k])] @ R.T
                P = V[(V[:, 2] >= z_band[0]) & (V[:, 2] <= z_band[1])]
                if not len(P): continue
        ext = max(ext, float(np.max((P[:, :2] - start_xy) @ fwd)))
    return ext


def _quat_yaw_pitch(yaw, pitch):
    cy, sy, cp, sp = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    qy = np.array([cy, 0, 0, sy]); qp = np.array([cp, 0, sp, 0])
    w1, x1, y1, z1 = qy; w2, x2, y2, z2 = qp
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


# ------------------------------------------------------------------ aerial
def build_track_point(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert)
    A, P, t0, Tt = p["amplitude"], p["period_s"], 3.0, p["track_s"]; w = 2 * np.pi / P; to = _takeoff(start, hover)
    def target(t):
        if t < t0: return to(t)
        r = minjerk(min((t - t0) / 1.0, 1.0)); rd = minjerk_d(min((t - t0) / 1.0, 1.0), 1.0) if t - t0 < 1.0 else 0.0
        s = np.array([np.sin(w * (t - t0)), 0.5 * np.sin(2 * w * (t - t0)), 0.0]); sd = np.array([w * np.cos(w * (t - t0)), w * np.cos(2 * w * (t - t0)), 0.0])
        return hover + A * r * s, A * (rd * s + r * sd)
    times = np.arange(t0 + 1.0, t0 + Tt + 1e-9, 0.02); pts = [target(t)[0].tolist() for t in times]
    goal = G.BaseTracking(times=times.tolist(), points=pts, t_start=t0 + 1.0, t_end=t0 + Tt, tol_rms=p["tol_rms"], tol_max=p["tol_max"], up_min=0.8)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(lambda m, d: AerialController(body, m, d, target)), goal, t0 + Tt + 0.2,
                   info=dict(hover=hover.tolist(), peak_target_speed=float(A * w * np.sqrt(2))))


register(Skill("track_point", "relocate:base:tracking", "thrust", frozenset({"aerial"}), build_track_point,
               "take off, then follow a known moving point (figure-eight) within an RMS and a peak error bound", "following a moving target, filming, escorting",
               defaults=dict(height=1.0, amplitude=0.5, period_s=8.0, track_s=9.0, tol_rms=0.06, tol_max=0.15, offset_m=0.1),
               perturbations=("nominal", "offset"), ranges=dict(amplitude=(0.3, 0.6), period_s=(7.0, 10.0))))


def build_hover_gust(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    from movement_law.sim import apply_push
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert); mj = _mj()
    m0 = Scene(body).compile(); mass = _robot_mass(m0, body); ang = float(rng.uniform(0, 2 * np.pi)) if p["random_dir"] else 0.0
    F = p["gust_frac"] * mass * 9.81 * np.array([np.cos(ang), np.sin(ang), 0.0]); tg = p["t_gust"]; rid = [None]
    def ev(m, d):
        if rid[0] is None: rid[0] = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body)
        apply_push(m, d, rid[0], F, tg, p["gust_s"])
    T = tg + p["gust_s"] + p["recover_s"] + p["hold_s"]
    times = [tg - 0.5, T]; pts = [hover.tolist(), hover.tolist()]
    goal = G.AllOf(G.Hover(target=hover, tol=p["tol"], hold_s=p["hold_s"], t_start=tg),
                   G.BaseTracking(times=times, points=pts, t_start=tg - 0.5, t_end=T, tol_rms=p["tol_rms"], tol_max=p["tol_max"], up_min=0.8))
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(lambda m, d: AerialController(body, m, d, _takeoff(start, hover))), goal, T,
                   events=(ev,), info=dict(hover=hover.tolist(), gust_N=F.tolist()))


register(Skill("hover_gust", "support:hover:gust", "thrust", frozenset({"aerial"}), build_hover_gust,
               "hold a hover through a lateral gust (gust_frac x weight for gust_s): bounded excursion, then back inside tol", "station keeping in wind",
               defaults=dict(height=1.0, gust_frac=0.3, gust_s=0.3, t_gust=3.5, recover_s=2.0, hold_s=1.5, tol=0.05, tol_rms=0.12, tol_max=0.3, random_dir=True, offset_m=0.1),
               perturbations=("nominal", "offset"), ranges=dict(gust_frac=(0.2, 0.35))))


def build_carry_payload(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert)
    m0 = Scene(body).compile(); mass = _robot_mass(m0, body); pm = p["payload_frac"] * mass
    mj = _mj(); d0 = mj.MjData(m0); mj.mj_forward(m0, d0); low = _lowest_point(m0, d0, body); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    hz = 0.02; off = (0.0, 0.0, low - float(d0.xpos[root][2]) + hz + 0.002)          # just above the lowest point: inside the gear, no floor contact
    scene = lambda: Scene(body).add_payload("payload", body.root_body, off, (0.03, 0.03, hz), pm)
    dest = hover + np.array(p["offset"]); Tm = p["move_s"]; to = _takeoff(start, hover); mv = _seg(hover, dest, 2.5, Tm)
    target = lambda t: to(t) if t < 2.5 else mv(t)
    goal = G.BaseAt(target=dest, tol=p["tol"], v_end=0.1, up_min=0.8)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(lambda m, d: AerialController(body, m, d, target)), goal, 2.5 + Tm + p["settle_s"],
                   info=dict(payload_kg=pm, dest=dest.tolist()))


register(Skill("carry_payload", "transfer:load:aerial", "thrust", frozenset({"aerial"}), build_carry_payload,
               "take off and fly to a point carrying a rigidly attached payload of payload_frac x body mass (the controller re-derives thrust from the loaded plant)",
               "parcel delivery, sensor pods", defaults=dict(height=1.0, payload_frac=0.3, offset=(1.0, 0.5, 0.0), move_s=3.0, settle_s=2.0, tol=0.08, offset_m=0.1),
               perturbations=("nominal", "offset"), ranges=dict(payload_frac=(0.15, 0.35))))


def build_perch(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert); mj = _mj()
    m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0); rest = start[2] - _lowest_point(m0, d0, body) + _floor_z(m0, body)      # COM height above the surface it rests on
    top = p["platform_h"]; c = start[:2] + np.array(p["platform_xy"]) + p["_dxy"]; hp = p["platform_half"]
    scene = lambda: Scene(body).add_wall("platform", (c[0], c[1], top / 2), (hp, hp, top / 2))
    above = np.array([c[0], c[1], top + rest + p["clear"]]); land_z = top + rest
    hov = np.array([start[0], start[1], above[2]]); to = _takeoff(start, hov); mv = _seg(hov, above, 2.5, p["move_s"])
    t_d = 2.5 + p["move_s"] + 0.5; v = p["v_descend"]
    def target(t):
        if t < 2.5: return to(t)
        if t < t_d: return mv(t)
        z = max(land_z - 0.05, above[2] - v * (t - t_d)); return np.array([above[0], above[1], z]), np.array([0, 0, -v if z > land_z - 0.05 else 0.0])
    def ctl(m, d):
        c_ = AerialController(body, m, d, target); st = dict(down=False); plat = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "platform")
        rg = body.robot_geoms(m)
        def f(m_, d_):
            if not st["down"] and d_.time > t_d:
                from movement_law.goals.base import contacts_between
                if contacts_between(m_, d_, rg, {plat})[1]: st["down"] = True
            if st["down"]: d_.ctrl[:] = 0.0
            else: c_(m_, d_)
        return f
    T = t_d + (above[2] - land_z + 0.05) / v + p["settle_s"]
    goal = G.Perched(platform="platform", v_touch=p["v_touch"], air_h=0.5 * top)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, T, info=dict(platform=c.tolist(), top=top))


register(Skill("perch", "absorb_momentum:perch", "thrust_contact", frozenset({"aerial"}), build_perch,
               "take off, fly over a raised platform and touch down on it below v_touch, ending at rest on the platform", "landing on ledges, roofs, charging pads",
               defaults=dict(height=0.6, platform_h=0.4, platform_xy=(0.8, 0.0), platform_half=0.25, clear=0.3, move_s=3.0, v_descend=0.25, v_touch=0.4, settle_s=1.5, offset_m=0.05),
               perturbations=("nominal", "offset"), ranges=dict(platform_h=(0.25, 0.5))))


def build_push_wall(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert); mj = _mj()
    m0 = Scene(body).compile(); d0 = mj.MjData(m0); mj.mj_forward(m0, d0); mass = _robot_mass(m0, body)
    u = np.array([1.0, 0.0]); ext = _front_extent(body, m0, d0, start[:2], u)           # radius of the airframe toward the wall
    wx = hover[0] + p["standoff"] + ext; hw = 0.05
    scene = lambda: Scene(body).add_wall("wall", (wx + hw, hover[1], 1.0), (hw, 1.0, 1.0))
    F = p["force_frac"] * mass * 9.81; touch = np.array([wx - ext, hover[1], hover[2]]); to = _takeoff(start, hover)
    st = {}
    def ctl(m, d):
        c = AerialController(body, m, d, lambda t: (hover, np.zeros(3)))
        delta = F / (c.mass * c.kp[0]); press = touch + np.array([delta, 0, 0]); st["delta"] = delta
        app = _seg(hover, touch - np.array([0.02, 0, 0]), 2.5, p["approach_s"]); t1 = 2.5 + p["approach_s"]; prs = _seg(touch - np.array([0.02, 0, 0]), press, t1, 1.0)
        c.target = lambda t: to(t) if t < 2.5 else (app(t) if t < t1 else prs(t))
        return c
    T = 2.5 + p["approach_s"] + 1.0 + p["hold_s"] + p["settle_s"]
    goal = G.AllOf(G.SustainedForce(target="wall", f_min=p["f_lo"] * F, f_max=p["f_hi"] * F, hold_s=p["hold_s"]))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, T, info=dict(force_target_N=F, wall_x=wx))


register(Skill("push_wall", "sustained_force:aerial", "thrust_contact", frozenset({"aerial"}), build_push_wall,
               "fly to a wall and press on it with a force in [f_lo, f_hi] x force_frac x weight for hold_s (position-offset force control from the derived gains)",
               "contact inspection, wall-mounted sensor placement", defaults=dict(height=1.0, standoff=0.5, approach_s=3.0, force_frac=0.15, f_lo=0.4, f_hi=2.0, hold_s=1.0, settle_s=0.5, offset_m=0.0),
               perturbations=("nominal",), ranges=dict(force_frac=(0.1, 0.2))))


# ------------------------------------------------------------------ wheeled
def build_park(body, p, dt, seed, pert):
    from movement_law.construct.wheeled import GoTo, DiffDrive
    rng, p, m0, d0, root, start, yaw0 = _wheeled_base(body, p, seed, pert)
    c, s = np.cos(yaw0), np.sin(yaw0); Rz = np.array([[c, -s], [s, c]])
    goal_xy = start[:2] + Rz @ np.array(p["offset"]) + p["_dxy"]; yaw_t = yaw0 + p["heading"]
    def ctl(m, d):
        g = GoTo(body, m, d, goal_xy, tol=p["stop_tol"]); dd = g.dd; st = dict(phase=0)
        wmax = p["frac"] * dd.vmax / max(abs(w["y"]) for w in dd.wheels)
        def f(m_, d_):
            pxy, yaw = dd.pose(d_)
            if st["phase"] == 0 and np.linalg.norm(np.array(d_.subtree_com[root][:2]) - goal_xy) < p["stop_tol"] * 1.5: st["phase"] = 1
            if st["phase"] == 0: g(m_, d_); return
            e = float((yaw_t - yaw + np.pi) % (2 * np.pi) - np.pi)
            dd.command(m_, d_, 0.0, float(np.clip(p["k_w"] * e, -wmax, wmax)) if abs(e) > 0.005 else 0.0)
        return f
    goal = G.BasePose(target=goal_xy.tolist(), yaw=float(yaw_t), tol=p["tol"], yaw_tol=p["yaw_tol"], v_end=0.05)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, p["horizon_s"], info=dict(goal=goal_xy.tolist(), yaw=float(yaw_t)))


register(Skill("park", "relocate:base:pose", "rolling", frozenset({"wheeled"}), build_park,
               "drive to a floor point, then turn to a commanded heading and stop (a floor pose)", "parking, docking alignment, charging-station approach",
               defaults=dict(offset=(0.8, 0.4), heading=-np.pi / 2, k_w=3.0, frac=0.5, stop_tol=0.02, tol=0.05, yaw_tol=0.05, horizon_s=12.0, offset_m=0.05),
               perturbations=("nominal", "offset"), ranges=dict(heading=(-2.5, 2.5))))


def build_follow_line(body, p, dt, seed, pert):
    from movement_law.construct.wheeled import GoTo
    rng, p, m0, d0, root, start, yaw0 = _wheeled_base(body, p, seed, pert)
    ang = yaw0 + p["angle"]; u = np.array([np.cos(ang), np.sin(ang)]); a = start[:2].copy(); b = a + u * p["length"]
    def ctl(m, d):
        g = GoTo(body, m, d, a + u * p["lookahead"], tol=p["stop_tol"], frac=p["frac"]); dd = g.dd
        wmax = p["frac"] * dd.vmax / max(abs(w["y"]) for w in dd.wheels); st = dict(aligned=False)
        def f(m_, d_):
            pxy, yaw = dd.pose(d_)
            if not st["aligned"]:                                   # turn on the spot onto the line's heading first
                e = float((ang - yaw + np.pi) % (2 * np.pi) - np.pi)
                if abs(e) < 0.03: st["aligned"] = True
                else: dd.command(m_, d_, 0.0, float(np.clip(3.0 * e, -wmax, wmax))); return
            c = np.array(d_.subtree_com[root][:2]); s_ = float((c - a) @ u)
            g.goal = a + u * min(s_ + p["lookahead"], p["length"]); g.tol = p["stop_tol"] if s_ + p["lookahead"] >= p["length"] else 0.0
            g(m_, d_)
        return f
    goal = G.CorridorFollow(a=a.tolist(), b=b.tolist(), half_width=p["half_width"], end_tol=p["end_tol"], v_end=0.05)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, p["horizon_s"], info=dict(a=a.tolist(), b=b.tolist()))


register(Skill("follow_line", "relocate:base_path:track", "rolling", frozenset({"wheeled"}), build_follow_line,
               "follow a straight floor line (pure pursuit) staying within half_width of it, and stop at its end", "line-following AGVs, aisle driving",
               defaults=dict(angle=0.5, length=1.2, lookahead=0.15, frac=0.5, stop_tol=0.02, half_width=0.05, end_tol=0.05, horizon_s=14.0),
               perturbations=("nominal",), ranges=dict(angle=(-1.0, 1.0), length=(0.8, 1.6))))


def build_dock(body, p, dt, seed, pert):
    from movement_law.construct.wheeled import GoTo
    from movement_law.goals.base import contacts_between
    rng, p, m0, d0, root, start, yaw0 = _wheeled_base(body, p, seed, pert); mj = _mj()
    fwd = np.array([np.cos(yaw0), np.sin(yaw0)]); ext = _front_extent(body, m0, d0, start[:2], fwd)
    face = start[:2] + fwd * (ext + p["distance"]) + p["_dxy"] * np.array([0, 1]); hw = 0.03
    cen = face + fwd * hw; side = np.array([-fwd[1], fwd[0]])
    zf = _floor_z(m0, body)                                          # the scene's floor need not be at z = 0
    scene = lambda: Scene(body).add_wall("dock", (cen[0], cen[1], zf + p["dock_h"] / 2), (hw, p["dock_w"], p["dock_h"] / 2), quat=_quat_yaw_pitch(yaw0, 0.0))
    stop = face - fwd * (ext + p["creep_from"])
    def ctl(m, d):
        g = GoTo(body, m, d, stop, tol=p["stop_tol"], frac=p["frac"]); dd = g.dd; st = dict(phase=0)
        dock = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "dock")}; rg = body.robot_geoms(m)
        def f(m_, d_):
            if st["phase"] == 0:
                if np.linalg.norm(np.array(d_.subtree_com[root][:2]) - stop) < 2 * p["stop_tol"]: st["phase"] = 1
                else: g(m_, d_); return
            if st["phase"] == 1 and contacts_between(m_, d_, rg, dock)[1]: st["phase"] = 2
            pxy, yaw = dd.pose(d_); e = float((yaw0 - yaw + np.pi) % (2 * np.pi) - np.pi)
            dd.command(m_, d_, p["v_creep"] if st["phase"] == 1 else p["hold_frac"] * p["v_creep"], 2.0 * e)   # after contact: keep a light push (stall on the dock)
        return f
    goal = G.Docked(dock="dock", v_max=p["v_max"], v_end=0.05)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, p["horizon_s"], info=dict(face=face.tolist(), front_extent=ext))


register(Skill("dock", "relocate:base:contact", "rolling", frozenset({"wheeled"}), build_dock,
               "drive up to a dock, creep into contact below v_max and stay touching it at rest", "charging docks, cart coupling, pushing against a stop",
               defaults=dict(distance=0.8, dock_h=0.1, dock_w=0.3, creep_from=0.06, v_creep=0.05, hold_frac=0.5, v_max=0.1, frac=0.5, stop_tol=0.02, horizon_s=14.0, offset_m=0.03),
               perturbations=("nominal", "offset"), ranges=dict(distance=(0.5, 1.2))))


def build_climb_ramp(body, p, dt, seed, pert):
    from movement_law.construct.wheeled import GoTo
    rng, p, m0, d0, root, start, yaw0 = _wheeled_base(body, p, seed, pert)
    fwd = np.array([np.cos(yaw0), np.sin(yaw0)]); ext = _front_extent(body, m0, d0, start[:2], fwd)
    th = np.radians(p["slope_deg"]); H = p["rise"]; Lr = H / np.sin(th); t = 0.01; w = p["width"]
    x0 = start[:2] + fwd * (ext + p["gap"])                           # bottom edge of the ramp
    mid = x0 + fwd * (Lr / 2 * np.cos(th)); nrm = np.array([np.sin(th) * -1, np.cos(th)])  # (along, up) normal of the top surface
    zf = _floor_z(m0, body)                                          # the scene's floor need not be at z = 0
    cxy = mid + fwd * (t * np.sin(th)); cz = zf + H / 2 - t * np.cos(th)
    top0 = x0 + fwd * (Lr * np.cos(th)); Lp = p["platform_len"]; pc = top0 + fwd * (Lp / 2)
    scene = lambda: (Scene(body).add_wall("ramp", (cxy[0], cxy[1], cz), (Lr / 2, w, t), quat=_quat_yaw_pitch(yaw0, -th))
                     .add_wall("platform", (pc[0], pc[1], zf + H / 2), (Lp / 2, w, H / 2), quat=_quat_yaw_pitch(yaw0, 0.0)))
    goal_xy = top0 + fwd * (Lp / 2); z_goal = float(start[2] + H)
    def ctl(m, d): return GoTo(body, m, d, goal_xy, tol=p["stop_tol"], frac=p["frac"])
    goal = G.BaseAt(target=(goal_xy[0], goal_xy[1], z_goal), tol=p["tol"], v_end=0.05, up_min=0.85)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, p["horizon_s"], info=dict(goal=goal_xy.tolist(), rise=H, slope_deg=p["slope_deg"]))


register(Skill("climb_ramp", "relocate:base:ramp", "rolling", frozenset({"wheeled"}), build_climb_ramp,
               "drive up a ramp of slope_deg onto a platform `rise` m high and stop on top", "loading docks, thresholds, kerb ramps",
               defaults=dict(slope_deg=8.0, rise=0.04, width=0.4, gap=0.15, platform_len=0.8, frac=0.5, stop_tol=0.02, tol=0.05, horizon_s=12.0),
               perturbations=("nominal",), ranges=dict(slope_deg=(5.0, 10.0), rise=(0.02, 0.05))))


# ------------------------------------------------------------------ planar base
def build_glide_park(body, p, dt, seed, pert):
    rng, p, m0, d0, root = _planar_setup(body, p, seed, pert)
    ax = _planar_axes(body, m0)
    if not {"x", "y", "yaw"} <= set(ax): raise RuntimeError("planar base needs x, y slides and a yaw hinge")
    from movement_law.goals.more import _yaw
    off = np.array(p["offset"], float) + p["_dxy"]; start = np.array(d0.subtree_com[root]); T = p["move_s"]; yaw0 = _yaw(d0, root)
    # the commanded quantity is the base COM: a yaw turn swings an off-axis COM, so the slide targets are corrected for it
    r_com = start[:2] - np.array(d0.xpos[root][:2]); c, s = np.cos(p["heading"]), np.sin(p["heading"]); swing = np.array([[c, -s], [s, c]]) @ r_com - r_com
    dq = off - swing; i_y = ax["yaw"]
    def plan(t, qp0):
        u = float(np.clip(t / T, 0, 1)); q = qp0.copy(); qd = np.zeros_like(qp0)
        for k, cc in (("x", 0), ("y", 1)):
            i, sg = ax[k]; q[i] = qp0[i] + sg * dq[cc] * minjerk(u); qd[i] = sg * dq[cc] * (minjerk_d(u, T) if t < T else 0.0)
        q[i_y] = qp0[i_y] + p["heading"] * minjerk(u); qd[i_y] = p["heading"] * (minjerk_d(u, T) if t < T else 0.0)
        return q, qd
    goal = G.BasePose(target=(start[:2] + off).tolist(), yaw=float(yaw0 + p["heading"]), tol=p["tol"], yaw_tol=p["yaw_tol"], v_end=0.05)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(_planar_ctl(body, plan)), goal, T + p["settle_s"],
                   info=dict(goal=(start[:2] + off).tolist()))


register(Skill("glide_park", "relocate:base:pose", "planar_joint", frozenset({"planar_base"}), build_glide_park,
               "move a holonomic base to a floor pose (position and heading together) and stop", "positioning a mobile manipulator at a workstation",
               defaults=dict(offset=(0.5, -0.3), heading=np.pi / 3, move_s=3.0, settle_s=2.0, tol=0.03, yaw_tol=0.03, offset_m=0.05),
               perturbations=("nominal", "offset"), ranges=dict(heading=(-2.0, 2.0))))


def build_glide_dock(body, p, dt, seed, pert):
    rng, p, m0, d0, root = _planar_setup(body, p, seed, pert)
    ax = _planar_axes(body, m0)
    if "x" not in ax: raise RuntimeError("planar base needs an x slide")
    start = np.array(d0.subtree_com[root]); fwd = np.array([1.0, 0.0]); ext = _front_extent(body, m0, d0, start[:2], fwd, z_band=(0.0, p["dock_h"]))
    face = start[0] + ext + p["distance"]; hw = 0.03
    scene = lambda: Scene(body).add_wall("dock", (face + hw, start[1], p["dock_h"] / 2), (hw, p["dock_w"], p["dock_h"] / 2))
    D = p["distance"] + p["press"]; T = p["move_s"]; i, sg = ax["x"]
    def plan(t, qp0):
        u = float(np.clip(t / T, 0, 1)); q = qp0.copy(); qd = np.zeros_like(qp0)
        q[i] = qp0[i] + sg * D * minjerk(u); qd[i] = sg * D * (minjerk_d(u, T) if t < T else 0.0); return q, qd
    goal = G.Docked(dock="dock", v_max=p["v_max"], v_end=0.05)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(_planar_ctl(body, plan)), goal, T + p["settle_s"], info=dict(face_x=face))


register(Skill("glide_dock", "relocate:base:contact", "planar_joint", frozenset({"planar_base"}), build_glide_dock,
               "glide a holonomic base into contact with a dock (planned to end `press` m past the face, so contact comes at the low-speed tail) and stay touching",
               "docking stations, pressing against fixtures", defaults=dict(distance=0.6, press=0.01, dock_h=0.1, dock_w=0.4, move_s=4.0, settle_s=1.5, v_max=0.1),
               perturbations=("nominal",), ranges=dict(distance=(0.4, 0.8))))


def build_glide_push(body, p, dt, seed, pert):
    rng, p, m0, d0, root = _planar_setup(body, p, seed, pert)
    ax = _planar_axes(body, m0)
    if "x" not in ax: raise RuntimeError("planar base needs an x slide")
    start = np.array(d0.subtree_com[root]); fwd = np.array([1.0, 0.0]); h = p["half"]; ext = _front_extent(body, m0, d0, start[:2], fwd, z_band=(0.0, 2 * h))
    box0 = start[:2] + fwd * (ext + h + p["gap"]) + p["_dxy"] * np.array([0, 1]); target = box0 + fwd * p["distance"]
    scene = lambda: Scene(body).add_box("box", (box0[0], box0[1], h), h, mass=p["mass"] * p["_mass_scale"], friction=(0.5, 0.02, 0.001))
    D = p["gap"] + p["distance"]; T = p["move_s"]; i, sg = ax["x"]
    def plan(t, qp0):
        u = float(np.clip(t / T, 0, 1)); q = qp0.copy(); qd = np.zeros_like(qp0)
        q[i] = qp0[i] + sg * D * minjerk(u); qd[i] = sg * D * (minjerk_d(u, T) if t < T else 0.0); return q, qd
    goal = G.ObjectAt(obj="box", target=(target[0], target[1], h), tol=p["tol"], released=False)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(_planar_ctl(body, plan)), goal, T + p["settle_s"], objects=("box",),
                   info=dict(box0=box0.tolist(), target=target.tolist()))


register(Skill("glide_push", "relocate:object", "base_push_planar", frozenset({"planar_base"}), build_glide_push,
               "push a box across the floor with a holonomic base to a target point", "moving carts and bins with the base",
               defaults=dict(half=0.06, mass=0.3, gap=0.05, distance=0.4, move_s=4.0, settle_s=1.5, tol=0.05, offset_m=0.02, mass_frac=0.3),
               perturbations=("nominal", "offset", "mass"), ranges=dict(distance=(0.3, 0.6))))
