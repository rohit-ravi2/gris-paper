"""Replay a saved rollout and write a web mp4. No new search.

Pick-place clips replay the frozen z already stored in the probe JSON, at the
timestep named in the job, with adaptation off. Landing clips replay the counted
s8220 controller with one stored parameter shift. The place settle is included,
because that is the moment the published distance is measured.

Render with MuJoCo offscreen. The GPU path is `MUJOCO_GL=egl` inside
`flock /tmp/gpu-8gb.lock`. Frames are h264, 720x480, yuv420p.
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mujoco
from engine import core, world as W, compose as C
from tasks.reach import ReachTask

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "generalize_auto")
TRACE_DIR = os.path.join(OUT, "renders")
U_PATH = f"{_REPO}/results/movements/M3b_box_jump/ladder_L1_anchor_s8220/validation_h0.20.json"
C07 = dict(mu_scale=0.8, box_dx=-0.01, u_sigma=0.03, seed=6007)

DEV = {
    "dev_close": dict(obj=(0.16, -0.30, 0.73), size=0.03, mass=0.2, table_z=0.68, target=(0.30, -0.14, 0.76)),
    "dev_closer": dict(obj=(0.14, -0.18, 0.73), size=0.03, mass=0.2, table_z=0.68, target=(0.30, -0.06, 0.76)),
}


def _demands(rt, cfg):
    target = list(cfg["target"])
    d1 = dict(rt.demand_default(), target_object="cube", tol=0.03, hold=0.15, grasp_on_reach="cube", omega_servo=120.0)
    d_lift = dict(rt.demand_default(), target_object="cube", offset=[0.0, 0.0, 0.10], tol=0.05, hold=0.15, omega_servo=120.0)
    d2 = dict(rt.demand_default(), target_world=target, tol=0.06, hold=0.15, release_at_end=True, omega_servo=120.0,
              score_held=True, score_release=True)
    return [d1, d_lift, d2]


def _place_frames(world, q, every=10):
    """Same settle as world.effect_place, plus the qpos frames and the measured dxy."""
    import branch_i as BI
    m = world.m
    d = mujoco.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    for e in world.eq.values():
        d.eq_active[e] = 0
    saved = []
    for a in range(m.nu):
        saved.append((int(m.actuator_gaintype[a]), m.actuator_gainprm[a].copy(), int(m.actuator_biastype[a]),
                      m.actuator_biasprm[a].copy(), m.actuator_ctrlrange[a].copy(), m.actuator_forcerange[a].copy(),
                      int(m.actuator_ctrllimited[a]), int(m.actuator_forcelimited[a])))
        jid = int(m.actuator_trnid[a][0])
        dof = int(m.jnt_dofadr[jid])
        ieff = 1.0 / max(float(np.linalg.inv(W._fullM(m, d))[dof, dof]), 1e-9)
        kp = ieff / m.opt.timestep ** 2
        BI._as_servo(m, a, kp, 2.0 * np.sqrt(kp * ieff), 1e4)
        d.ctrl[a] = d.qpos[m.jnt_qposadr[jid]]
    frames = [d.qpos.copy()]
    try:
        n = int(0.5 / m.opt.timestep)
        for s in range(n):
            mujoco.mj_step(m, d)
            if s % every == 0:
                frames.append(d.qpos.copy())
    finally:
        for a, (gt, gp, bt, bp, cr, fr, cl, fl_) in enumerate(saved):
            m.actuator_gaintype[a] = gt
            m.actuator_gainprm[a] = gp
            m.actuator_biastype[a] = bt
            m.actuator_biasprm[a] = bp
            m.actuator_ctrlrange[a] = cr
            m.actuator_forcerange[a] = fr
            m.actuator_ctrllimited[a] = cl
            m.actuator_forcelimited[a] = fl_
    return frames, m.opt.timestep * every


def _replay_place(spec):
    """spec: name, src json, dt, out stem."""
    import json
    saved = json.load(open(os.path.join(OUT, spec["json"])))
    cfg = dict(DEV[spec["pose"]])
    objs = [W.obj("cube", kind="box", size=(cfg["size"],) * 3, mass=cfg["mass"], pos=cfg["obj"], rgba=(0.2, 0.5, 0.9, 1))]
    surfs = [W.surface("table", pos=(0.50, 0, cfg["table_z"]), size=(0.40, 0.4, 0.02))]
    scene = W.build_scene("G1", objs, surfs)
    rt = ReachTask("G1", scene=scene, objects=objs, surfaces=surfs)
    base = _demands(rt, cfg)
    steps = []
    for z, meta, demand in zip(saved["z_1ms"], saved["steps_1ms"], base):
        demand = dict(demand)
        if meta.get("alt_used"):
            demand.update(meta["alt_used"])
        steps.append(dict(task=rt, demand=demand, z=np.asarray(z, float)))
    res = C.run_sequence("G1", steps, settle_T=0, adapt_iters=0, freeze_T=0, dt=spec["dt"])
    q, _v = res["final_state"]
    S = rt.plant(steps[-1]["demand"], spec["dt"])
    world = rt.world(S)
    frames, frame_dt = _place_frames(world, q, every=max(1, int(round(0.01 / S["m"].opt.timestep))))
    # Uniform 10 ms samples from the step trace, then the settle.
    step_q = [qq for _t, qq in res["trace"]]
    stride = max(1, int(round(0.01 / spec["dt"])))
    Q = [np.asarray(qq, float) for qq in step_q[::stride]]
    Q.extend(np.asarray(f, float) for f in frames)
    Q = np.asarray(Q, float)
    eff_key = "effect_1ms" if spec["dt"] == core.DT_OPT else "effect_0p5ms"
    want = float(saved[eff_key]["dxy"])
    got = W.effect_place(world, None, _data_at(S["m"], q), "cube", cfg["target"], tol=0.06, surface="table")
    print(f"PLACE {spec['stem']} saved_dxy={want:.4f} replay_dxy={got['dxy']:.4f} ok={got['ok']} frames={len(Q)}", flush=True)
    if abs(got["dxy"] - want) > 0.01:
        raise SystemExit(f"replay does not match the saved place: {spec['stem']}")
    path = os.path.join(TRACE_DIR, spec["stem"] + ".npz")
    np.savez(path, Q=Q, dt=np.array(0.01), scene=np.array(scene), kind=np.array("place"))
    print("TRACE", path, flush=True)


def _data_at(m, q):
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    return d


def _replay_land(spec):
    import json
    from engine.boxjump2 import make_plant, par_from, rollout, u_default, u_from_par
    base = np.asarray(json.load(open(U_PATH))["u"], float)
    trial = spec.get("trial")
    if spec.get("base") == "default":
        uu = np.asarray(u_default(), float)
    else:
        uu = np.asarray(base, float)
    if trial and trial.get("u_sigma"):
        rng = np.random.default_rng(int(trial["seed"]))
        uu = np.clip(uu + rng.normal(0, float(trial["u_sigma"]), len(uu)), -1, 1)
    if spec.get("name"):
        par = par_from(uu)
        par[spec["name"]] = par[spec["name"]] + spec["delta"]
        uu = u_from_par(par)
    S = make_plant("G1", 0.20, spec["dt"], box_dx=float((trial or {}).get("box_dx", 0.0)),
                   mu_scale=float((trial or {}).get("mu_scale", 1.0)), start_noise=None)
    o = rollout(S, par_from(uu), record=True)
    Q = np.asarray(o["trace"], float)
    # The scene file the plant was built from. Playback is kinematic.
    from engine import boxjump as BJ
    D = __import__("engine.boxjump2", fromlist=["geometry"]).geometry("G1")["D"]
    dx = float((trial or {}).get("box_dx", 0.0))
    scene = f"{_REPO}/results/movements/M3_box_jump/models/scene_G1_h0.200_D{D:.3f}_dx{dx:+.3f}.xml"
    print(f"LAND {spec['stem']} valid={o['valid']} fell={not o['gates'].get('not_fell', False)} frames={len(Q)} rod_end={o.get('rod_end')}", flush=True)
    path = os.path.join(TRACE_DIR, spec["stem"] + ".npz")
    np.savez(path, Q=Q, dt=np.array(0.01), scene=np.array(scene), kind=np.array("land"))
    print("TRACE", path, flush=True)
    return o


def _jobs():
    ms = core.DT_OPT
    half = core.DT_CHECK
    place = []
    for stem, js, pose, dt in (
        ("dev_close_s2_1ms", "ga7_dev_close_r1_s2.json", "dev_close", ms),
        ("dev_close_s2_0p5ms", "ga7_dev_close_r1_s2.json", "dev_close", half),
        ("dev_closer_s1_1ms", "ga7_dev_closer_r1_s1.json", "dev_closer", ms),
        ("dev_closer_s1_0p5ms", "ga7_dev_closer_r1_s1.json", "dev_closer", half),
        ("dev_closer_s2_1ms", "ga7_dev_closer_r1_s2.json", "dev_closer", ms),
        ("dev_closer_s2_0p5ms", "ga7_dev_closer_r1_s2.json", "dev_closer", half),
        ("ga9_closer_s1_1ms", "ga9_dev_closer_r1_s1.json", "dev_closer", ms),
        ("ga9_closer_s1_0p5ms", "ga9_dev_closer_r1_s1.json", "dev_closer", half),
    ):
        place.append(dict(stem=stem, json=js, pose=pose, dt=dt))
    land = [
        dict(stem="land_dip_n0_1ms", trial=None, name="torso_dip", delta=-0.10, dt=ms),
        dict(stem="land_ramp_n0_1ms", trial=None, name="t_ramp", delta=0.03, dt=ms),
        dict(stem="land_lean_n0_1ms", trial=None, name="lean_dip", delta=-0.03, dt=ms),
        dict(stem="land_ke_c07_1ms", trial=C07, name="k_e", delta=0.20, dt=ms),
        dict(stem="land_kcp_c07_1ms", trial=C07, name="kcp", delta=0.30, dt=ms),
        dict(stem="land_fly_c07_1ms", trial=C07, name="waist_fly", delta=-0.15, dt=ms),
        dict(stem="land_fly_n0_0p5ms", trial=None, name="waist_fly", delta=-0.15, dt=half),
        dict(stem="land_fly05_c07_1ms", trial=C07, name="waist_fly", delta=-0.05, dt=ms),
        dict(stem="land_phi_c07_1ms", trial=C07, name="phi", delta=0.05, dt=ms),
        dict(stem="land_phi_m_c07_1ms", trial=C07, name="phi", delta=-0.05, dt=ms),
        dict(stem="land_default_n0_1ms", trial=None, base="default", dt=ms),
        dict(stem="land_default_c07_1ms", trial=C07, base="default", dt=ms),
        dict(stem="land_tuck_n0_1ms", trial=None, name="t_tuck", delta=-0.031403318648660486, dt=ms),
        dict(stem="land_tuck_c07_1ms", trial=C07, name="t_tuck", delta=-0.031403318648660486, dt=ms),
        dict(stem="land_absorb_c07_1ms", trial=C07, name="absorb", delta=-0.018766193924323302, dt=ms),
        dict(stem="land_tuck_plus_n0_1ms", trial=None, name="t_tuck", delta=0.031403318648660486, dt=ms),
        dict(stem="land_tuck_plus_c07_1ms", trial=C07, name="t_tuck", delta=0.031403318648660486, dt=ms),
    ]
    return place, land


def traces(only=None):
    os.makedirs(TRACE_DIR, exist_ok=True)
    place, land = _jobs()
    for spec in place:
        if only and spec["stem"] not in only:
            continue
        _replay_place(spec)
    for spec in land:
        if only and spec["stem"] not in only:
            continue
        _replay_land(spec)


def _render_one(stem, title, sub, kind):
    import subprocess
    import tempfile
    import shutil
    from PIL import Image, ImageDraw, ImageFont
    z = np.load(os.path.join(TRACE_DIR, stem + ".npz"))
    Q = z["Q"]
    dt = float(z["dt"])
    scene = str(z["scene"])
    m = mujoco.MjModel.from_xml_path(scene)
    if Q.shape[1] != m.nq:
        raise SystemExit(f"{stem} nq {Q.shape[1]} != {m.nq}")
    W_, H_, fps = 720, 480, 30
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, W_)
    m.vis.global_.offheight = max(m.vis.global_.offheight, H_)
    rd = mujoco.Renderer(m, H_, W_)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if kind == "place":
        cam.lookat[:] = [0.22, -0.16, 0.85]
        cam.distance, cam.azimuth, cam.elevation = 1.65, 205, -22
        track = False
    elif kind == "strike":
        cam.lookat[:] = np.asarray(z["lookat"], float)
        cam.distance, cam.azimuth, cam.elevation = 2.15, 125, -8
        track = False
    elif kind == "stack":
        cam.lookat[:] = np.asarray(z["lookat"], float)
        cam.distance, cam.azimuth, cam.elevation = 2.4, 150, -12
        track = False
    elif kind == "bat":
        track = _bat_camera(cam, stem, z)
    else:
        cam.lookat[:] = [0.3, 0.0, 0.7]
        cam.distance, cam.azimuth, cam.elevation = 3.1, 135, -8
        track = True
    try:
        fb = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
        fs = ImageFont.truetype("DejaVuSans.ttf", 14)
    except Exception:
        fb = fs = ImageFont.load_default()
    T = min((len(Q) - 1) * dt, 6.0)
    tmp = tempfile.mkdtemp(prefix="genrender_", dir="/tmp")
    out = os.path.join(TRACE_DIR, stem + ".mp4")
    try:
        k = 0
        t = 0.0
        while t <= T + 1e-9:
            i = min(int(round(t / dt)), len(Q) - 1)
            d.qpos[:] = Q[i]
            mujoco.mj_forward(m, d)
            if track:
                cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.75]
            rd.update_scene(d, camera=cam)
            im = Image.fromarray(rd.render())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, W_, 50], fill=(10, 16, 26))
            dr.text((12, 5), title, fill=(240, 244, 250), font=fb)
            dr.text((12, 30), sub, fill=(170, 186, 205), font=fs)
            dr.rectangle([0, H_ - 26, W_, H_], fill=(10, 16, 26))
            dr.text((12, H_ - 22), f"t = {t:.2f} s    simulation", fill=(255, 214, 140), font=fs)
            im.save(f"{tmp}/f{k:04d}.png")
            if "closest_t" in z.files and abs(t - float(z["closest_t"])) <= 0.5 / fps:
                im.save(f"/tmp/{stem}_close.png")
            if t + 1.0 / fps > T + 1e-9:
                im.save(f"/tmp/{stem}_end.png")
            k += 1
            t += 1.0 / fps
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/f%04d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", "-preset", "veryfast",
                        "-movflags", "+faststart", out], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("VIDEO", out, os.path.getsize(out), flush=True)


TITLES = {
    "dev_close_s2_1ms": ("Close cube, seed 2, 1 ms", "Placed. Every step valid. Not one of the eight."),
    "dev_close_s2_0p5ms": ("Close cube, seed 2, 0.5 ms", "Same frozen motion. Placed. Every step valid."),
    "dev_closer_s1_1ms": ("Closer cube, seed 1, 1 ms", "The cube is put down. The lift is the higher alternative."),
    "dev_closer_s1_0p5ms": ("Closer cube, seed 1, 0.5 ms", "Same frozen lift. The stance is lost."),
    "dev_closer_s2_1ms": ("Closer cube, seed 2, 1 ms", "The carry went to a waypoint. The cube is not placed."),
    "dev_closer_s2_0p5ms": ("Closer cube, seed 2, 0.5 ms", "Same waypoint. The cube is not placed."),
    "ga9_closer_s1_1ms": ("Closer cube, handoff check, 1 ms", "Lift and carry are the real search. The cube is placed."),
    "ga9_closer_s1_0p5ms": ("Closer cube, handoff check, 0.5 ms", "The lift holds. The carry dwell is short by 1 ms."),
    "land_dip_n0_1ms": ("Less dip pitch, undisturbed, 1 ms", "torso pitch in the dip reduced by 0.10 rad. It falls."),
    "land_ramp_n0_1ms": ("Slower push, undisturbed, 1 ms", "Push ramp increased by 0.03 s. It falls."),
    "land_lean_n0_1ms": ("Dip mass 3 cm back, undisturbed, 1 ms", "The jump that was landing falls the other way."),
    "land_ke_c07_1ms": ("Higher placement gain, stored trial, 1 ms", "k_e raised by 0.20. The stored fall is unchanged."),
    "land_kcp_c07_1ms": ("Higher capture gain, stored trial, 1 ms", "kcp raised by 0.30. The touchdown line does not move."),
    "land_fly_c07_1ms": ("Flight trunk extended, stored trial, 1 ms", "Heels short of the edge. The body falls."),
    "land_fly_n0_0p5ms": ("Flight trunk extended, undisturbed, 0.5 ms", "Upright at the end. The grade fails on a hop."),
    "land_fly05_c07_1ms": ("Smaller flight extension, stored trial, 1 ms", "The body still falls on the box."),
    "land_phi_c07_1ms": ("More horizontal launch, stored trial, 1 ms", "The body still falls on the box."),
    "land_phi_m_c07_1ms": ("Less horizontal launch, stored trial, 1 ms", "The line moves. The heels arrive short."),
    "land_default_n0_1ms": ("Construction default, undisturbed, 1 ms", "It leaves the ground and misses the box."),
    "land_default_c07_1ms": ("Construction default, stored trial, 1 ms", "It leaves the ground and misses the box."),
    "land_tuck_n0_1ms": ("Shorter flight tuck, undisturbed, 1 ms", "Upright at the end. The grade fails on a hop."),
    "land_tuck_c07_1ms": ("Shorter flight tuck, stored trial, 1 ms", "The end line is the other way. The body falls."),
    "land_absorb_c07_1ms": ("Less yield at the stop, stored trial, 1 ms", "The touchdown line does not move."),
    "land_tuck_plus_n0_1ms": ("Longer flight tuck, undisturbed, 1 ms", "The heels arrive short. The body falls."),
    "land_tuck_plus_c07_1ms": ("Longer flight tuck, stored trial, 1 ms", "The fall stays forward. The heels arrive short."),
    "strike_im_n0_1ms": ("Stored swing, nominal tee, 1 ms", "The ball leaves the tee. 2.67 m/s."),
    "strike_im_hi_1ms": ("Stored swing, ball raised 12 cm, 1 ms", "The palm misses. The stance is lost."),
    "strike_rules_n0_1ms": ("Prior, nominal tee, 1 ms", "The prior does not reach the ball."),
    "strike_ex_n0_1ms": ("Earlier swing, nominal tee, 1 ms", "The ball still leaves the tee. 2.60 m/s."),
    "strike_ex_hi_1ms": ("Earlier swing, ball raised 12 cm, 1 ms", "The palm misses. The stance is lost."),
    "strike_task_n0_1ms": ("Prior aimed at the ball, nominal tee, 1 ms", "Aiming the prior does not reach the ball."),
    "strike_task_hi_1ms": ("Prior aimed at the ball, raised 12 cm, 1 ms", "Aiming higher does not reach the ball."),
    "strike_hz_task_n0_1ms": ("Aimed prior, nominal tee, through 0.80 s", "The palm comes back to 24 cm. The ball stays."),
    "strike_hz_task_hi_1ms": ("Aimed prior, ball raised 12 cm, through 0.80 s", "The palm comes back to 26 cm. The ball stays."),
    "strike_gn_n0_1ms": ("Higher gain, nominal tee, through 0.80 s", "The ball stays. The last frame is still on its feet."),
    "strike_gn_hi_1ms": ("Higher gain, ball raised 12 cm, through 0.80 s", "The ball stays. The last frame is still on its feet."),
    "strike_st_n0_1ms": ("Release from the stance, nominal tee, through 0.80 s", "The palm comes to 18 cm. The ball stays."),
    "strike_st_hi_1ms": ("Release from the stance, ball raised 12 cm, through 0.80 s", "The palm comes to 18 cm. The ball stays."),
    "stack_task_n0_1ms": ("Derived place point, two light boxes, 1 ms", "The body falls. The boxes stay apart."),
    "stack_rules_n0_1ms": ("Fixed nudge, two light boxes, 1 ms", "The body falls. The boxes stay apart."),
}


def _bat_camera(cam, stem, z):
    """Frame a battery clip from the stored lookat. Push clips follow the pelvis."""
    cam.lookat[:] = np.asarray(z["lookat"], float)
    if stem.startswith("bat_push"):
        cam.distance, cam.azimuth, cam.elevation = 2.8, 140, -8
        return True
    if stem.startswith("bat_step"):
        look = np.asarray(z["lookat"], float).copy()
        look[0] += 0.22
        look[2] = 0.45
        cam.lookat[:] = look
        cam.distance, cam.azimuth, cam.elevation = 2.6, 160, -18
        return False
    if stem.startswith("bat_reach"):
        cam.distance, cam.azimuth, cam.elevation = 2.2, 120, -5
        return False
    if stem.startswith("bat_box"):
        cam.distance, cam.azimuth, cam.elevation = 2.4, 150, -15
        return False
    if stem.startswith("bat_strike"):
        cam.distance, cam.azimuth, cam.elevation = 2.15, 125, -8
        return False
    look = np.asarray(z["lookat"], float)
    end = np.asarray(z["Q"][-1][:3], float)
    cam.lookat[:] = [0.5 * (look[0] + end[0]), 0.5 * (look[1] + end[1]), 0.65]
    spread = float(np.hypot(end[0] - look[0], end[1] - look[1]))
    cam.distance = max(2.6, spread + 2.8)
    cam.azimuth, cam.elevation = 150, -20
    return False


BAT_TITLES = {
    "bat_push_G1_forward": ("G1, 45 N forward", "It stays up. The first decision is the ankle."),
    "bat_push_G1_backward": ("G1, 45 N backward", "It stays up. The first decision is the ankle."),
    "bat_push_G1_left": ("G1, 45 N to the left", "It stays up. The first decision is the ankle."),
    "bat_push_G1_right": ("G1, 45 N to the right", "It stays up. The first decision is the ankle."),
    "bat_push_H1_forward": ("H1, 45 N forward", "It stays up. The first decision is the ankle."),
    "bat_push_H1_backward": ("H1, 45 N backward", "It tips over backward. The first decision is the ankle."),
    "bat_push_H1_left": ("H1, 45 N to the left", "It stays up. The first decision is the ankle."),
    "bat_push_H1_right": ("H1, 45 N to the right", "It stays up. The first decision is the ankle."),
    "bat_push_T1_forward": ("T1, 45 N forward", "It stays up. The first decision is the ankle."),
    "bat_push_T1_backward": ("T1, 45 N backward", "It stays up. The first decision is the ankle."),
    "bat_push_T1_left": ("T1, 45 N to the left", "It stays up. The first decision is the ankle."),
    "bat_push_T1_right": ("T1, 45 N to the right", "It stays up. The first decision is the ankle."),
    "bat_reach_G1_A_1ms": ("G1 reach A, 1 ms", "The body falls. The hand does not reach."),
    "bat_reach_G1_A_05ms": ("G1 reach A, 0.5 ms", "Closest is 6 cm. The body falls."),
    "bat_reach_G1_B_1ms": ("G1 reach B, 1 ms", "The body falls. The hand does not reach."),
    "bat_reach_G1_B_05ms": ("G1 reach B, 0.5 ms", "The body falls. Closest is 5 cm."),
    "bat_reach_H1_A_1ms": ("H1 reach A, 1 ms", "The body falls. The hand does not reach."),
    "bat_reach_H1_A_05ms": ("H1 reach A, 0.5 ms", "The grade passes. Closest is 1.3 cm."),
    "bat_reach_H1_B_1ms": ("H1 reach B, 1 ms", "The body falls. The hand does not reach."),
    "bat_reach_H1_B_05ms": ("H1 reach B, 0.5 ms", "The grade passes. Closest is 1.3 cm."),
    "bat_box_G1_1ms": ("G1, light box, 1 ms", "The box does not move. The body is on the floor."),
    "bat_box_G1_05ms": ("G1, light box, 0.5 ms", "The box does not move. The body is on the floor."),
    "bat_strike_G1_1ms": ("G1, raised ball, 1 ms", "The hand stays down. The ball stays on the tee."),
    "bat_strike_G1_05ms": ("G1, raised ball, 0.5 ms", "The hand stays down. The ball stays on the tee."),
    "bat_strike_H1_1ms": ("H1, raised ball, 1 ms", "The body is on the floor. The ball stays on the tee."),
    "bat_strike_H1_05ms": ("H1, raised ball, 0.5 ms", "The body is on the floor. The ball stays on the tee."),
    "bat_step_G1": ("G1, 4 cm box", "The box is in front of the feet. No step is commanded."),
    "bat_step_H1": ("H1, 4 cm box", "The box is in front of the feet. No step is commanded."),
    "bat_step_T1": ("T1, 4 cm box", "The box is in front of the feet. No step is commanded."),
    "bat_stack_G1_n_1ms": ("G1 stack, nominal, 1 ms", "The body falls. The boxes stay apart."),
    "bat_stack_G1_n_05ms": ("G1 stack, nominal, 0.5 ms", "The body falls. The free box is thrown."),
    "bat_stack_G1_s_1ms": ("G1 stack, shifted, 1 ms", "The body falls. The boxes stay apart."),
    "bat_stack_G1_s_05ms": ("G1 stack, shifted, 0.5 ms", "The body falls. The free box is thrown."),
    "bat_stack_H1_n_1ms": ("H1 stack, nominal, 1 ms", "The body falls. The boxes stay apart."),
    "bat_stack_H1_n_05ms": ("H1 stack, nominal, 0.5 ms", "The free box is on the floor."),
    "bat_stack_H1_s_1ms": ("H1 stack, shifted, 1 ms", "The boxes stay put. The body leaves its feet."),
    "bat_stack_H1_s_05ms": ("H1 stack, shifted, 0.5 ms", "The boxes stay apart. The body is not upright."),
}


def _peek(stem, title, sub):
    """Write the start, middle, and end frames. No encode."""
    from PIL import Image, ImageDraw, ImageFont
    z = np.load(os.path.join(TRACE_DIR, stem + ".npz"))
    Q = z["Q"]
    dt = float(z["dt"])
    scene = str(z["scene"])
    m = mujoco.MjModel.from_xml_path(scene)
    if Q.shape[1] != m.nq:
        raise SystemExit(f"{stem} nq {Q.shape[1]} != {m.nq}")
    W_, H_ = 720, 480
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, W_)
    m.vis.global_.offheight = max(m.vis.global_.offheight, H_)
    rd = mujoco.Renderer(m, H_, W_)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    track = _bat_camera(cam, stem, z)
    try:
        fb = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
        fs = ImageFont.truetype("DejaVuSans.ttf", 14)
    except Exception:
        fb = fs = ImageFont.load_default()
    idxs = {"start": 0, "mid": (len(Q) - 1) // 2, "end": len(Q) - 1}
    outdir = "/tmp/bat_check"
    os.makedirs(outdir, exist_ok=True)
    for name, i in idxs.items():
        d.qpos[:] = Q[i]
        mujoco.mj_forward(m, d)
        if track:
            cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.75]
        rd.update_scene(d, camera=cam)
        im = Image.fromarray(rd.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W_, 50], fill=(10, 16, 26))
        dr.text((12, 5), title, fill=(240, 244, 250), font=fb)
        dr.text((12, 30), sub, fill=(170, 186, 205), font=fs)
        dr.rectangle([0, H_ - 26, W_, H_], fill=(10, 16, 26))
        dr.text((12, H_ - 22), f"t = {i * dt:.2f} s    simulation", fill=(255, 214, 140), font=fs)
        im.save(os.path.join(outdir, f"{stem}_{name}.png"))
    print(f"STILL {stem} n={len(Q)} z0={float(Q[0][2]):.3f} z1={float(Q[-1][2]):.3f} nq={m.nq}", flush=True)
    rd.close()


def videos(only=None):
    pool = dict(TITLES)
    if only:
        for stem in only:
            if stem in BAT_TITLES:
                pool[stem] = BAT_TITLES[stem]
    for stem, (title, sub) in pool.items():
        if only and stem not in only:
            continue
        if stem.startswith("bat_"):
            kind = "bat"
        elif stem.startswith("land_"):
            kind = "land"
        elif stem.startswith("strike_"):
            kind = "strike"
        elif stem.startswith("stack_"):
            kind = "stack"
        else:
            kind = "place"
        _render_one(stem, title, sub, kind)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "traces"
    only = sys.argv[2:] or None
    if cmd == "traces":
        traces(only)
    elif cmd == "videos":
        videos(only)
    elif cmd == "stills":
        stems = only or list(BAT_TITLES)
        for stem in stems:
            title, sub = BAT_TITLES[stem]
            _peek(stem, title, sub)
    else:
        raise SystemExit("usage: render_generalize.py traces|videos|stills [stem ...]")
