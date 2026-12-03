"""Offscreen rendering of one skill episode (engineering media only; a render is never evidence or a certificate).

render_episode(body, skill, out, ...) runs the episode exactly as `mlaw run` does (same scene, controller, goal), keeps the
decimated qpos trace at the video frame rate, then replays the frames through mujoco.Renderer on the episode's own model.
The camera is derived from the model (no body names): it looks at the mean subtree COM of the robot over the episode, at a
distance from the model extent. Output: .mp4 (imageio-ffmpeg) or .gif (imageio). Needs an offscreen GL backend: the CLI sets
MUJOCO_GL=egl for `mlaw render` unless MUJOCO_GL is already set (osmesa also works, slower)."""
import os
import numpy as np


def _camera(m, frames_com, radius, azimuth, elevation, zoom):
    """Look at the mean robot COM; distance from the bodies' own spread (radius about the COM, max over the episode) plus the
    COM's travel, so a large floor plane (m.stat.extent) does not push the camera away."""
    import mujoco
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.mean(frames_com, axis=0)
    spread = float(np.max(np.ptp(frames_com, axis=0))) if len(frames_com) > 1 else 0.0
    cam.distance = max(0.35, zoom * (2.6 * radius + 1.2 * spread))
    cam.azimuth, cam.elevation = azimuth, elevation
    return cam


def _label(img, text):
    """Burn a one-line caption into the bottom of the frame (PIL if available, else unchanged)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return img
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    h = max(14, im.height // 18)
    dr.rectangle([0, im.height - h - 6, im.width, im.height], fill=(0, 0, 0))
    dr.text((8, im.height - h - 3), text, fill=(255, 255, 255))
    return np.asarray(im)


def render_frames(body, skill, params=None, dt=1e-3, seed=0, perturbation="nominal", instance=None, fps=30, width=640, height=480,
                  azimuth=135.0, elevation=-20.0, zoom=1.0, caption=True):
    """Run the episode and return (frames [N,H,W,3] uint8, result dict without the trace)."""
    import mujoco
    from movement_law.runner import run_episode
    r = run_episode(body, skill, params, dt=dt, seed=seed, perturbation=perturbation, instance=instance, record_every_s=1.0 / fps, keep_model=True)
    tr = r.pop("_trace", None); m = r.pop("_model", None)
    if tr is None or m is None:
        raise ValueError(f"no trace to render: {'; '.join(r.get('reasons', [])) or 'construction failed'}")
    qs = tr.arrays()["qpos"]
    d = mujoco.MjData(m)
    root = 1 if m.nbody > 1 else 0
    coms, rad = [], 0.05
    for q in qs[:: max(1, len(qs) // 40)]:
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); c = np.array(d.subtree_com[root]); coms.append(c)
        rad = max(rad, float(np.max(np.linalg.norm(d.xpos[1:] - c, axis=1))) if m.nbody > 1 else rad)
    cam = _camera(m, np.array(coms), min(rad, 3.0), azimuth, elevation, zoom)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width); m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
    ren = mujoco.Renderer(m, height=height, width=width)
    frames = []
    tag = f"{r['skill']} on {r['body']}  {'goal met' if r['ok'] else 'goal NOT met'}  (engineering render, not a certificate)"
    try:
        for q in qs:
            d.qpos[:] = q; mujoco.mj_forward(m, d)
            ren.update_scene(d, camera=cam); img = ren.render()
            frames.append(_label(img, tag) if caption else img)
    finally:
        ren.close()
    return np.array(frames, dtype=np.uint8), r


def write_video(frames, out, fps=30):
    import imageio.v2 as imageio
    out = str(out); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if out.endswith(".gif"):
        imageio.mimsave(out, list(frames[::2]), duration=2.0 / fps, loop=0)
    else:
        imageio.mimsave(out, list(frames), fps=fps, codec="libx264", quality=7, macro_block_size=8)
    return out


def render_episode(body, skill, out, **kw):
    fps = kw.get("fps", 30)
    frames, r = render_frames(body, skill, **kw)
    r["video"] = write_video(frames, out, fps=fps); r["frames"] = int(len(frames))
    return r


def montage(clip_paths, out, fps=30, max_s=6.0):
    """Concatenate rendered clip files, each evenly subsampled to at most max_s seconds, streaming (constant memory)."""
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(os.path.abspath(str(out))), exist_ok=True)
    w = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=7, macro_block_size=8)
    total = 0
    try:
        for cp in clip_paths:
            rd = imageio.get_reader(str(cp)); n = rd.count_frames(); rd.close()
            keep = int(max_s * fps); idx = set(np.linspace(0, n - 1, keep).astype(int).tolist()) if n > keep else set(range(n))
            rd = imageio.get_reader(str(cp))
            for i, f in enumerate(rd):
                if i in idx: w.append_data(f); total += 1
            rd.close()
    finally:
        w.close()
    return str(out), total / fps
