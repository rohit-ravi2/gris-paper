"""Re-simulate a scored trial and write an h264 clip. Rendering is not part of the score."""
import os
import subprocess
import tempfile

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 720, 480, 30


def frames_to_mp4(frames, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="balance_frames_")
    try:
        for i, im in enumerate(frames):
            im.save(os.path.join(tmp, f"f{i:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
             os.path.join(tmp, "f%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "23", path],
            check=True)
    finally:
        subprocess.run(["rm", "-rf", tmp], check=False)
    return path


def clip(model, qtrace, dt_q, path, title, caption):
    """qtrace is qpos at dt_q. The camera stays beside the start pose."""
    m = model
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
    rd = mujoco.Renderer(m, H, W)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.6
    cam.azimuth = 90
    cam.elevation = -8
    if len(qtrace):
        cam.lookat[:] = [float(qtrace[0][0]), float(qtrace[0][1]), 0.7]
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    frames = []
    if len(qtrace) == 0:
        return None
    for i, q in enumerate(qtrace):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        rd.update_scene(d, camera=cam)
        im = Image.fromarray(rd.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 44], fill=(10, 16, 26))
        dr.text((12, 6), title, fill=(240, 244, 250), font=font)
        dr.text((12, 26), caption, fill=(180, 196, 214), font=font)
        dr.rectangle([0, H - 24, W, H], fill=(10, 16, 26))
        dr.text((12, H - 20), f"t = {i * dt_q:.2f} s", fill=(255, 214, 140), font=font)
        frames.append(im)
    rd.close()
    return frames_to_mp4(frames, path)
