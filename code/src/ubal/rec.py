"""Clip helpers shared by the evidence renders: a 30 fps qpos recorder (opt-in through REC_NPZ in the L4 runners) and
one renderer for a qpos sequence. The clips are replays of the stored simulation; nothing is re-simulated at draw time."""
import json
import os

import numpy as np

FPS = 30


class Recorder:
    """Collect qpos every 1/FPS of simulated time; save as an npz with the scene description."""

    def __init__(self, dt, meta=None):
        self.every = max(1, int(round(1.0 / FPS / dt)))
        self.dt = float(dt)
        self.q, self.t = [], []
        self.meta = dict(meta or {})

    def step(self, d, s, t):
        if s % self.every == 0:
            self.q.append(d.qpos.copy())
            self.t.append(float(t))

    def save(self, path, **extra):
        meta = dict(self.meta, dt=self.dt, **extra)
        np.savez(path, q=np.asarray(self.q), t=np.asarray(self.t), meta=json.dumps(meta, default=str))
        return path


def render_q(m, qs, out, fps=FPS, azimuth=135, elevation=-12, distance=2.6, size=(480, 640), follow=True, lookat=None):
    """Draw a qpos sequence on the model's scene to an h264 mp4 (offscreen EGL). The camera tracks the COM by default."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import imageio
    d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, *size)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth
    with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=7) as w:
        for q in qs:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            if follow:
                cam.lookat[:] = d.subtree_com[0]
            elif lookat is not None:
                cam.lookat[:] = lookat
            ren.update_scene(d, cam)
            w.append_data(ren.render())
    return out


def render_npz(npz, out, **cam):
    """Render a Recorder npz: the scene is rebuilt from the saved robot/dt/situation (G1 flat ground for the L4 runners)."""
    from wbc.run import make
    z = np.load(npz, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    S, facts, R, ctl = make(meta.get("robot", "G1"), float(meta["dt"]), meta.get("sit") or {})
    render_q(S["m"], z["q"], out, **cam)
    return meta


if __name__ == "__main__":
    import sys
    kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[3:])}
    print("RENDER", sys.argv[2], json.dumps(render_npz(sys.argv[1], sys.argv[2], **kw)))


def montage(m, qs, out, ts, fps=FPS, azimuth=120, elevation=-15, distance=2.4, size=(640, 480), labels=None, scale=0.5):
    """A contact sheet of frames at the given times (s) from a qpos sequence."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from PIL import Image, ImageDraw
    d = mujoco.MjData(m); ren = mujoco.Renderer(m, size[1], size[0]); cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth
    W, H = int(size[0] * scale), int(size[1] * scale)
    sheet = Image.new("RGB", (W * len(ts), H + 18), "white"); dr = ImageDraw.Draw(sheet)
    for j, t in enumerate(ts):
        i = min(len(qs) - 1, int(t * fps)); d.qpos[:] = qs[i]; mujoco.mj_forward(m, d); cam.lookat[:] = d.subtree_com[0]; ren.update_scene(d, cam)
        sheet.paste(Image.fromarray(ren.render()).resize((W, H)), (j * W, 18))
        dr.text((j * W + 4, 2), (labels[j] if labels else f"t={t:.1f}s z={float(d.subtree_com[0][2]):.2f}"), fill="black")
    sheet.save(out)
    return out


def montage_npz(npz, out, ts, **cam):
    from wbc.run import make
    z = np.load(npz, allow_pickle=False); meta = json.loads(str(z["meta"]))
    S, facts, R, ctl = make(meta.get("robot", "G1"), float(meta["dt"]), meta.get("sit") or {})
    return montage(S["m"], z["q"], out, ts, **cam)
