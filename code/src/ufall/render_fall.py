"""L2 evidence clips: one gb1 row under the promoted balance controller, handed at the time-budget commit to a fall mode
(the derived tuck or a library fall), rendered offscreen at 30 fps, plus a 6-frame montage.
Usage: PYTHONPATH=src FALL_COMMIT=time python -m ufall.render_fall <row_id> <tuck_early|lib:D015> [dt]
  → results/unified/renders/l2/<id>_<mode>_<dt>.mp4 and .png"""
import json, os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("FALL_COMMIT", "time")
import numpy as np, mujoco, imageio
import wbc.grid as Gm
from wbc.run import make
from ufall.decide import row_of
from ufall.harness import fall_trial, FallMode
from ubal.margin_v6 import MarginV6
from movement_law.paths import RESULTS

FPS = 30


class Rec:
    """Records qpos at FPS from every control tick, whichever controller is active."""
    def __init__(self):
        self.q, self.t, self.k = [], [], -1
        self.t_commit = None

    def tick(self, d, t):
        k = int(t * FPS)
        if k != self.k:
            self.k = k
            self.q.append(d.qpos.copy()); self.t.append(t)


class RecFall:
    def __init__(self, inner, rec, t):
        self.inner, self.rec = inner, rec
        rec.t_commit = t

    def torque(self, d, t):
        self.rec.tick(d, t)
        return self.inner.torque(d, t)

    def touched(self, *a):
        self.inner.touched(*a)


def render(rid, mode, dt=1e-3):
    row = row_of(rid); sit = Gm._situation(row); P = json.loads(Gm.PREREG.read_text())
    rec = Rec()

    class Pol(MarginV6):
        def update(self, d, t):
            rec.tick(d, t)
            return super().update(d, t)

    def factory(R, d, t, ctx):
        if mode.startswith("lib:"):
            from ufall.libfall import LibFall
            inner = LibFall(mode[4:], ctx["S"]["m"], d, R, ctx["facts"]["torso"])
        else:
            inner = FallMode(mode, R, d.qpos[R["qad"]])
        return RecFall(inner, rec, t)

    r = fall_trial(row, sit, dt, mode=mode, policy=lambda c, S, f: Pol(c, S, f, sit, flags="fast,anchor,amomneg"),
                   fall_factory=factory, P=P)
    S, facts, R, _ = make("G1", dt, sit); m = S["m"]; d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.distance = 2.8; cam.elevation = -15; cam.azimuth = 135
    out = RESULTS / "unified" / "renders" / "l2"; out.mkdir(parents=True, exist_ok=True)
    tag = f"{rid}_{mode.replace(':', '-')}_{dt:g}"
    frames = []
    for q in rec.q:
        d.qpos[:] = q; mujoco.mj_forward(m, d); cam.lookat[:] = d.subtree_com[0]; ren.update_scene(d, cam); frames.append(ren.render().copy())
    with imageio.get_writer(out / f"{tag}.mp4", fps=FPS, codec="libx264", quality=7) as w:
        for f in frames:
            w.append_data(f)
    # montage: commit, then five frames through the fall
    tc = rec.t_commit or 0.0
    ts = [tc] + [tc + x for x in (0.15, 0.3, 0.45, 0.7, 1.2)]
    idx = [int(np.argmin(np.abs(np.asarray(rec.t) - t))) for t in ts]
    from PIL import Image, ImageDraw
    W, H = 320, 240
    sheet = Image.new("RGB", (W * len(idx), H + 18), "white"); dr = ImageDraw.Draw(sheet)
    for j, i in enumerate(idx):
        sheet.paste(Image.fromarray(frames[i]).resize((W, H)), (j * W, 18))
        dr.text((j * W + 4, 2), f"t={rec.t[i]:.2f}s" + (" commit" if j == 0 else ""), fill="black")
    sheet.save(out / f"{tag}.png")
    info = dict(id=rid, mode=mode, dt=dt, reason=r.get("reason"), t_commit=r.get("t_commit"), head_hit=r.get("head_hit"),
                worst_bw=r.get("worst_bw"), ke_end=r.get("ke_end"), order=list(r.get("first_contact_speed", {})), frames=len(frames))
    (out / f"{tag}.json").write_text(json.dumps(info, indent=1))
    print("RENDER", json.dumps(info), flush=True)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3)
