"""L1 evidence clips: one gb1 row or ladder rung under a named controller, offscreen render at 30 fps.
Usage: PYTHONPATH=src python -m ubal.render_cmp <row_id> <v51|flags> [dt]  → results/unified/renders/l1/<id>_<ctl>_<dt>.mp4"""
import json, os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio
import wbc.grid as Gm
from wbc.run import rollout, make
from ufall.decide import row_of
from ubal.margin_policy import MarginPolicy
from ubal.margin_v6 import MarginV6
from movement_law.paths import RESULTS

def render(rid, ctl, dt=1e-3):
    row = row_of(rid); sit = Gm._situation(row); P = json.loads(Gm.PREREG.read_text())
    st = (lambda c, S, f: MarginPolicy(c, S, f, sit)) if ctl == "v51" else (lambda c, S, f: MarginV6(c, S, f, sit, flags=ctl))
    r = rollout("G1", dt=dt, T=P["horizon_s"], push=row["push"], t_push=P["t_push_s"], cond=sit, stepper=st, record_q=True)
    S, facts, R, _ = make("G1", dt, sit); m = S["m"]; d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.distance = 2.6; cam.elevation = -12; cam.azimuth = 135
    out = RESULTS / "unified" / "renders" / "l1"; out.mkdir(parents=True, exist_ok=True)
    path = out / f"{rid}_{ctl.replace(',', '+')}_{dt:g}.mp4"
    with imageio.get_writer(path, fps=30, codec="libx264", quality=7) as w:
        for q in r["q"]:
            d.qpos[:] = q; mujoco.mj_forward(m, d); cam.lookat[:] = d.subtree_com[0]; ren.update_scene(d, cam); w.append_data(ren.render())
    print("RENDER", path.name, "verdict", r["ok"], r["reason"], "frames", len(r["q"]), flush=True)

if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3)
