"""Render the G1 scoreboard-v4 failures (1 ms) as h264 clips. Each clip is a re-simulation with the v4 executor;
the script checks that the re-run reproduces the scored outcome (reason and end time) before keeping the clip.

Usage: python -m ubal.render_failures            (stage 1, CPU: re-simulate, verify, save traces)
       MUJOCO_GL=egl flock /tmp/gpu-8gb.lock python -m ubal.render_failures render   (stage 2: draw)
Output: results/unified/renders/failures_v4/<set>_<id>_G1_1ms.mp4 and index.json
"""
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "u6")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402
import wbc.grid as Gm  # noqa: E402
from wbc.run import rollout, make  # noqa: E402
from ubal.stepper import UStepper  # noqa: E402
from balance_law.render import clip  # noqa: E402

SCORED = RESULTS / "unified" / "j2" / "0e3c568f46c9_u6"
OUT = RESULTS / "unified" / "renders" / "failures_v4"


def describe(row):
    f, dur, dvec = row["push"]
    ang = np.degrees(np.arctan2(dvec[1], dvec[0]))
    dirn = {0: "forward", 180: "backward", -180: "backward", 90: "to the left", -90: "to the right"}.get(int(round(ang)), f"at {ang:.0f}°")
    extra = []
    if row.get("friction"):
        extra.append(f"friction {row['friction']}")
    if row.get("narrow_x"):
        extra.append(f"{row['narrow_x'] * 100:.0f} cm strip")
    if row.get("rail") is True:
        extra.append("rail in reach")
    return f"{f:.0f} N {dirn} for {dur:.2f} s" + ("" if not extra else ", " + ", ".join(extra)), abs(dvec[1]) > abs(dvec[0])


def render_all():
    """Stage 2: rebuild each situation's plant (CPU) and draw the saved traces (GPU, inside the lock)."""
    for npz in sorted(OUT.glob("*.npz")):
        z = np.load(npz, allow_pickle=False)
        row = json.loads(str(z["row"]))
        plant = make(row["robot"], 1e-3, Gm._situation(row))
        out = npz.with_suffix(".mp4")
        cap = str(z["cap"]).replace(" 1 steps", " 1 step")
        _clip(plant[0]["m"], z["q"], float(z["dt_q"]), str(out), str(z["title"]), cap, float(z["azimuth"]))
        print("MP4", out.name, flush=True)


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "render":
        return render_all()
    OUT.mkdir(parents=True, exist_ok=True)
    P = json.loads(Gm.PREREG.read_text())
    todo, _ = Gm.rows("all")
    index = []
    for row in todo:
        key = f"{row['set']}_{row['id']}_{row['robot']}_0.001"
        scored = json.loads((SCORED / f"{key}.json").read_text())
        scored2 = json.loads((SCORED / f"{key[:-5]}0.0005.json").read_text())
        if scored["ok"] and scored2["ok"]:
            continue
        sit = Gm._situation(row)
        plant = make(row["robot"], 1e-3, sit)
        r = rollout(row["robot"], dt=1e-3, T=P["horizon_s"], push=row["push"], t_push=P["t_push_s"], cond=sit,
                    stepper=lambda c, S, f: UStepper(c, S, f, sit), plant=plant, record_q=True)
        same = (r["reason"] == scored["reason"]) and abs(r["t_end"] - scored["t_end"]) < 1e-6
        text, lateral = describe(row)
        verdict = {"TIPPED": "tips over", "COLLAPSED": "collapses", "NOT_QUIET": "still moving at 2.5 s",
                   None: "stands"}[r["reason"]]
        title = f"Unitree G1 · {row['id']} · {text}"
        cap = f"1 ms · {verdict} · {r['n_steps']} steps · simulation (MuJoCo)"
        path = OUT / f"{row['set']}_{row['id']}_G1_1ms.mp4"
        if not same:
            print("MISMATCH", key, r["reason"], r["t_end"], "scored", scored["reason"], scored["t_end"], flush=True)
            continue
        # stage 1 (CPU, no lock): save the verified trace; stage 2 renders it under the GPU lock
        np.savez(path.with_suffix(".npz"), q=r["q"], dt_q=r["dt_q"], title=title, cap=cap,
                 azimuth=180 if lateral else 90, row=json.dumps(row))
        index.append(dict(key=key, id=row["id"], set=row["set"], push=row["push"], situation=sit, reason=r["reason"],
                          reason_0p5ms=scored2["reason"], t_end=r["t_end"], n_steps=r["n_steps"],
                          clip=str(path.relative_to(RESULTS.parent)), replay_matches_score=same))
        print("CLIP", path.name, r["reason"], r["t_end"], flush=True)
    (OUT / "index.json").write_text(json.dumps(index, indent=1, default=float))


def _clip(m, q, dt_q, path, title, cap, azimuth):
    import balance_law.render as BR
    from PIL import Image, ImageDraw, ImageFont
    W, H = BR.W, BR.H
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
    rd = mujoco.Renderer(m, H, W)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 3.0, azimuth, -10
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except Exception:
        font = ImageFont.load_default()
    frames = []
    for i, qq in enumerate(q):
        d.qpos[:] = qq
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [0.5 * (float(q[0][0]) + float(qq[0])), 0.5 * (float(q[0][1]) + float(qq[1])), 0.6]
        rd.update_scene(d, camera=cam)
        im = Image.fromarray(rd.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 46], fill=(10, 16, 26))
        dr.text((12, 5), title, fill=(240, 244, 250), font=font)
        dr.text((12, 26), cap, fill=(180, 196, 214), font=font)
        dr.rectangle([0, H - 24, W, H], fill=(10, 16, 26))
        t = i * dt_q
        dr.text((12, H - 21), f"t = {t:.2f} s" + ("   push" if 0.5 <= t < 0.5 + 0.2 else ""), fill=(255, 214, 140), font=font)
        frames.append(im)
    rd.close()
    return BR.frames_to_mp4(frames, path)


if __name__ == "__main__":
    main()
