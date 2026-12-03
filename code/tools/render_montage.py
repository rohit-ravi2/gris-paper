#!/usr/bin/env python3
"""Engineering montage: render a list of (body, skill) dev episodes offscreen and concatenate the ones whose goal was met.
Not evidence, not a certificate, not a graded run (one nominal dev episode per cell, seed 0, dt 1 ms).
usage: MUJOCO_GL=egl PYTHONPATH=src python tools/render_montage.py OUTDIR [--max-s 5]"""
import argparse, json, os, sys, time
os.environ.setdefault("MUJOCO_GL", "egl")
if os.environ["MUJOCO_GL"] == "disable": os.environ["MUJOCO_GL"] = "egl"
from movement_law.render import render_frames, write_video, montage

CELLS = [  # (body, skill, params, camera kw) across forms
    ("franka_emika_panda", "unstack", {}, {}),
    ("trossen_vx300s", "reach_around", {}, {}),
    ("boston_dynamics_spot_arm", "pick_place_legged", {}, {"zoom": 0.8}),
    ("boston_dynamics_spot_arm", "stack_legged", {}, {"zoom": 0.8}),
    ("skydio_x2", "waypoints", {}, {"zoom": 1.4, "elevation": -30.0}),
    ("stanford_tidybot", "mm_pick_place", {}, {}),
    ("unitree_go2", "body_tilt", {}, {"zoom": 0.9}),
    ("booster_t1", "stand_push", {}, {"zoom": 0.9}),
    ("aloha", "reach_dual", {}, {}),
    ("leap_hand_right", "finger_press", {}, {"zoom": 0.7}),
    ("toy_diffdrive", "drive_path", {}, {"zoom": 1.5, "elevation": -45.0}),
    ("toy_quadrotor", "orbit", {}, {"zoom": 1.5}),
]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--max-s", type=float, default=5.0); ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--only", nargs="*"); ap.add_argument("--from-clips", action="store_true", help="skip rendering; montage the clip files already in OUT (montage_log.json order)")
    a = ap.parse_args()
    if a.from_clips:
        log = json.load(open(os.path.join(a.out, "montage_log.json"))) if os.path.exists(os.path.join(a.out, "montage_log.json")) else [dict(body=b, skill=s, ok=True) for b, s, _, _ in CELLS]
        clips = [os.path.join(a.out, f"{r['body']}__{r['skill']}.mp4") for r in log if r.get("ok") and os.path.exists(os.path.join(a.out, f"{r['body']}__{r['skill']}.mp4"))]
        p, sec = montage(clips, os.path.join(a.out, "montage.mp4"), fps=a.fps, max_s=a.max_s); print("montage", p, "clips", len(clips), "seconds", round(sec, 1)); return 0
    os.makedirs(a.out, exist_ok=True); clips, log = [], []
    for body, skill, params, cam in CELLS:
        if a.only and f"{body}:{skill}" not in a.only: continue
        t0 = time.time()
        try:
            fr, r = render_frames(body, skill, params, fps=a.fps, **cam)
            row = dict(body=body, skill=skill, ok=r["ok"], frames=len(fr), reasons=r.get("reasons", [])[:2], wall_s=round(time.time() - t0, 1))
            cp = write_video(fr, os.path.join(a.out, f"{body}__{skill}.mp4"), fps=a.fps); del fr
            if r["ok"]: clips.append(cp)
        except Exception as ex:
            row = dict(body=body, skill=skill, ok=False, error=f"{type(ex).__name__}: {ex}"[:300], wall_s=round(time.time() - t0, 1))
        log.append(row); print(json.dumps(row), flush=True)
    if clips:
        p, sec = montage(clips, os.path.join(a.out, "montage.mp4"), fps=a.fps, max_s=a.max_s)
        print("montage", p, "clips", len(clips), "seconds", round(sec, 1))
    json.dump(log, open(os.path.join(a.out, "montage_log.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
