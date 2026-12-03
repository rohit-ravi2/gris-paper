"""Side-by-side render, healthy vs damaged (track B). Kinematic replay of recorded 1 ms traces (qpos every 4 ms); nothing steps physics.
usage: python engine/damage_render.py <out.mp4> <left trace.npz> <left label> <left sub> <right trace.npz> <right label> <right sub> <case> [t_max]
The damaged joint's link is tinted red on the right panel. 1280x720 (two 640x720 panels), 30 fps, real time."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from PIL import Image
import branch_i as BI
from engine import cinematic as K

LINK = {"knee_lock": ("left_knee_link",), "ankle_dead": ("left_ankle_pitch_link", "left_ankle_roll_link"), "hip30": ("left_hip_pitch_link",)}
WHAT = {"knee_lock": "left knee locked at 0.3 rad, motor off", "ankle_dead": "left ankle-pitch motor dead (passive, damping 2 N m s/rad)",
        "hip30": "left hip-pitch torque at 30 % (26.4 of 88 N m)"}


def panel(path):
    Z = np.load(path); return Z["t"], Z["qpos"], Z["com"]


def main(out, lp, ll, ls, rp, rl, rs, case, t_max=None):
    mj = BI.ROBOTS["G1"]["mjcf"]; PW = K.W//2
    A, B = K.Studio(mj, w=PW, h=K.H, fog=(14.0, 60.0)), K.Studio(mj, w=PW, h=K.H, fog=(14.0, 60.0))
    for bn in LINK[case]:
        b = mujoco.mj_name2id(B.m, mujoco.mjtObj.mjOBJ_BODY, bn)
        for g in range(B.m.ngeom):
            if B.m.geom_bodyid[g] == b: B.m.geom_rgba[g] = [0.85, 0.15, 0.12, 1.0]; B.m.geom_matid[g] = -1
    TL, QL, CL = panel(lp); TR, QR, CR = panel(rp)
    t_end = max(TL[-1], TR[-1]) if t_max is None else min(float(t_max), max(TL[-1], TR[-1]))
    Wr = K.Writer(out); n = int(t_end*K.FPS) + 1; still = None
    for i in range(n):
        t = i/K.FPS; ims = []
        for S_, T_, Q_, C_, lab, sub, done in ((A, TL, QL, CL, ll, ls, t > TL[-1]), (B, TR, QR, CR, rl, rs, t > TR[-1])):
            tt = min(t, T_[-1]); S_.set(K.track_q(Q_, T_, tt)); c = K.track_q(C_, T_, tt)
            img = S_.frame([c[0], c[1]*0.5, 0.62], 2.9, 125.0, -10.0, key_target=[c[0], c[1], 0.8])
            im = K.finish(img); im = K.title(im, lab, sub, scale=0.62)
            if done: im = K.note(im, f"run ended t = {T_[-1]:.2f} s (fall detector); pose held", (20, 640), color=K.WARN, size=15)
            ims.append(im)
        fr = Image.new("RGBA", (K.W, K.H)); fr.paste(ims[0], (0, 0)); fr.paste(ims[1], (PW, 0))
        fr = K.note(fr, "WHAT-IF: JOINT FAILURE  ·  " + WHAT[case] + "  ·  stock G1, 10 ms lag, published ratings", (20, 680), color=K.ACC, size=15)
        fr = K.note(fr, f"t = {t:4.1f} s  (real time)", (K.W - 200, 680), color=K.SUB, size=15)
        Wr.add(fr, hold=30 if i == 0 else 1)
        if still is None and t >= min(3.0, 0.6*t_end): still = fr
    Wr.add(fr, hold=45); o, d = Wr.close(); (still or fr).convert("RGB").save(out.replace(".mp4", ".jpg"), quality=88); print(o, f"{d:.1f} s")


if __name__ == "__main__":
    a = sys.argv[1:]; main(*a[:8], t_max=(float(a[8]) if len(a) > 8 else None))
