"""Cinematic render (2026-10-26) of a research-loop grasp run from a replayed capture (cinematic_capture_lab.py; kinematic replay of
the recorded qpos, nothing re-simulated). 1280x720: wide shot, slow-motion close-up of descent + close + lift, hold fast forward, shake.
usage: python cinematic_lab.py <construction> <obj> <cond> "<object label>" "<value line>" "<validity line>" [FAIL label]"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from engine import cinematic as C
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
cons, obj, key, label, value, valid = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]; seed = 0
fail = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] else None
cache = f"{ROOT}/results/demo/cinematic/cache/lab_{cons}_{obj}_{key}"; OUT = f"{ROOT}/results/demo/cinematic/hands/lab_constructions"; os.makedirs(OUT, exist_ok=True)
info = json.load(open(cache + ".json")); D = np.load(cache + ".npz"); Q, T = D["Q"], D["t"]
st = C.Studio(cache + ".mjb", fog=(6.0, 30.0)); m = st.m
oa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")])
P = Q[:, oa:oa + 3]; hb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link"); dk = mujoco.MjData(m)
Hp = []
for q in Q: dk.qpos[:] = q; mujoco.mj_kinematics(m, dk); Hp.append(dk.xpos[hb].copy())
Hp = np.array(Hp); F = 0.5*(P + Hp) if fail else P            # failure: frame between hand and object (the object leaves the hand)
k = 25; Fs = np.array([F[max(0, i - k):i + k + 1].mean(0) for i in range(len(F))])
def focus(t): return C.track_q(Fs, T, t) + np.array([0, 0, 0.03])
TORSO = np.array([0.12, -0.10, 0.92])
task = f"Unitree G1 + Dex3 hand (stock MuJoCo Menagerie)  ·  held-out object: {label}"
chips = [f"construction {cons}, frozen before testing, z = 0, no per-object setting",
         ("fingers at declared rating · arm IK re-solved on the moving body · opening from hand clearance" if cons == "pinch_v2"
          else "fingers capped at 0.6 rating · arm IK on the settled stance · fixed 10 mm opening"),
         "no weld: held by contact friction", "10 ms actuator lag", "contact: condim 4, mu 0.8, solref 0.004", f"condition {key}"]
AZ, EL, DIST = 80, -10, 0.42
def compose(img, t, fac, shot):
    im = C.finish(img); im = C.badge(im, fac, t, extra=shot)
    im = C.title(im, f"Held-out shape · {cons}", f"{obj}  ·  replay of the scored run at 1 ms (matches the lab card at 1 ms and 0.5 ms)")
    if fail: im = C.note(im, fail, (40, 100))
    return C.lower_third(im, task, value, valid, chips, scale=0.78)
if False:
    t, az, el, dist = map(float, sys.argv[8:12]); st.set(C.track_q(Q, T, t)); f = focus(t) if dist < 1 else TORSO
    compose(st.frame(f, dist, az, el), t, 1.0, "still").convert("RGB").save(f"{OUT}/{obj}_still_t{t:.1f}.png"); sys.exit()
t_end = float(T[-1]); w = C.Writer(f"{OUT}/{cons}_{obj}_{key}{'_FAILURE' if fail else ''}.mp4")
for t, fac in C.timeline(2.8, base=1.0):
    st.set(C.track_q(Q, T, t)); w.add(compose(st.frame(TORSO, 2.0, 150, -15, key_target=TORSO), t, fac, "wide"))
for t, fac in C.timeline(t_end, windows=[(3.0, 4.6, 0.2), (5.7, 8.6, 4.0), (8.7, 10.7, 0.5)], base=1.0, t_start=2.8):
    st.set(C.track_q(Q, T, t)); f = focus(t); az = AZ - 10 + 20*(t - 2.8)/(t_end - 2.8)
    w.add(compose(st.frame(f, DIST, az, EL, key_target=f), t, fac, "close-up"))
for t, fac in C.timeline(t_end, base=1.0, t_start=8.5):
    st.set(C.track_q(Q, T, t)); w.add(compose(st.frame(TORSO, 1.6, 120, -12, key_target=TORSO), t, fac, "wide"))
print("wrote", w.close())
