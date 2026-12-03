"""Cinematic render (2026-10-21) of H2 precision pinch from the replayed capture (cinematic_capture_h2.py; kinematic replay of
the recorded qpos, nothing re-simulated). 1280x720: wide establishing shot, slow-motion close-up of the pinch, lift, hold
(fast forward) and wrist shake, then a wide shot of the shake. usage: python cinematic_h2.py cube3|pen [still t az el dist]"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from engine import cinematic as C
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
obj = sys.argv[1]; cache = f"{ROOT}/results/demo/cinematic/cache/h2_{obj}"; OUT = f"{ROOT}/results/demo/cinematic/hands/H2_precision_pinch"
info = json.load(open(cache + ".json")); D = np.load(cache + ".npz"); Q, T = D["Q"], D["t"]
st = C.Studio(cache + ".mjb", fog=(6.0, 30.0)); m = st.m
oa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")])
P = Q[:, oa:oa + 3]; k = 25; Ps = np.array([P[max(0, i - k):i + k + 1].mean(0) for i in range(len(P))])   # smoothed object track for the camera
def focus(t): return C.track_q(Ps, T, t) + np.array([0, 0, 0.035])
TORSO = np.array([0.12, -0.10, 0.92])
chk = info["check"]; r1, r5 = chk["0.001"]["replay"], chk["0.0005"]["replay"]
if obj == "cube3":
    task = "Unitree G1 + Dex3 hand (stock MuJoCo Menagerie)  ·  precision pinch: 3 cm cube, 60 g"
    value = f"lifted {100*r1['lift']:.1f} cm  ·  slip {1000*r1['slip']:.1f} mm through 3 s hold + 2 Hz wrist shake"
    valid = "valid at both time steps (1 ms and 0.5 ms)  ·  robust, verified: 4/4 + 3/3 + 9/9 fresh perturbations pass at both dt"
    chips = ["no weld: held by contact friction", "thumb-index pinch (index_1 + thumb_2)", f"grip cap {r1['grip_frac']:.2f} x rated 1.4 N m",
             "10 ms actuator lag", "contact: condim 4, mu 0.8, solref 0.004"]
    fail = None
else:
    task = "Unitree G1 + Dex3 hand (stock MuJoCo Menagerie)  ·  tripod pinch: pen 1 x 14 cm, 15 g"
    value = f"lifted {100*r1['lift']:.1f} cm  ·  slip {1000*r1['slip']:.1f} mm (nominal run)"
    valid = "nominal valid at both time steps (1 ms and 0.5 ms)  ·  robustness FAILED verification: 2/3 on held-out V1-V3"
    chips = ["no weld: held by contact friction", "tripod: index_1 + middle_1 + thumb_2", "seeded pass rate 12/21 (P/V x 3 seeds)", "robustness OPEN",
             "10 ms actuator lag", "contact: condim 4, mu 0.8, solref 0.004"]
    fail = "ROBUSTNESS NOT VERIFIED (FAILURE)"
AZ, EL, DIST = (80, -8, 0.36) if obj == "cube3" else (80, -10, 0.45)
def compose(img, t, fac, shot):
    im = C.finish(img); im = C.badge(im, fac, t, extra=shot)
    im = C.title(im, "H2 precision pinch", f"{obj}  ·  replay of the stored nominal run at 1 ms (replayed = stored lift and slip)")
    if fail: im = C.note(im, fail, (40, 100))
    return C.lower_third(im, task, value, valid, chips, scale=0.78)
if len(sys.argv) > 2:      # still for camera checks
    t, az, el, dist = map(float, sys.argv[2:6]); st.set(C.track_q(Q, T, t)); f = focus(t) if dist < 1 else TORSO
    compose(st.frame(f, dist, az, el), t, 1.0, "still").convert("RGB").save(f"{OUT}/{obj}_still_t{t:.1f}.png"); sys.exit()
t_end = float(T[-1]); w = C.Writer(f"{OUT}/H2_{obj}_pinch_cinematic.mp4")
# shot 1: wide, real time, reach and pre-shape
for t, fac in C.timeline(2.8, base=1.0):
    st.set(C.track_q(Q, T, t)); w.add(compose(st.frame(TORSO, 2.0, 150, -15, key_target=TORSO), t, fac, "wide"))
# shot 2: close-up; descend + close + lift onset in slow motion, hold fast forward, shake at half speed
for i, (t, fac) in enumerate(C.timeline(t_end, windows=[(3.0, 4.6, 0.2), (5.7, 8.6, 4.0), (8.7, 10.7, 0.5)], base=1.0, t_start=2.8)):
    st.set(C.track_q(Q, T, t)); f = focus(t); az = AZ - 10 + 20*(t - 2.8)/(t_end - 2.8)
    w.add(compose(st.frame(f, DIST, az, EL, key_target=f), t, fac, "close-up"))
# shot 3: wide, real time, the shake
for t, fac in C.timeline(t_end, base=1.0, t_start=8.5):
    st.set(C.track_q(Q, T, t)); w.add(compose(st.frame(TORSO, 1.6, 120, -12, key_target=TORSO), t, fac, "wide"))
print("wrote", w.close())
