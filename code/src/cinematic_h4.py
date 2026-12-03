"""Cinematic render (2026-10-21) of H4 pen drawing from the replayed capture (cinematic_capture_h4.py; kinematic replay of the
recorded qpos, nothing re-simulated; the ink is the recorded pen-tip/paper contact points). 1280x720: wide establishing shot,
slow-motion close-up of the tripod pick from the holder, close-up of the line (slow motion at touchdown), transfer, close-up
of the circle, closing wide shot and a top view of the drawn paper.  usage: python cinematic_h4.py [still t az el dist]"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from engine import cinematic as C
from engine.pen_drawing import TIP_C
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
cache = f"{ROOT}/results/demo/cinematic/cache/h4_pen"; OUT = f"{ROOT}/results/demo/cinematic/hands/H4_pen_drawing"
D = np.load(cache + ".npz"); Q, T = D["Q"], D["t"]; INK = [D["ink0"], D["ink1"]]
c1, c5 = json.load(open(cache + "_0.001.json")), json.load(open(cache + "_0.0005.json"))
assert c1["match"] and c5["match"], "replay must equal the stored verified rows"
r1, r5 = c1["replay"], c5["replay"]
_sm = C.studio_model
def studio_model(path, fog=(8.0, 40.0)):                 # tighter shadow map: the 0.5 mm paper showed shadow acne at 4096 / default clip
    m = _sm(path, fog); m.vis.quality.shadowsize = 8192; m.vis.map.shadowclip = 0.25; m.vis.map.shadowscale = 0.4; return m
C.studio_model = studio_model
st = C.Studio(cache + ".mjb", fog=(6.0, 30.0)); m = st.m
ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
def tip(): return st.d.xpos[ob] - st.d.xmat[ob].reshape(3, 3)[:, 2]*TIP_C
INK_RGBA = (0.05, 0.12, 0.55, 1.0)
def ink(t):
    g = []
    for a in INK:
        for row in a[(a[:, 0] <= t)][::3]: g.append(("sphere", row[1:4] + np.array([0, 0, 0.0002]), [0.0008, 0, 0], INK_RGBA))
    return g
PAPER = np.array([0.30, -0.24, 0.8205]); TORSO = np.array([0.10, -0.12, 0.92]); HOLDER = np.array([0.22, -0.40, 0.90])
task = "Unitree G1 + Dex3 hand (stock Menagerie)  ·  pen drawing: 10 cm line + 6 cm circle at 1-3 N, pen picked from a holder"
value = (f"path RMS: line {r1['line_rms']:.3f}/{r5['line_rms']:.3f} mm  ·  circle {r1['circle_rms']:.3f}/{r5['circle_rms']:.3f} mm  ·  "
         f"1-3 N: {100*r1['circle_band']:.0f}/{100*r5['circle_band']:.0f} %")
valid = f"1 / 0.5 ms values  ·  pen slip in hand {r1['slip_mm']:.2f}/{r5['slip_mm']:.2f} mm  ·  valid at both time steps (seed 0; 2 of 3 seeds)  ·  ROBUSTNESS FAILURE: 0/12 perturbations pass at both dt"
chips = ["no weld: held by contact friction", "tripod grasp, spec scaffold, z = 0 (no search)", "grip 0.79 x rated (1.11 N m)",
         "10 ms actuator lag", "contact: condim 4, mu 0.8, solref 0.004", "touchdown peaks 5-6 N (band share, not a bound)"]
def compose(img, t, fac, shot):
    im = C.finish(img); im = C.badge(im, fac, t, extra=shot)
    im = C.title(im, "H4 pen drawing", "replay of the verified nominal run at 1 ms (replayed = stored RMS, force band, slip); ink = recorded tip contacts")
    return C.lower_third(im, task, value, valid, chips, scale=0.74)
def shot(t, f, dist, az, el, kt=None):
    st.set(C.track_q(Q, T, t)); return st.frame(f, dist, az, el, geoms=ink(t), key_target=f if kt is None else kt)
def tipf(t): st.set(C.track_q(Q, T, t)); return tip()
AZ_D, EL_D, D_D = 20, -35, 0.26      # drawing close-up: behind-right of the hand, the ink stays visible
if len(sys.argv) > 1:
    t, az, el, dist = map(float, sys.argv[1:5]); f = TORSO if dist > 1 else (PAPER if dist > 0.4 else tipf(t))
    compose(shot(t, f, dist, az, el), t, 1.0, "still").convert("RGB").save(f"{OUT}/still_t{t:.1f}_az{az:g}_el{el:g}_d{dist:g}.png"); sys.exit()
w = C.Writer(f"{OUT}/H4_pen_drawing_cinematic.mp4"); t_end = float(T[-1])
for t, fac in C.timeline(4.0, base=1.0, t_start=0.5):                                    # 1 wide: stand, reach
    w.add(compose(shot(t, TORSO, 1.7, 150, -18), t, fac, "wide"))
for t, fac in C.timeline(9.5, windows=[(4.2, 7.0, 0.35)], base=1.0, t_start=4.0):          # 2 tripod pick from holder
    f = (1 - min(1, max(0, t - 7.5)/2))*HOLDER + min(1, max(0, t - 7.5)/2)*PAPER
    w.add(compose(shot(t, f, 0.36 + 0.1*min(1, max(0, t - 7.5)/2), 190 + 30*(t - 4)/5.5, -20, kt=f), t, fac, "close-up, pick"))
for t, fac in C.timeline(17.0, windows=[(12.1, 13.0, 0.25), (13.0, 16.5, 1.0)], base=1.5, t_start=9.5):   # 3 line
    f = tipf(t) + np.array([0, 0, 0.02])
    w.add(compose(shot(t, f, D_D, AZ_D + 15*(t - 9.5)/7.5, EL_D), t, fac, "close-up, line"))
for t, fac in C.timeline(21.4, base=2.0, t_start=17.0):                                  # 4 transfer
    w.add(compose(shot(t, PAPER, 0.45, 35 - 5*(t - 17)/4.4, -40), t, fac, "transfer"))
for t, fac in C.timeline(29.4, windows=[(21.3, 22.0, 0.25)], base=1.0, t_start=21.4):      # 5 circle
    f = tipf(t) + np.array([0, 0, 0.02])
    w.add(compose(shot(t, f, D_D, 30 + 15*(t - 21.4)/8, EL_D), t, fac, "close-up, circle"))
for t, fac in C.timeline(t_end, base=1.0, t_start=29.4):                                  # 6 wide closing
    w.add(compose(shot(t, TORSO, 1.5, 135, -20), t, fac, "wide"))
im = compose(shot(t_end, PAPER + np.array([0, 0, 0.02]), 0.38, 30, -45), t_end, 1.0, "drawn path (recorded tip contacts)")
w.add(im, hold=int(3*C.FPS)); print("wrote", w.close())
