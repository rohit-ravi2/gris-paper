"""Cinematic render (2026-10-21) of H1 fingertip pointing from the replayed capture (cinematic_capture_h1fp.py; kinematic replay
of the recorded qpos at 1 ms, nothing re-simulated). 1280x720: wide establishing shot, close-up tracking the right index fingertip
over all 16 touches (transits fast forward, touches real time, first table and first panel touch in slow motion), wide closing shot.
Target markers: 2 cm buttons (declared radius 1 cm), grey-blue = pending, amber = current, green = touched. usage: python cinematic_h1fp.py [still t]"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from engine import cinematic as C
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
cache = f"{ROOT}/results/demo/cinematic/cache/h1fp_dt"; OUT = f"{ROOT}/results/demo/cinematic/hands/H1_fingertip_pointing"
os.makedirs(OUT, exist_ok=True)
i1, i5 = json.load(open(cache + "1.json")), json.load(open(cache + "0.5.json"))
assert i1["match"] and i5["match"], "replay does not match the stored verifier row"
D = np.load(cache + "1.npz"); Q, T, F = D["Q"], D["t"], D["F"]
st = C.Studio(cache + "1.mjb", fog=(6.0, 30.0)); m = st.m; tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_index_tip")
P = np.zeros((len(Q), 3))
for i, q in enumerate(Q): st.set(q); P[i] = st.d.geom_xpos[tip]
k = 15; Ps = np.array([P[max(0, i - k):i + k + 1].mean(0) for i in range(len(P))])     # smoothed tip track for the camera
TO = i1["touches"]; SR = json.load(open(f"{ROOT}/results/hands/H1_fingertip_pointing/verify/r2/nom_dt1ms.json"))["touches"]   # same run (match): t0 for absolute touch-done time
for c, r in zip(TO, SR): assert abs(c["t_contact"] - r["t_contact"]) < 1e-9; c["t_done"] = r["t0"] + r["t_touch"]
T_end = float(T[-1]); TORSO = np.array([0.18, -0.15, 0.92])
RX = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)                               # cylinder axis -> world +x (panel normal)
def markers(t):
    g = []
    for c in TO:
        done = t >= c["t_done"]; act = c["t_contact"] - 1.0 <= t < c["t_done"]
        rgba = (0.25, 0.85, 0.45, 1) if done else ((1.0, 0.75, 0.25, 1) if act else (0.55, 0.62, 0.75, 1))
        x = np.array(c["tgt"], float)
        if c["surf"] == "table": g.append(("cyl", x + [0, 0, 0.0006], [0.010, 0.0005, 0], rgba, None))
        else: g.append(("cyl", x - [0.0006, 0, 0], [0.010, 0.0005, 0], rgba, RX))
    return g
s1, s5 = i1["replay"], i5["replay"]
TASK = "Unitree G1 + Dex3 hand (stock MuJoCo Menagerie)  ·  fingertip pointing: 16 buttons (8 table, 8 vertical panel), right index tip"
VALUE = f"16/16 touches  ·  error max {s1['err_max_mm']:.2f} mm  ·  peak tip force {s1['Fpk']:.2f} N"
VALID = (f"valid at both time steps (1 ms and 0.5 ms; 0.5 ms: max {s5['err_max_mm']:.2f} mm, {s5['Fpk']:.2f} N)  ·  "
         "robustness FAILED verification: 7/10 held-out perturbations (bar 3/4)")
CHIPS = [f"error mean {s1['err_mean_mm']:.2f} mm, target radius 10 mm", "force band 1-3 N (filtered)", "no weld: held by contact friction (pointing: tip-on-surface contact only)", "10 ms actuator lag", "contact: condim 3, mu 1.0, solref 0.010",
         "finger servos stock +-1.4 N m (thumb_0 +-2.45)", "zero stray tip contact", "robustness OPEN"]
def compose(img, t, fac, shot):
    f = float(F[int(np.clip(np.searchsorted(T, t), 0, len(F) - 1))])
    im = C.finish(img); im = C.badge(im, fac, t); im = C.note(im, f"tip force {f:.2f} N", (1280 - 220, 84), color=(255, 226, 170), size=17)
    im = C.title(im, "H1 fingertip pointing", "replay of the verified nominal run at 1 ms (replayed = stored error, force, duration)")
    im = C.note(im, "ROBUSTNESS NOT VERIFIED (FAILURE): nominal valid, 7/10 held-out perturbations", (40, 100))
    return C.lower_third(im, TASK, VALUE, VALID, CHIPS, scale=0.72)
def close(t):
    i = int(np.clip(np.searchsorted(T, t), 0, len(T) - 1)); f = Ps[i]
    h = float(np.clip((t - TO[7]["t_done"] - 3.0)/6.0, 0, 1)); h = h*h*(3 - 2*h)            # table -> panel camera blend during the long transit
    return f, 0.32 + 0.06*h, 72 - 50*h + 6*np.sin(t/9.0), -36 + 26*h
if len(sys.argv) > 2:      # wide closing-shot still
    t = float(sys.argv[1]); st.set(C.track_q(Q, T, t)); compose(st.frame(TORSO + [0.05, 0, 0.05], 1.5, 55, -14, geoms=markers(t), key_target=TORSO), t, 1.0, "wide").convert("RGB").save(f"{OUT}/still_wide3_t{t:.1f}.png"); sys.exit()
if len(sys.argv) > 1:      # stills for camera checks
    t = float(sys.argv[1]); st.set(C.track_q(Q, T, t)); f, d, az, el = close(t)
    compose(st.frame(f, d, az, el, geoms=markers(t), key_target=f), t, 1.0, "close-up").convert("RGB").save(f"{OUT}/still_close_t{t:.1f}.png")
    compose(st.frame(TORSO, 1.9, 140, -14, geoms=markers(t), key_target=TORSO), t, 1.0, "wide").convert("RGB").save(f"{OUT}/still_wide_t{t:.1f}.png"); sys.exit()
w = C.Writer(f"{OUT}/H1_fingertip_pointing_cinematic.mp4")
t_c0 = TO[0]["t_contact"]; p0 = next(c for c in TO if c["surf"] == "panel")
# shot 1: wide, establishing, 3x through the settle and the first transit
for t, fac in C.timeline(t_c0 - 2.0, base=3.0):
    st.set(C.track_q(Q, T, t)); w.add(compose(st.frame(TORSO, 1.9, 140, -14, geoms=markers(t), key_target=TORSO), t, fac, "wide"))
# shot 2: close-up of the tip; transits 6x, every touch real time, first table and first panel touch at 0.25x
win = [(c["t_contact"] - 0.4, c["t_done"] + 0.4, 0.25 if c["i"] in (TO[0]["i"], p0["i"]) else 1.0) for c in TO]
t_last = TO[-1]["t_contact"] - 1.5
for t, fac in C.timeline(t_last, windows=win, base=6.0, t_start=t_c0 - 2.0):
    st.set(C.track_q(Q, T, t)); f, d, az, el = close(t); w.add(compose(st.frame(f, d, az, el, geoms=markers(t), key_target=f), t, fac, "close-up"))
# shot 3: wide, real time, the last touch and the return
for t, fac in C.timeline(T_end, base=1.0, t_start=t_last):
    st.set(C.track_q(Q, T, t)); w.add(compose(st.frame(TORSO + [0.05, 0, 0.05], 1.5, 55, -14, geoms=markers(t), key_target=TORSO), t, fac, "wide"))
print("wrote", w.close())
