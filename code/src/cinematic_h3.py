"""Cinematic render (2026-10-21) of H3 peg-in-hole from the replayed capture (cinematic_capture_h3.py; kinematic replay of the
recorded qpos, nothing re-simulated). 1280x720: wide establishing shot, slow-motion close-up of the pinch grasp and lift,
tracking shot of the transport, low close-up of the hole entry (slow motion), descent, seat and release, closing wide shot.
usage: python cinematic_h3.py c05 [still t az el dist]"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from engine import cinematic as C
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
clr = sys.argv[1]; cache = f"{ROOT}/results/demo/cinematic/cache/h3_{clr}"; OUT = f"{ROOT}/results/demo/cinematic/hands/H3_peg_in_hole"
info = json.load(open(cache + ".json")); D = np.load(cache + ".npz"); Q, T = D["Q"], D["t"]
st = C.Studio(cache + ".mjb", fog=(6.0, 30.0)); m = st.m
oa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")])
P = Q[:, oa:oa + 3]; k = 25; Ps = np.array([P[max(0, i - k):i + k + 1].mean(0) for i in range(len(P))])
HOLE = np.array([0.30, -0.10, 0.69])          # block top (TOP + 40 mm) at the hole axis
def focus(t): return C.track_q(Ps, T, t) + np.array([0, 0, 0.01])
TORSO = np.array([0.12, -0.10, 0.92])
chk = info["check"]; r1, r5 = chk["0.001"]["replay"], chk["0.0005"]["replay"]
assert chk["0.001"]["match"] and chk["0.0005"]["match"], "replay must equal the stored verified rows"
c_mm = {"c05": 0.5, "c10": 1.0}[clr]
task = f"Unitree G1 + Dex3 hand (stock Menagerie)  ·  peg-in-hole: 10 mm peg, 20 g, {c_mm:.1f} mm radial clearance"
value = f"inserted {r1['depth_at_release_mm']:.1f} mm held  ·  offset {r1['off_end_mm']:.2f}/{r5['off_end_mm']:.2f} mm  ·  slip {r1['slip_in_hand_ins_mm']:.2f}/{r5['slip_in_hand_ins_mm']:.2f} mm"
valid = "1 / 0.5 ms values  ·  valid at both time steps (1 ms and 0.5 ms)  ·  robust, verified: 4/4, 4/4, 3/4 (seeds 0-2) + 3/3 held-out, both dt"
chips = ["no weld: held by contact friction", "thumb-index pinch, spec scaffold, z = 0 (no search)", "grip 0.6 x rated (0.84 N m)",
         "10 ms actuator lag", "contact: condim 4, mu 0.8, solref 0.004"]
def compose(img, t, fac, shot):
    im = C.finish(img); im = C.badge(im, fac, t, extra=shot)
    im = C.title(im, "H3 peg-in-hole", f"{c_mm:.1f} mm clearance  ·  replay of the verified nominal run at 1 ms (replayed = stored depth, offset, slip)")
    return C.lower_third(im, task, value, valid, chips, scale=0.78)
AZ_G, EL_G, D_G = 150, -12, 0.30     # grasp / lift close-up (front-right of the robot)
AZ_H, EL_H, D_H = 60, -6, 0.26       # hole close-up, low
if len(sys.argv) > 2:
    t, az, el, dist = map(float, sys.argv[2:6]); st.set(C.track_q(Q, T, t)); f = (HOLE if t > 8.8 else focus(t)) if dist < 1 else TORSO
    compose(st.frame(f, dist, az, el), t, 1.0, "still").convert("RGB").save(f"{OUT}/{clr}_still_t{t:.1f}_az{az:g}_el{el:g}.png"); sys.exit()
t_end = float(T[-1]); w = C.Writer(f"{OUT}/H3_peg_in_hole_{clr}_cinematic.mp4")
for t, fac in C.timeline(4.4, base=1.0, t_start=1.6):                                   # 1 wide: reach, real time
    st.set(C.track_q(Q, T, t)); w.add(compose(st.frame(TORSO, 1.9, 150, -15, key_target=TORSO), t, fac, "wide"))
for t, fac in C.timeline(8.8, windows=[(4.5, 5.6, 0.25), (5.6, 7.0, 0.5)], base=1.0, t_start=4.4):   # 2 grasp + lift + transport
    st.set(C.track_q(Q, T, t)); f = focus(t) if t < 7.2 else (1 - min(1, (t - 7.2)/1.6))*focus(t) + min(1, (t - 7.2)/1.6)*HOLE
    w.add(compose(st.frame(f, D_G, AZ_G - 15*(t - 4.4)/4.4, EL_G, key_target=f), t, fac, "close-up"))
for t, fac in C.timeline(14.6, windows=[(9.6, 10.9, 0.25), (10.9, 13.3, 3.0), (13.3, 14.2, 0.25)], base=1.0, t_start=8.8):   # 3 hole
    st.set(C.track_q(Q, T, t)); f = HOLE + np.array([0, 0, 0.012])
    w.add(compose(st.frame(f, D_H + 0.04*(t - 8.8)/5.8, AZ_H + 20*(t - 8.8)/5.8, EL_H, key_target=f), t, fac, "close-up, hole"))
for t, fac in C.timeline(t_end, base=1.0, t_start=13.4):                                 # 4 wide closing
    st.set(C.track_q(Q, T, t)); w.add(compose(st.frame(TORSO, 1.6, 120, -12, key_target=TORSO), t, fac, "wide"))
print("wrote", w.close())
