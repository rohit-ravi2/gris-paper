"""Cinematic capture + render (2026-10-21) for H5b second hand (Shadow, stock Menagerie, 6-DoF positioning base).
Replays one stored validation row on fresh plants at 1 ms (recorded, H5_REC_EVERY=5) and 0.5 ms, checks the replay against
the stored row (ok, lift/slip or depth), then renders 1280x720 kinematically from the recorded qpos.
usage: H5_CLOSE=<h2|rated> python cinematic_h5b.py <obj|peg> <validation json> <seed> <key> <label>"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("H5_REC_EVERY", "5")
import numpy as np, mujoco
from engine import cinematic as C, second_hand as SH, second_hand_peg as SP
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
obj, vpath, seed, key, label = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
V = json.load(open(vpath)); z = V["z"]; os.environ["H2_SEED"] = str(seed)
OUT = f"{ROOT}/results/demo/cinematic/hands/H5b_second_hand"; os.makedirs(OUT, exist_ok=True); cache = f"{ROOT}/results/demo/cinematic/cache/h5b_{label}"
CAP = {}
if obj == "peg":
    from engine import peg_in_hole as PH
    pert = PH.PERTS.get(key); _r = SP.rollout
    def rr(S, *a, **k): CAP["m"] = S["m"]; return _r(S, *a, **k)
    SP.rollout = rr; run = lambda dt, rec: SP.run_one("shadow", "c10", z, dt, pert, seed, record=rec); KEYS = ("ok", "depth_end_mm", "lift")
else:
    pert = dict(SH.PERTS, **SH.VPERTS).get(key); _r = SH.rollout
    def rr(S, *a, **k): CAP["m"] = S["m"]; return _r(S, *a, **k)
    SH.rollout = rr; run = lambda dt, rec: SH.run_one("shadow", obj, z, dt, pert, record=rec); KEYS = ("ok", "lift", "slip")
rs = {}
for dt in (0.001, 0.0005):
    r = run(dt, dt == 0.001); rs[dt] = r
    if dt == 0.001: Q = np.asarray(r["trace"]); T = np.arange(len(Q))*SH.REC_EVERY*dt; mujoco.mj_saveModel(CAP["m"], cache + ".mjb", None)
chk = {}
for dt in rs:
    st_ = V["rows"][f"s{seed}/{key}@{dt*1000:g}ms"]; chk[str(dt)] = dict(stored={k: st_.get(k) for k in KEYS}, replay={k: rs[dt].get(k) for k in KEYS})
    chk[str(dt)]["match"] = bool(all((abs(st_.get(k) - rs[dt].get(k)) <= 5e-4 if isinstance(st_.get(k), float) else st_.get(k) == rs[dt].get(k)) for k in KEYS))
json.dump(dict(obj=obj, z=z, seed=seed, key=key, close=SH.CLOSE, check=chk, reasons={str(dt): rs[dt]["reasons"] for dt in rs}), open(cache + ".json", "w"), indent=1, default=float)
print(json.dumps(chk, default=float), flush=True)
# ------------------------------------------------------------------------------------------------ render
st = C.Studio(cache + ".mjb", fog=(6.0, 30.0)); m = st.m
oa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")]); P = Q[:, oa:oa + 3]; k = 25
Ps = np.array([P[max(0, i - k):i + k + 1].mean(0) for i in range(len(P))])
pb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rh_palm"); dd = mujoco.MjData(m); PB = []
for q in Q: dd.qpos[:] = q; mujoco.mj_kinematics(m, dd); PB.append(dd.xpos[pb].copy())
PB = np.array(PB); PBs = np.array([PB[max(0, i - k):i + k + 1].mean(0) for i in range(len(PB))])
r1 = rs[0.001]; ok = bool(r1["ok"] and rs[0.0005]["ok"]); summ = V["summary"]
arm = "CLOSE_adapted (Jacobian force target)" if SH.CLOSE == "rated" else "frozen H2/H3 construction"
if obj == "peg":
    task = "Shadow Hand (stock MuJoCo Menagerie) on a 6-DoF base  ·  H3 peg-in-hole, 1.0 mm clearance"
    value = f"depth {r1['depth_end_mm']:.1f} mm  ·  wall force max {r1['F_ins_true_max_N']:.2f} N  ·  {key}, seed {seed}"
else:
    task = f"Shadow Hand (stock MuJoCo Menagerie) on a 6-DoF base  ·  H2 protocol: {obj}"
    value = f"lift {100*r1['lift']:.1f} cm  ·  slip {1000*r1['slip']:.1f} mm  ·  {key}, seed {seed}"
rob = f"nominal {summ['valid_nominal']}  ·  P {summ['P_pooled']}" + (f"  ·  V {summ['V_pooled']}" if "V_pooled" in summ else "") + f"  ·  robust: {'yes' if summ['robust'] else 'NO'}"
valid = (f"{'PASS' if ok else 'FAIL'} at 1 ms and 0.5 ms (replay = stored row: {all(c['match'] for c in chk.values())})  ·  {rob}")
chips = [arm, "no weld: held by contact friction", "contact: condim 4, mu 0.8, solref 0.004", "10 ms actuator lag", "finger ratings 1 N m (declared)"]
fail = None if ok else "FAILURE: " + ", ".join(sorted(set(rs[0.001]["reasons"]) | set(rs[0.0005]["reasons"])))
def focus(t): return 0.5*(C.track_q(Ps, T, t) + C.track_q(PBs, T, t))
def compose(img, t, fac, shot):
    im = C.finish(img); im = C.badge(im, fac, t, extra=shot)
    im = C.title(im, "H5b second hand: Shadow", f"{label}  ·  replay of the stored run (fresh plant, seed {seed})")
    if fail: im = C.note(im, fail, (40, 100))
    return C.lower_third(im, task, value, valid, chips, scale=0.78)
t_end = float(T[-1]); w = C.Writer(f"{OUT}/H5b_{label}_cinematic.mp4")
for t, fac in C.timeline(min(2.5, t_end), base=1.0):
    st.set(C.track_q(Q, T, t)); f = focus(t); w.add(compose(st.frame(f, 0.75, 135, -20, key_target=f), t, fac, "wide"))
wins = [(3.0, 5.0, 0.25), (5.8, 8.6, 4.0)] if obj != "peg" else [(3.0, 5.6, 0.3), (9.5, min(t_end, 16.0), 0.5)]
for t, fac in C.timeline(t_end, windows=wins, base=1.0, t_start=min(2.5, t_end)):
    st.set(C.track_q(Q, T, t)); f = focus(t); az = 70 + 40*(t - 2.5)/max(t_end - 2.5, 1e-3)
    w.add(compose(st.frame(f, 0.32, az, -12, key_target=f), t, fac, "close-up"))
print("wrote", w.close())
