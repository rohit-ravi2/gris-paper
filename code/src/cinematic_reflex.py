"""Grip reflex A/B side-by-side (H-B, 2026-10-21). capture: replay one stored A/B pair (same H2 task, perturbation, seed) on
fresh plants at 1 ms (recorded every 5 steps) and 0.5 ms for both arms, check replay = stored A/B rows, save traces + models.
render: kinematic replay (nothing re-simulated), A (body-derived) left, B (+ grip reflex) right, same cameras and clock.
usage: python cinematic_reflex.py capture <obj> <key> <seed> | render <obj> <key> <seed>"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CACHE = f"{ROOT}/results/demo/cinematic/cache"; OUT = f"{ROOT}/results/demo/cinematic/hands/reflex"; RUNS = f"{ROOT}/results/hands/grip_reflex/runs"
cmd, obj, key, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); tag = f"reflex_{obj}_{key}_s{seed}"
os.environ["H2_SEED"] = str(seed); os.environ["H2_REC_EVERY"] = "5"
import numpy as np, mujoco

if cmd == "capture":
    from engine import precision_pinch as PP, precision_pinch_edge as PE, verify_h2_physics as V
    V.VPERTS.update(PP.PERTS); pert = V.VPERTS.get(key); kind, z = V.CFG[obj]
    CAP = {}; _r, _re = PP.rollout, PE.rollout_edge
    def rollout(S, *a, **k): CAP["m"] = S["m"]; return _r(S, *a, **k)
    def rollout_edge(S, *a, **k): CAP["m"] = S["m"]; return _re(S, *a, **k)
    PP.rollout = rollout; PE.rollout_edge = rollout_edge; os.makedirs(CACHE, exist_ok=True); chk = {}
    for arm in ("A", "B"):
        os.environ["GRIP_REFLEX"] = "1" if arm == "B" else "0"
        for dt in (0.001, 0.0005):
            r = PE.run_one(z, dt, pert, record=(dt == 0.001)) if kind == "edge" else PP.run_one(obj, z, dt, pert, record=(dt == 0.001))
            st = json.load(open(f"{RUNS}/{obj}/{arm}/{key}_dt{dt*1e3:g}ms_s{seed}.json"))
            chk[f"{arm}@{dt}"] = dict(stored=dict(ok=st["ok"], lift=st["lift"], slip=st["slip"]), replay=dict(ok=r["ok"], lift=r["lift"], slip=r["slip"]),
                                      match=bool(st["ok"] == r["ok"] and abs(st["lift"] - r["lift"]) <= 5e-4 and abs(st["slip"] - r["slip"]) <= 5e-4),
                                      reasons=r["reasons"], reflex=r.get("reflex"))
            if dt == 0.001:
                Q = np.asarray(r["trace"]); np.savez(f"{CACHE}/{tag}_{arm}.npz", Q=Q, t=np.arange(len(Q))*5*dt, rx=np.array(r.get("reflex_trace", []), float))
                mujoco.mj_saveModel(CAP["m"], f"{CACHE}/{tag}_{arm}.mjb", None)
    json.dump(dict(obj=obj, key=key, seed=seed, pert=pert, z=z, check=chk), open(f"{CACHE}/{tag}.json", "w"), indent=1, default=float)
    print(json.dumps({k: (v["match"], v["replay"]) for k, v in chk.items()}, default=float))

elif cmd == "render":
    from PIL import Image
    from engine import cinematic as C
    os.makedirs(OUT, exist_ok=True); info = json.load(open(f"{CACHE}/{tag}.json")); ck = info["check"]
    HW = C.W//2; st = {}; D = {}
    for arm in ("A", "B"):
        st[arm] = C.Studio(f"{CACHE}/{tag}_{arm}.mjb", w=HW, h=C.H, fog=(6.0, 30.0)); D[arm] = np.load(f"{CACHE}/{tag}_{arm}.npz")
    m = st["A"].m; oa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")])
    QA = D["A"]["Q"]; T = D["A"]["t"]; P = QA[:, oa:oa + 3]; k = 25
    Ps = np.array([P[max(0, i - k):i + k + 1].mean(0) for i in range(len(P))])            # camera follows arm A's object (same start in both)
    QB = D["B"]["Q"]; PB = QB[:, oa:oa + 3]; PBs = np.array([PB[max(0, i - k):i + k + 1].mean(0) for i in range(len(PB))])
    def focus(t): return 0.5*(C.track_q(Ps, T, t) + C.track_q(PBs, D["B"]["t"], t)) + np.array([0, 0, 0.035])
    def rx_at(arm, t):
        R = D[arm]["rx"]
        if not len(R): return None
        i = int(np.searchsorted(R[:, 0], t)); return R[min(max(i - 1, 0), len(R) - 1)] if R[0, 0] <= t else None
    def half(arm, t, f, dist, az, el):
        st[arm].set(C.track_q(D[arm]["Q"], D[arm]["t"], t)); im = C.finish(st[arm].frame(f, dist, az, el, key_target=f))
        c = ck[f"{arm}@0.001"]; c5 = ck[f"{arm}@0.0005"]; ok = c["replay"]["ok"] and c5["replay"]["ok"]
        name = "A  body-derived grip" if arm == "A" else "B  + grip-load reflex"
        im = C.title(im, name, f"1 ms: {'PASS' if c['replay']['ok'] else 'FAIL'}  ·  0.5 ms: {'PASS' if c5['replay']['ok'] else 'FAIL'}", y=92, scale=0.8)
        x = rx_at(arm, t)
        if x is not None: im = C.note(im, f"grip {x[1]:.1f} N   pad load {x[2]:.1f} N", (40, 150), color=C.INK if ok else C.WARN, size=17)
        return im
    pen = obj == "pen"
    task = f"Unitree G1 + Dex3 (stock Menagerie)  ·  H2 {'tripod pinch, pen 1 x 14 cm, 15 g' if pen else obj}  ·  perturbation {key}, seed {seed}"
    rA, rB = ck["A@0.001"]["reflex"] or {}, ck["B@0.001"]["reflex"] or {}
    value = f"A: {'held' if ck['A@0.001']['replay']['ok'] else 'dropped'}  ·  B: {'held' if ck['B@0.001']['replay']['ok'] else 'dropped'}, slip {1000*ck['B@0.001']['replay']['slip']:.1f} mm  ·  mean grip A {rA.get('G_mean', 0):.1f} N, B {rB.get('G_mean', 0):.1f} N"
    valid = "both arms replay = stored rows at 1 ms and 0.5 ms  ·  same z, same seed, same plant  ·  arm B pooled P+V pass rate in GRIP_REFLEX.md"
    chips = ["no weld: contact friction only", "reflex: grip = max(base, 3.04 x load / mu) + slip step-up", "limits <= declared 1.4 N m ratings", "10 ms actuator lag", "contact: condim 4, mu 0.8, solref 0.004"]
    def compose(t, fac, shot, f, dist, az, el):
        im = Image.new("RGBA", (C.W, C.H)); im.paste(half("A", t, f, dist, az, el), (0, 0)); im.paste(half("B", t, f, dist, az, el), (HW, 0))
        im = C.badge(im, fac, t, extra=shot); im = C.title(im, "Grip reflex A/B", "left: body-derived  ·  right: + grip-load coupling reflex  ·  kinematic replay of stored runs")
        return C.lower_third(im, task, value, valid, chips, scale=0.72)
    t_end = float(min(T[-1], D["B"]["t"][-1])); TORSO = np.array([0.12, -0.10, 0.92])
    if len(sys.argv) > 5:      # still only (opening the video writer first would truncate the mp4)
        t = float(sys.argv[5]); compose(t, 1.0, "still", focus(t), 0.45, 80, -10).convert("RGB").save(f"{OUT}/{tag}_still_t{t:.1f}.png"); sys.exit()
    w = C.Writer(f"{OUT}/{tag}_side_by_side.mp4")
    for t, fac in C.timeline(2.8, base=1.0):
        w.add(compose(t, fac, "wide", TORSO, 1.8, 150, -15))
    for t, fac in C.timeline(t_end, windows=[(3.0, 4.6, 0.25), (5.7, 8.6, 3.0), (8.6, t_end, 0.5)], base=1.0, t_start=2.8):
        f = focus(t); w.add(compose(t, fac, "close-up", f, 0.45, 70 + 20*(t - 2.8)/(t_end - 2.8), -10))
    print("wrote", w.close())
