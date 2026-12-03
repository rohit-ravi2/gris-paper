"""THROW ATLAS (2026-11-15): amortise the throw's search once, offline, so a task pays only a short refine.
The mixed-task bench showed the throw is a capability only within ~1 m of a stored solution (2/8; 3/8 at 5x budget, with no right-bearing
solution in the store). The atlas grows the store over a target grid by continuation: each grid point warms from the nearest solution
already in the store (stored + atlas so far), keeps that solution's wind-up reference, runs the aim search, then the robust stage (worst
over the nominal plant and the in-loop perturbation draws), and is judged as the task compiler judges a throw (both dt, 4 draws).
Every point is saved (pass or not) as a ledger the task compiler can warm from.
usage: python -m engine.throw_atlas <i,j,k>      (grid indices in order; points ordered so each has a solved neighbour earlier in its chain)"""
import sys, os, json, time, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

GRID = [(5.5, -10.0), (6.0, -20.0), (6.0, 0.0), (6.0, 20.0), (7.0, -20.0), (7.0, 0.0), (7.0, 20.0), (8.0, -20.0), (8.0, 0.0), (8.0, 20.0), (7.0, -10.0), (7.0, 10.0)]
STORED = {"r1_robust/d5_straight_s13": (5.0, 0.0), "r1_robust/d5_left20_s11": (5.0, 20.0), "r2/d10_straight_soft_error_s26": (10.0, 0.0), "r2/d10_left20_soft_error_s22": (10.0, 20.0)}
AIM_ITERS = int(os.environ.get("ATLAS_AIM", "300")); ROB_ITERS = int(os.environ.get("ATLAS_ROB", "100"))


def store():
    """The store the task compiler warms from: the four October solutions + every atlas point that passed."""
    from engine import throw_target as TT
    s = {} if TT.GRIP else {k: v for k, v in STORED.items()}       # grip mode: only grip-solved entries count as solved
    ad = f"{TT.OUT}/atlas"
    if os.path.isdir(ad):
        for f in os.listdir(ad):
            if f.endswith(".json"):
                L = json.load(open(f"{ad}/{f}"))
                if L.get("pass") and bool(L.get("grip", False)) == TT.GRIP: s[f"atlas/{f[:-5]}"] = (L["dist"], L["az_deg"])
    return s


def TA_weld_store():
    from engine import throw_target as TT
    g = TT.GRIP; TT.GRIP = False
    try: return store()
    finally: TT.GRIP = g


def nearest(st, dist, az):
    return min(st, key=lambda n: abs(st[n][0] - dist)/5.0 + abs(st[n][1] - az)/20.0)


def solve(dist, az, seed=0):
    from engine import throw_target as TT, throw_release as TR
    st = store(); warm = os.environ.get("ATLAS_WARM") or nearest(st or TA_weld_store(), dist, az); t0 = time.time()
    tgt = dict(dist=float(dist), az=float(np.radians(az))); S_b = TT.plant(TT.DTS[0])
    L, C0 = TT.load_ledger(f"{TT.OUT}/{warm}.json"); C = TR.StateConstruction.__new__(TR.StateConstruction)
    C.ref = C0.ref; C.nT = C0.nT; C.tgt = tgt; C.xy, C.c = TT.target_xy(S_b, tgt); C.xy = np.asarray(C.xy); C.c = np.asarray(C.c)
    (fb, zb, rb, meta), hist, secs1 = TT.search(C, 500 + seed, AIM_ITERS, 16, objective="error", sigma=0.05, z0=np.array(L["z"]), loop_dts=(TT.DTS[0],))
    (fr, zr, rr, meta2), hist2, secs2 = TT.search(C, 600 + seed, ROB_ITERS, 16, objective="error", sigma=0.03, z0=zb, loop_dts=(TT.DTS[0],), loop_perts=TT.PERTS_LOOP)
    chk = TT.check_r1(C, zr, perts=TT.PERTS_R1[:4])
    ok = bool(chk["nominal_hit_both"] and chk["n_pass_v2"] >= 3)
    tid = f"d{dist:g}_az{az:+g}_s{seed}" + ("_grip" if TT.GRIP else ""); ad = f"{TT.OUT}/atlas"; os.makedirs(ad, exist_ok=True)
    led = dict(job="throw_atlas", dist=dist, az_deg=az, spec=tgt, target_xy=np.asarray(C.xy).tolist(), warm_from=warm, aim_iters=AIM_ITERS, rob_iters=ROB_ITERS, secs=round(time.time() - t0), pass_=ok, grip=TT.GRIP, grip_params=dict(hold=TT.GRIP_HOLD, open=TT.GRIP_OPEN, mu=TT.GRIP_MU), check=chk, z=np.asarray(zr).tolist(),
               err_both=[o["err"] for o in chk["nominal"]], speed=chk["nominal"][0]["speed"])
    led["pass"] = led.pop("pass_")
    json.dump(led, open(f"{ad}/{tid}.json", "w"), indent=1, default=float); pickle.dump(C.ref, open(f"{ad}/{tid}_ref.pkl", "wb"))
    print(f"ATLAS {tid} warm {warm} pass {ok} err {led['err_both']} speed {led['speed']:.2f} draws {chk['n_pass_v2']}/4 | {led['secs']} s", flush=True)
    return led


if __name__ == "__main__":
    # either grid indices "i,j,k" or an explicit point "d8,az20"; ATLAS_SEED picks the seed, ATLAS_WARM forces the warm start
    sd = int(os.environ.get("ATLAS_SEED", "0"))
    if sys.argv[1].startswith("d"):
        d_, a_ = sys.argv[1].split(","); solve(float(d_[1:]), float(a_[2:]), sd)
    else:
        for i in [int(x) for x in sys.argv[1].split(",")]: solve(*GRID[i], sd)
