"""H5b port check (single episodes only; NOT a certification). Writes tests/bodies/ports/hands/hands_port_<stamp>.json.
 1. identity (Shadow): Reg report == committed H5b prediction registration; predict() (redirected) == committed prediction.json and
    plans.json; the cube2 scene XML is byte-identical to one of the legacy cached scenes; replay of the validated cube2 z_A, seed 0,
    nominal, at 1 and 0.5 ms vs the recorded validation rows (run2, read-only).
 2. LEAP and Allegro (ratings from spec rated_torque, derived model copy): registration, predict, ONE z = 0 cube2 rollout per dt.
Run: MOVEMENT_LAW_MODELS=... PYTHONPATH=src tests/bodies/run_capped.sh 4G ... python tests/bodies/run_hands_port.py [shadow|others]
"""
import json, os, sys, time, glob
os.environ.setdefault("H2_SEED", "0"); os.environ.setdefault("H5_CLOSE", "h2")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/ports/hands"; os.makedirs(OUT, exist_ok=True)
from engine import second_hand as SH
from bodyspec.adapters import hands as A

H5B = os.environ.get("H5B_DIR", "results/hands/H5b_second_hand")
LEGACY_SCENES = os.environ.get("MOVEMENT_LAW_MODELS", "models") + "/menagerie_hands/shadow_hand"


def j(x): return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else (None if o is None else float(o))))
def strip(r): return {k: v for k, v in r.items() if k != "trace"}


def main(only=None):
    stamp = time.strftime("%Y%m%d_%H%M%S"); res = f"{os.environ.get('SCRATCH', '/tmp')}/hands_res_{stamp}"
    rep = dict(made=time.strftime("%Y-%m-%d %H:%M %Z"), env=dict(H2_SEED=os.environ["H2_SEED"], H5_CLOSE=os.environ["H5_CLOSE"]), identity={}, hands={})
    if only in (None, "shadow"):
        I = rep["identity"]; reg = A.register("shadow_hand_right"); hid = "shadow_hand_right"
        with A.results_dir(res):
            P = j(SH.predict(hid)); W = json.load(open(f"{H5B}/shadow/prediction.json"))
            I["registration_equal"] = P["registration"] == W["registration"]
            I["prediction_equal"] = {k: P[k] == W[k] for k in W if k != "hand"}
            pl_e = json.load(open(f"{res}/{hid}/plans.json")); pl_w = json.load(open(f"{H5B}/shadow/plans.json"))
            I["plans_equal"] = pl_e == pl_w if not isinstance(pl_w, dict) else {k: pl_e.get(k) == pl_w.get(k) for k in pl_w}
            sc = SH.scene(hid, "cube2"); txt = open(sc).read()
            I["scene_identical_to_legacy_cached"] = [os.path.basename(p) for p in glob.glob(f"{LEGACY_SCENES}/scene_h5b_*.xml") if open(p).read() == txt]
            I["scene_written_in"] = os.path.dirname(sc)
            V = json.load(open(f"{H5B}/shadow/cube2/validation_h2_zA.json")); z = V["z"]; rr = {}
            for dt, key in ((0.001, "s0/nominal@1ms"), (0.0005, "s0/nominal@0.5ms")):
                t0 = time.time(); r = j(strip(SH.run_one(hid, "cube2", z, dt))); want = V["rows"][key]
                diff = sorted(k for k in set(r) | set(want) if r.get(k) != want.get(k))
                rr[key] = dict(equal=not diff, diff_keys=diff, ok=r.get("ok"), recorded_ok=want.get("ok"), wall_s=round(time.time() - t0, 1),
                               got={k: r.get(k) for k in diff[:8]}, want={k: want.get(k) for k in diff[:8]})
                print("replay", key, not diff, r.get("ok"), want.get("ok"), diff[:6], flush=True)
            I["replay_cube2_zA"] = rr
        print("identity", {k: v for k, v in I.items() if k != "replay_cube2_zA"}, flush=True)
    for hid in ("leap_hand_right", "wonik_allegro_right"):
        if only not in (None, "others"): break
        R = rep["hands"][hid] = dict(unmet=A.requirements(hid))
        if R["unmet"]: R["status"] = "not portable"; print(hid, R); continue
        reg = A.register(hid); R["ratings_applied"] = sorted(set(reg["ratings_applied"].values())); R["entry"] = reg["entry"]
        try:
            with A.results_dir(res):
                P = j(SH.predict(hid)); R["prediction"] = {k: P[k] for k in P if k in ("finger_span_mm", "tripod_threshold_mm", "objects")}
                R["rollouts_z0_cube2"] = {}
                for dt in (0.001, 0.0005):
                    t0 = time.time(); r = j(strip(SH.run_one(hid, "cube2", np.zeros(SH.NZ), dt)))
                    R["rollouts_z0_cube2"][str(dt)] = dict(r, wall_s=round(time.time() - t0, 1))
            R["status"] = "ported (z = 0, single episodes)"
        except Exception as ex:
            import traceback; R["status"] = f"error: {ex!r}"; R["tb"] = traceback.format_exc()[-1500:]
        print(hid, R["status"], {k: (v.get("ok"), v.get("reasons")) for k, v in R.get("rollouts_z0_cube2", {}).items()}, flush=True)
    p = f"{OUT}/hands_port_{only or 'all'}_{stamp}.json"; json.dump(rep, open(p, "w"), indent=1, default=str); print("wrote", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
