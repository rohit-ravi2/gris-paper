"""W3 port check (single episodes only; NOT a certification). Writes tests/bodies/ports/nleg/<stamp>.json.
 1. identity: ext unitree_go2 vs legacy "Go2" route: plant (legs/tau/om/sag/ctrlrange), body_spec, predict (in memory) and the committed
    W3 prediction_Go2.json; replay of the W3 0.5 m/s s6 best gait (run2, read-only) at 1 and 0.5 ms vs its recorded r1 / r2.
 2. other quadrupeds: requirements(); where portable (speed gate relaxed, disclosed), body_spec + predict + ONE prior rollout (z = 0, v 0.5) per dt.
Run: MOVEMENT_LAW_MODELS=... PYTHONPATH=src tests/bodies/run_capped.sh 4G python tests/bodies/run_nleg_port.py
"""
import json, os, sys, time, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/ports/nleg"; os.makedirs(OUT, exist_ok=True)
from engine import nleg as NL, nleg_sim as NS
from bodyspec.adapters import nleg as A

W3 = "/home/rohit/projects/movement-law/run2/results/movements/W3_quadruped"
KEYS = ("valid", "reasons", "v_meas", "cot", "periodic_run", "label_measured", "phase_measured", "flight_frac", "duty_measured", "overspeed", "slip_max")


def j(x): return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


def ctx(robot, res):
    with A.results_dir(res):
        if not os.path.exists(f"{res}/prediction_{robot}.json"): NL.predict(robot)
        return NS.Ctx(robot)


def plant_sig(S):
    m = S["m"]
    return j(dict(M=S["M"], key=S["key"], legs=[{k: L[k] for k in ("names", "jnt", "dof", "aid", "tau", "om", "sag", "rng", "geom")} for L in S["legs"]],
                  ctrl=m.actuator_ctrlrange[S["aids"]], frc=m.actuator_forcerange[S["aids"]], gain=m.actuator_gainprm[S["aids"], 0], bias=m.actuator_biastype[S["aids"]]))


def main(only=None):
    rep = dict(made=time.strftime("%Y-%m-%d %H:%M %Z"), identity={}, bodies={})
    stamp = time.strftime("%Y%m%d_%H%M%S"); res = f"/home/rohit/scratch/robot-bodies/nleg_res_{stamp}"
    if only in (None, "go2"):
        A.register("unitree_go2")
        I = rep["identity"]
        I["plant_equal"] = plant_sig(NL.load("Go2", 0.001)) == plant_sig(NL.load("unitree_go2", 0.001))
        Bl, Be = j(NL.body_spec("Go2")), j(NL.body_spec("unitree_go2")); I["body_spec_equal"] = Bl == Be
        with A.results_dir(f"{res}/legacy"): Pl = j(NL.predict("Go2"))
        with A.results_dir(f"{res}/ext"): Pe = j(NL.predict("unitree_go2"))
        strip = lambda P: {k: P[k] for k in ("body", "vmax_predicted", "ceiling", "schedules")}
        I["predict_equal_legacy"] = strip(Pl) == strip(Pe)
        W = json.load(open(f"{W3}/prediction_Go2.json")); I["predict_equal_committed_W3"] = strip(j(W)) == strip(Pe)
        if not I["predict_equal_committed_W3"]:
            I["committed_diff_keys"] = [k for k in ("body", "vmax_predicted", "ceiling", "schedules") if j(W)[k] != Pe[k]]
        b = json.load(open(f"{W3}/Go2/v0.5/search_s6.json"))["best"]; z = b["z"]
        C = ctx("unitree_go2", f"{res}/ext"); rr = {}
        for dt, ref in ((0.001, b["r1"]), (0.0005, b["r2"])):
            t0 = time.time(); r = NS.rollout(C, 0.5, z, dt); got = {k: j(r[k]) for k in KEYS}; want = {k: ref[k] for k in KEYS}
            rr[str(dt)] = dict(equal=got == want, got=got, recorded=want, wall_s=round(time.time() - t0, 1))
            print("replay", dt, got == want, got["valid"], got["v_meas"], got["cot"], flush=True)
        I["replay_s6"] = rr
        print("identity", {k: v for k, v in I.items() if k != "replay_s6"}, flush=True)
    for bid in ["unitree_go1", "unitree_a1", "boston_dynamics_spot", "anybotics_anymal_c", "anybotics_anymal_b", "google_barkour_vb"]:
        if only not in (None, "others"): break
        R = rep["bodies"][bid] = dict(unmet_strict=A.requirements(bid), unmet_relaxed=A.requirements(bid, True))
        if R["unmet_relaxed"]: R["status"] = "not portable to W3 as is"; print(bid, R["status"], R["unmet_relaxed"][:3], flush=True); continue
        A.register(bid, allow_missing_speed=True); S = NL.load(bid, 0.001)
        R.update(converted=S["converted"], no_rated_speed=S["no_rated_speed"], disclosed="OVERSPEED gate off: no CITED rated speed (om = inf)")
        try:
            C = ctx(bid, f"{res}/ext"); P = C.pred; R["vmax_predicted"] = P["vmax_predicted"]; R["predicted_0.5"] = P["schedules"]["0.5"]["predicted"]["label"]
            R["rollouts"] = {}
            for dt in NL.DTS:
                t0 = time.time(); r = NS.rollout(C, 0.5, np.zeros(len(C.B["legs"]) - 1 + NS.NZ_EXTRA), dt)
                R["rollouts"][str(dt)] = dict({k: j(r[k]) for k in KEYS}, wall_s=round(time.time() - t0, 1))
            R["status"] = "ported (prior gait, single episodes)"
        except Exception as e:
            R["status"] = f"error: {type(e).__name__}: {e}"
        print(bid, R["status"], {k: (v["valid"], v["reasons"][:3], v["v_meas"]) for k, v in R.get("rollouts", {}).items()}, flush=True)
    p = f"{OUT}/nleg_port_{stamp}.json"; json.dump(rep, open(p, "w"), indent=1, default=str); print("wrote", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
