"""H5a HELD-OUT OBJECTS (2026-10-21). The frozen Dex3 pinch/tripod construction (precision_pinch + grip reflex v1, tag
hands-freeze-h5a) picks six objects never used in development: lift 10 cm, hold 3 s, shake (H2 protocol and gates), z = 0
(no search: grip_frac(0) = 0.6 closing torque, every other offset zero), fresh plants at 1 and 0.5 ms, seeds 0-2,
nominal + P1-P4 + V1-V3. Arms (paired, same z, same seed, same key): A = construction with the reflex in monitor mode,
B = + grip reflex v1 (the frozen construction).

Objects (declared before any simulation; masses are the stated material assumptions):
  sphere15  : solid sphere, 15 mm diameter, 5 g (glass marble)
  cube4     : cube 40 mm, 150 g (heavier than any H2 object)
  cyl2x8    : cylinder 20 mm diameter x 80 mm, lying on its side along world y, 30 g (modelled as a capsule r 10 mm, 80 mm overall:
              the MuJoCo cylinder rolls on the table with no hand present, see rest_check_cylinder.json; H2 pen precedent)
  plate_slot: plate 3 mm x 10 mm x 50 mm tall, 4 g (aluminium), standing in a slot: two 8 mm thick, 10 mm tall, 30 mm long
              walls with 0.5 mm clearance per side; the slot moves with the object perturbation
  mug       : cylinder r 35 mm x 80 mm, D handle on the side facing the robot (-x): flat bar 7 mm radial x 14 mm tangential,
              15-65 mm above the table, 25 mm from the body, joined by two 7 mm struts; 150 g total. Grasp target = the bar.
  block     : box 30 x 60 x 20 mm (long axis along world y), 25 g (wood)
usage: h5a_heldout.py predict | rest | run <workers> <objs|all> <arms> <keys|default> <seeds> | summary"""
import sys, os, json, time, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import core, precision_pinch as PP

OUT = f"{core.RES}/hands/H5a_heldout_objects"
os.makedirs(OUT, exist_ok=True)
_r, _gap = 0.035, 0.025; _bx = _r + _gap + 0.0035
OBJ = {
    "sphere15": dict(kind="sphere", size=(0.0075, 0, 0), mass=0.005, h=0.015, width=0.015),
    "cube4": dict(kind="box", size=(0.02, 0.02, 0.02), mass=0.150, h=0.04, width=0.04),
    # the lying cylinder is modelled as a CAPSULE (r 10 mm, 80 mm overall), the H2 pen precedent: the rest check (no hand) showed a
    # MuJoCo cylinder on its side rolling 9 mm / 51 deg in 1 s on the table at both dt even with native+multi CCD (rest_check_cylinder.json)
    "cyl2x8": dict(kind="capsule", size=(0.01, 0.03, 0), mass=0.030, h=0.02, width=0.02, axis="y"),
    "plate_slot": dict(kind="box", size=(0.0015, 0.005, 0.025), mass=0.004, h=0.05, width=0.003, support_h=0.010,
                       fixture=[dict(size=(0.004, 0.015, 0.005), pos=(+(0.0015 + 0.0005 + 0.004), 0, 0.005)),
                                dict(size=(0.004, 0.015, 0.005), pos=(-(0.0015 + 0.0005 + 0.004), 0, 0.005))]),
    "mug": dict(kind="cylinder", size=(_r, 0.04, 0), mass=0.150, h=0.08, width=0.07, support_h=0.022,
                parts=[dict(kind="cylinder", size=(_r, 0.04, 0), pos=(0, 0, 0), mass=0.135),
                       dict(kind="box", size=(0.0035, 0.007, 0.025), pos=(-_bx, 0, 0.0), mass=0.006),                    # bar 15-65 mm
                       dict(kind="box", size=(0.0125, 0.007, 0.0035), pos=(-(_r + 0.0125), 0, 0.0215), mass=0.0045),    # top strut
                       dict(kind="box", size=(0.0125, 0.007, 0.0035), pos=(-(_r + 0.0125), 0, -0.0215), mass=0.0045)],  # bottom strut
                feature=dict(xy=(-_bx, 0.0), half=(0.0035, 0.007, 0.025), bottom=0.015, top=0.065)),
    "block": dict(kind="box", size=(0.015, 0.03, 0.01), mass=0.025, h=0.02, width=0.03),
}
PP.OBJECTS.update(OBJ)
PP.PLAN_FILE = f"{OUT}/plans.json"
KEYS = ["nominal", "P1", "P2", "P3", "P4", "V1", "V2", "V3"]
VPERTS = {"V1": dict(dx=0.009, dy=0.009, yaw=-0.18, mass=1.2, mu=0.82), "V2": dict(dx=-0.010, dy=-0.009, yaw=0.22, mass=0.9, mu=0.88),
          "V3": dict(dx=0.004, dy=-0.012, yaw=0.15, mass=1.3, mu=0.80)}       # = verify_h2_physics.VPERTS
PERTS = dict(PP.PERTS, **VPERTS)


def predict():
    """Grasp type, contact plan and force margins from the hand spec only (kinematics; no simulation)."""
    m = mujoco.MjModel.from_xml_path(PP.W.BASE["G1H"]); hand = PP.Hand(m); jid, _ = PP._ids(m)
    rating = {n: float(m.jnt_actfrcrange[jid(n)][1]) for n in PP.FJ}; mu = PP.CONTACT["friction"][0]; mu_st = mu/(PP.CONTACT["condim"] - 1)
    a_sh = PP.SHAKE["amp"]*(2*np.pi*PP.SHAKE["f"])**2*0.17 + PP.SHAKE["amp"]**2*(2*np.pi*PP.SHAKE["f"])**2*0.17
    rows, plans = {}, {}
    for name, o in OBJ.items():
        P = PP.grasp_plan(hand, name); plans[name] = P; fr = P["frame"]; hand.set(P["q"]); u = fr["u"]
        def nmax(fn, sg):
            Jh = hand.jac(fn, P["e"]); lim = [rating[n]/abs(float(Jh[:, hand.dof[n]] @ (sg*u))) for n in PP.FJ if n.split("_")[2] == fn and abs(float(Jh[:, hand.dof[n]] @ (sg*u))) > 1e-6]
            return min(lim) if lim else 0.0
        NT, NI = nmax("thumb", 1.0), nmax("index", -1.0); NM = nmax("middle", -1.0) if P["gtype"] == "tripod" else 0.0
        Ngrip = min(NT, NI + NM); W_ = o["mass"]*(PP.G + a_sh)
        rows[name] = dict(gtype=P["gtype"], feasible=P["feasible"], e_mm=round(1000*P["e"], 1), contact_h_mm=round(1000*P["h_c"], 1), aperture_mm=round(1000*P["w"], 1),
                          support_mm=round(1000*P["support"], 1), tip_below_mm=round(1000*fr["tip_below_c"], 1), others_above_mm=round(1000*fr["others_above_c"], 1),
                          opp_cost=round(fr["cost"], 6), N_grip_max=round(Ngrip, 1), N_req_coulomb=round(W_/(2*mu), 3), N_req_stick=round(W_/(2*mu_st), 3),
                          margin_stick=round(Ngrip/(W_/(2*mu_st)), 1), close_interference_mm=round(1000*(P["w"] - max(P["w"] - 0.03, 0.002)), 1), scan=P["scan"])
    ser = {k: dict({kk: vv for kk, vv in P.items() if kk not in ("frame", "q")}, q=P["q"], frame={kk: (np.asarray(vv).tolist() if hasattr(vv, "__len__") else vv) for kk, vv in P["frame"].items()}) for k, P in plans.items()}
    json.dump(ser, open(PP.PLAN_FILE, "w"), indent=1, default=float)
    out = dict(rating_Nm=rating, mu=mu, mu_stick=mu_st, a_shake=round(a_sh, 2), objects=rows, spec=OBJ)
    json.dump(out, open(f"{OUT}/prediction.json", "w"), indent=1, default=float); return out


def rest(names=None):
    """Scene sanity (no hand-object interaction): fresh plant at both dt, settle, then 1 s with the robot standing still; object drift."""
    out = {}
    for name in (names or OBJ):
        for dt in (0.001, 0.0005):
            S = PP.plant(name, dt); m = S["m"]; d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; mujoco.mj_forward(m, d)
            ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj"); p0 = d.xpos[ob].copy(); q0 = d.xquat[ob].copy()
            for (a_, dof, qad, tau, kp, kd) in S["held"]: d.ctrl[a_] = S["q_settled"][qad]
            for _ in range(int(1.0/dt)): mujoco.mj_step(m, d)
            out[f"{name}@{dt*1e3:g}ms"] = dict(drift_mm=round(1000*float(np.linalg.norm(d.xpos[ob] - p0)), 3), rot_deg=round(float(np.degrees(2*np.arccos(min(1, abs(float(q0 @ d.xquat[ob])))))), 3),
                                              z_mm=round(1000*float(d.xpos[ob][2] - PP.TOP), 2), neq=int(m.neq))
            print(name, dt, out[f"{name}@{dt*1e3:g}ms"], flush=True)
    json.dump(out, open(f"{OUT}/rest_check{os.environ.get('H5A_REST_TAG', '')}.json", "w"), indent=1); return out


def run(job):
    obj, arm, key, dt, seed = job
    path = f"{OUT}/runs/{obj}/{arm}/{key}_dt{dt*1e3:g}ms_s{seed}.json"
    if os.path.exists(path): return dict(job=job, skipped=True)
    os.environ["GRIP_REFLEX"] = "1" if arm == "B" else "0"; os.environ["H2_SEED"] = str(seed)
    from engine import grip_reflex as GR; GR.LAW = "v1"
    t0 = time.time()
    try:
        r = PP.run_one(obj, np.zeros(PP.NZ), dt, PERTS.get(key)); r.pop("trace", None); r.pop("reflex_trace", None)
    except Exception as ex:
        import traceback; r = dict(ok=False, reasons=[f"error {ex!r}"], tb=traceback.format_exc()[-1500:])
    r.update(obj=obj, arm=arm, key=key, dt=dt, seed=seed, pert=PERTS.get(key), wall_s=round(time.time() - t0, 1), maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    def cv(x):
        if isinstance(x, (np.floating, np.integer, np.bool_)): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        return str(x)
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(r, open(path, "w"), indent=1, default=cv)
    return dict(job=job, ok=r["ok"], reasons=r.get("reasons"), wall=r["wall_s"], rss=r["maxrss_mb"], hold=r.get("contacts_lift"), slip=r.get("slip"))


def audit_once(obj, dt=0.001):
    """Model audit on a fresh plant: no equality constraints, object contract on every object geom, runtime ratings = declared."""
    S = PP.plant(obj, dt); m = S["m"]; ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == ob]
    return dict(neq=int(m.neq), obj_geoms=len(gs), condim=sorted({int(m.geom_condim[g]) for g in gs}), friction=sorted({tuple(np.round(m.geom_friction[g], 5)) for g in gs}),
                solref=sorted({tuple(np.round(m.geom_solref[g], 5)) for g in gs}), mass=round(float(m.body_mass[ob]), 5), ratings=PP.ratings_report(S))


def summary():
    import glob
    R = {}
    for f in glob.glob(f"{OUT}/runs/*/*/*.json"):
        r = json.load(open(f)); R[(r["obj"], r["arm"], r["key"], r["seed"], r["dt"])] = r
    out = {}
    for obj in OBJ:
        so = {}
        for arm in ("A", "B"):
            rows = {}
            for key in KEYS:
                for sd in (0, 1, 2):
                    a, b = R.get((obj, arm, key, sd, 0.001)), R.get((obj, arm, key, sd, 0.0005))
                    if a is None or b is None: continue
                    rows[(key, sd)] = bool(a["ok"] and b["ok"])
            nom = [rows[(k, s)] for (k, s) in rows if k == "nominal"]; per = {k: [rows[(k, s)] for s in (0, 1, 2) if (k, s) in rows] for k in KEYS[1:]}
            fails = {}
            for (o, a_, k, s, dt), r in R.items():
                if o == obj and a_ == arm and not r["ok"]:
                    for why in r.get("reasons", []): fails[why] = fails.get(why, 0) + 1
            hold = {}
            for (o, a_, k, s, dt), r in R.items():
                if o == obj and a_ == arm and r["ok"]: t = "+".join(r.get("contacts_lift") or []); hold[t] = hold.get(t, 0) + 1
            passing = [r for (o, a_, k, s, dt), r in R.items() if o == obj and a_ == arm and r["ok"]]
            so[arm] = dict(nominal=f"{sum(nom)}/{len(nom)}", perturbed=f"{sum(sum(v) for v in per.values())}/{sum(len(v) for v in per.values())}",
                           per_key={k: f"{sum(v)}/{len(v)}" for k, v in per.items()}, robust_keys=sum(1 for v in per.values() if len(v) == 3 and sum(v) == 3),
                           robust_by_seed={s: sum(rows.get((k, s), False) for k in KEYS[1:]) for s in (0, 1, 2)},
                           all_keys=f"{sum(rows.values())}/{len(rows)}", fail_reasons=fails, hold_contacts=hold,
                           slip_max_mm=round(1000*max((r["slip"] for r in passing), default=float("nan")), 2), runs=sum(1 for k_ in R if k_[0] == obj and k_[1] == arm),
                           G_mean=round(float(np.median([r["reflex"]["G_mean"] for r in passing if r.get("reflex") and r["reflex"].get("G_mean") is not None] or [np.nan])), 2))
            so[arm]["_rows"] = {f"{k}_s{s}": v for (k, s), v in rows.items()}
        A_, B_ = so["A"]["_rows"], so["B"]["_rows"]; common = [k for k in A_ if k in B_]
        so["paired"] = dict(B_only=sum(B_[k] and not A_[k] for k in common), A_only=sum(A_[k] and not B_[k] for k in common), n=len(common))
        out[obj] = so
    json.dump(out, open(f"{OUT}/summary.json", "w"), indent=1); return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "predict": print(json.dumps(predict()["objects"], indent=1, default=float))
    elif cmd == "rest": rest(sys.argv[2].split(",") if len(sys.argv) > 2 else None)
    elif cmd == "audit": print(json.dumps({o: audit_once(o) for o in sys.argv[2].split(",")}, indent=1, default=str))
    elif cmd == "summary":
        for o, v in summary().items(): print(o, {a: {k: v[a][k] for k in ("nominal", "perturbed", "robust_by_seed", "fail_reasons", "hold_contacts")} for a in ("A", "B")}, v["paired"])
    elif cmd == "run":
        nw = int(sys.argv[2]); objs = list(OBJ) if sys.argv[3] == "all" else sys.argv[3].split(","); arms = sys.argv[4].split(",")
        keys = KEYS if sys.argv[5] == "default" else sys.argv[5].split(","); seeds = [int(s) for s in sys.argv[6].split(",")]
        jobs = [(o, a, k, dt, sd) for sd in seeds for o in objs for k in keys for dt in (0.001, 0.0005) for a in arms]
        from multiprocessing import Pool
        with Pool(nw, maxtasksperchild=1) as p:
            for r in p.imap_unordered(run, jobs): print(json.dumps(r, default=str), flush=True)
