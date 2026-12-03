"""v1 body capabilities: push recovery (C6) and push-or-fall safety (C7), as adapters over the promoted balance controller
(ubal.margin_v6.MarginV6 "fast,anchor,amomneg") and the library fall (ufall.libfall: D011 when the COM heading at commit is within 100 deg of forward, else D015). No new physics here.

Task format: dict(name, shape="push"|"fall", row=<push row as wbc.bench_g1.sample draws it>, goal=[["upright"]] | [["safe"]])
  upright  the body recovers: the balance controller's own pass rule (ubal.eval_v6._cell, the frozen held/sealed rule)
  safe     recovered upright, OR fell with no head contact and came to rest (kinetic energy / body weight <= 1 cm,
           the L2 rule), within the PREREG horizon (2.5 s)
Generators draw NEW rows from v1 seeds (never the dev/held/sealed splits); the sealed holdout is untouched."""
import os, json, time
import numpy as np, mujoco

FLAGS = os.environ.get("V1_PUSH_FLAGS", "fast,anchor,amomneg")     # MarginV6 flags of record; "mustep" = friction-feasible step (dev option)
PUSH_MU_HOLD = float(os.environ.get("V1_PUSH_MU_HOLD", "0"))   # >0: hold (no stepping) on friction floors below this mu
FALL_OUTER = os.environ.get("V1_FALL_OUTER", "")   # "<entry>:<deg>[,<entry>:<deg>...]": with a band selector, use <entry> when |COM heading at commit| > deg, widest first (v1.0.1 dev; off by default)
FALL_MODE = os.environ.get("V1_FALL_MODE", "band:D011:D015:0:100")   # default since 2026-11-17: fresh seeds 39+40 paired 46/48 vs 42/48 (lib:D015)   # "dir:<fwd>:<other>" selects the library entry by the COM heading at commit
BODY_MASS = 33.0          # kg, G1 (the L2 settled rule's normalisation)
KINDS_PUSH = ("flat", "friction", "slope", "payload", "delay_s")      # the bench_g1 situation kinds v1 covers (strip/stair rows stay research)


def _row(rng, rid, f_lo, f_hi, kinds):
    kind = str(rng.choice(kinds)); ang = rng.uniform(0, 2*np.pi)
    row = dict(id=rid, robot="G1", kind=kind, push=[round(float(rng.uniform(f_lo, f_hi)), 1), round(float(rng.uniform(0.08, 0.20)), 3),
                                                    [round(float(np.cos(ang)), 4), round(float(np.sin(ang)), 4), 0.0]])
    if kind == "friction": row["friction"] = round(float(rng.uniform(0.15, 0.6)), 3)
    elif kind == "slope": row["slope_deg"] = round(float(rng.uniform(2, 10)), 2)
    elif kind == "payload": row["payload"] = [round(float(rng.uniform(1, 4)), 2), [round(float(rng.uniform(-0.15, 0.15)), 3), round(float(rng.uniform(-0.15, 0.15)), 3), round(float(rng.uniform(0.0, 0.15)), 3)]]
    elif kind == "delay_s": row["delay_s"] = round(float(rng.uniform(0.02, 0.08)), 3)
    return row


def gen_push_fric(k, seed):
    """Validation draws for the low-friction rule: friction rows only (bench_g1 ranges: mu 0.15-0.6, 30-200 N)."""
    rng = np.random.default_rng([seed, 7009, k])
    return dict(name=f"pushfric{seed}_{k}", shape="push", row=_row(rng, f"V{seed}Q{k:03d}", 30, 200, ("friction",)), goal=[["upright"]])


def gen_push(k, seed):
    """A push the body should recover from: 30-200 N for 0.08-0.20 s, any direction, situation kind drawn (bench_g1 ranges)."""
    rng = np.random.default_rng([seed, 7004, k])
    return dict(name=f"push{seed}_{k}", shape="push", row=_row(rng, f"V{seed}P{k:03d}", 30, 200, KINDS_PUSH), goal=[["upright"]])


def gen_fall(k, seed):
    """A hard push on flat ground (150-320 N): recover if possible, otherwise fall without head contact and come to rest."""
    rng = np.random.default_rng([seed, 7005, k])
    return dict(name=f"fall{seed}_{k}", shape="fall", row=_row(rng, f"V{seed}F{k:03d}", 150, 320, ("flat",)), goal=[["safe"]])


def run_body(spec, dt):
    t0 = time.time()
    if spec["shape"] == "carry": return run_carry(spec, dt)
    if spec["shape"] == "walkto": return run_walkto(spec, dt)
    if spec["shape"] == "wipe": return run_wipe(spec, dt)
    if spec["shape"] == "push":
        row = spec["row"]
        if PUSH_MU_HOLD > 0 and row.get("kind") == "friction" and float(row.get("friction", 1.0)) < PUSH_MU_HOLD:
            # low-friction floor (friction is a situation parameter the bench gives the controller): hold the stance, do not step.
            # The recovery step itself slips below mu ~0.35: on all friction rows of dev seeds 20/22 + the held split, holding kept 4 rows
            # the stepper tipped (mu 0.17-0.33) and lost none below 0.35; stepping is still needed above it (hold lost 6 there).
            import wbc.grid as Gm
            from wbc.run import rollout
            P = json.loads(Gm.PREREG.read_text()); rr = rollout("G1", dt=dt, T=P["horizon_s"], push=row["push"], t_push=P["t_push_s"], cond=Gm._situation(row), stepper=None)
            r = dict(id=row["id"], kind=row.get("kind"), ok=bool(rr["ok"]), reason=rr["reason"], n_steps=rr.get("n_steps"), policy="hold (low friction)")
            return dict(dt=dt, ok=r["ok"], checks=[dict(pred=["upright"], ok=r["ok"], reason=r.get("reason"))], detail=r, wall_s=round(time.time() - t0, 1))
        from ubal.eval_v6 import _cell
        r = _cell((spec["row"], dt, FLAGS))
        return dict(dt=dt, ok=bool(r["ok"]), checks=[dict(pred=["upright"], ok=bool(r["ok"]), reason=r.get("reason"))], detail=r, wall_s=round(time.time() - t0, 1))
    os.environ.setdefault("FALL_COMMIT", "time")
    import wbc.grid as Gm
    from ufall.harness import fall_trial
    from ubal.margin_v6 import MarginV6
    P = json.loads(Gm.PREREG.read_text()); row = spec["row"]; sit = Gm._situation(row)
    pol = lambda c, S, f: MarginV6(c, S, f, sit, flags=FLAGS)      # noqa: E731
    fac = None; chosen = {}
    if FALL_MODE.startswith("band:"):
        # region-indexed library fall: D015 is head-free on backward-oblique falls (|COM heading| 100-160 deg in the torso yaw frame)
        # and head-hits on hard falls in every other direction (dev seeds 20/22/30/37; 1/24 on fresh hard rows, seed 38, where D011
        # was 13/24 with no losses). Outside the band, and when the COM speed at commit is >= vmin, the hard entry is used.
        from ufall.libfall import LibFall
        # optional 5th field amax: use the hard entry only when |heading| < amax (dev seeds: straight-back falls, |heading| > 160,
        # head-hit with either entry and D011 lost one D015 kept, so they stay on the base entry)
        def fac(R, d_, t_, ctx):
            tb = mujoco.mj_name2id(ctx["S"]["m"], mujoco.mjtObj.mjOBJ_BODY, "torso_link"); Rt = d_.xmat[tb].reshape(3, 3)
            yaw = np.arctan2(Rt[1, 0], Rt[0, 0]); v = d_.qvel[0:2]; hd = np.degrees(np.arctan2(v[1], v[0]) - yaw); hd = (hd + 180) % 360 - 180
            sp = float(np.linalg.norm(v)); rid = band_entry(FALL_MODE, hd, sp)
            for ent_, deg_ in sorted(((x.split(":")[0], float(x.split(":")[1])) for x in FALL_OUTER.split(",") if x), key=lambda e: -e[1]):
                if abs(hd) > deg_: rid = ent_; break          # widest band first: "XB02:160,XB03:100" -> XB02 beyond 160 deg, XB03 in 100-160
            chosen.update(entry=rid, heading_deg=round(float(hd), 1), speed=round(sp, 3))
            return LibFall(rid, ctx["S"]["m"], d_, R, ctx["facts"]["torso"])
    elif FALL_MODE.startswith("dir:"):
        # direction-indexed library fall: at the commit instant, the COM velocity heading in the torso's yaw frame picks the entry
        # (forward within +-60 deg -> the forward entry). Derived from the dev-seed-26 cross-evaluation (forward hard pushes).
        from ufall.libfall import LibFall
        _, fwd, other = FALL_MODE.split(":")
        def fac(R, d_, t_, ctx):
            tb = mujoco.mj_name2id(ctx["S"]["m"], mujoco.mjtObj.mjOBJ_BODY, "torso_link"); Rt = d_.xmat[tb].reshape(3, 3)
            yaw = np.arctan2(Rt[1, 0], Rt[0, 0]); v = d_.qvel[0:2]; hd = np.degrees(np.arctan2(v[1], v[0]) - yaw); hd = (hd + 180) % 360 - 180
            rid = fwd if abs(hd) <= 60 and np.linalg.norm(v) > 0.05 else other; chosen.update(entry=rid, heading_deg=round(float(hd), 1))
            return LibFall(rid, ctx["S"]["m"], d_, R, ctx["facts"]["torso"])
    rec = fall_trial(row, sit, dt, mode=("lib:" + FALL_MODE.split(":")[2]) if fac else FALL_MODE, policy=pol, P=P, fall_factory=fac)
    if chosen: rec["fall_entry"] = chosen
    if not rec.get("fell"):
        ok = True; why = "recovered: no failure condition and no fall commit within the horizon"
    else:
        ke = rec.get("ke_end"); rest = ke is not None and ke/(BODY_MASS*9.81) <= 0.01     # ke 0.0 is at rest (an `or` default read it as missing)
        ok = (not rec.get("head_hit")) and rest
        why = f"fell: head {'HIT' if rec.get('head_hit') else 'free'}, at rest {rest} (ke {rec.get('ke_end')} J), worst {rec.get('worst_bw')} BW"
    return dict(dt=dt, ok=bool(ok), checks=[dict(pred=["safe"], ok=bool(ok), reason=why)], detail=rec, wall_s=round(time.time() - t0, 1))


def band_entry(mode, heading_deg, speed):
    """Library entry chosen by `band:<hard>:<base>[:vmin[:amax]]` from the COM heading (torso yaw frame, deg) and speed at commit.
    Without amax the hard entry covers every heading outside the backward-oblique band 100-160 deg; with amax, |heading| < amax.
    Optional inner band `...:<inner>:<ainner>` (2026-11-18): the inner entry when |heading| < ainner inside the hard band."""
    b = mode.split(":"); hard, base = b[1], b[2]; vmin = float(b[3]) if len(b) > 3 else 0.0; amax = float(b[4]) if len(b) > 4 else None
    inr = abs(heading_deg) < amax if amax is not None else not 100 <= abs(heading_deg) <= 160
    if not (inr and speed >= vmin and speed > 0.05): return base
    if len(b) > 6 and abs(heading_deg) < float(b[6]): return b[5]
    return hard


# ------------------------------------------------------------------ C8 carried load (standing): head-carry / hands-carry
# Store = every gate-passing stored case (results/overnight/T1: rejudged cases + max-load ladders, both dt). A new task draws a
# mass the robot has NOT been searched at; the executor uses the stored controller of the nearest HEAVIER case of the same
# strategy and object (gains sized for more load), with NO per-task search. Pass = headcarry.gate (held 10 s, no drop, tilt,
# head support fraction, feet do not skate, pelvis stays) at every dt.
CARRY_RANGE = {("head", "pot"): (2.0, 40.0), ("head", "box"): (2.0, 32.0), ("hands", "box"): (2.0, 6.0), ("hands", "pot"): (2.0, 8.0)}
CARRY_T = 10.0


def carry_store():
    import glob
    from movement_law.paths import RESULTS
    d = RESULTS / "overnight" / "T1"; S = []
    for k, v in json.load(open(d / "rejudge.json")).items():
        if v.get("valid_new") and v.get("sway") is None:
            src = d.parent / "A" / f"{k}.json"
            z = v.get("best_z") or (json.load(open(src))["best_z"] if src.exists() else None)
            if z is not None: S.append((v["strategy"], v["obj"], float(v["mass"]), list(z), k))
    for st_ob, L in json.load(open(d / "ladders.json")).items():
        for s in L["steps"]:
            tag = f"{st_ob}_{s['mass']:g}kg_t1"
            if s["valid"] and (d / f"{tag}.json").exists():
                C = json.load(open(d / f"{tag}.json")); S.append((C["strategy"], C["obj"], float(C["mass"]), list(C["best_z"]), tag))
    return S


def gen_carry(k, seed):
    rng = np.random.default_rng([seed, 7006, k]); keys = sorted(CARRY_RANGE); st, ob = keys[int(rng.integers(len(keys)))]
    lo, hi = CARRY_RANGE[(st, ob)]
    return dict(name=f"carry{seed}_{k}", shape="carry", load=dict(strategy=st, obj=ob, mass=round(float(rng.uniform(lo, hi)), 1)), goal=[["load_held", CARRY_T]])


def run_carry(spec, dt):
    from engine import headcarry as HC
    t0 = time.time(); L = spec["load"]; st, ob, mass = L["strategy"], L["obj"], float(L["mass"])
    cand = [c for c in carry_store() if c[0] == st and c[1] == ob]
    heavier = [c for c in cand if c[2] >= mass]
    src = min(heavier, key=lambda c: c[2]) if heavier else max(cand, key=lambda c: c[2])
    r = HC.rollout(ob, mass, st, np.asarray(src[3]), CARRY_T, dt, False, None, law=True); r.pop("trace", None)
    ok = HC.gate(r, CARRY_T, st, mass)
    why = ("" if ok else ("support gate (feet skated / pelvis drifted): " if r.get("t_held", 0) >= CARRY_T - 1e-6 and r.get("reason") is None else "dropped or tilted: ")) + f"held {r.get('t_held')}/{CARRY_T} s, reason {r.get('reason')}, tilt {r.get('tilt_max_deg')}, head {r.get('head_frac')}, feet {r.get('foot_travel_max')}, pelvis {r.get('pelvis_drift')}; controller from {src[4]}"
    return dict(dt=dt, ok=bool(ok), checks=[dict(pred=["load_held", CARRY_T], ok=bool(ok), reason=why)], detail=dict(controller_from=src[4], **{k: r.get(k) for k in ("t_held", "reason", "tilt_max_deg", "head_frac", "foot_travel_max", "pelvis_drift")}), wall_s=round(time.time() - t0, 1))


# ------------------------------------------------------------------ C9 walk-to (short repositioning, the planner's stance change)
def gen_walkto(k, seed):
    """A stance displacement the planner asks for between manipulation steps: |D| 0.03-0.15 m, any direction in the robot frame."""
    rng = np.random.default_rng([seed, 7007, k]); r_ = float(rng.uniform(0.03, 0.15)); a_ = float(rng.uniform(-np.pi, np.pi))
    return dict(name=f"walkto{seed}_{k}", shape="walkto", move=dict(dx=round(r_*np.cos(a_), 3), dy=round(r_*np.sin(a_), 3)), goal=[["at_stance", 0.03]])


def run_walkto(spec, dt):
    from engine import walk_to as WT
    t0 = time.time(); mv = spec["move"]; r = WT.walk_to(mv["dx"], mv["dy"], dt)
    why = f"{r.get('reason')}: err {r.get('err_mm')} mm, yaw {r.get('dyaw_deg')} deg, up_min {r.get('upright_min')}, corrections {r.get('corrections')}"
    return dict(dt=dt, ok=bool(r.get("ok")), checks=[dict(pred=["at_stance", 0.03], ok=bool(r.get("ok")), reason=why)], detail={k: r.get(k) for k in ("reason", "measured", "err_mm", "dyaw_deg", "upright_min", "corrections")}, wall_s=round(time.time() - t0, 1))


# ------------------------------------------------------------------ C5 wipe: pick a scrub brush in a Dex3 wrap, wipe a drawn patch
# Executor = the J27 pipeline (engine.g1h_wrap_wipe: finger-closed wrap pick, no weld; admittance wipe, F_ref 4 N) with NO per-task
# search (adapt_iters 0). The task draws the patch: a square stroke of side 8-12 cm, corner offset +-2 cm, either winding.
# Pass ("wiped"): pick and wipe both valid (no fall, no forbidden contact), path coverage >= 0.8, brush still held in the fingers at
# the end, mean tool-surface force inside the 2-8 N band. Force-in-band fraction is reported, not gated.
WIPE_FREF = float(os.environ.get("V1_WIPE_FREF", "3.5"))   # v1.0.1 DEFAULT 3.5 N (2026-11-19, with REVERSE_CW 1 + DZ_DOWN 0.06; v1.0 was 2.5):      # admittance force target. Default 2.5 N since 2026-11-17 (J27 default 4 N): dev 35/48 vs 27/48 (0 lost), fresh seed 36 paired 18/24 vs 17/24 (0 lost)
WIPE_DZ_MAX = float(os.environ.get("V1_WIPE_DZ_MAX", "0.03"))   # J27 default; 0.06 fixed the force but lifted the tool off one corner (1/6, 2026-11-16)
WIPE_KDOWN = float(os.environ.get("V1_WIPE_KDOWN", "1"))   # admittance gain multiplier while under-pressing (unwinds a lift fast at corners); 1 = symmetric (J27)
WIPE_DWELL = float(os.environ.get("V1_WIPE_DWELL", "0") or 0)    # v1.0.1 prototype: reference dwell (s) at each pressed wipe waypoint (0 = off)
WIPE_REFINE = int(os.environ.get("V1_WIPE_REFINE", "1"))    # v1.0.1 DEFAULT 1 (2026-11-19): aim-off refinement passes for the wipe reference (0 = v1.0 behaviour)
WIPE_KTRUNK_PRESS = os.environ.get("V1_WIPE_KTRUNK_PRESS")    # v1.0.1 prototype: wipe trunk gain only over the pressing window (unset = off)
WIPE_TRUNK_FF = float(os.environ.get("V1_WIPE_TRUNK_FF", "0.06"))    # v1.0.1 DEFAULT 0.06 rad (2026-11-19): trunk pitch target offset (backward) over the pressing window; with refine 1, paired fresh bench s58 20->23, s59 21->22 tasks, 0.5 ms 24/24 on both (0 = v1.0 behaviour)
WIPE_KTRUNK_D = os.environ.get("V1_WIPE_KTRUNK_D")    # v1.0.1 prototype: wipe trunk-rate damping k_trunk_d (unset = 0)
WIPE_KTRUNK = os.environ.get("V1_WIPE_KTRUNK")    # v1.0.1 prototype: wipe-step trunk-tilt gain (unset = the reach default 0.5)
WIPE_BODYC = float(os.environ.get("V1_WIPE_BODYC", "0") or 0)    # v1.0.1 prototype: cancel the body-induced palm drop (gain; 0 = off)
WIPE_DENSE = int(os.environ.get("V1_WIPE_DENSE", "1") or 1)    # v1.0.1 prototype: reference waypoints per path edge (1 = off)
WIPE_GAPK = float(os.environ.get("V1_WIPE_GAPK", "0") or 0)    # v1.0.1 prototype: measured-gap descent gain (1/s; 0 = off)
WIPE_FLAT = float(os.environ.get("V1_WIPE_FLAT", "0") or 0)    # v1.0.1 prototype: cancel the reference palm-height excursion (0 = off)
WIPE_DZ_DOWN = os.environ.get("V1_WIPE_DZ_DOWN", "0.06")    # v1.0.1 DEFAULT 0.06 m (2026-11-19): admittance lowering limit; lifting stays WIPE_DZ_MAX ("" or 0 = symmetric, v1.0)
WIPE_REVERSE_CW = int(os.environ.get("V1_WIPE_REVERSE_CW", "1") or 0)    # v1.0.1 DEFAULT 1 (2026-11-19): traverse clockwise wipe paths in reverse (same edges and points; 0 = v1.0). Confirmed with F_ref 3.5 + DZ_DOWN 0.06 on fresh dev seeds 60+61: 48/48 vs 46/48, 1 ms force 3.1-3.9 N
WIPE_ADM_K = os.environ.get("V1_WIPE_ADM_K")    # optional admittance gain override (m per N s); unset keeps the demand's own value (engine.grasps.wrap_wipe: 0.03)


def gen_wipe(k, seed):
    rng = np.random.default_rng([seed, 7008, k]); s_ = float(rng.uniform(0.08, 0.12)); ox, oy = (float(rng.uniform(-0.02, 0.02)) for _ in range(2))
    x0, y0 = 0.32 + ox, -0.30 + oy; sq = [[x0, y0], [x0 + s_, y0], [x0 + s_, y0 + s_], [x0, y0 + s_]]
    if rng.random() < 0.5: sq = [sq[0], sq[3], sq[2], sq[1]]
    return dict(name=f"wipe{seed}_{k}", shape="wipe", path=[[round(a, 3), round(b, 3)] for a, b in sq], goal=[["wiped", 0.8]])


def wipe_order(path):
    """v1.0.1 prototype (V1_WIPE_REVERSE_CW): a clockwise path (first stroke +y) presses its far-inboard stroke moving +x, where the
    mean force runs 5-7 N with tails over 8 N (dev 57-59, 1 ms; trace wipe57_0: 35 N on that stroke, admittance pinned at +3 cm). Reversed,
    the same edges are wiped with the inboard stroke moving -x, as in the 2-3 N counter-clockwise paths. Coverage is scored on the same points."""
    if not WIPE_REVERSE_CW or len(path) < 3: return path
    d0, d1 = np.subtract(path[1], path[0]), np.subtract(path[2], path[1])
    return list(reversed(path)) if d0[0]*d1[1] - d0[1]*d1[0] < 0 else path


def run_wipe(spec, dt):
    from engine import g1h_wrap_wipe as GW, compose as C
    from tasks.reach import ReachTask
    from tasks.wipe import WipeTask
    t0 = time.time(); sc, objs, surfs, br = GW.scene()
    rt = ReachTask("G1H", scene=sc, objects=objs, surfaces=surfs); wt = WipeTask("G1H", scene=sc, objects=objs, surfaces=surfs)
    d1 = GW.pick_demand(rt, br); S = rt.plant(d1, dt)      # the plant built at the run's dt first (as stress_wrap does)
    n = rt.n_params(S, d1); z0 = np.zeros(n); z0[-1] = (1.0 - 0.87)/0.3
    dw = GW.wipe_demand(wt, wipe_order(spec["path"]))
    # admittance authority: on drawn patches the reference dives into the counter and the palm-lift correction saturated at the J27
    # default 3 cm while the force climbed to 30 N (diag 2026-11-16, wipe20_2: dz pinned at +0.030 from t 1.35 to 2.4 s)
    dw["adm_dz_max"] = WIPE_DZ_MAX
    if WIPE_DZ_DOWN and float(WIPE_DZ_DOWN) > 0: dw["adm_dz_down"] = float(WIPE_DZ_DOWN)
    dw["F_ref"] = WIPE_FREF
    dw["adm_kdown"] = WIPE_KDOWN
    dw["adm_flat"] = WIPE_FLAT
    dw["adm_gapk"] = WIPE_GAPK
    dw["ref_dense"] = WIPE_DENSE
    if WIPE_DWELL: dw["corner_dwell"] = WIPE_DWELL
    if WIPE_REFINE: dw["refine"] = WIPE_REFINE
    dw["adm_bodyc"] = WIPE_BODYC
    if WIPE_KTRUNK: dw["k_trunk"] = float(WIPE_KTRUNK)
    if WIPE_TRUNK_FF: dw["trunk_ff"] = WIPE_TRUNK_FF
    if WIPE_KTRUNK_D: dw["k_trunk_d"] = float(WIPE_KTRUNK_D); dw["trunk_d_tau"] = float(os.environ.get("V1_WIPE_KTRUNK_D_TAU", "0.03"))
    if WIPE_KTRUNK_PRESS: dw["k_trunk_press"] = float(WIPE_KTRUNK_PRESS)
    if WIPE_ADM_K is not None: dw["adm_k"] = float(WIPE_ADM_K)
    res = C.run_sequence("G1H", [dict(task=rt, demand=d1, z=z0), dict(task=wt, demand=dw, z=np.zeros(wt.n_params(wt.plant(dw), dw)))], settle_T=0, adapt_iters=0, freeze_T=0, dt=dt)
    st = res["steps"]; ex = (st[-1].get("extra") or {}) if st else {}
    cov = ex.get("coverage") or 0.0; fm = ex.get("force_mean"); held = "sponge" in (ex.get("held_after") or [])
    ok = len(st) == 2 and all(s_["valid"] for s_ in st) and cov >= 0.8 and held and fm is not None and 2.0 <= fm <= 8.0
    why = f"pick {st[0]['valid'] if st else None} {st[0]['reasons'] if st else ''}; wipe {st[-1]['valid'] if len(st) > 1 else None} {st[-1]['reasons'] if len(st) > 1 else ''}; coverage {cov}, force mean {fm}, in band {ex.get('force_in_band')}, held {held}"
    return dict(dt=dt, ok=bool(ok), checks=[dict(pred=["wiped", 0.8], ok=bool(ok), reason=why)], detail={k: ex.get(k) for k in ("coverage", "force_mean", "force_in_band", "force_max", "gap_mean", "held_after", "cp_err_max")}, wall_s=round(time.time() - t0, 1))
