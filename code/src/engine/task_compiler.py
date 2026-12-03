"""TASK COMPILER (overnight 2026-11-13). The workshop's architecture, built from the layers that exist: a task is a desired change
of the world (an object somewhere else, a tool held and tilted, a ball caught), the compiler maps it onto the capability whose
certificate admits it (pinch path, wrap, release gate, catch gate), the gated executor runs it, and the harness runs MANY
configurations drawn from a frozen distribution in parallel, at both timesteps, under Harry's card rules (frozen before the run,
machine-checkable verdict, append-only ledger). Nothing is authored per configuration: the configuration is the only input.
usage: task_compiler.py smoke <family> | fanout <family> <n> <seed> [workers] | page"""
import sys, os, json, time, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{ROOT}/results/unified/cycle3/night"; os.makedirs(OUT, exist_ok=True)
DTS = (1e-3, 5e-4)
WORKERS = int(os.environ.get("NIGHT_WORKERS", "4"))


# ------------------------------------------------------------------ configuration distributions (frozen; seeded)
def draw_place(rng, k):
    """Pick-and-place: an object drawn from the pinch classes with the sealed-suite pose/mass/friction draw, set down at a drawn
    destination on the table (the destination is a new number for every configuration)."""
    obj = str(rng.choice(["cube2", "cube3", "cube25"]))
    return dict(family="place", k=k, obj=obj, pert=dict(dx=round(float(rng.uniform(-0.012, 0.012)), 4), dy=round(float(rng.uniform(-0.012, 0.012)), 4), yaw=round(float(rng.uniform(-0.25, 0.25)), 3),
                mass=round(float(rng.uniform(0.85, 1.3)), 3), mu=round(float(rng.uniform(0.78, 0.95)), 3)),
                place=[round(float(rng.uniform(-0.05, 0.05)), 3), round(float(rng.uniform(0.07, 0.17)), 3)])


def draw_stack(rng, k):
    """The cube set down on a drawn base cube (size, mass, position all drawn); the same pose draw on the picked cube."""
    s = round(float(rng.uniform(0.015, 0.025)), 4); dxy = [round(float(rng.uniform(-0.04, 0.04)), 3), round(float(rng.uniform(0.08, 0.16)), 3)]
    return dict(family="stack", k=k, obj="cube3", base=dict(size=s, mass=round(float(rng.uniform(0.06, 0.2)), 3), dxy=dxy),
                pert=dict(dx=round(float(rng.uniform(-0.012, 0.012)), 4), dy=round(float(rng.uniform(-0.012, 0.012)), 4), yaw=round(float(rng.uniform(-0.25, 0.25)), 3),
                          mass=round(float(rng.uniform(0.85, 1.3)), 3), mu=round(float(rng.uniform(0.78, 0.95)), 3)), place=dxy)


def draw_catch(rng, k):
    """A tossed ball: launch point drawn in distance, bearing and height, flight time drawn; the catch pose comes from reach."""
    d = float(rng.uniform(2.0, 4.0)); b = float(rng.uniform(-0.5, 0.5)); dz = float(rng.uniform(-0.1, 0.4)); T = float(rng.uniform(0.6, 0.9))
    return dict(family="catch", k=k, p0=[round(d*np.cos(b), 3), round(d*np.sin(b), 3), round(dz, 3)], T=round(T, 3))


def draw_wrap(rng, k):
    """A standing tool: handle radius, length, grasp height, mass drawn; the certificate predicts the tilt it can hold."""
    r = round(float(rng.uniform(0.009, 0.017)), 4); L = round(float(rng.uniform(0.5, 1.2)), 3); g = round(float(rng.uniform(0.08, 0.2)), 3)
    return dict(family="wrap", k=k, r=r, L=L, g=g, mass=round(float(rng.uniform(0.2, 1.3)), 3))


def draw_throw(rng, k):
    """A floor target at a drawn distance and bearing; the throw is searched (state release in the loop, a short refine warm from the
    nearest stored throw) and then judged on fresh plants at both timesteps and on 4 draws of the perturbation distribution."""
    return dict(family="throw", k=k, dist=round(float(rng.uniform(4.0, 8.0)), 2), az_deg=round(float(rng.uniform(-20.0, 20.0)), 1))


DRAWS = dict(place=draw_place, stack=draw_stack, catch=draw_catch, wrap=draw_wrap, throw=draw_throw)


# ------------------------------------------------------------------ the compiler: a configuration -> capability -> run
def _register(cfg):
    from engine import precision_pinch as PP
    if cfg["family"] in ("place", "stack"):
        if "cube25" not in PP.OBJECTS: PP.OBJECTS["cube25"] = dict(kind="box", size=(0.0125, 0.0125, 0.0125), mass=0.040, h=0.025, width=0.025)
        if cfg["family"] == "stack":
            b = cfg["base"]; nm = f"cube3_stack_k{cfg['k']}"
            PP.OBJECTS[nm] = dict(kind="box", size=(0.015, 0.015, 0.015), mass=0.060, h=0.03, width=0.03, extras=[dict(kind="box", size=(b["size"],)*3, mass=b["mass"], dxy=tuple(b["dxy"]))])
            return nm
        return cfg["obj"]
    return None


def run_cfg(cfg, dt):
    """One configuration at one timestep. Returns a flat row (ok, reasons, numbers)."""
    t0 = time.time(); row = dict(family=cfg["family"], k=cfg["k"], dt=dt, cfg=cfg)
    try:
        if cfg["family"] in ("place", "stack"):
            from engine import precision_pinch as PP, object_path as OP
            name = _register(cfg); os.environ["PLACE"] = f"{cfg['place'][0]},{cfg['place'][1]}"
            plant0 = PP.plant
            def plant_p(nm, dt_, pert=None):      # the sealed-suite draw: pose in the scene, mass and friction on the model
                S = plant0(nm, dt_, {k: v for k, v in (pert or {}).items() if k in ("dx", "dy", "yaw")}); PP.apply_object_perturbation(S["m"], nm, pert or {}); return S
            PP.plant = plant_p
            try:
                if cfg["family"] == "stack" and not os.path.exists(f"{OP.OUT}/plan_{name}.json"):      # the grasp plan depends only on the picked cube: reuse cube3's
                    import shutil; shutil.copy(f"{OP.OUT}/plan_cube3.json", f"{OP.OUT}/plan_{name}.json")
                P = OP.load_plan(name)
                if not P["feasible"]: row.update(ok=False, reasons=["plan infeasible: " + str(P.get("reason"))]); return row
                r = OP.execute(name, P, dt=dt, seed=0, pert=cfg["pert"], verbose=False)
            finally: PP.plant = plant0
            row.update(ok=bool(r["ok"]), reasons=r["reasons"], lift=r["lift"], slip=r["slip"], place_err_mm=(None if not r.get("place") else round(1000*r["place"]["err_xy"], 1)), upright=(None if not r.get("place") else r["place"]["upright"]))
        elif cfg["family"] == "catch":
            from engine import catch as CT
            CT.LAUNCH["toss"] = dict(p0=CT.P_C + np.array(cfg["p0"]), T=cfg["T"])
            r = CT.run("toss", dt, float(os.environ.get("CATCH_TCLOSE", "0.08")), os.environ.get("V1_RECORD"), verbose=False)   # close when predicted time-to-arrival <= CATCH_TCLOSE s (0.08 since 2026-11-17; was 0.10)
            row.update(ok=bool(r["ok"]), reasons=([] if r["ok"] else [r.get("fail") or "not held"]), arrival_speed=r.get("arrival_speed"), reach_mm=r.get("reach_mm"), contacts=r.get("contacts_end"), world=r.get("world"))
        elif cfg["family"] == "wrap":
            from engine import wrap_hold as WH
            nm = f"tool_k{cfg['k']}"; r_, L_, g_, M_ = cfg["r"], cfg["L"], cfg["g"], cfg["mass"]
            WH.TOOLS[nm] = dict(r=r_, L=L_, g=g_, parts=[dict(kind="cylinder", size=(r_, (L_ - 0.0)/2), pos=(0, 0, -(L_/2 - g_)), mass=M_)], support="floor", total=M_)
            os.environ["WRAP_CLOSE"] = "all"
            r = WH.run(nm, dt, 90.0, os.environ.get("V1_RECORD"), verbose=False)
            cert = WH.certify(nm, r, verbose=False) if r.get("contact_set") else dict(predicted_tilt_deg=None)
            cap = r.get("capability") or {}
            # the wrap's pass: lifted and held through the 2 s hold (the tilt it then survives is the capability, measured against the certificate)
            held_hold = any(ev.get("event") == "hold" and ev.get("contacts") for ev in r.get("events", [])) and r.get("lift", 0) >= 0.08
            th, ct = cap.get("tilt_deg"), cert.get("predicted_tilt_deg")
            wr_ = r.get("world") or {}; held_hold = held_hold and not wr_.get("reasons")
            row.update(world=r.get("world"), ok=bool(held_hold), reasons=([] if held_hold else [r.get("fail") or "+".join(wr_.get("reasons") or []) or "not held through the hold"]), tilt_held=th, cert_tilt=ct, cert_err_deg=(None if th is None or ct is None else round(float(th) - float(ct), 1)), lift=r.get("lift"), contacts_hold=next((ev.get("contacts") for ev in r.get("events", []) if ev.get("event") == "hold"), None))
        elif cfg["family"] == "throw":
            # one search per configuration (the many-actors part): the target is new, the construction is the stored one
            from engine import throw_target as TT, throw_release as TR
            tgt = dict(dist=float(cfg["dist"]), az=float(np.radians(cfg["az_deg"]))); S_b = TT.plant(TT.DTS[0])
            # warm from the nearest stored throw in distance AND bearing, and keep ITS wind-up reference: the knots were found on that
            # reference (card 01 rebuilt a reference per target and the 30-iteration refine lost the throw: 2.4-3.0 m/s at 6.8-7.3 m)
            from engine import throw_atlas as TA
            stored = TA.store()          # the four October solutions + every passing throw-atlas point (2026-11-15)
            warm = min(stored, key=lambda n: abs(stored[n][0] - cfg["dist"])/5.0 + abs(stored[n][1] - cfg["az_deg"])/20.0)
            L, C0 = TT.load_ledger(f"{TT.OUT}/{warm}.json"); C = TR.StateConstruction.__new__(TR.StateConstruction)
            C.ref = C0.ref; C.nT = C0.nT; C.tgt = tgt; C.xy, C.c = TT.target_xy(S_b, tgt); C.xy = np.asarray(C.xy); C.c = np.asarray(C.c)
            # B7 LATENCY LADDER (THROW_LADDER=1): the stored solution's release is state-triggered, so it may already hit a nearby target.
            # Check it as is (10 rollouts), then after a short refine, and pay the full search only if both fail. Same pass rule.
            ladder = [0, 15, int(os.environ.get("THROW_ITERS", "60"))] if os.environ.get("THROW_LADDER") == "1" else [int(os.environ.get("THROW_ITERS", "60"))]
            secs = 0.0; zb = np.array(L["z"]); rung = None
            for it_ in ladder:
                if it_ > 0:
                    (fb, zb, rb, meta), hist, s_ = TT.search(C, 100 + cfg["k"], it_, 16, objective="error", sigma=0.05, z0=np.array(L["z"]), loop_dts=(dt,)); secs += s_
                chk = TT.check_r1(C, zb, perts=TT.PERTS_R1[:4]); rung = it_
                if chk["nominal_hit_both"] and chk["n_pass_v2"] >= 3: break
            row["ladder_rung"] = rung
            if os.environ.get("V1_RECORD"):        # render: the judged solution replayed once at this dt on the throw plant, recorded
                import mujoco
                S_r = TT.plant(dt); tr_ = C.run(S_r, zb, record=True)["trace"]
                np.savez_compressed(os.environ["V1_RECORD"], qpos=tr_["q"], dt=tr_["dt"], ball_traj=tr_.get("ball_traj"), release_step=tr_.get("release_step"))
                mujoco.mj_saveModel(S_r["m"], os.environ["V1_RECORD"][:-4] + ".mjb", None)
            row.update(ok=bool(chk["nominal_hit_both"] and chk["n_pass_v2"] >= 3), reasons=([] if chk["nominal_hit_both"] else ["nominal miss"]) + ([] if chk["n_pass_v2"] >= 3 else [f"draws {chk['n_pass_v2']}/4"]),
                       err_both=[o["err"] for o in chk["nominal"]], speed=chk["nominal"][0]["speed"], world=chk["nominal"][0].get("world"), nominal_reasons=[o["reasons"] for o in chk["nominal"]], draws_pass=chk["n_pass_v2"], warm=warm, search_secs=round(secs), z=zb.tolist())
    except Exception as ex:
        row.update(ok=False, reasons=["error: " + str(ex)[:160]], trace=traceback.format_exc()[-600:])
    row["secs"] = round(time.time() - t0); return row


def _job(args):
    cfg, dt = args; os.nice(int(os.environ.get("NIGHT_NICE", "0"))); os.environ.setdefault("MUJOCO_GL", "egl"); return run_cfg(cfg, dt)


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k/n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/d; return (round(c - h, 3), round(c + h, 3))


def fanout(family, n, seed, workers=WORKERS, artifact=None):
    """n configurations drawn with `seed`, each at both timesteps, in `workers` processes. Writes the rows and a summary."""
    rng = np.random.default_rng(seed); cfgs = [DRAWS[family](rng, k) for k in range(n)]
    if family in ("place", "stack"):          # plans are built once, serially (the planner writes a cache file per object name)
        from engine import object_path as OP
        for cfg in cfgs:
            nm = _register(cfg)
            if cfg["family"] == "stack" and not os.path.exists(f"{OP.OUT}/plan_{nm}.json"):
                import shutil; shutil.copy(f"{OP.OUT}/plan_cube3.json", f"{OP.OUT}/plan_{nm}.json")
            if not os.path.exists(f"{OP.OUT}/plan_{nm}.json"): print(f"planning {nm}", flush=True); OP.load_plan(nm)
    jobs = [(cfg, dt) for cfg in cfgs for dt in (DTS if family != "throw" else DTS[:1])]; t0 = time.time()
    for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v_] = "1"       # one thread per worker: spinning BLAS threads starved every worker under the shared load
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers) as pool:
        rows = []
        for row in pool.imap_unordered(_job, jobs):
            rows.append(row); print(f"  [{family} k{row['k']} dt {row['dt']}] ok {row['ok']} {row.get('reasons')} {row['secs']} s", flush=True)
    by_k = {}
    for r in rows: by_k.setdefault(r["k"], {})[r["dt"]] = r
    both = [k for k, d in by_k.items() if all(d.get(dt, {}).get("ok") for dt in (DTS if family != "throw" else DTS[:1]))]   # a throw row's ok already covers both timesteps
    p1 = sum(1 for r in rows if r["dt"] == DTS[0] and r["ok"]); p5 = sum(1 for r in rows if r["dt"] == DTS[1] and r["ok"]) if family != "throw" else p1
    errs = sum(1 for r in rows if any(str(x).startswith("error") for x in (r.get("reasons") or [])))
    reasons = {}
    for r in rows:
        for x in (r.get("reasons") or []): reasons[x[:40]] = reasons.get(x[:40], 0) + 1
    lo, hi = wilson(len(both), n)
    summ = dict(family=family, n=n, seed=seed, n_runs=len(rows), pass_1ms=round(p1/n, 3), pass_05ms=round(p5/n, 3), pass_both=round(len(both)/n, 3), both_ci_lo=lo, both_ci_hi=hi, errors=errs,
                dt_disagree=sum(1 for k, d in by_k.items() if d.get(DTS[0], {}).get("ok") != d.get(DTS[1], {}).get("ok")), reasons=dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8]), secs=round(time.time() - t0), workers=workers)
    out = dict(summary=summ, rows=sorted(rows, key=lambda r: (r["k"], r["dt"])), configs=cfgs)
    path = artifact or f"{OUT}/fanout_{family}_s{seed}.json"; json.dump(out, open(path, "w"), indent=1, default=float)
    print(f"[fanout {family} n{n} s{seed}] both {summ['pass_both']} [{lo}, {hi}] 1ms {summ['pass_1ms']} 0.5ms {summ['pass_05ms']} errors {errs} | {summ['secs']} s -> {path}", flush=True)
    return summ


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "smoke":
        fam = sys.argv[2]; cfg = DRAWS[fam](np.random.default_rng(1), 0); print(json.dumps(cfg)); os.environ.setdefault("MUJOCO_GL", "egl")
        r = run_cfg(cfg, 1e-3); print("SMOKE", json.dumps(r, default=float)[:1200], flush=True)
    elif cmd == "fanout":
        fanout(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else WORKERS)
