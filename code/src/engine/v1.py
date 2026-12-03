"""MOVEMENT ENGINE v1.0 — the single entry point (docs/RELEASE_v1_PLAN.md).

goal (task IR) -> world (shared table world) -> planner (task_ir.compile_goal) -> engine (task_ir.run_ir + capability
executors) -> verified effect (predicates on the final simulated world + world audit) -> truthful render (labelled replay).

usage:
  python -m engine.v1 list
  python -m engine.v1 run <task.json> [--dt 0.001|0.0005|both] [--out result.json]
  python -m engine.v1 gen <capability> --seed S --k K                  print one generated task (no simulation)
  python -m engine.v1 bench <capability> --seed S [--n N] [--k0 K] [--dt both] [--out DIR]
  python -m engine.v1 freeze                                           record the generator hash (results/release_v1/FROZEN.json)
  python -m engine.v1 summary <bench.jsonl>

A task passes a bench only if it passes at EVERY requested dt. Release seeds (>= 100) refuse to run unless the generator hash
matches FROZEN.json. The v1 configuration (shared table world, throw latency ladder) is fixed here, before any engine import."""
import sys, os, json, time, hashlib, inspect, resource, argparse
from pathlib import Path

V1_ENV = dict(SHARED="1", THROW_LADDER="1")          # the configuration of the B3 held-out bench (seed 7): one table world, rung ladder
for _k, _v in V1_ENV.items(): os.environ.setdefault(_k, _v)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from movement_law.paths import REPO                 # noqa: E402

OUT = REPO / "results" / "release_v1"

if os.environ.get("V1_TRACE_OPENS"):
    # asset audit for the clean-checkout package: log every file under the repo or the models dir that the engine opens for reading
    _trace_f = os.environ["V1_TRACE_OPENS"]; _roots = (str(REPO), os.environ.get("MOVEMENT_LAW_MODELS", str(REPO.parent / "models")))
    def _hook(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            pth = os.path.abspath(os.fsdecode(args[0])); mode = args[1] if len(args) > 1 else "r"
            if pth.startswith(_roots) and (mode is None or "r" in str(mode) or mode == 0) and "/src/" not in pth and "/.venv" not in pth:
                with open(_trace_f, "a") as _f: _f.write(pth + "\n")
    sys.addaudithook(_hook)
RELEASE_SEED_MIN = 100
VERSION = "1.0.0-dev"


# ------------------------------------------------------------------ capabilities
def _ir_cap(name, desc, gen, status, bar):
    return dict(name=name, kind="ir", desc=desc, gen=gen, status=status, bar=bar)


def gen_place(k, seed):
    from engine import task_ir as TI
    return TI.gen_task(k, seed, mixed=False)


def gen_mixed(k, seed):
    from engine import task_ir as TI
    return TI.gen_task(k, seed, mixed=True)


def _toss(rng):
    import numpy as np
    d_ = float(rng.uniform(2.0, 4.0)); b_ = float(rng.uniform(-0.5, 0.5))
    return dict(p0=[round(d_*np.cos(b_), 3), round(d_*np.sin(b_), 3), round(float(rng.uniform(-0.1, 0.4)), 3)], T=round(float(rng.uniform(0.6, 0.9)), 3))


def gen_catch(k, seed):
    """One toss, drawn as task_ir.gen_task draws it (distance 2-4 m, bearing +-0.5 rad, height -0.1..0.4 m, flight 0.6-0.9 s)."""
    import numpy as np
    rng = np.random.default_rng([seed, 7001, k])
    return dict(name=f"catch{seed}_{k}", shape="catch", scene=dict(objects=[dict(id="ball", kind="ball", xy=[0.6, 0.0], toss=_toss(rng))]), goal=[["caught", "ball"]])


def gen_throw(k, seed):
    """One floor target inside the atlas envelope (5.5-8 m, +-20 deg; the envelope the store covers, docs/RELEASE_v1_PLAN.md C2)."""
    import numpy as np
    rng = np.random.default_rng([seed, 7002, k]); r_ = float(rng.uniform(5.5, 8.0)); a_ = np.radians(float(rng.uniform(-20.0, 20.0)))
    return dict(name=f"throw{seed}_{k}", shape="throw", scene=dict(objects=[dict(id="ball", kind="ball", xy=[0.6, 0.0]), dict(id="t", kind="target", xy=[round(r_*np.cos(a_), 2), round(r_*np.sin(a_), 2)])]),
                goal=[["hit", "ball", "t"]])


def gen_wrap(k, seed):
    import numpy as np
    rng = np.random.default_rng([seed, 7003, k])
    return dict(name=f"wrap{seed}_{k}", shape="wrap", scene=dict(objects=[dict(id="tool", kind=str(rng.choice(["broom", "pole"])), xy=[0.4, -0.3])]), goal=[["held", "tool"]])


def gen_push(k, seed):
    from engine import v1_body as VB
    return VB.gen_push(k, seed)


def gen_push_fric(k, seed):
    from engine import v1_body as VB
    return VB.gen_push_fric(k, seed)


def gen_carry(k, seed):
    from engine import v1_body as VB
    return VB.gen_carry(k, seed)


def gen_walkto(k, seed):
    from engine import v1_body as VB
    return VB.gen_walkto(k, seed)


def gen_wipe(k, seed):
    from engine import v1_body as VB
    return VB.gen_wipe(k, seed)


def gen_fall(k, seed):
    from engine import v1_body as VB
    return VB.gen_fall(k, seed)


def gen_wide(k, seed):
    from engine import task_wide as TW
    return TW.gen_task_wide(k, seed)


def gen_widemix(k, seed):
    from engine import task_wide as TW
    return TW.gen_task_wide_mixed(k, seed)


def gen_wide3(k, seed):
    from engine import task_wide as TW
    return TW.gen_task_wide3(k, seed)


def gen_wide2(k, seed):
    from engine import task_wide as TW
    return TW.gen_task_wide2(k, seed)


def gen_corner(k, seed):
    from engine import task_corner as TC
    return TC.gen_task_corner(k, seed)


def gen_corner4(k, seed):
    from engine import task_corner as TC
    return TC.gen_task_corner4(k, seed)


def gen_wide4r(k, seed):
    from engine import task_rearrange as TR
    return TR.gen_task_wide4r(k, seed)


def gen_wide4(k, seed):
    from engine import task_rearrange as TR
    return TR.gen_task_wide4(k, seed)


WIDE_CAPS = ("wide", "widemix", "wide3", "wide2", "corner", "wide4", "corner4", "wide4r")      # v1.0.1 dev: own generator hash (generator_hash_wide) and freeze file (FROZEN_WIDE.json); the v1 hash is untouched


CAPS = {
    "place": _ir_cap("place", "pick-place / stack / bin on the table (pinch grasp, contact-gated set-down)", gen_place, "in engine", 0.70),
    "throw": _ir_cap("throw", "throw a ball to hit a floor target 5.5-8 m away, +-20 deg", gen_throw, "in engine", 0.75),
    "catch": _ir_cap("catch", "catch a tossed ball (2-4 m, +-0.5 rad) in one hand", gen_catch, "in engine", 0.75),
    "wrap": _ir_cap("wrap", "pick up and hold a long tool in a whole-hand wrap", gen_wrap, "in engine", 0.80),
    "mixed": _ir_cap("mixed", "two-step tasks mixing place, catch, wrap and throw in one world", gen_mixed, "in engine", 0.70),
    "push": dict(name="push", kind="body", desc="recover balance from a push (30-200 N, situations: flat/friction/slope/payload/delay)", gen=gen_push, status="in engine", bar=0.75),
    "pushfric": dict(name="pushfric", kind="body", desc="DEV ONLY: push recovery on friction floors (validation draws for the low-friction rule)", gen=gen_push_fric, status="dev", bar=0.75),
    "carry": dict(name="carry", kind="body", desc="stand holding a load 10 s: on the head (pot <=40 kg, box <=32 kg) or between the palms (<=6-8 kg)", gen=gen_carry, status="in engine", bar=0.75),
    "walkto": dict(name="walkto", kind="body", desc="step to a new stance 3-15 cm away (any direction): error <= 3 cm, |yaw| <= 5 deg, no tip", gen=gen_walkto, status="in engine", bar=0.75),
    "wipe": dict(name="wipe", kind="body", desc="pick a scrub brush in a finger wrap and wipe a drawn 8-12 cm patch on the counter (coverage >= 0.8, 2-8 N)", gen=gen_wipe, status="experimental", bar=0.70),
    "fall": dict(name="fall", kind="body", desc="hard push (150-320 N): recover, or fall head-free and come to rest", gen=gen_fall, status="in engine", bar=0.80),
    "wide": dict(name="wide", kind="wide", desc="DEV (v1.0.1): table tasks across a 1.2 m table, real stepping between stations, multi-hop relays, 1-3 goals", gen=gen_wide, status="dev", bar=0.50),
    "widemix": dict(name="widemix", kind="wide", desc="DEV (v1.0.1): wide-table work, then catch and/or throw at the last stance (2-4 goals)", gen=gen_widemix, status="dev", bar=0.50),
    "wide2": dict(name="wide2", kind="wide", desc="DEV (v1.0.1): carries both ways along the wide table (left hand toward -y, right toward +y); needs WIDE_ISOLATE=1", gen=gen_wide2, status="dev", bar=0.50),
    "corner": dict(name="corner", kind="wide", desc="DEV (v1.0.1): an L counter of two wide tables, work on both joined by a turning walk (objects stay on their table)", gen=gen_corner, status="dev", bar=0.50),
    "corner4": dict(name="corner4", kind="wide", desc="DEV (v1.0.1): the L counter with rearrangement parts (stacked starts, parks) on either table; raised picks need raised_cert.json", gen=gen_corner4, status="dev", bar=0.50),
    "wide4r": dict(name="wide4r", kind="wide", desc="DEV (v1.0.1): wide4 rearrangements the right hand alone can do (planner-selected draws; raised picks need raised_cert.json)", gen=gen_wide4r, status="dev", bar=0.50),
    "wide4": dict(name="wide4", kind="wide", desc="DEV (v1.0.1): rearrangement from stacked starts (unstack, reverse a tower, swap occupied tops, dig out, move a stack, Sussman); raised picks need raised_cert.json", gen=gen_wide4, status="dev", bar=0.50),
    "wide3": dict(name="wide3", kind="wide", desc="DEV (v1.0.1): longer wide-table sequences, 3-5 place goals over 4-5 movables (two towers, bin4, sort3, tower + bin)", gen=gen_wide3, status="dev", bar=0.50),
}
BODY_SHAPES = ("push", "fall", "carry", "walkto", "wipe")
PLANNED = {}


# ------------------------------------------------------------------ provenance
def generator_hash():
    """Hash of the source of every task generator v1 uses (frozen before a release run)."""
    from engine import task_ir as TI
    from engine import v1_body as VB
    src = "".join(inspect.getsource(f) for f in (TI.gen_task, gen_place, gen_mixed, _toss, gen_catch, gen_throw, gen_wrap, VB._row, VB.gen_push, VB.gen_fall, VB.gen_carry, VB.gen_walkto, VB.gen_wipe))
    src += json.dumps([VB.PUSH_MU_HOLD]) + json.dumps([VB.FLAGS, VB.FALL_MODE, VB.KINDS_PUSH, sorted(map(list, VB.CARRY_RANGE)), VB.CARRY_T])
    src += json.dumps(TI.CATALOG, sort_keys=True, default=str) + json.dumps(V1_ENV, sort_keys=True)
    return hashlib.sha256(src.encode()).hexdigest()[:16]


# Wide-world generator versions (2026-11-23, Rohit: a new catalog is a new version; the frozen v1 is never overwritten). v1: the left side
# of the catalog empty (every result before WIDE_LEFT_CERT); v2_left: catalog_ext's versioned left catalog read (WIDE_LEFT_CERT=1).
WIDE_HASHES = {"v1": "425a47c84031385b", "v2_left": "9eeaf6c091c2ed29"}


def generator_version():
    """Which wide generator version this process draws from (WIDE_HASHES): v2_left with the left catalog on, else v1."""
    from engine import catalog_ext as CX
    return "v2_left" if CX.LEFT_ON else "v1"


def generator_hash_wide():
    """Hash of the wide-world generators and everything they draw from: their source, the planner/geometry constants, the catalog
    extension and the CERTIFIED kind list (a newly certified kind changes the tasks, so it changes this hash)."""
    from engine import task_wide as TW, catalog_ext as CX, task_ir as TI
    src = "".join(inspect.getsource(f) for f in (TW.gen_task_wide, TW.gen_task_wide_mixed, TW.gen_task_wide3, TW.gen_task_wide2, TW.two_way_kinds, TW._toss, TW._target, gen_wide, gen_widemix, gen_wide3, gen_wide2, gen_corner))
    from engine import task_corner as TC
    from engine import task_rearrange as TR, blocks_plan as BP
    src += inspect.getsource(TC.gen_task_corner4) + inspect.getsource(TC.subtask_clear4) + inspect.getsource(gen_corner4) + json.dumps(TC.CORNER4_PAIRS)
    src += inspect.getsource(TR.gen_task_wide4r) + inspect.getsource(TR.right_only) + inspect.getsource(gen_wide4r) + json.dumps([TR.WIDE4R_SHAPES, TR.WIDE4R_DRAWS])
    src += inspect.getsource(TR.gen_task_wide4) + inspect.getsource(gen_wide4) + json.dumps(dict(shapes4=TR.WIDE4_SHAPES, tops=TR.TOPS_ANY, room=TR.PARK_ROOM, max_level=BP.MAX_LEVEL))
    src += inspect.getsource(TC.gen_task_corner) + inspect.getsource(TC.subtask_clear) + json.dumps(dict(pairs=TC.CORNER_PAIRS, layouts={k: [list(map(float, v_)) for v_ in v.values()] for k, v in TC.LAYOUTS.items()}, robot=TC.ROBOT_HALF, margin=TC.MARGIN))
    src += json.dumps(dict(shapes2=TW.WIDE2_SHAPES, left=sorted(CX.CERTIFIED_LEFT), yaw_left=CX.YAW_OK_LEFT, band_left=CX.BAND_LEFT), sort_keys=True)
    src += json.dumps(dict(shapes3=TW.WIDE3_SHAPES, tower_kinds=TW.TOWER_KINDS, bin_gap=TW.BIN_GAP_Y, tall_clear=TW.WP.TALL_CLEAR))
    src += json.dumps(dict(shapes=TW.WIDE_SHAPES, mixed=TW.MIXED_SHAPES, y=(TW.Y_LO, TW.Y_HI), x=(TW.X_LO, TW.X_HI), table=(TW.TABLE_HY, TW.TABLE_CY)))
    src += json.dumps({k: [v[0], v[1]] for k, v in CX.NEW.items()}, sort_keys=True, default=str) + json.dumps(sorted(CX.CERTIFIED)) + json.dumps([CX.YAW_OK, CX.YAW_MAX_DEG, CX.BAND], sort_keys=True)
    src += json.dumps(TI.CATALOG, sort_keys=True, default=str)
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def _column_aim():
    """The set-down target rule a wide/corner run used (column aim is the default since 2026-11-21; absent env no longer means off)."""
    from engine import task_wide as TW
    return bool(TW.COLUMN_AIM)


def code_hash():
    import subprocess
    try: return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception: return None


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k/n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*((p*(1 - p)/n + z*z/(4*n*n))**0.5)/d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def peak_rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1)


# ------------------------------------------------------------------ run
def run_task(spec, dts=(1e-3, 5e-4), verbose=False, render=None):
    """Run one task at each dt. Pass = every goal predicate holds on the final world at EVERY dt."""
    from engine import task_ir as TI
    if spec.get("shape") in BODY_SHAPES:
        from engine import v1_body as VB
        runs = []
        for dt in dts:
            try:
                if render:
                    from engine import v1_render as VR
                    with VR.Capture() as cap: r = VB.run_body(spec, dt)
                    try:
                        why = "; ".join(str(c.get("reason")) for c in r.get("checks", []))[:110]
                        fe = (r.get("detail") or {}).get("fall_entry")
                        fe = f" | library fall {fe['entry']}, heading {fe['heading_deg']:+.0f} deg at commit" if fe else ""
                        r["render"] = VR.render_body(cap, str(Path(render).with_suffix("")) + f"_dt{dt:g}.mp4", f"{spec['name']} ({spec['shape']}): {'PASS' if r['ok'] else 'FAIL'}{fe}",
                                                     f"MuJoCo, sim dt {dt:g} s, real time, replay of the simulated states | {why}")
                    except Exception as ex: r["render_error"] = repr(ex)[:300]
                else: r = VB.run_body(spec, dt)
                runs.append(r)
            except Exception as ex: runs.append(dict(dt=dt, ok=False, error=repr(ex)[:400], wall_s=0.0))
        return dict(task=spec.get("name"), ok=all(r.get("ok") for r in runs), spec=spec, runs=runs, version=VERSION, code=code_hash(),
                    generator=generator_hash(), env=dict(V1_ENV, **{k: os.environ[k] for k in ("WALK", "RESTAND", "CATCH_GIVE", "CATCH_SEQ", "THROW_GRIP", "WALK_SETTLE", "WALK_STEP", "FALL_REACH_SCALE", "V1_PUSH_FLAGS", "V1_PUSH_MU_HOLD", "V1_FALL_MODE", "WALK_MAX", "V1_WIPE_FREF", "V1_WIPE_DZ_MAX", "V1_BIN_REGION", "V1_WIPE_ADM_K", "V1_WIPE_KDOWN", "CATCH_GATE_DT", "CATCH_TCLOSE", "CATCH_FCLOSE", "FALL_GATE_DT", "HOLD_DT_REF", "HOLD_DT_REF_SCOPE", "CARRY_HOLD_DT_REF", "V1_WIPE_FLAT", "V1_WIPE_GAPK", "V1_WIPE_DENSE", "V1_WIPE_BODYC", "V1_WIPE_KTRUNK", "V1_WIPE_DWELL", "V1_WIPE_REFINE", "V1_WIPE_KTRUNK_PRESS", "V1_WIPE_TRUNK_FF", "V1_WIPE_KTRUNK_D", "V1_WIPE_KTRUNK_D_TAU", "V1_WIPE_REVERSE_CW", "V1_WIPE_DZ_DOWN", "V1_FALL_OUTER", "PLACE_AIM", "PLACE_AIM_BIAS", "PLACE_AIM_BIAS_LEFT") if k in os.environ}), peak_rss_mb=peak_rss_mb())
    if spec.get("world") == "corner":
        from engine import task_corner as TC
        runs = []
        for dt in dts:
            TI._drop_plant_cache(); t0 = time.time()
            try: r = TC.run_corner(spec, dt, seed=0, verbose=verbose)
            except Exception as ex: r = dict(ok=False, error=repr(ex)[:400])
            r["wall_s"] = round(time.time() - t0, 1); runs.append(r)
        return dict(task=spec.get("name"), ok=all(r.get("ok") for r in runs), spec=spec, runs=runs, version=VERSION, code=code_hash(),
                    generator=generator_hash_wide(), generator_version=generator_version(), column_aim=_column_aim(), env=dict(V1_ENV, **{k: os.environ[k] for k in ("WIDE_PLAN", "WIDE_ISOLATE", "WALK_TURN_STEP", "PLACE_AIM", "PLACE_AIM_BIAS", "PLACE_AIM_BIAS_LEFT", "WIDE_RAISED_PICK", "WIDE_PARK_TWO_WAY", "WIDE_COLUMN_AIM", "WIDE_YAW_ALIGN", "WIDE_YAW_ALIGN_DEV", "PICK_YAW_ALIGN", "PICK_YAW_HALF", "PLACE_INHAND", "WIDE_RELAY_LOOSE", "WIDE_RELAY_CLEAR_MIN", "WIDE_SQUARE_UP", "WIDE_STACK_CHECK", "WIDE_RECOVER", "WIDE_RECOVER_REARR", "WIDE_RESEAT", "WIDE_CHAIN_SEARCH", "WIDE_LANDING_CLEAR", "WIDE_DROP_CHECK", "WIDE_RELEASE_CHECK", "PINCH_STACK_DECOR", "WIDE_LEFT_CERT", "WIDE_TABLE_TRUE") if k in os.environ}), peak_rss_mb=peak_rss_mb())
    if spec.get("world") == "wide":
        from engine import task_wide as TW
        runs = []
        for dt in dts:
            TI._drop_plant_cache(); t0 = time.time()
            try: r = TW.run_wide(spec, dt, seed=0, verbose=verbose)
            except Exception as ex: r = dict(ok=False, error=repr(ex)[:400])
            r["wall_s"] = round(time.time() - t0, 1); runs.append(r)
        return dict(task=spec.get("name"), ok=all(r.get("ok") for r in runs), spec=spec, runs=runs, version=VERSION, code=code_hash(),
                    generator=generator_hash_wide(), generator_version=generator_version(), column_aim=_column_aim(), env=dict(V1_ENV, **{k: os.environ[k] for k in ("WIDE_HOP_MAX", "WIDE_WALK_SEG", "WIDE_PICK_X_OK", "WALK_SETTLE", "WALK_STEP", "WIDE_PLAN", "WIDE_TALL_CLEAR", "WIDE_FINAL_HOP", "WIDE_ISOLATE", "PLACE_AIM", "PLACE_AIM_BIAS", "PLACE_AIM_BIAS_LEFT", "WIDE_RAISED_PICK", "WIDE_PARK_TWO_WAY", "WIDE_COLUMN_AIM", "WIDE_YAW_ALIGN", "WIDE_YAW_ALIGN_DEV", "PICK_YAW_ALIGN", "PICK_YAW_HALF", "PLACE_INHAND", "WIDE_RELAY_LOOSE", "WIDE_RELAY_CLEAR_MIN", "WIDE_SQUARE_UP", "WIDE_STACK_CHECK", "WIDE_RECOVER", "WIDE_RECOVER_REARR", "WIDE_RESEAT", "WIDE_CHAIN_SEARCH", "WIDE_LANDING_CLEAR", "WIDE_DROP_CHECK", "WIDE_RELEASE_CHECK", "PINCH_STACK_DECOR", "WIDE_LEFT_CERT", "WIDE_TABLE_TRUE") if k in os.environ}), peak_rss_mb=peak_rss_mb())
    errs = TI.validate(spec)
    if errs: return dict(task=spec.get("name"), ok=False, error="invalid task: " + "; ".join(errs))
    runs = []
    for dt in dts:
        TI._drop_plant_cache(); t0 = time.time()
        rec = None
        if render:      # traces + compiled models go to a temp dir (the .mjb files are ~100 MB each); the mp4 and the qpos traces are kept
            import tempfile
            (OUT / "_tmp").mkdir(parents=True, exist_ok=True)       # on disk: /tmp is tmpfs here and its pages count against the job's memory cap
            tmp_rec = tempfile.mkdtemp(prefix="v1rec_", dir=OUT / "_tmp"); rec = f"{tmp_rec}/{Path(render).stem}_dt{dt:g}"
        try: r = TI.run_ir(spec, dt, seed=0, verbose=verbose, record=rec)
        except Exception as ex: r = dict(ok=False, error=repr(ex)[:400])
        r["wall_s"] = round(time.time() - t0, 1); runs.append(r)
        if render and rec:
            try:
                import shutil, glob
                from engine import v1_render as VR
                out_mp4 = str(Path(render).with_suffix("")) + f"_dt{dt:g}.mp4"; Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
                r["render"] = VR.render_run(rec, out_mp4, r)
                for f in glob.glob(f"{rec}_s*.npz"): shutil.move(f, str(Path(out_mp4).parent / Path(f).name))
            except Exception as ex: r["render_error"] = repr(ex)[:300]
            finally: shutil.rmtree(tmp_rec, ignore_errors=True)
    return dict(task=spec.get("name"), ok=all(r.get("ok") for r in runs), spec=spec, runs=runs, version=VERSION, code=code_hash(),
                generator=generator_hash(), env=dict(V1_ENV, **{k: os.environ[k] for k in ("WALK", "RESTAND", "CATCH_GIVE", "CATCH_SEQ", "THROW_GRIP", "WALK_SETTLE", "WALK_STEP", "FALL_REACH_SCALE", "V1_PUSH_FLAGS", "V1_PUSH_MU_HOLD", "V1_FALL_MODE", "WALK_MAX", "V1_WIPE_FREF", "V1_WIPE_DZ_MAX", "V1_BIN_REGION", "V1_WIPE_ADM_K", "V1_WIPE_KDOWN", "CATCH_GATE_DT", "CATCH_TCLOSE", "CATCH_FCLOSE", "FALL_GATE_DT", "HOLD_DT_REF", "HOLD_DT_REF_SCOPE", "CARRY_HOLD_DT_REF", "V1_WIPE_FLAT", "V1_WIPE_GAPK", "V1_WIPE_DENSE", "V1_WIPE_BODYC", "V1_WIPE_KTRUNK", "V1_WIPE_DWELL", "V1_WIPE_REFINE", "V1_WIPE_KTRUNK_PRESS", "V1_WIPE_TRUNK_FF", "V1_WIPE_KTRUNK_D", "V1_WIPE_KTRUNK_D_TAU", "V1_WIPE_REVERSE_CW", "V1_WIPE_DZ_DOWN", "V1_FALL_OUTER", "PLACE_AIM", "PLACE_AIM_BIAS", "PLACE_AIM_BIAS_LEFT") if k in os.environ}), peak_rss_mb=peak_rss_mb())


def _dts(s):
    return (1e-3, 5e-4) if s == "both" else (float(s),)


def cmd_bench(a):
    cap = CAPS.get(a.capability)
    if cap is None: sys.exit(f"capability {a.capability!r}: " + (f"planned, not built ({PLANNED[a.capability]})" if a.capability in PLANNED else "unknown"))
    if a.seed >= RELEASE_SEED_MIN:
        wide = a.capability in WIDE_CAPS; fz = OUT / ("FROZEN_WIDE.json" if wide else "FROZEN.json")
        if not fz.exists() or json.loads(fz.read_text())["generator"] != (generator_hash_wide() if wide else generator_hash()): sys.exit("release seed refused: generator not frozen or changed since freeze")
    out = Path(a.out or OUT / "bench"); out.mkdir(parents=True, exist_ok=True)
    fn = out / f"{a.capability}_s{a.seed}.jsonl"; dts = _dts(a.dt)
    done = {json.loads(l)["task"] for l in open(fn)} if fn.exists() else set()
    for k in range(a.k0, a.k0 + a.n):
        spec = cap["gen"](k, a.seed)
        if spec["name"] in done: continue           # resumable: one line per task
        r = run_task(spec, dts); r["k"] = k
        with open(fn, "a") as f: f.write(json.dumps(r, default=float) + "\n")
        fail = [(x.get("dt"), [s_.get("reasons") for s_ in x.get("steps", []) if not s_.get("ok")] or [c.get("reason") for c in (x.get("checks") or []) if not c.get("ok")] or x.get("error")) for x in r["runs"] if not x.get("ok")]
        print("V1BENCH", a.capability, spec["name"], "ok", r["ok"], "wall", [x["wall_s"] for x in r["runs"]], "rss", r["peak_rss_mb"], "fail", json.dumps(fail, default=str)[:300], flush=True)
    summary(fn)


def summary(fn):
    rows = [json.loads(l) for l in open(fn)]; k = sum(r["ok"] for r in rows); n = len(rows)
    per_dt = {}
    for r in rows:
        for x in r["runs"]: per_dt.setdefault(str(x.get("dt")), []).append(bool(x.get("ok")))
    s = dict(file=str(fn), n=n, passed=k, rate=round(k/n, 3) if n else None, wilson95=wilson(k, n),
             per_dt={d: f"{sum(v)}/{len(v)}" for d, v in per_dt.items()}, generators=sorted({r.get("generator") for r in rows}), codes=sorted({str(r.get("code")) for r in rows}),
             wall_s_mean=round(sum(x["wall_s"] for r in rows for x in r["runs"])/max(1, sum(len(r["runs"]) for r in rows)), 1),
             peak_rss_mb_max=max((r.get("peak_rss_mb", 0) for r in rows), default=0))
    s["mixed_versions"] = len(s["generators"]) > 1 or len(s["codes"]) > 1
    if s["mixed_versions"] and any(f"_s{x}" in str(fn) for x in range(RELEASE_SEED_MIN, RELEASE_SEED_MIN + 100)):
        s["INVALID"] = "release bench spans more than one code or generator hash"
    print("V1SUMMARY", json.dumps(s), flush=True); return s


def main(argv=None):
    p = argparse.ArgumentParser(prog="engine.v1"); sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("list")
    r = sp.add_parser("run"); r.add_argument("task"); r.add_argument("--dt", default="0.001"); r.add_argument("--out"); r.add_argument("--render", help="out.mp4 (one per dt)")
    g = sp.add_parser("gen"); g.add_argument("capability"); g.add_argument("--seed", type=int, default=0); g.add_argument("--k", type=int, default=0)
    b = sp.add_parser("bench"); b.add_argument("capability"); b.add_argument("--seed", type=int, required=True); b.add_argument("--n", type=int, default=12)
    b.add_argument("--k0", type=int, default=0); b.add_argument("--dt", default="both"); b.add_argument("--out")
    sp.add_parser("freeze"); sp.add_parser("freeze-wide"); s = sp.add_parser("summary"); s.add_argument("file")
    a = p.parse_args(argv)
    if a.cmd == "list":
        for c in CAPS.values(): print(f"{c['name']:8s} {c['status']:10s} bar {c['bar']:.2f}  {c['desc']}")
        for n_, d_ in PLANNED.items(): print(f"{n_:8s} {'planned':10s}            {d_}")
    elif a.cmd == "gen": print(json.dumps(CAPS[a.capability]["gen"](a.k, a.seed)))
    elif a.cmd == "run":
        spec = json.loads(Path(a.task).read_text()); res = run_task(spec, _dts(a.dt), verbose=True, render=a.render)
        txt = json.dumps(res, default=float, indent=1)
        if a.out: Path(a.out).write_text(txt)
        print("V1RESULT", json.dumps(dict(task=res["task"], ok=res["ok"], runs=[dict(dt=x.get("dt"), ok=x.get("ok"), wall_s=x.get("wall_s"), checks=x.get("checks"), error=x.get("error"), render=x.get("render") or x.get("render_error")) for x in res.get("runs", [])]), default=float))
    elif a.cmd == "bench": cmd_bench(a)
    elif a.cmd == "freeze":
        OUT.mkdir(parents=True, exist_ok=True); fz = dict(generator=generator_hash(), code=code_hash(), env=V1_ENV, at=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
        (OUT / "FROZEN.json").write_text(json.dumps(fz, indent=1)); print("FROZEN", fz)
    elif a.cmd == "freeze-wide":
        OUT.mkdir(parents=True, exist_ok=True); fz = dict(generator=generator_hash_wide(), code=code_hash(), env=V1_ENV, at=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
        (OUT / "FROZEN_WIDE.json").write_text(json.dumps(fz, indent=1)); print("FROZEN_WIDE", fz)
    elif a.cmd == "summary": summary(Path(a.file))


if __name__ == "__main__":
    main()
