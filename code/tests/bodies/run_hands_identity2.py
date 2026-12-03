"""H5b port identity, stage 2 (after stage 1 found ~1e-6 drift between today's predict and the 2026-10-21 committed plans):
 a. legacy route 'shadow' (HANDS entry pointing at models/menagerie_hands; predict only, which writes nothing beside the model) vs the
    ext route, both run NOW with SH.OUT redirected: plans/prediction must be exactly equal (isolates the port from code/library drift);
 b. the committed 2026-10-21 plans copied into the redirected OUT for the ext route, then the validated cube2 z_A replayed at seed 0
    nominal 1 / 0.5 ms vs the recorded rows (isolates the plant + rollout from the planner drift).
Single episodes only."""
import json, os, sys, time, shutil
os.environ.setdefault("H2_SEED", "0"); os.environ.setdefault("H5_CLOSE", "h2")
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/ports/hands"
from engine import second_hand as SH
from bodyspec.adapters import hands as A
sys.path.insert(0, HERE); import run_hands_port as P
stamp = time.strftime("%Y%m%d_%H%M%S"); res = f"{os.environ.get('SCRATCH', '/tmp')}/hands_res2_{stamp}"; hid = "shadow_hand_right"
import numpy, scipy, mujoco
rep = dict(made=time.strftime("%Y-%m-%d %H:%M %Z"), python=sys.executable, versions=dict(numpy=numpy.__version__, scipy=scipy.__version__, mujoco=mujoco.__version__))
A.register(hid)
STAGES = sys.argv[1] if len(sys.argv) > 1 else "ab"
if "a" in STAGES:
  with A.results_dir(f"{res}/now"):
    Pl = P.j(SH.predict("shadow")); Pe = P.j(SH.predict(hid))
    rep["predict_now_legacy_vs_ext"] = {k: Pl[k] == Pe[k] for k in Pl if k != "hand"}
    a = json.load(open(f"{res}/now/shadow/plans.json")); b = json.load(open(f"{res}/now/{hid}/plans.json")); rep["plans_now_equal"] = a == b
  print("a.", rep, flush=True)
os.makedirs(f"{res}/committed/{hid}", exist_ok=True)
shutil.copy(f"{P.H5B}/shadow/plans.json", f"{res}/committed/{hid}/plans.json")
with A.results_dir(f"{res}/committed"):
    V = json.load(open(f"{P.H5B}/shadow/cube2/validation_h2_zA.json")); z = V["z"]; rr = {}
    sc = SH.scene(hid, "cube2"); txt = open(sc).read()
    import glob
    rep["scene_identical_to_legacy_cached"] = [os.path.basename(p) for p in glob.glob(f"{P.LEGACY_SCENES}/scene_h5b_*.xml") if open(p).read() == txt]
    for dt, key in ((0.001, "s0/nominal@1ms"), (0.0005, "s0/nominal@0.5ms")):
        r = P.j(P.strip(SH.run_one(hid, "cube2", z, dt))); want = V["rows"][key]
        diff = sorted(k for k in set(r) | set(want) if r.get(k) != want.get(k)); rr[key] = dict(equal=not diff, diff=diff, ok=r.get("ok"), recorded_ok=want.get("ok"))
        print("b.", key, rr[key], flush=True)
    rep["replay_committed_plans"] = rr
p = f"{OUT}/hands_identity2_{stamp}.json"; json.dump(rep, open(p, "w"), indent=1, default=str); print("wrote", p, rep)
