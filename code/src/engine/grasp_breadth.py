"""B5 grasp breadth probe (2026-11-15 night): the derived-path planner on held-out shapes, picked and SET DOWN 10 cm along +y (PLACE),
at both dt. Objects: lying cylinder (cyl2x8, capsule r 10 mm x 80 mm), mug (tripod at the rim), plate standing in a slot (plate_slot).
usage: python -m engine.grasp_breadth [names...]   (name or name:gt, e.g. mug:tripod)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import h5a_heldout  # noqa: F401  (registers the held-out objects)
from engine import object_path as OP
names = sys.argv[1:] or ["cyl2x8", "mug:tripod", "plate_slot"]
out = f"{os.environ.get('REMOTE_OUT', '.')}/grasp_breadth.jsonl"
os.environ["PLACE"] = os.environ.get("PLACE", "0.0,0.10")
for nm_ in names:
    nm, gt = (nm_.split(":") + [None])[:2]
    if gt: os.environ["OBJECT_PATH_GT"] = gt
    else: os.environ.pop("OBJECT_PATH_GT", None)
    t0 = time.time(); P = OP.load_plan(nm); row = dict(name=nm, gt=gt, feasible=P["feasible"], grasp_type=P.get("grasp_type"), plan_secs=round(time.time() - t0), runs=[])
    if P["feasible"]:
        for dt in (1e-3, 5e-4):
            import gc, throw as T_; T_._CACHE.clear(); gc.collect()     # OOM fix (see task_ir._drop_plant_cache)
            t1 = time.time(); r = OP.execute(nm, P, dt=dt, verbose=False)
            row["runs"].append(dict(dt=dt, ok=r["ok"], reasons=r["reasons"], lift=r.get("lift"), slip=r.get("slip"), place=r.get("place"), secs=round(time.time() - t1)))
    open(out, "a").write(json.dumps(row, default=float) + "\n")
    print("B5", nm, gt, P["feasible"], [(o["dt"], o["ok"], o["reasons"], (o["place"] or {}).get("err_xy")) for o in row["runs"]], flush=True)
