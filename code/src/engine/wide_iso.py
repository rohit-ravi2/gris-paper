"""STEP ISOLATION for the wide world (v1.0.1 dev, 2026-11-20 Mac session): every walk_to call and every place step runs in its own spawned
child process, so a bench's peak memory is one step's peak plus a small parent, not the sum of the G1 walking plant, the G1H pinch plant
and whatever the interpreter keeps between them.
Why: the 8 GB Mac shares RAM with two other research lines (caps 1200 + 1000 MiB). Mac pilot 2026-11-20 04:52: one walk_to (0.20 m, 1 ms)
peaked 487 MiB under memcap; wide benches on rohit-pc peaked 1.16-1.21 GiB in one process (wide88). The physics is unchanged: the child
receives exactly the module state the in-process call would see (pinch-plant table shift and size, the per-step object entry with its
extras, the PLACE set-down offset, the catalog extension), runs the same function and returns its result dict.
A script that enables it must keep its work under `if __name__ == "__main__":` (spawned children re-import the main module;
without the guard every child re-runs the script and the pool crash-loops: Mac pilot 2026-11-20 05:40).
Switch: WIDE_ISOLATE=1 (default 0 = in-process, as before). Equivalence (same pass/fail, same place errors) is checked on dev before
any bench relies on it (results/v101/macpilot)."""
import os, multiprocessing as mp

_CTX = mp.get_context("spawn")


def enabled():
    return os.environ.get("WIDE_ISOLATE", "0") == "1"


def _peak_mib():
    import resource, sys
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r/2**20 if sys.platform == "darwin" else r/1024, 1)


def _walk_child(dx, dy, dt):
    from engine import walk_to as WT
    r = WT.walk_to(dx, dy, dt); r["child_peak_mib"] = _peak_mib(); return r


def _walk_pose_child(dx, dy, dpsi, dt):
    from engine import walk_turn as WK
    r = WK.walk_pose(dx, dy, dpsi, dt); r.pop("lands", None); r.pop("hold", None); r["child_peak_mib"] = _peak_mib(); return r


def walk_pose(dx, dy, dpsi_deg, dt):
    """engine.walk_turn.walk_pose (walk with a heading change), in a child when enabled."""
    if not enabled():
        from engine import walk_turn as WK
        return WK.walk_pose(dx, dy, dpsi_deg, dt)
    return _run(_walk_pose_child, float(dx), float(dy), float(dpsi_deg), float(dt))


def _place_child(p):
    """p: dict(name, entry, table=(dx, dy, hy, cy), place='dx,dy', plan, dt, seed, pert, record, extra_objects, side, cls).
    plan None (left hand): the child loads the side's plan: the object class's plan is derived on first use (object_path.load_plan, IK
    only) and copied to the per-step name, as the parent does for the right hand."""
    from engine import precision_pinch as PP, object_path as OP, catalog_ext as CX
    assert PP.SIDE == p.get("side", "right"), (PP.SIDE, p.get("side"))      # the side is fixed at import: the parent set PINCH_SIDE before spawning
    PP.SLIM = os.environ.get("PLANT_SLIM", "1") == "1"     # one plant per child (precision_pinch SLIM PLANT); PLANT_SLIM=0 restores the full cache
    CX.register()
    for k, v in p.get("extra_objects", {}).items(): PP.OBJECTS.setdefault(k, v)
    PP.OBJECTS[p["name"]] = p["entry"]
    PP.TABLE_DX, PP.TABLE_DY, PP.TABLE_HY, PP.TABLE_CY = p["table"]; PP.EXTRA_TABLES = p.get("extra_tables", [])
    plan = p["plan"]
    if plan is None:
        import shutil
        sfx = "" if PP.SIDE == "right" else "_" + PP.SIDE; dst = f"{OP.OUT}/plan_{p['name']}{sfx}.json"
        if not os.path.exists(dst):
            OP.load_plan(p["cls"]); shutil.copy(f"{OP.OUT}/plan_{p['cls']}{sfx}.json", dst)
        plan = OP.load_plan(p["name"])
        if not plan.get("feasible"): return dict(ok=False, reasons=[f"no {PP.SIDE}-hand plan for {p['cls']}: {plan.get('reason')}"], world=None, child_peak_mib=_peak_mib())
    os.environ["PLACE"] = p["place"]
    r = OP.execute(p["name"], plan, dt=p["dt"], seed=p["seed"], pert=p["pert"], record=p["record"], verbose=False)
    r = {k: v for k, v in r.items() if k not in ("trace",)}; r["child_peak_mib"] = _peak_mib(); return r


def _run(fn, *args, side="right"):
    """fn(*args) in a fresh spawned child. The child's hand side comes from PINCH_SIDE in the environment it is spawned with (precision_pinch
    reads it at import, and the child imports the main module before fn runs), so it is set around the spawn and restored after."""
    old = os.environ.get("PINCH_SIDE"); os.environ["PINCH_SIDE"] = side
    try:
        with _CTX.Pool(1, maxtasksperchild=1) as pool:
            return pool.apply(fn, args)
    finally:
        if old is None: os.environ.pop("PINCH_SIDE", None)
        else: os.environ["PINCH_SIDE"] = old


def walk_to(dx, dy, dt):
    if not enabled():
        from engine import walk_to as WT
        return WT.walk_to(dx, dy, dt)
    return _run(_walk_child, float(dx), float(dy), float(dt))


def place(name, plan, dt, seed, pert, record, side="right", cls=None):
    """OP.execute(name, plan, ...) with the CURRENT module state of precision_pinch and the PLACE env, in a child when enabled. side: the hand
    (a left-hand step always runs in a child; plan None = the child loads the left plan of class cls)."""
    from engine import precision_pinch as PP, object_path as OP
    if not enabled():
        assert side == PP.SIDE, f"a {side}-hand step in a {PP.SIDE}-hand process: set WIDE_ISOLATE=1"
        return OP.execute(name, plan, dt=dt, seed=seed, pert=pert, record=record, verbose=False)
    extra = {k: PP.OBJECTS[k] for k in ("cube25",) if k in PP.OBJECTS}
    return _run(_place_child, dict(name=name, entry=PP.OBJECTS[name], table=(PP.TABLE_DX, PP.TABLE_DY, PP.TABLE_HY, PP.TABLE_CY), place=os.environ["PLACE"],
                                   plan=plan, dt=dt, seed=seed, pert=pert, record=record, extra_objects=extra, side=side, cls=cls, extra_tables=list(PP.EXTRA_TABLES)), side=side)
