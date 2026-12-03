"""TASK IR (2026-11-15): the task-level layer of the engine. A task is a SCENE (objects from a catalog, with poses) and a GOAL
(predicates on the final world). The compiler turns the goal into an ordered list of executor calls on the existing gated
capabilities; nothing here is movement-specific and no task is tuned. This is the interface a prompt front end writes to.

Goal predicates (all checked on the final world, never on a step):
  ["on", a, b]        a rests on top of b (b may be "table")          -> place(a, onto=b)
  ["in", a, region]   a rests inside a named region (bin, tray)      -> place(a, onto=region)
  ["hit", a, target]  a thrown object strikes target                  -> throw(a, at=target)
  ["caught", a]       a tossed object ends in the hand                -> catch(a)
  ["held", tool]      a long tool held in a wrap grasp, lifted        -> wrap(tool)
usage: python -m engine.task_ir demo        (dry compile of example specs, no simulation)"""
import sys, json

CATALOG = {          # kind -> executor-relevant defaults (sizes in m, masses in kg); the executors read these, not hand-set per task
    "cube":   dict(size=0.03, mass=0.060, grasp="pinch"),
    "cube2":  dict(size=0.02, mass=0.020, grasp="pinch"),
    "cube25": dict(size=0.025, mass=0.040, grasp="pinch"),
    "cube4":  dict(size=0.04, mass=0.120, grasp="base"),      # base only: no certified pinch plan at 4 cm
    "ball":   dict(radius=0.035, mass=0.145, grasp="palm", toss=dict(p0=[3.0, 0.0, 0.2], T=0.75)),   # default toss for "caught" (launch point rel. the catch point, flight time)
    "broom":  dict(length=1.2, mass=0.45, grasp="wrap", r=0.014, g=0.15),
    "pole":   dict(length=0.8, mass=0.6, grasp="wrap", r=0.016, g=0.12),
    "spoon":  dict(length=0.30, mass=0.05, grasp="wrap"),
    "bin":    dict(region=True),
    "target": dict(region=True),
}
EXECUTOR = {"on": "place", "in": "place", "hit": "throw", "caught": "catch", "held": "wrap"}


def ir_schema():
    """JSON schema of the task format: the tool input a prompt front end must fill (2026-11-15). Kinds and predicates are closed enums
    built from CATALOG and EXECUTOR, so a model cannot name an object or action the engine has no executor for."""
    obj = {"type": "object", "required": ["id", "kind", "xy"], "additionalProperties": False, "properties": {
        "id": {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,15}$"},
        "kind": {"type": "string", "enum": sorted(CATALOG)},
        "xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
               "description": "m. Cubes and bins: offset from the nominal pick spot on the table (x -0.05..0.05, y -0.10..0.17). Targets: floor point from the robot (4-8 m)."},
        "toss": {"type": "object", "required": ["p0", "T"], "properties": {"p0": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}, "T": {"type": "number", "minimum": 0.5, "maximum": 1.0}}}}}
    goal = {"type": "array", "minItems": 2, "maxItems": 3, "items": {"type": "string"}, "description": "[predicate, object, target?]; predicate one of " + ", ".join(sorted(EXECUTOR))}
    return {"type": "object", "required": ["name", "scene", "goal"], "additionalProperties": False, "properties": {
        "name": {"type": "string", "pattern": "^[A-Za-z0-9_]{1,40}$"},
        "scene": {"type": "object", "required": ["objects"], "additionalProperties": False, "properties": {"objects": {"type": "array", "minItems": 1, "maxItems": 8, "items": obj}}},
        "goal": {"type": "array", "minItems": 1, "maxItems": 6, "items": goal}}}


def validate(spec):
    ids = {o["id"]: o for o in spec["scene"]["objects"]}; errs = []
    for o in ids.values():
        if o["kind"] not in CATALOG: errs.append(f"unknown kind {o['kind']} for {o['id']}")
    for g in spec["goal"]:
        if g[0] not in EXECUTOR: errs.append(f"unknown predicate {g[0]}")
        for a in g[1:]:
            if a != "table" and a not in ids: errs.append(f"{g}: unknown object {a}")
    return errs


def compile_goal(spec):
    """Order the goal: stacks build bottom-up (an 'on' whose base is itself moved waits for that move); everything else keeps the
    order given. Returns executor steps; each step names the object, its target, and the world it starts from is the previous
    step's measured world (task_sequence carries it)."""
    errs = validate(spec)
    if errs: raise ValueError("; ".join(errs))
    on = [g for g in spec["goal"] if g[0] in ("on", "in")]; rest = [g for g in spec["goal"] if g[0] not in ("on", "in")]
    moved = {g[1] for g in on}; done = set(); steps = []
    while on:
        ready = [g for g in on if g[2] not in moved or g[2] in done]
        if not ready: raise ValueError(f"cyclic stacking goal: {on}")
        objs = {o["id"]: o for o in spec["scene"]["objects"]}
        g = min(ready, key=lambda g: sum(v*v for v in objs[g[1]]["xy"]))       # reach order: the object nearest the nominal pick spot first
        on.remove(g); done.add(g[1]); steps.append(dict(executor="place", obj=g[1], onto=g[2], pred=g))
    for g in rest: steps.append(dict(executor=EXECUTOR[g[0]], obj=g[1], target=(g[2] if len(g) > 2 else None), pred=g))
    return steps


DEMOS = [
    dict(name="tower3", scene=dict(objects=[dict(id="A", kind="cube", xy=[0, 0]), dict(id="B", kind="cube4", xy=[0, 0.12]), dict(id="C", kind="cube", xy=[0, -0.09])]),
         goal=[["on", "C", "A"], ["on", "A", "B"]]),
    dict(name="clear3", scene=dict(objects=[dict(id="a", kind="cube", xy=[0, 0]), dict(id="b", kind="cube2", xy=[0, -0.09]), dict(id="c", kind="cube25", xy=[0.04, -0.06]),
                                            dict(id="bin", kind="bin", xy=[0.035, 0.14])]),
         goal=[["in", "a", "bin"], ["in", "b", "bin"], ["in", "c", "bin"]]),
    dict(name="mixed4", scene=dict(objects=[dict(id="a", kind="cube", xy=[0, -0.02]), dict(id="base", kind="cube4", xy=[0, 0.10]), dict(id="ball", kind="ball", xy=[0.6, 0.0]),
                                            dict(id="broom", kind="broom", xy=[0.4, -0.3]), dict(id="t", kind="target", xy=[6.0, 1.0])]),
         goal=[["on", "a", "base"], ["caught", "ball"], ["held", "broom"], ["hit", "ball", "t"]]),
    dict(name="clear_and_throw", scene=dict(objects=[dict(id="A", kind="cube", xy=[0, 0]), dict(id="C", kind="cube", xy=[0, -0.06]), dict(id="bin", kind="bin", xy=[0.035, 0.14]),
                                                    dict(id="ball", kind="ball", xy=[0.05, -0.12]), dict(id="t", kind="target", xy=[5.0, 0.0])]),
         goal=[["in", "A", "bin"], ["in", "C", "bin"], ["hit", "ball", "t"]]),
]

def _run_other(st, objs, dt, si):
    import numpy as np
    from engine import task_compiler as TC
    o = objs[st["obj"]]; cat = CATALOG[o["kind"]]
    if st["executor"] == "throw":
        t = objs[st["target"]]["xy"]; cfg = dict(family="throw", k=si, dist=round(float(np.hypot(*t)), 2), az_deg=round(float(np.degrees(np.arctan2(t[1], t[0]))), 1))
    elif st["executor"] == "catch":
        toss = o.get("toss", cat.get("toss")); cfg = dict(family="catch", k=si, p0=list(toss["p0"]), T=float(toss["T"]))
    elif st["executor"] == "wrap":
        if cat.get("length", 0) < 0.5: return dict(ok=False, reasons=[f"short tool {o['kind']}: the wrap on a stool scene is not wired into run_ir yet"])
        cfg = dict(family="wrap", k=si, r=cat["r"], L=cat["length"], g=cat["g"], mass=cat["mass"])
    else: return dict(ok=False, reasons=[f"no executor {st['executor']}"])
    return TC.run_cfg(cfg, dt)


PINCH_CLASS = {"cube": "cube3", "cube2": "cube2", "cube25": "cube25"}     # IR kind -> executor class with a certified grasp plan
REGION_HALF = (0.06, 0.04)
RESTAND = __import__("os").environ.get("RESTAND", "1") == "1"
SPAN_MAX = 0.18      # m: longest single-stance carry before the planner inserts a relay
TABLE_X_MIN = 0.28   # m: set-down spots stay 3 cm inside the table's near edge (x 0.25)
SHARED = __import__("os").environ.get("SHARED", "0") == "1"
WALK_MAX = float(__import__("os").environ.get("WALK_MAX", "0.15"))   # walk only inside the benched walk-to envelope (|D| <= 0.15 m); a longer
# stance change (the wrap stance, 0.35 m) falls back to the labelled RE-STAND. Seed 32 mixed, WALK=1: every walk tip was the 0.35 m wrap walk.
# BIN_REGION: an "in <region>" set-down step is judged by the goal's own predicate (inside the region + 2 cm, above the table top)
# when the executor's set-down gate failed only on its spot error (>= 2 cm from the chosen grid spot) or tilt. The executor gate
# targets one grid spot and an upright cube, stricter than "rests inside the bin"; on the dev place benches 22 of 34 failed bin
# steps left the object inside the bin and aborted the task (2026-11-17). The goal predicate and the final checks are unchanged.
BIN_REGION = __import__("os").environ.get("V1_BIN_REGION", "1") == "1"   # default since 2026-11-17: fresh seeds 42+43 paired 40/48 vs 36/48, no losses
WALK = __import__("os").environ.get("WALK", "0") == "1"        # B6: walk-to (stepping, measured stance) replaces the re-stand shift    # B3: one table world for every executor
WRAP_DY = 0.35       # m: a long tool stands on the floor past the table's right end (base-frame y -0.60); the robot re-stands 35 cm to stand at it
SPOT_GAP = 0.06      # bin spots: 3.5 cm let the second set-down knock the first cube off the table (bench gen0_2, 2026-11-15)


def _drop_plant_cache():
    """OOM FIX (2026-11-16): throw.setup caches every plant by (scene, start); every step of every task builds new scenes (shifted
    tables, shared-world tags, per-task object names), so a 24-task bench process accumulated plants until the 4 GiB cgroup killed it
    at 4.18 GB anon after 7 tasks (bench-b3-s5-05ms, 23:04:41). Nothing is reused across steps, so the cache is emptied before each step."""
    import gc, throw as T_
    T_._CACHE.clear(); gc.collect()


def run_ir(spec, dt=1e-3, seed=0, verbose=True, record=None):
    """GENERIC SEQUENCE EXECUTOR: run a compiled goal with the world carried between steps (generalises tower3 and clear_table).
    Each place step: the scene is the measured world (the moved object at its pose, every other body as an extra), the target is
    the base object's current position or a reach-checked free spot in the region, the contact-gated place runs. The pass is the
    goal's predicates on the final world. Steps of other executors are reported as not wired yet (no silent skips)."""
    import os, shutil, numpy as np
    from engine import precision_pinch as PP, object_path as OP, precision_pinch_edge as PE
    if "cube25" not in PP.OBJECTS: PP.OBJECTS["cube25"] = dict(kind="box", size=(0.0125, 0.0125, 0.0125), mass=0.040, h=0.025, width=0.025)   # as task_compiler registers it
    TOP = PP.TOP; nom = np.array([PP.OBJ_XY[0], PP.OBJ_XY[1], TOP]); steps = compile_goal(spec)
    objs = {o["id"]: o for o in spec["scene"]["objects"]}
    def half(k): return CATALOG[objs[k]["kind"]]["size"]/2
    world = {k: np.array([nom[0] + o["xy"][0], nom[1] + o["xy"][1], TOP + half(k)]) for k, o in objs.items() if "size" in CATALOG[o["kind"]]}      # the table world: cubes (ball, tools and targets live in their own scenes)
    regions = {k: nom[:2] + np.array(o["xy"]) for k, o in objs.items() if CATALOG[o["kind"]].get("region")}
    res = dict(task=spec.get("name"), dt=dt, plan=[(st["executor"], st["obj"], st.get("onto") or st.get("target")) for st in steps], steps=[]); taken = []
    queue = list(steps); si = -1; stance = np.zeros(2); walks = []      # stance: the robot's position in the table frame (walk-to)
    def go(target_xy):
        """WALK=1: step from the current stance to target_xy (table frame) with walk_to; the stance becomes the MEASURED one."""
        D = np.asarray(target_xy, float) - stance
        if np.linalg.norm(D) < 0.01: return dict(ok=True, skipped=True)
        if np.linalg.norm(D) > WALK_MAX: return None      # outside the walk envelope: the caller uses the labelled RE-STAND
        from engine import walk_to as WT
        r_ = WT.walk_to(float(D[0]), float(D[1]), dt); walks.append(r_)
        if r_["reason"] is None: stance[:] = stance + np.asarray(r_["measured"])
        return r_
    while queue:
        _drop_plant_cache()
        st = queue.pop(0); si += 1
        if st["executor"] != "place":
            # throw / catch / wrap run in their own scenes (open floor), through the same calls the configuration runner makes; their own
            # pass rule decides the predicate. The table world is not shared with these scenes yet (stated, not hidden).
            from engine import shared_world as SW, wrap_hold as WH
            wk = None
            if SHARED:      # B3: the table and every cube on it go into this executor's scene, at the stance the executor uses
                if WALK:
                    if st["executor"] == "wrap": wk = go([0.0, -WRAP_DY])
                    if st["executor"] == "wrap" and wk is None: tdx, tdy = 0.0, WRAP_DY      # beyond WALK_MAX: labelled RE-STAND for this step
                    if wk is not None and not wk["ok"] and wk.get("reason"):
                        res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=[f"walk: {wk['reason']}"], walk=wk)); res["ok"] = False; return res
                    if not (st["executor"] == "wrap" and wk is None): tdx, tdy = -float(stance[0]), -float(stance[1])
                    if st["executor"] == "wrap" and wk is not None: WH.TOOL_XY = (0.30 + tdx, -0.25 - WRAP_DY + tdy)      # the tool stands at table-frame (0.30, -0.25 - WRAP_DY)
                else:
                    tdx, tdy = 0.0, (WRAP_DY if st["executor"] == "wrap" else 0.0)
                SW.WORLD = dict(table_dx=tdx, table_dy=tdy, boxes=[dict(name=k, half=[float(half(k))]*3, pos=[float(p_[0] + tdx), float(p_[1] + tdy), float(p_[2])], mass=float(CATALOG[objs[k]["kind"]]["mass"])) for k, p_ in world.items()])
            if record is not None: __import__("os").environ["V1_RECORD"] = f"{record}_s{si + 1}.npz"
            try: r = _run_other(st, objs, dt, si)
            finally: SW.WORLD = None; WH.TOOL_XY = (0.30, -0.25); __import__("os").environ.pop("V1_RECORD", None)
            if wk is not None: r = dict(r, walk=wk)
            res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=r["ok"], reasons=r.get("reasons", []), detail={k: v for k, v in r.items() if k not in ("cfg", "z", "trace")}))
            if verbose: print(f"IR step {si + 1} {st['pred']}: ok {r['ok']} {r.get('reasons')}", flush=True)
            if not r["ok"]: res["ok"] = False; return res
            continue
        a = st["obj"]; cls = PINCH_CLASS.get(objs[a]["kind"])
        if cls is None: res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=[f"no certified grasp for kind {objs[a]['kind']}"])); res["ok"] = False; return res
        pos = world[a]; P0 = OP.load_plan(cls); cnd = P0["candidates"][0]
        if st["onto"] == "@relay": tgt = np.array(st["relay_xy"])
        elif st["onto"] in world: tgt = world[st["onto"]][:2].copy()
        else:          # region: nearest free grid spot where the arm reaches the plan's grasp pose (as clear_table)
            S_r = PP.plant("cube3", dt); c0 = regions[st["onto"]]; tgt = None
            grid = sorted([c0 + np.array([gx, gy]) for gx in np.arange(-REGION_HALF[0], REGION_HALF[0] + 1e-9, 0.02) for gy in np.arange(-REGION_HALF[1], REGION_HALF[1] + 1e-9, 0.02)], key=lambda g: np.linalg.norm(g - pos[:2]))
            for g in grid:
                if any(np.linalg.norm(g - t) < SPOT_GAP for t in taken): continue
                if g[0] < TABLE_X_MIN: continue          # the table's near edge is x 0.25; two bench spots lay beyond it (gen1_2, gen1_10)
                # reach is checked from the stance the robot will set down from (the RE-STAND rule below), not the home stance: bins drawn
                # at y >= 0.15 were refused as unreachable although the re-stand brings them in (v1 dev bench gen20_6, gen20_11, 2026-11-16)
                gy_ = g[1] + ((max(-0.05 - float(pos[1] - nom[1]), min(-0.02 - float(pos[1] - nom[1]), 0.17 - float(g[1] - nom[1])))) if RESTAND else 0.0)
                # every certified node, in the executor's order (object_path.execute takes the first one the arm reaches): checking
                # candidates[0] alone refused every bin spot for the 3 cm cube, whose first node is unreachable even at the pick spot
                for cnd_ in P0["candidates"]:
                    e_p, e_r, _, _ = PE.ik_multi(S_r, np.asarray(cnd_["R"]), np.asarray(cnd_["c_h"]), cnd_["q"], np.array([g[0], gy_, np.asarray(cnd_["c_w"])[2]]), n=6, seed=seed)
                    if e_p < 0.003 and e_r < 0.05: break
                if e_p < 0.003 and e_r < 0.05: tgt = g; break
            if tgt is None: res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=["no reachable free spot in region"])); res["ok"] = False; return res
            taken.append(tgt)
        # RELAY (2026-11-15): one stance carries reliably only ~18 cm (bench seed 1: carries of 21-25 cm landed 2-14 cm off with the carry
        # gate satisfied). A longer carry is split by the planner with the skills it has: set the object down on a free table spot partway,
        # re-stand, pick it up again. The relay is not a goal predicate; the final checks are unchanged.
        span = float(np.linalg.norm(tgt - pos[:2]))
        if span > SPAN_MAX and st["onto"] != "@relay":
            u = (tgt - pos[:2])/span; relay = None
            for frac in (0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65):
                for side in (0.0, 0.015, -0.015, 0.03, -0.03, 0.06, -0.06):
                    c = pos[:2] + frac*span*u + side*np.array([-u[1], u[0]])
                    # the relayed cube is picked again: keep it inside the pick band (x within 2 cm of the nominal spot, as the generator
                    # draws picks). Off-band relay spots forced a fallback grasp node that dropped the cube (v1 bench seed 21: 4 of 6 failures)
                    if abs(c[0] - nom[0]) <= 0.02 and c[0] >= TABLE_X_MIN and all(np.linalg.norm(c - world[k][:2]) >= 0.05 for k in world if k != a) and all(np.linalg.norm(c - t) >= SPOT_GAP for t in taken):
                        relay = c; break
                if relay is not None: break
            if relay is not None:
                if st["onto"] in regions: taken[:] = [t for t in taken if t is not tgt]
                queue.insert(0, st); queue.insert(0, dict(executor="place", obj=a, onto="@relay", relay_xy=[float(relay[0]), float(relay[1])], pred=["relay", a])); si -= 1; continue
        # RE-STAND (labelled stand-in for a walk-to skill, 2026-11-15): the 24-task bench showed the grasp works only for picks within
        # ~5 cm of the nominal spot along y. Before each step the robot stands at another place along the table: table and every object
        # shift together by s in the robot frame (what a side-step would do), s chosen to bring the pick to -2 cm while the set-down stays
        # at most 17 cm out. No locomotion is simulated; the step's world is converted back to the table frame afterwards.
        py, ty = float(pos[1] - nom[1]), float(tgt[1] - nom[1])
        s_y = round(max(-0.05 - py, min(-0.02 - py, 0.17 - ty)), 4) if RESTAND else 0.0
        wk = None
        if WALK:            # B6: walk there (the robot moves -s_y along the table); the table shift is the MEASURED stance
            wk = go([0.0, -s_y])
        if wk is not None:
            if wk.get("reason"):
                res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=False, reasons=[f"walk: {wk['reason']}"], walk=wk)); res["ok"] = False; return res
            s_y = round(-float(stance[1]), 4); PP.TABLE_DX = round(-float(stance[0]), 4)
        PP.TABLE_DY = s_y; sh = np.array([PP.TABLE_DX, s_y, 0.0])
        others = [k for k in world if k != a]; name = f"ir_{spec.get('name', 'task')}_s{si}_{seed}" + (f"_y{s_y:+.4f}" if s_y else "")
        PP.OBJECTS[name] = dict(PP.OBJECTS[cls], extras=[dict(kind="box", size=(half(k),)*3, mass=CATALOG[objs[k]["kind"]]["mass"], dxy=tuple(np.round(world[k][:2] - pos[:2], 4)), z=round(float(world[k][2] - TOP), 4)) for k in others])
        if not os.path.exists(f"{OP.OUT}/plan_{name}.json"): shutil.copy(f"{OP.OUT}/plan_{cls}.json", f"{OP.OUT}/plan_{name}.json")
        P = OP.load_plan(name); dxy = tgt - pos[:2]; os.environ["PLACE"] = f"{dxy[0]:.4f},{dxy[1]:.4f}"
        pert = dict(dx=round(float(pos[0] - nom[0] + sh[0]), 4), dy=round(py + s_y, 4), yaw=0.0)
        try: r = OP.execute(name, P, dt=dt, seed=seed, pert=pert, record=(None if record is None else f"{record}_s{si + 1}.npz"), verbose=verbose)
        finally: PP.TABLE_DY = 0.0; PP.TABLE_DX = 0.0
        w = r.get("world"); res["steps"].append(dict(step=si + 1, pred=st["pred"], ok=r["ok"], reasons=r["reasons"], world=w, stance_dy=s_y, place_dxy=[round(float(dxy[0]), 4), round(float(dxy[1]), 4)],
                                 place=r.get("place"), carry_residual_mm=r.get("carry_residual_mm"), lat_err_mm=r.get("lat_err_mm"), upright_min=r.get("upright_min"), events=[e["event"] for e in r.get("events", [])], walk=wk))
        if BIN_REGION and w is not None and not r["ok"] and st["onto"] in regions and r.get("reasons") and set(r["reasons"]) <= {"place_err>=2cm", "tipped"}:
            pa = np.array(w["obj"]["pos"]) - sh; off = np.abs(pa[:2] - regions[st["onto"]])
            if np.all(off < np.array(REGION_HALF) + 0.02) and pa[2] > TOP:
                s_ = res["steps"][-1]; s_.update(ok=True, gate_reasons=s_["reasons"], reasons=[], region_off_mm=np.round(1000*off, 1).tolist()); r = dict(r, ok=True)
        if verbose: print(f"IR step {si + 1} {st['pred']}: ok {r['ok']} {r['reasons']}", flush=True)
        if w is None or not r["ok"]: res["ok"] = False; return res
        world[a] = np.array(w["obj"]["pos"]) - sh
        for j, k in enumerate(others): world[k] = np.array(w[f"extra_{j}"]["pos"]) - sh
    # the pass: every goal predicate on the final world (throw / catch / wrap predicates were decided by their step's own pass rule)
    checks = [dict(pred=x["pred"], ok=x["ok"]) for x in res["steps"] if x["pred"][0] in ("hit", "caught", "held")]
    for g in spec["goal"]:
        if g[0] == "on":
            a, b = g[1], g[2]; d = float(np.linalg.norm(world[a][:2] - world[b][:2])); dz = float(world[a][2] - world[b][2] - half(a) - half(b))
            checks.append(dict(pred=g, ok=bool(d < 0.02 and abs(dz) < 0.01), xy_mm=round(1000*d, 1), z_mm=round(1000*dz, 1)))
        elif g[0] == "in":
            off = np.abs(world[g[1]][:2] - regions[g[2]]); checks.append(dict(pred=g, ok=bool(np.all(off < np.array(REGION_HALF) + 0.02) and world[g[1]][2] > TOP), off_mm=np.round(1000*off, 1).tolist()))
    res["checks"] = checks; res["ok"] = all(c["ok"] for c in checks)
    if verbose: print(f"IR TASK {spec.get('name')} ok {res['ok']} {checks}", flush=True)
    return res


# ------------------------------------------------------------------ held-out benchmark: generated tasks, zero per-task tuning
SHAPES = ("stack2", "tower3", "bin2", "stack_bin")
MIXED = ("place_catch", "place_throw", "catch_wrap", "wrap_throw")      # mixed shapes: a table step and/or the open-floor skills


def gen_task(k, seed=0, mixed=False):
    """A task never seen: shape, kinds, positions and goal drawn from seed*1000+k. Picks lie in the region the executors reach
    (x -2..2 cm, y -10..0 cm from the nominal spot), bases and the bin in the set-down region (x -4..4, y 7..17 cm); 5 cm spacing."""
    import numpy as np
    rng = np.random.default_rng(seed*1000 + k); shape = SHAPES[k % len(SHAPES)]; pick_kinds = ["cube", "cube25", "cube2"]
    if mixed:
        shape = MIXED[k % len(MIXED)]; objs = []; goal = []
        if "place" in shape:
            objs += [dict(id="p0", kind=str(rng.choice(["cube", "cube25", "cube2"])), xy=[round(float(rng.uniform(-0.02, 0.02)), 3), round(float(rng.uniform(-0.06, 0.0)), 3)]),
                     dict(id="base", kind=str(rng.choice(["cube4", "cube"])), xy=[round(float(rng.uniform(-0.04, 0.04)), 3), round(float(rng.uniform(0.07, 0.15)), 3)])]
            goal.append(["on", "p0", "base"])
        if "catch" in shape or "throw" in shape:       # the toss as draw_catch draws it: distance 2-4 m, bearing +-0.5 rad, height -0.1..0.4, flight 0.6-0.9 s
            d_ = float(rng.uniform(2.0, 4.0)); b_ = float(rng.uniform(-0.5, 0.5))
            objs.append(dict(id="ball", kind="ball", xy=[0.6, 0.0], toss=dict(p0=[round(d_*np.cos(b_), 3), round(d_*np.sin(b_), 3), round(float(rng.uniform(-0.1, 0.4)), 3)], T=round(float(rng.uniform(0.6, 0.9)), 3))))
        if "catch" in shape: goal.append(["caught", "ball"])
        if "wrap" in shape: objs.append(dict(id="tool", kind=str(rng.choice(["broom", "pole"])), xy=[0.4, -0.3])); goal.append(["held", "tool"])
        if "throw" in shape:                           # a floor target as draw_throw draws it: 4-8 m, bearing +-20 deg
            r_ = float(rng.uniform(4.0, 8.0)); a_ = np.radians(float(rng.uniform(-20.0, 20.0)))
            objs.append(dict(id="t", kind="target", xy=[round(r_*np.cos(a_), 2), round(r_*np.sin(a_), 2)])); goal.append(["hit", "ball", "t"])
        return dict(name=f"mix{seed}_{k}", shape=shape, scene=dict(objects=objs), goal=goal)
    def draw(region, taken):
        for _ in range(200):
            xy = [round(float(rng.uniform(*region[0])), 3), round(float(rng.uniform(*region[1])), 3)]
            if all((xy[0] - t[0])**2 + (xy[1] - t[1])**2 >= 0.05**2 for t in taken): taken.append(xy); return xy
        raise RuntimeError("no free spot")
    PICK = ((-0.02, 0.02), (-0.10, 0.0)); SET = ((-0.04, 0.04), (0.07, 0.17)); taken = []; objs = []; goal = []
    n_pick = 1 if shape == "stack2" else 2
    for i in range(n_pick): objs.append(dict(id=f"p{i}", kind=str(rng.choice(pick_kinds)), xy=draw(PICK, taken)))
    if shape in ("stack2", "tower3", "stack_bin"): objs.append(dict(id="base", kind=str(rng.choice(["cube4", "cube"])), xy=draw(SET, taken)))
    if shape in ("bin2", "stack_bin"): objs.append(dict(id="bin", kind="bin", xy=draw(SET, taken)))
    if shape == "stack2": goal = [["on", "p0", "base"]]
    elif shape == "tower3": goal = [["on", "p1", "p0"], ["on", "p0", "base"]]
    elif shape == "bin2": goal = [["in", "p0", "bin"], ["in", "p1", "bin"]]
    else: goal = [["on", "p0", "base"], ["in", "p1", "bin"]]
    return dict(name=f"gen{seed}_{k}", shape=shape, scene=dict(objects=objs), goal=goal)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "bench":
    import os, time
    ks = [int(x) for x in os.environ["BENCH_KS"].split(",")] if os.environ.get("BENCH_KS") else range(int(sys.argv[2]), int(sys.argv[3])); dt = float(sys.argv[4]); seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    out = os.environ.get("REMOTE_OUT", "."); os.makedirs(out, exist_ok=True)
    for k in ks:
        _drop_plant_cache()
        spec = gen_task(k, seed, mixed=os.environ.get("BENCH_MIXED") == "1"); t0 = time.time()
        try: r = run_ir(spec, dt, seed=k, verbose=False)
        except Exception as ex: r = dict(ok=False, error=repr(ex)[:300])
        r.update(spec=spec, wall_s=round(time.time() - t0, 1)); json.dump(r, open(f"{out}/bench_{spec['name']}_{dt:g}.json", "w"), default=float, indent=1)
        fail = next((s_ for s_ in r.get("steps", []) if not s_["ok"]), None)
        if fail: print("DIAG", spec["name"], json.dumps({k_: fail.get(k_) for k_ in ("pred", "stance_dy", "place_dxy", "place", "carry_residual_mm", "lat_err_mm", "upright_min")}, default=float), flush=True)
        print("BENCH", spec["name"], spec["shape"], [o["kind"] for o in spec["scene"]["objects"]], "ok", r.get("ok"), "wall", r["wall_s"], "fail", (fail and (fail["pred"], fail["reasons"][:2])) or r.get("error") or [c for c in r.get("checks", []) if not c["ok"]], flush=True)

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "run":
    name, dt = sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
    spec = next(s for s in DEMOS if s["name"] == name); r = run_ir(spec, dt)
    print("IRRESULT", json.dumps(r, default=float), flush=True)

if __name__ == "__main__" and sys.argv[1:] == ["demo"]:
    for s in DEMOS: print(s["name"], json.dumps([(st["executor"], st["obj"], st.get("onto") or st.get("target")) for st in compile_goal(s)]))
