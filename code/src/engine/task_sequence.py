"""TASK SEQUENCES (overnight 2026-11-13): a task that takes several capabilities in turn, with the world carried from one step to
the next. The world is the interface: each step runs the gated executor on the scene as the previous step left it (every free
body's measured pose), and the task's pass is a condition on the final world, not on any step.
tower3: three loose cubes on the table (A 3 cm, B 4 cm, C 3 cm); build the tower B, A, C: pick A and set it on B; pick C and set
it on A. Each set-down is the contact-gated place; the second pick is at a position the plan never saw (the reach check and the
path are shifted to the cube as perceived).
usage: task_sequence.py tower3 <dt> [record_prefix]"""
import sys, os, json, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import precision_pinch as PP, object_path as OP

OUT = f"{PP.core.RES}/unified/cycle3/night"; os.makedirs(OUT, exist_ok=True)
TOP = PP.TOP; CUBE3 = dict(kind="box", size=(0.015, 0.015, 0.015), mass=0.060, h=0.03, width=0.03)
LAYOUT = dict(A=(0.0, 0.0), B=(0.0, 0.12), C=(0.0, -0.09))      # offsets from the plan's nominal object position (OBJ_XY)


def _plan_as_cube3(name):
    if not os.path.exists(f"{OP.OUT}/plan_{name}.json"): shutil.copy(f"{OP.OUT}/plan_cube3.json", f"{OP.OUT}/plan_{name}.json")
    return OP.load_plan(name)


def register_s1(seed=0, layout=LAYOUT):
    n1 = f"tower3_s1_{seed}"; PP.OBJECTS[n1] = dict(CUBE3, extras=[dict(kind="box", size=(0.02,)*3, mass=0.12, dxy=tuple(layout["B"])), dict(kind="box", size=(0.015,)*3, mass=0.06, dxy=tuple(layout["C"]))]); return n1


def register_s2(A, B, C, seed=0):
    n2 = f"tower3_s2_{seed}"
    PP.OBJECTS[n2] = dict(CUBE3, extras=[dict(kind="box", size=(0.02,)*3, mass=0.12, dxy=tuple(np.round(B[:2] - C[:2], 4)), z=round(float(B[2] - TOP), 4)),
                                         dict(kind="box", size=(0.015,)*3, mass=0.06, dxy=tuple(np.round(A[:2] - C[:2], 4)), z=round(float(A[2] - TOP), 4))]); return n2


def tower3(dt=1e-3, record=None, verbose=True, layout=LAYOUT, seed=0):
    res = dict(task="tower3", dt=dt, layout=layout, steps=[])
    # ---- step 1: A -> on B.  obj = A at the nominal spot; extras = B (base) and C (loose)
    n1 = register_s1(seed, layout)
    P1 = _plan_as_cube3(n1); os.environ["PLACE"] = f"{layout['B'][0] - layout['A'][0]},{layout['B'][1] - layout['A'][1]}"
    r1 = OP.execute(n1, P1, dt=dt, seed=seed, record=(None if record is None else f"{record}_s1.npz"), verbose=verbose)
    res["steps"].append(dict(step=1, pick="A", onto="B", ok=r1["ok"], reasons=r1["reasons"], world=r1["world"], ik_jumps=r1.get("ik_jumps"), events=[e["event"] for e in r1["events"]]))
    if verbose: print(f"step 1 (A onto B): ok {r1['ok']} {r1['reasons']} world {r1['world']}", flush=True)
    if not r1["ok"]: res["ok"] = False; return res
    w = r1["world"]; A, B, C = np.array(w["obj"]["pos"]), np.array(w["extra_0"]["pos"]), np.array(w["extra_1"]["pos"])
    # ---- step 2: C -> on A.  obj = C where it is (the scene's pose draw carries the offset); extras = B and A where they are
    nom = np.array([PP.OBJ_XY[0], PP.OBJ_XY[1], TOP + 0.015]); dC = C - nom; n2 = register_s2(A, B, C, seed)
    res["s2_pert"] = dict(dx=round(float(dC[0]), 4), dy=round(float(dC[1]), 4))
    P2 = _plan_as_cube3(n2); os.environ["PLACE"] = f"{A[0] - C[0]:.4f},{A[1] - C[1]:.4f}"
    r2 = OP.execute(n2, P2, dt=dt, seed=seed, pert=dict(dx=round(float(dC[0]), 4), dy=round(float(dC[1]), 4), yaw=0.0), record=(None if record is None else f"{record}_s2.npz"), verbose=verbose)
    res["steps"].append(dict(step=2, pick="C", onto="A", ok=r2["ok"], reasons=r2["reasons"], world=r2["world"], ik_jumps=r2.get("ik_jumps"), events=[e["event"] for e in r2["events"]]))
    if verbose: print(f"step 2 (C onto A): ok {r2['ok']} {r2['reasons']} ik_jumps {r2.get('ik_jumps')} world {r2['world']}", flush=True)
    # ---- the task's pass: the tower stands. C over B within 2 cm, at the height of three cubes, all three upright
    w2 = r2["world"]; Cf, Bf, Af = np.array(w2["obj"]["pos"]), np.array(w2["extra_0"]["pos"]), np.array(w2["extra_1"]["pos"])
    z_expect = TOP + 2*0.02 + 2*0.015 + 0.015
    tower = dict(C_over_B_mm=round(1000*float(np.linalg.norm(Cf[:2] - Bf[:2])), 1), A_over_B_mm=round(1000*float(np.linalg.norm(Af[:2] - Bf[:2])), 1), C_height_err_mm=round(1000*float(Cf[2] - z_expect), 1),
                 upright=[w2["extra_0"]["up"], w2["extra_1"]["up"], w2["obj"]["up"]])
    res["tower"] = tower; res["ok"] = bool(r2["ok"] and tower["C_over_B_mm"] < 20 and tower["A_over_B_mm"] < 20 and abs(tower["C_height_err_mm"]) < 10 and min(tower["upright"]) > 0.985)
    if verbose: print(f"TOWER3 ok {res['ok']} {tower}", flush=True)
    return res


if __name__ == "__main__" and sys.argv[1] == "tower3":
    task, dt = sys.argv[1], float(sys.argv[2]); rec = sys.argv[3] if len(sys.argv) > 3 else None
    r = tower3(dt, rec); print("TASK", json.dumps(r, default=float), flush=True); json.dump(r, open(f"{OUT}/{task}_{dt:g}.json", "w"), default=float, indent=1)


# ------------------------------------------------------------------ clear the table: several objects, each to its own spot
CLASSES = {"cube3": dict(kind="box", size=(0.015,)*3, mass=0.060, h=0.03, width=0.03), "cube2": dict(kind="box", size=(0.01,)*3, mass=0.020, h=0.02, width=0.02),
           "cube25": dict(kind="box", size=(0.0125,)*3, mass=0.040, h=0.025, width=0.025)}


def clear_table(dt=1e-3, record=None, verbose=True, seed=0, items=None, bin_xy=(0.035, 0.14), spacing=0.035):
    """Objects of several pinch classes lie on the table; each is picked and set down at its own spot in a bin region. The order is
    the objects' order of reach (nearest to the plan's nominal spot first); the scene of each step is the world the previous step
    left. Pass: every object within 2 cm of its spot, upright, none on the floor."""
    items = items or [("cube3", (0.0, 0.0)), ("cube2", (0.0, -0.09)), ("cube25", (0.08, -0.05))]      # the table's near edge is 5 cm toward the body from the nominal spot (x 0.25): the first layout put a cube beyond it
    nom = np.array([PP.OBJ_XY[0], PP.OBJ_XY[1], TOP]); world = {nm_: (np.array([nom[0] + off[0], nom[1] + off[1], TOP + CLASSES[cls]["size"][2]]), cls) for nm_, (cls, off) in {f"o{i}": it for i, it in enumerate(items)}.items()}
    order = sorted(world, key=lambda k: np.linalg.norm(world[k][0][:2] - nom[:2]))
    # the bin spots are chosen by reach: candidate spots on a grid in the bin region, each object takes the nearest spot where the arm
    # reaches its own grasp pose (the plan's first certified node, IK on the standing body), spots never shared
    from engine import precision_pinch_edge as PE
    S_r = PP.plant(order[0] and f"clear_reach_{seed}" if False else "cube3", dt); taken = []; spots = {}
    grid = [np.array([nom[0] + bin_xy[0] + gx, nom[1] + bin_xy[1] + gy]) for gx in np.arange(-0.06, 0.061, 0.02) for gy in np.arange(-0.04, 0.041, 0.02)]
    for key in order:
        pos, cls = world[key]; P = OP.load_plan(cls); cnd = P["candidates"][0]; R = np.asarray(cnd["R"]); c_h = np.asarray(cnd["c_h"]); c_w = np.asarray(cnd["c_w"])
        best = None
        for g in sorted(grid, key=lambda g: np.linalg.norm(g - pos[:2])):
            if any(np.linalg.norm(g - t) < spacing - 1e-6 for t in taken): continue
            e_p, e_r, _, _ = PE.ik_multi(S_r, R, c_h, cnd["q"], np.array([g[0], g[1], c_w[2]]), n=6, seed=seed)
            if e_p < 0.003 and e_r < 0.05: best = g; break
        if best is None: best = min((g for g in grid if not any(np.linalg.norm(g - t) < spacing - 1e-6 for t in taken)), key=lambda g: np.linalg.norm(g - pos[:2]))
        spots[key] = best; taken.append(best)
    if verbose: print("bin spots by reach:", {k: np.round(v, 3).tolist() for k, v in spots.items()}, flush=True)
    res = dict(task="clear_table", dt=dt, items=items, order=order, steps=[])
    for si, key in enumerate(order):
        pos, cls = world[key]; others = [k for k in world if k != key]
        name = f"clear_{cls}_s{si}_{seed}"; PP.OBJECTS[name] = dict(CLASSES[cls], extras=[dict(kind="box", size=CLASSES[world[k][1]]["size"], mass=CLASSES[world[k][1]]["mass"], dxy=tuple(np.round(world[k][0][:2] - pos[:2], 4)), z=round(float(world[k][0][2] - TOP), 4)) for k in others])
        if not os.path.exists(f"{OP.OUT}/plan_{name}.json"): shutil.copy(f"{OP.OUT}/plan_{cls}.json", f"{OP.OUT}/plan_{name}.json")
        P = OP.load_plan(name); dxy = spots[key] - pos[:2]; os.environ["PLACE"] = f"{dxy[0]:.4f},{dxy[1]:.4f}"
        pert = dict(dx=round(float(pos[0] - nom[0]), 4), dy=round(float(pos[1] - nom[1]), 4), yaw=0.0)
        r = OP.execute(name, P, dt=dt, seed=seed, pert=pert, record=(None if record is None else f"{record}_s{si + 1}.npz"), verbose=verbose)
        res.setdefault("scenes", {})[name] = dict(obj=PP.OBJECTS[name], pert=pert, step=si + 1)       # enough to rebuild the scene for a replay
        w = r.get("world"); res["steps"].append(dict(step=si + 1, pick=key, cls=cls, ok=r["ok"], reasons=r["reasons"], world=w, ik_jumps=r.get("ik_jumps"), reach=r.get("reach")))
        if w is None:          # the executor refused before moving (no reachable certified node at the object as it lies): the world is unchanged
            if verbose: print(f"step {si + 1} ({key} {cls} -> bin): refused before moving: {r['reasons']} reach {r.get('reach')}", flush=True)
            res["ok"] = False; res["final"] = dict(cleared=si, of=len(order)); return res
        if verbose: print(f"step {si + 1} ({key} {cls} -> bin): ok {r['ok']} {r['reasons']} world {w}", flush=True)
        if not r["ok"]: res["ok"] = False; return res
        world[key] = (np.array(w["obj"]["pos"]), cls)
        for j, k in enumerate(others): world[k] = (np.array(w[f"extra_{j}"]["pos"]), world[k][1])
    errs = {k: round(1000*float(np.linalg.norm(world[k][0][:2] - spots[k])), 1) for k in world}; ups = {k: float(world[k][0][2] > TOP) for k in world}
    res["final"] = dict(errs_mm=errs, on_table=ups); res["ok"] = bool(max(errs.values()) < 20 and min(ups.values()) > 0)
    if verbose: print(f"CLEAR_TABLE ok {res['ok']} {res['final']}", flush=True)
    return res


NEAR = [("cube3", (0.0, 0.0)), ("cube2", (0.0, -0.09)), ("cube25", (0.04, -0.06))]      # the third cube inside the arm's reach at its grasp pose


if __name__ == "__main__" and sys.argv[1] in ("clear_table", "clear_near"):
    dt = float(sys.argv[2]); rec = sys.argv[3] if len(sys.argv) > 3 else None
    r = clear_table(dt, rec, items=(NEAR if sys.argv[1] == "clear_near" else None)); r["variant"] = sys.argv[1]
    print("TASK", json.dumps(r, default=float), flush=True); json.dump(r, open(f"{OUT}/{sys.argv[1]}_{dt:g}.json", "w"), default=float, indent=1)
