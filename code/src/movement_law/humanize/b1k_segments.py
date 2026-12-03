"""BEHAVIOR-1K activities as SEGMENTS on the G1 (2026-11-29, BEHAVIOR campaign; extends b1k_wide).

An activity's ground goal literals are split by the G1 capability that produces them:
    relocation (ontop / inside / nextto / touching)   -> ONE wide-table segment (b1k_wide: engine.task_wide)
    not covered (X, dust / stain / ...)                -> g1_wipe          (pick a brush, wipe a drawn patch; v1.0 engine)
    contains / covered / filled with a granular or liquid substance (and their negations)
                                                       -> shovel_dig_cage_legged   (grains into a bin; liquid as grains, applying as a dump)
    toggled_on / not toggled_on                        -> press_button_legged
    open / not open: a drawer                          -> slide_rail_legged;   any other openable -> open_door_legged
    attached / not attached                            -> cage_hang_on_peg_legged / cage_unhang_from_peg_legged (hanger-on-peg proxy, G1 cage)
    cloth (folded, unfolded, draped, overlaid)         -> OUT: frictional cloth grasps are not viable in MuJoCo flex (g1_notes/mu*.log)
    thermal, cutting, fracture, soaking, ...           -> OUT: physics gap
Each segment runs in its OWN world (no state carried between segments: labelled `segments_in_separate_worlds`); the activity passes
only if every segment passes. Segment instances are drawn per (activity, segment index) at dev seeds, so no two segments share a run.
usage: python -m movement_law.humanize.b1k_segments plan OUT.json
       python -m movement_law.humanize.b1k_segments run NAME DT OUT_DIR"""
import os, json, hashlib, time, collections
from . import behavior as B
from . import b1k_wide as W

BODY = "unitree_g1_dex3"
OUT_CLOTH = ("folded", "unfolded", "draped", "overlaid")


def _sub(args):
    return W.cat(args[1]) if len(args) > 1 else ""


def segment_of(neg, p, args, objs):
    """-> (skill, label) or raise W.Unsupported(reason)."""
    sub = _sub(args); name = W.cat(objs.get(args[0], args[0])) if args else ""
    if p in OUT_CLOTH: raise W.Unsupported(f"{'not ' if neg else ''}{p}: cloth (frictional cloth grasps not viable in MuJoCo flex)")
    if p == "covered":
        if any(k in sub for k in B._DIRT):
            if neg: return "g1_wipe", f"wipe {sub} off {name}"
            raise W.Unsupported(f"covered({name},{sub}): applying dirt (soiling) not modelled")
        return "shovel_dig_cage_legged", f"{'remove' if neg else 'apply'} {sub} on {name} (substance as grains, applying as a dump)"
    if p in ("contains", "filled"):
        return "shovel_dig_cage_legged", f"{'empty' if neg else 'fill'} {name} {'with ' + sub if sub else ''} (substance as grains)"
    if p == "toggled_on": return "press_button_legged", f"switch {name} {'off' if neg else 'on'}"
    if p == "open":
        sk = ("cage_drawer_close_legged" if neg else "cage_drawer_open_legged") if "drawer" in name else "open_door_legged"   # G1 cage drawer (library47)
        return sk, f"{'close' if neg else 'open'} {name}"
    if p == "attached": return ("cage_unhang_from_peg_legged" if neg else "cage_hang_on_peg_legged"), f"{'detach' if neg else 'attach'} {name} (attach_as_hang_on_peg)"
    m = B.map_literal(neg, p, args)
    raise W.Unsupported(f"{'not ' if neg else ''}{p}: {m[3] if m and m[3] else 'no G1 capability'} ({m[0] if m else 'unmapped'})")


# thermal state literals: the robot-side manipulation only (the item into / onto the heat or cold appliance the activity declares, the
# appliance switched on), as RoboCasa grades its own cooking tasks; the thermal state is NOT simulated (labelled, counted apart)
THERMAL = {"cooked": ("stove", "oven", "microwave", "grill", "toaster", "pan", "pot", "saucepan", "frying_pan", "griddle", "skillet", "wok", "kettle"),
           "hot": ("stove", "oven", "microwave", "grill", "toaster", "kettle", "pan", "pot", "saucepan", "frying_pan", "skillet"),
           "frozen": ("freezer", "refrigerator", "electric_refrigerator", "fridge"),
           "not frozen": ("microwave", "sink", "countertop", "bowl"), "not hot": ("countertop", "sink", "table")}
SWITCHED = ("stove", "oven", "microwave", "grill", "toaster", "kettle")


def thermal_rewrite(lits, objs, init):
    out = []; subs = set()
    for neg, p, a in lits:
        key = ("not " if neg else "") + p
        if key in THERMAL and len(a) == 1:
            cands = [o for o, c in objs.items() if any(W.has(W.cat(c), (k,)) for k in THERMAL[key]) and o != a[0]]
            if not cands: raise W.Unsupported(f"{key}: no heat / cold appliance in the activity's objects")
            app = sorted(cands, key=lambda o: [k for k in THERMAL[key] if W.has(W.cat(objs[o]), (k,))] and THERMAL[key].index(next(k for k in THERMAL[key] if W.has(W.cat(objs[o]), (k,)))))[0]
            # the item already has a placement goal on a support (cookies on the cookie sheet): the SUPPORT goes into the appliance
            # (the item rides on it; the container-carry split runs it), not the item twice placed
            sup = next((l_[2][1] for l_ in lits if not l_[0] and l_[1] in ("ontop", "inside") and len(l_[2]) == 2 and l_[2][0] == a[0] and l_[2][1] != app), None)
            out.append((False, "inside", [sup if sup else a[0], app]))
            if any(W.has(W.cat(objs[app]), (k,)) for k in SWITCHED) and key in ("cooked", "hot"): out.append((False, "toggled_on", [app]))
            subs.add("thermal_state_not_simulated")
        else: out.append((neg, p, a))
    seen = set(); ded = []
    for l in out:
        k_ = (l[0], l[1], tuple(l[2]))
        if k_ not in seen: seen.add(k_); ded.append(l)
    return ded, subs


LAYOUTS = (("v2", 0.13), ("v2", 0.10), ("v2", 0.07), ("v1", None))


def wide_spec(t, plan=True):
    """The first layout (widest mover spacing first: free relay spots between movers) that the wide planner plans; the layout is
    planner-selected (as task_rearrange.gen_task_wide4r selects its draws) and recorded. plan=False: the first that builds."""
    from engine import task_wide as TW
    last = None; tried = []
    for kind, sp in LAYOUTS:
        try: spec = W.layout_v2(t, sp=sp) if kind == "v2" else W.layout(t)
        except W.Unsupported as ex: tried.append(f"{kind} {sp}: {ex}"); last = ex; continue
        if not plan: return spec, None, tried
        p = TW.run_wide(spec, plan_only=True, verbose=False)
        bad = next((x for x in p.get("steps", []) if not x.get("ok", True)), None)
        ok = not p.get("error") and bool(p.get("plan")) and bad is None and all(cc.get("ok") for cc in p.get("checks", [{"ok": False}]))
        err = p.get("error") or (bad and f"{bad['pred']}: {'; '.join(map(str, bad['reasons'][:2]))}") or (None if ok else "end checks fail at plan level")
        tried.append(f"{kind} {sp}: {'planned' if ok else err}")
        if ok: spec["b1k"]["layout_tried"] = tried; return spec, None, tried
        last = err
    if isinstance(last, W.Unsupported): raise last
    return spec, last, tried


def _split_containers(rw):
    """(rewrite for the fill segment, rewrite for the container-carry segment): a container that receives objects AND is itself moved
    is filled in one segment (a bin region) and carried in another (as a graspable proxy), separate worlds."""
    def conts(lits):                                     # receivers (container or support) that are themselves placed
        pl = [a for n, p, a in lits if p in ("inside", "ontop") and not n and len(a) == 2]
        mv = {a[0] for n, p, a in lits if p in W.RELOC and not n and len(a) == 2}     # placed, or moved next to something
        return {a[1] for a in pl} & mv
    def fill(lits, objs, init):
        lits, sub = rw(lits, objs, init) if rw else (lits, set()); C = conts(lits)
        return [l for l in lits if not (l[1] in W.RELOC and len(l[2]) == 2 and l[2][0] in C)], set(sub) | {"container_moved_as_separate_segment"}
    def carry(lits, objs, init):
        lits, sub = rw(lits, objs, init) if rw else (lits, set()); C = conts(lits)
        return [l for l in lits if (l[1] in W.RELOC and len(l[2]) == 2 and l[2][0] in C)] + [l for l in lits if not (l[1] in W.RELOC and len(l[2]) == 2)], set(sub) | {"container_moved_as_separate_segment"}
    return fill, carry


def split_by_destination(t, k):
    """t -> k sub-activities (destination groups dealt round-robin by size), each its own wide segment (its own table)."""
    import copy
    groups = {}
    for g in t["goals"]: groups.setdefault(g[2], []).append(g)
    order = sorted(groups.values(), key=len, reverse=True); parts = [[] for _ in range(k)]
    for i, gs in enumerate(order): min(parts, key=lambda p_: sum(len(x) for x in p_)).append(gs)
    out = []
    for part in parts:
        goals = [g for gs in part for g in gs]
        if not goals: continue
        u = copy.deepcopy(t); u["goals"] = goals; mv = {g[1] for g in goals}
        stack_dep = {m for m in mv if t["start"].get(m, ("table", None))[0] == "on"}
        for m in stack_dep: mv.add(t["start"][m][1])
        u["movers"] = sorted(m for m in t["movers"] if m in mv); u["start"] = {m: t["start"][m] for m in u["movers"]}
        u["regions"] = sorted({g[2] for g in goals if g[0] == "in"}); u["bases"] = sorted({g[2] for g in goals if g[0] == "on"} - set(u["movers"]))
        u["anchors"] = sorted({g[2] for g in goals if g[0] in ("near", "apart")} - set(u["movers"]))
        u["subs"] = sorted(set(t["subs"]) | {"large_activity_split_across_tables"}); u["other"] = []
        out.append(u)
    return out


def wide_segments(t, plan, label):
    """One wide segment; or the activity split by destination over 2..max(4, #destinations) tables, when one table cannot hold it
    (table capacity) or when the planner refuses the one-table plan (no relay chain, no free spot, end checks): the first split
    whose every table plans is taken. A refused one-table plan with no planning split is kept as the recorded refusal."""
    one = None
    try:
        spec, err, tried = wide_spec(t, plan)
        one = [dict(kind="wide", spec=spec, label=label, planned=err is None if plan else None, plan_error=err, layout_tried=tried)]
        if not plan or err is None: return one
    except W.Unsupported as ex:
        if not str(ex).startswith("table capacity"): raise
    n_dest = len({g[2] for g in t["goals"]})
    for k in range(2, max(4, n_dest) + 1):
        try:
            segs = []
            for i, u in enumerate(split_by_destination(t, k)):
                spec, err, tried = wide_spec(u, plan); spec["name"] += f"_t{i}"
                segs.append(dict(kind="wide", spec=spec, label=f"{label} (table {i + 1} of {k})", planned=err is None if plan else None, plan_error=err, layout_tried=tried))
        except W.Unsupported as ex:
            if not str(ex).startswith("table capacity"): raise
            continue
        if not plan or all(x["planned"] for x in segs): return segs
    if one: return one
    raise W.Unsupported(f"table capacity: does not fit {max(4, n_dest)} tables")


def compile_activity(name, plan=False, thermal=True):
    rw = thermal_rewrite if thermal else None
    def placement(part):
        """translate (placements); a container that is itself moved -> fill segment + container-carry segment (_carry)."""
        try: return W.translate(name, only_reloc=True, rewrite=rw, part=part)
        except W.Unsupported as ex:
            if not str(ex).startswith("a container is itself moved"): raise
            fill, carry = _split_containers(rw)
            t_ = W.translate(name, only_reloc=True, rewrite=fill, part=part); t2 = W.translate(name, only_reloc=True, rewrite=carry, part=part)
            t2["other"] = []                                   # state literals ride with the first segment only
            t_["_carry"] = t2; return t_
    try: t = placement(None)
    except W.Unsupported as ex:
        if not str(ex).startswith("mixed relation"): raise
        # placement and spatial relations in one activity: placements first (converted next-to included), then the relations, separate worlds
        t = placement("placement")
        try: t["_rel"] = W.translate(name, only_reloc=True, rewrite=rw, part="relations"); t["_rel"]["other"] = []
        except W.Unsupported as ex2:
            if not str(ex2).startswith("no relocation goal"): raise
    segs = []
    if t["goals"]: segs += wide_segments(t, plan, "relocation")
    if t.get("_carry") and t["_carry"]["goals"]:
        for x in wide_segments(t["_carry"], plan, "carry the filled container (second wide segment)"): x["spec"]["name"] += "_carry"; segs.append(x)
    if t.get("_rel") and t["_rel"]["goals"]:
        for x in wide_segments(t["_rel"], plan, "spatial relations (second wide segment)"): x["spec"]["name"] += "_rel"; segs.append(x)
    for neg, p, a in t["other"]:
        sk, lab = segment_of(neg, p, a, t["objs"])
        segs.append(dict(kind="skill", skill=sk, label=lab, literal=("not " if neg else "") + p, args=a))
    if not segs: raise W.Unsupported("no goal literal")
    for i, s in enumerate(segs):                        # dev instance per (activity, segment): never a release seed / instance
        h = int(hashlib.sha1(f"{name}:{i}".encode()).hexdigest()[:8], 16); s["seed"] = h % 90; s["instance"] = h % 900
    labels = sorted(set(t.get("subs", [])))
    return dict(activity=name, segments=segs, n_lits=len(t["other"]) + len(t.get("goals", [])), thermal="thermal_state_not_simulated" in labels)


def plan_all(out):
    from engine import task_wide as TW
    rows = []
    for n in W.all_names():
        r = dict(activity=n)
        try:
            c = compile_activity(n, plan=True); r.update(c)
            ws = [s for s in c["segments"] if s["kind"] == "wide"]
            r["status"] = "PLANNED" if all(s.get("planned", True) for s in ws) else "PLAN_REFUSED"
            r["skills"] = sorted({s.get("skill", "wide") for s in c["segments"]})
        except W.Unsupported as ex: r.update(status="VACUOUS_UNDER_PROXY" if str(ex).startswith("VACUOUS") else "OUT_OF_SCOPE", reason=str(ex))
        except Exception as ex: r.update(status="ERROR", reason=repr(ex)[:300])
        rows.append(r)
    json.dump(rows, open(out, "w"), indent=1, default=float)
    print(json.dumps(collections.Counter(r["status"] for r in rows)), flush=True)
    print(json.dumps(collections.Counter(tuple(r["skills"]) for r in rows if r["status"] == "PLANNED").most_common(20), default=str), flush=True)
    return rows


SKILL_LABELS = {"cage_hang_on_peg_legged": "attach_as_hang_on_peg", "cage_unhang_from_peg_legged": "attach_as_hang_on_peg"}


def record_labels(c):
    """Labels every activity record carries: the composition label plus the proxy each segment skill stands in for."""
    return ["segments_in_separate_worlds"] + sorted({SKILL_LABELS[s["skill"]] for s in c["segments"] if s.get("skill") in SKILL_LABELS})


def run_segment(s, dt):
    t0 = time.time()
    if s["kind"] == "wide":
        from engine import task_wide as TW
        from engine.task_ir import _drop_plant_cache
        _drop_plant_cache()
        try: r = TW.run_wide(s["spec"], dt, seed=0, verbose=False)
        except Exception as ex: r = dict(ok=False, error=repr(ex)[:300])
        fail = next((x for x in r.get("steps", []) if not x["ok"]), None)
        why = [] if r.get("ok") else [str((fail and (fail["pred"], fail["reasons"][:2])) or r.get("error") or "end checks failed")[:300]]
        return dict(kind="wide", label=s["label"], ok=bool(r.get("ok")), reasons=why, wall_s=round(time.time() - t0, 1), checks=r.get("checks"))
    from movement_law.runner import run_episode
    try: r = run_episode(BODY, s["skill"], dt=dt, seed=s["seed"], instance=s["instance"])
    except Exception as ex: r = dict(ok=False, reasons=[f"{type(ex).__name__}: {ex}"[:300]])
    r.pop("_trace", None); r.pop("legacy", None)
    return dict(kind="skill", skill=s["skill"], label=s["label"], ok=bool(r.get("ok")), reasons=[str(x)[:300] for x in r.get("reasons", [])],
                metrics=r.get("metrics"), wall_s=round(time.time() - t0, 1))


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "plan": plan_all(sys.argv[2])
    elif sys.argv[1] == "run":
        n, dt, out = sys.argv[2], float(sys.argv[3]), sys.argv[4]; os.makedirs(out, exist_ok=True)
        c = compile_activity(n, plan=True); res = []
        for s in c["segments"]:
            res.append(run_segment(s, dt))
            if not res[-1]["ok"]: break                      # the activity fails at its first failing segment (later ones not run)
        ok = len(res) == len(c["segments"]) and all(r["ok"] for r in res)
        rec = dict(activity=n, dt=dt, ok=ok, segments=res, n_segments=len(c["segments"]), plan=c, labels=record_labels(c))
        json.dump(rec, open(f"{out}/{n}_{dt:g}.json", "w"), default=float, indent=1)
        print("B1K", n, "ok", ok, "segments", f"{sum(r['ok'] for r in res)}/{len(c['segments'])}", "wall", round(sum(r["wall_s"] for r in res), 1),
              "fail", next((f"{r.get('skill', r['kind'])}: {r['reasons'][:1]}" for r in res if not r["ok"]), None), flush=True)
