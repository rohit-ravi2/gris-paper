"""RoboCasa (MIT; kitchen tasks, atomic + composite) -> G1 segment chains (2026-11-29, BEHAVIOR campaign).

RoboCasa tasks are Python classes; nothing is imported or run. Each class's `_check_success` (resolved through its RoboCasa bases)
is read with `ast`, and its success helpers become goal literals:
    OU.check_obj_in_receptacle(o, r)      o onto / into the object r           -> ['on', o, r]     (r = a 4 cm base cube proxy)
    OU.check_obj_fixture_contact(o, F)    o touching fixture F                 -> ['in', o, F]     (flat region; containers: open bin)
    OU.obj_inside_of(o, F)                o inside fixture F                   -> ['in', o, F]     (open bin region)
    <stove>.check_obj_location_on_stove   o on a burner                        -> ['in', o, stove] (flat region)
    OU.check_obj_any_counter_contact(o)   o on the counter                     -> ['in', o, counter]
    <sink>.check_obj_under_water(o)       o under the running faucet           -> ['in', o, sink]  (open bin) + faucet press
    knob / microwave / blender / toaster / sink-handle state                    -> press_button_legged (knob_as_button)
    <fixture>.is_closed / is_open         door (open_door_legged) or drawer / rack (slide_rail_legged)
    OU.gripper_obj_far, liquid sites      ignored (our skills release; liquid is not modelled)
Atomic tasks are mapped by class name (PickPlace<From>To<To>, Open / Close <fixture>, TurnOn / TurnOff, ...). Start places come from
`_get_obj_cfgs` (placement fixture) when it parses, else the counter. Unparsed helpers make the task OUT_OF_SCOPE with the helper
named. Labels as in b1k_wide (proxy_scale, house_as_one_table, ...), plus `kitchen_as_one_table`.
usage: python -m movement_law.humanize.robocasa plan OUT.json  |  run NAME DT OUT_DIR"""
import os, re, ast, glob, json, hashlib, collections
from . import b1k_wide as W
from . import b1k_segments as S

SRC = "/mnt/ssd4tb/libero/robocasa/robocasa/environments/kitchen"
CONT_FIX = ("cab", "cabinet", "microwave", "oven", "sink", "drawer", "fridge", "dishwasher", "toaster", "blender", "mixer", "basin", "bowl", "pot", "pan", "kettle")
DRAWERISH = ("drawer", "rack")


def classes():
    """name -> dict(bases, check (ast FunctionDef or None), cfgs (FunctionDef or None), file)."""
    out = {}
    for f in sorted(glob.glob(f"{SRC}/**/*.py", recursive=True)):
        try: tree = ast.parse(open(f).read())
        except SyntaxError: continue
        for n in tree.body:
            if isinstance(n, ast.ClassDef):
                fn = {m.name: m for m in n.body if isinstance(m, ast.FunctionDef)}
                out[n.name] = dict(bases=[getattr(b, "id", getattr(b, "attr", "")) for b in n.bases], check=fn.get("_check_success"),
                                   cfgs=fn.get("_get_obj_cfgs"), file=os.path.relpath(f, SRC), atomic="/atomic/" in f)
    return out


def resolve(C, name, key):
    seen = set()
    while name in C and name not in seen:
        seen.add(name)
        if C[name][key] is not None: return C[name][key]
        name = next((b for b in C[name]["bases"] if b in C), None)
    return None


def _s(n):
    return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None


def _fix(n):
    """self.<fixture> -> fixture name."""
    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self": return n.attr
    return None


# ------------------------------------------------------------------ unrolling: object names built in loops (f"can{i+1}" for i in range(4))
def class_consts(file):
    """self.<attr> -> a value, from the task's class file: a constant, or the FIRST option of self.rng.choice([...]) /
    the low end of self.rng.integers(lo, hi) (one recorded task instance, as BEHAVIOR's exists takes its first instance)."""
    out = {}
    try: tree = ast.parse(open(f"{SRC}/{file}").read())
    except Exception: return out
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and _fix(n.targets[0]):
            v = n.value
            if isinstance(v, ast.Call) and getattr(v.func, "id", "") in ("int", "str") and v.args: v = v.args[0]
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr in ("choice", "integers", "randint") and v.args:
                v = v.args[0].elts[0] if isinstance(v.args[0], (ast.List, ast.Tuple)) and v.args[0].elts else v.args[0]
            if isinstance(v, ast.Constant) and isinstance(v.value, (int, str)): out.setdefault(_fix(n.targets[0]), v.value)
    return out


def _ev(n, env, consts):
    """Evaluate a small constant expression (names, self constants, + - *, range, lists, f-strings, comprehensions) or raise."""
    if isinstance(n, ast.Constant): return n.value
    if isinstance(n, ast.Name) and n.id in env: return env[n.id]
    if _fix(n) and _fix(n) in consts: return consts[_fix(n)]
    if isinstance(n, (ast.List, ast.Tuple)): return [_ev(e, env, consts) for e in n.elts]
    if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
        a, b = _ev(n.left, env, consts), _ev(n.right, env, consts)
        return a + b if isinstance(n.op, ast.Add) else a - b if isinstance(n.op, ast.Sub) else a * b
    if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "range": return list(range(*[int(_ev(a, env, consts)) for a in n.args]))
    if isinstance(n, ast.JoinedStr):
        return "".join(str(_ev(v.value, env, consts)) if isinstance(v, ast.FormattedValue) else str(v.value) for v in n.values)
    if isinstance(n, (ast.ListComp, ast.GeneratorExp)) and len(n.generators) == 1 and not n.generators[0].ifs and isinstance(n.generators[0].target, ast.Name):
        g = n.generators[0]; return [_ev(n.elt, dict(env, **{g.target.id: v}), consts) for v in _ev(g.iter, env, consts)]
    raise ValueError("not constant")


class _Unroll(ast.NodeTransformer):
    """Substitute known names / self constants; unroll comprehensions and for-loops over constant iterables; fold f-strings."""
    def __init__(self, env, consts): self.env = env; self.consts = consts

    def _const(self, n):
        try:
            v = _ev(n, self.env, self.consts)
            if isinstance(v, (str, int)): return ast.copy_location(ast.Constant(v), n)
        except Exception: pass
        return None

    def visit_Name(self, n): return self._const(n) or n if n.id in self.env else n
    def visit_Attribute(self, n): return (self._const(n) or self.generic_visit(n)) if _fix(n) in self.consts else self.generic_visit(n)
    def visit_JoinedStr(self, n): return self._const(n) or self.generic_visit(n)
    def visit_BinOp(self, n): return self._const(n) or self.generic_visit(n)

    def _iter(self, g):
        try: return _ev(g.iter, self.env, self.consts)
        except Exception: return None

    def _comp(self, n):
        g = n.generators[0] if len(n.generators) == 1 else None
        vals = self._iter(g) if g is not None and not g.ifs and isinstance(g.target, ast.Name) else None
        if vals is None: return self.generic_visit(n)
        elts = [_Unroll(dict(self.env, **{g.target.id: v}), self.consts).visit(ast.parse(ast.unparse(n.elt), mode="eval").body) for v in vals]
        return ast.copy_location(ast.List(elts=elts, ctx=ast.Load()), n)
    visit_ListComp = _comp
    visit_GeneratorExp = _comp

    def visit_For(self, n):
        vals = self._iter(n) if isinstance(n.target, ast.Name) else None
        if vals is None: return self.generic_visit(n)
        out = []
        for v in vals:
            for st in n.body: out.append(_Unroll(dict(self.env, **{n.target.id: v}), self.consts).visit(ast.parse(ast.unparse(st)).body[0]))
        return out


def unroll(fn, consts):
    """A copy of fn with loop-built names made literal: top-level `x = <constant expr>` bindings, comprehensions and for-loops."""
    if fn is None: return None
    fn = ast.parse(ast.unparse(fn)).body[0]; env = {}
    for st in fn.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            try: env[st.targets[0].id] = _ev(st.value, env, consts)
            except Exception: pass
    return ast.fix_missing_locations(_Unroll(env, consts).visit(fn))


def check_literals(fn):
    """Walk _check_success: (neg, kind, args) for each success helper; raises W.Unsupported on an unknown helper."""
    lits = []; unknown = set()
    negs = {id(n.operand) for n in ast.walk(fn) if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not)}
    for n in ast.walk(fn):
        if not isinstance(n, ast.Call): continue
        f = n.func; name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        owner = _fix(f.value) if isinstance(f, ast.Attribute) else None
        a = n.args; neg = id(n) in negs
        if name in ("gripper_obj_far", "add_obj_liquid_site", "transform_global_to_local", "point_outside_scene", "check_obj_upright", "check_obj_grasped",
                    "get_fixture", "len", "all", "any", "range", "isinstance", "abs", "float", "int", "min", "max", "list", "zip", "enumerate", "append", "get",
                    "items", "keys", "values", "sum", "format", "startswith", "lower", "copy", "norm", "array", "dot", "set", "sorted", "print", "update"):
            continue
        if name == "check_obj_in_receptacle" and len(a) >= 3: lits.append((neg, "on", [_s(a[1]), _s(a[2])]))
        elif name == "check_obj_fixture_contact" and len(a) >= 3: lits.append((neg, "fix", [_s(a[1]), _fix(a[2])]))
        elif name == "obj_inside_of" and len(a) >= 3: lits.append((neg, "inside", [_s(a[1]), _fix(a[2])]))
        elif name == "check_obj_location_on_stove": lits.append((neg, "fix", [_s(a[1]) if len(a) > 1 else None, "stove"]))
        elif name == "check_obj_any_counter_contact" and len(a) >= 2: lits.append((neg, "fix", [_s(a[1]), "counter"]))
        elif name == "check_obj_under_water": lits.append((neg, "inside", [_s(a[1]) if len(a) > 1 else (_s(a[0]) if a else None), "sink"])); lits.append((False, "press", ["sink"]))
        elif name in ("get_knobs_state", "get_state", "get_handle_state", "check_item_in_bowl") and owner:
            if name == "check_item_in_bowl": lits.append((neg, "inside", [_s(a[1]) if len(a) > 1 else None, owner]))
            else: lits.append((False, "press", [owner]))
        elif name == "is_burner_on": lits.append((neg, "press", [owner or "stove"]))
        elif name == "check_contact" and len(a) >= 2:
            x, y = (_s(a[0]) or _fix(a[0])), (_s(a[1]) or _fix(a[1]))
            if isinstance(a[0], ast.Attribute) and not _fix(a[0]): x = None
            lits.append((neg, "on" if (_s(a[1]) and _s(a[0])) else "fix", [x, y]))
        elif name in ("is_closed", "is_open") and owner: lits.append((name == "is_closed", "open", [owner]))
        elif name in ("check_rack_contact",) and owner: lits.append((neg, "inside", [_s(a[1]) if len(a) > 1 else None, owner]))
        elif name in ("check_fxtr_contact", "obj_fixture_bbox_min_dist", "get_obj_basin_loc"):
            lits.append((neg, "fix", [_s(a[1]) if len(a) > 1 else None, _fix(a[2]) if len(a) > 2 else (owner or "sink")]))
        elif name.startswith("check") or name.startswith("get_") or name.startswith("is_") or name.startswith("obj_"): unknown.add(name)
    if unknown: raise W.Unsupported(f"success helper(s) not mapped: {sorted(unknown)[:4]}")
    lits = [l for l in lits if all(x for x in l[2])]
    if not lits: raise W.Unsupported("no mappable success literal (dynamic object names or computed checks)")
    return lits


def starts(fn):
    """obj name -> placement fixture (self.<fixture>) or placement object, from _get_obj_cfgs."""
    st = {}
    if fn is None: return st
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "dict":
            kw = {k.arg: k.value for k in n.keywords}
            if "name" in kw and "placement" in kw and isinstance(kw["placement"], ast.Call):
                pk = {k.arg: k.value for k in kw["placement"].keywords}
                st[_s(kw["name"])] = _fix(pk.get("fixture")) or _s(pk.get("object")) or "counter"
    return st


def atomic_literals(name):
    m = re.match(r"PickPlace([A-Z][a-zA-Z]*?)To([A-Z][a-zA-Z]*)$", name)
    if m:
        to = m.group(2).lower(); return [(False, "inside" if any(k in to for k in CONT_FIX) else "fix", ["obj", to])], {"obj": m.group(1).lower()}
    if re.match(r"(Open|Close)", name):
        fx = re.sub(r"^(Open|Close)", "", name).lower() or "door"; return [(name.startswith("Close"), "open", [fx])], {}
    if re.match(r"(TurnOn|TurnOff|StartCoffee|MicrowavePressButton|PreheatOven|AdjustWaterTemperature|TurnSinkSpout)", name):
        return [(name.startswith("TurnOff"), "press", [name.lower()])], {}
    if name.startswith("Slide"): return [(False, "open", ["rack_" + name.lower()])], {}
    if name.startswith("Coffee"): return [(False, "fix", ["mug", "coffee_machine" if "Setup" in name else "counter"])], {"mug": "counter" if "Setup" in name else "coffee_machine"}
    if name == "NavigateKitchen": raise W.Unsupported("navigation (walking to a fixture): no wide-table goal")
    raise W.Unsupported("atomic task not mapped by name")


def translate(name, C=None):
    C = C or classes(); c = C[name]
    if c["atomic"]:
        lits, st = atomic_literals(name)
    else:
        fn = resolve(C, name, "check")
        if fn is None: raise W.Unsupported("no _check_success (abstract base)")
        k_ = class_consts(c["file"])
        try: lits = check_literals(fn)
        except W.Unsupported: lits = check_literals(unroll(fn, k_))          # names built in loops / lists: unrolled (one recorded instance)
        st = starts(unroll(resolve(C, name, "cfgs"), k_))
    movers = set(); goals = []; other = []; vac = []; subs = {"kitchen_as_one_table"}; region_kind = {}; start = {}
    for neg, k, a in lits:
        if k == "press": other.append((neg, "toggled_on", a)); continue
        if k == "open": other.append((neg, "open", a)); continue
        o, r = a
        if neg:
            if st.get(o, "counter") != r: vac.append(f"not {k}({o},{r})"); continue          # never there: holds at the start
            goals.append(["in", o, f"out_of:{r}"]); movers.add(o); region_kind[f"out_of:{r}"] = "target"; subs.add("take_out_to_a_region"); continue
        if st.get(o) == r: vac.append(f"{k}({o},{r})"); continue
        movers.add(o)
        if k == "on": goals.append(["on", o, r])
        else:
            goals.append(["in", o, r]); cont = k == "inside" or any(x in r for x in CONT_FIX)
            region_kind[r] = "bin" if cont else "target"; subs.add("container_as_open_bin" if cont else "fixture_as_table_region")
    # a success check with alternatives (any drumstick on each plate: `or` / any()) lists one object under several destinations; the
    # objects are dealt to the least-loaded option in turn (one per plate), labelled; an object cannot be placed in two places
    opts = collections.OrderedDict()
    for g in goals: opts.setdefault(g[1], []).append(g)
    for o, gs in opts.items():                       # 'and on the counter' beside a specific destination: the counter is the table itself
        if len(gs) > 1 and any(not str(g[2]).startswith("counter") for g in gs): opts[o] = [g for g in gs if not str(g[2]).startswith("counter")]
    goals = [g for gs in opts.values() for g in gs]
    if any(len(v) > 1 for v in opts.values()):
        load_ = collections.Counter(); goals = []
        for o, gs in opts.items():
            g = min(gs, key=lambda g_: load_[g_[2]]); load_[g[2]] += 1; goals.append(g)
        subs.add("alternatives_dealt_one_each")
    W.multi_base_to_region(goals, region_kind, subs)
    bases = sorted({g[2] for g in goals if g[0] == "on"} - movers)
    for b in bases: region_kind.pop(b, None)
    mv = sorted(movers)
    for m in mv:
        s0 = st.get(m)
        start[m] = ("on", s0) if s0 in movers or s0 in bases else ("table", None)
    load = collections.defaultdict(list)
    for g in goals:
        if g[0] == "in": load[g[2]].append(g)
    for r, gs in load.items():
        if len(gs) > W.CAP:
            for i, g in enumerate(gs): g[2] = f"{r}#{i // W.CAP}"; region_kind[g[2]] = region_kind[r]
            subs.add("large_place_as_several_regions")
    regions = sorted({g[2] for g in goals if g[0] == "in"})
    return dict(name=f"robocasa__{name}", other=other, objs={}, init=[], movers=mv, regions=regions, bases=bases, anchors=[], goals=goals,
                start=start, vacuous=vac, subs=sorted(subs), kinds={o: W.proxy_kind(o) for o in mv}, categories={o: o for o in mv + regions + bases},
                region_kind=region_kind)


def segment(neg, p, a):
    x = a[0]
    if p == "toggled_on": return "press_button_legged", f"{x}: {'off' if neg else 'on'} (knob_as_button)"
    sk = ("cage_drawer_close_legged" if neg else "cage_drawer_open_legged") if any(k in x for k in DRAWERISH) else "open_door_legged"
    return sk, f"{'close' if neg else 'open'} {x}"


def compile_task(name, plan=False, C=None):
    t = translate(name, C); segs = []
    if t["goals"]:
        spec, err, tried = S.wide_spec(t, plan); spec["robocasa"] = dict(task=name)
        segs.append(dict(kind="wide", spec=spec, label="placement", planned=err is None if plan else None, plan_error=err, layout_tried=tried))
    for neg, p, a in t["other"]:
        sk, lab = segment(neg, p, a); segs.append(dict(kind="skill", skill=sk, label=lab, literal=("not " if neg else "") + p, args=a))
    if not segs: raise W.Unsupported("VACUOUS_UNDER_PROXY: every goal literal holds at the start" if t["vacuous"] else "no goal literal")
    for i, s in enumerate(segs):
        h = int(hashlib.sha1(f"robocasa:{name}:{i}".encode()).hexdigest()[:8], 16); s["seed"] = h % 90; s["instance"] = h % 900
    return dict(activity=name, source="RoboCasa", segments=segs, n_lits=len(t["goals"]) + len(t["other"]))


def plan_all(out):
    C = classes(); rows = []
    for n in sorted(C):
        if n in ("Kitchen",) or n.startswith("Manipulate"): continue
        r = dict(activity=n, source="RoboCasa", file=C[n]["file"])
        try:
            c = compile_task(n, plan=True, C=C); r.update(c)
            r["status"] = "PLANNED" if all(s.get("planned", True) for s in c["segments"] if s["kind"] == "wide") else "PLAN_REFUSED"
            r["skills"] = sorted({s.get("skill", "wide") for s in c["segments"]})
        except W.Unsupported as ex: r.update(status="VACUOUS_UNDER_PROXY" if str(ex).startswith("VACUOUS") else "OUT_OF_SCOPE", reason=str(ex))
        except Exception as ex: r.update(status="ERROR", reason=repr(ex)[:300])
        rows.append(r)
    json.dump(rows, open(out, "w"), indent=1, default=float)
    print(json.dumps(collections.Counter(r["status"] for r in rows)), flush=True)
    print(json.dumps(collections.Counter(tuple(r["skills"]) for r in rows if r["status"] == "PLANNED").most_common(12), default=str), flush=True)
    return rows


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "plan": plan_all(sys.argv[2])
    elif sys.argv[1] == "run":
        n, dt, out = sys.argv[2], float(sys.argv[3]), sys.argv[4]; os.makedirs(out, exist_ok=True)
        c = compile_task(n, plan=True); res = []
        for s in c["segments"]:
            res.append(S.run_segment(s, dt))
            if not res[-1]["ok"]: break
        ok = len(res) == len(c["segments"]) and all(r["ok"] for r in res)
        json.dump(dict(activity=n, source="RoboCasa", dt=dt, ok=ok, segments=res, n_segments=len(c["segments"]), plan=c, labels=S.record_labels(c)),
                  open(f"{out}/{n}_{dt:g}.json", "w"), default=float, indent=1)
        print("B1K", n, "ok", ok, "segments", f"{sum(r['ok'] for r in res)}/{len(c['segments'])}", "wall", round(sum(r["wall_s"] for r in res), 1),
              "fail", next((f"{r.get('skill', r['kind'])}: {r['reasons'][:1]}" for r in res if not r["ok"]), None), flush=True)
