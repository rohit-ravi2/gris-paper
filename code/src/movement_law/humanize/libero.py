"""LIBERO (Lifelong-Robot-Learning, MIT; 130 tabletop tasks in BDDL) -> G1 segment chains (2026-11-29, BEHAVIOR campaign).

The same pipeline as b1k_segments: the task's goal literals become a wide-table placement segment plus one segment per state
literal, run in separate worlds on the G1. LIBERO's goal predicates and their G1 segments:
    On(a, b)            b an object (plate, bowl, ...)        -> ['on', a, b]   (b = a 4 cm base cube proxy)
                        b a fixture region (table / cabinet top / stove ...)   -> ['in', a, region]   (flat target region)
    In(a, region)       a container region (basket, drawer, microwave, ...)    -> ['in', a, region]   (open bin region)
    Open / Close(r)     a drawer region -> slide_rail_legged;  any other (microwave door) -> open_door_legged
    Turnon / Turnoff(f) a stove / faucet knob -> press_button_legged   (labelled knob_as_button)
Every record carries the b1k_wide proxy labels (proxy_scale, house_as_one_table, container_as_open_bin, ...).
Task files are read in place from SRC (never copied into the repo).
usage: python -m movement_law.humanize.libero plan OUT.json
       python -m movement_law.humanize.libero run NAME DT OUT_DIR"""
import os, re, glob, json, hashlib, collections
from . import b1k_wide as W
from . import b1k_segments as S
from . import behavior as B

SRC = "/mnt/ssd4tb/libero/LIBERO/libero/libero/bddl_files"
DRAWER = ("drawer", "cabinet", "top_region", "middle_region", "bottom_region")


def names():
    return sorted(os.path.relpath(p, SRC)[:-5] for p in glob.glob(f"{SRC}/*/*.bddl"))


def parse(path):
    tree, _ = B._parse(B._tokens(open(path).read()))
    sec = {}
    def walk(x):
        if isinstance(x, list):
            if x and isinstance(x[0], str) and x[0] in (":objects", ":fixtures", ":init", ":goal", ":language"): sec[x[0]] = x[1:]
            for y in x: walk(y)
    walk(tree)
    def typed(toks):
        out = {}; pend = []; i = 0
        while i < len(toks):
            if toks[i] == "-": [out.__setitem__(p, toks[i + 1]) for p in pend]; pend = []; i += 2
            else: pend.append(toks[i]); i += 1
        return out
    objs, fix = typed(sec.get(":objects", [])), typed(sec.get(":fixtures", []))
    init = [l for l in sec.get(":init", []) if isinstance(l, list)]
    g = sec.get(":goal", [[]])[0]; goal = [l for l in (g[1:] if g and str(g[0]).lower() == "and" else [g]) if isinstance(l, list)]
    return objs, fix, init, goal, " ".join(str(x) for x in sec.get(":language", []))


def owner(region, objs, fix):
    """The object / fixture a region name belongs to (longest name prefix), and the region part."""
    best = None
    for o in list(objs) + list(fix):
        if region == o: return o, ""
        if region.startswith(o + "_") and (best is None or len(o) > len(best)): best = o
    return (best, region[len(best) + 1:]) if best else (None, region)


def translate(name):
    objs, fix, init, goal, lang = parse(f"{SRC}/{name}.bddl")
    movers = set(); goals = []; other = []; subs = set(); vacuous = []
    start = {}
    for l in init:
        if l[0].lower() == "on" and len(l) == 3: start[l[1]] = l[2]
    region_kind = {}
    for l in goal:
        p = l[0].lower(); a = l[1:]
        if p in ("on", "in") and len(a) == 2:
            x, y = a; o, part = owner(y, objs, fix)
            if start.get(x) == y: vacuous.append(f"{p}({x},{y})"); continue
            movers.add(x)
            if p == "on" and y in objs: goals.append(["on", x, y])
            else:
                goals.append(["in", x, y])
                cont = p == "in"                                  # On a fixture region = a flat region (cabinet top, stove)
                region_kind[y] = "bin" if cont else "target"
                subs.add("container_as_open_bin" if cont else "fixture_as_table_region")
                if any(k in y for k in DRAWER) and p == "in": subs.add("drawer_as_open_bin")
        elif p in ("open", "close"): other.append((p == "close", "open", a))
        elif p in ("turnon", "turnoff"): other.append((p == "turnoff", "toggled_on", a))
        else: raise W.Unsupported(f"{p}: no G1 mapping")
    W.multi_base_to_region(goals, region_kind, subs)
    regions = sorted({g[2] for g in goals if g[0] == "in"}); bases = sorted({g[2] for g in goals if g[0] == "on"} - movers)
    st = {}
    for m in movers:
        s0 = start.get(m)
        st[m] = ("on", s0) if s0 in movers or s0 in bases else ("table", None)
    mv = sorted(movers)
    t = dict(name=name.replace("/", "__"), other=other, objs={**objs, **fix}, init=init, movers=mv, regions=regions, bases=bases, anchors=[],
             goals=goals, start=st, vacuous=vacuous, subs=sorted(subs), kinds={o: W.proxy_kind(o.rsplit("_", 1)[0]) for o in mv},
             categories={o: o for o in mv + regions + bases}, region_kind=region_kind, language=lang)
    return t


def segment(neg, p, a, objs):
    x = a[0] if a else ""
    if p == "toggled_on": return "press_button_legged", f"turn {x} {'off' if neg else 'on'} (knob_as_button)"
    if p == "open":
        sk = ("cage_drawer_close_legged" if neg else "cage_drawer_open_legged") if any(k in x for k in DRAWER) else "open_door_legged"
        return sk, f"{'close' if neg else 'open'} {x}"
    raise W.Unsupported(f"{p}: no G1 mapping")


def compile_task(name, plan=False):
    t = translate(name); segs = []
    if t["goals"]:
        spec, err, tried = S.wide_spec(t, plan); spec["libero"] = dict(task=name, language=t["language"])
        segs.append(dict(kind="wide", spec=spec, label="placement", planned=err is None if plan else None, plan_error=err, layout_tried=tried))
    for neg, p, a in t["other"]:
        sk, lab = segment(neg, p, a, t["objs"]); segs.append(dict(kind="skill", skill=sk, label=lab, literal=("not " if neg else "") + p, args=a))
    if not segs: raise W.Unsupported("VACUOUS_UNDER_PROXY: every goal literal holds at the start" if t["vacuous"] else "no goal literal")
    for i, s in enumerate(segs):
        h = int(hashlib.sha1(f"libero:{name}:{i}".encode()).hexdigest()[:8], 16); s["seed"] = h % 90; s["instance"] = h % 900
    return dict(activity=name, source="LIBERO", language=t["language"], segments=segs, n_lits=len(t["goals"]) + len(t["other"]))


def plan_all(out):
    rows = []
    for n in names():
        r = dict(activity=n, source="LIBERO")
        try:
            c = compile_task(n, plan=True); r.update(c)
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
        tag = n.replace("/", "__")
        json.dump(dict(activity=n, source="LIBERO", dt=dt, ok=ok, segments=res, n_segments=len(c["segments"]), plan=c, labels=S.record_labels(c)),
                  open(f"{out}/{tag}_{dt:g}.json", "w"), default=float, indent=1)
        print("B1K", tag, "ok", ok, "segments", f"{sum(r['ok'] for r in res)}/{len(c['segments'])}", "wall", round(sum(r["wall_s"] for r in res), 1),
              "fail", next((f"{r.get('skill', r['kind'])}: {r['reasons'][:1]}" for r in res if not r["ok"]), None), flush=True)
