"""Rearrangement from stacked starts: engine.blocks_plan (symbolic, fewest moves), wide_plan.park_spot, generator wide4
(engine.task_rearrange) planned by task_wide.run_wide, the raised-pick guard, and the raised-pick probe's pure parts."""
import importlib.util, json, os, subprocess, sys
import numpy as np
import pytest
from engine import blocks_plan as BP, task_wide as TW, wide_plan as WP, task_rearrange as TR

HERE = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(HERE, "..")


def O(i, k, xy=(0.0, 0.0), on=None):
    return dict(id=i, kind=k, xy=list(xy), **({"on": on} if on else {}))


def spec(objs, goal):
    return dict(name="t", world="wide", scene=dict(objects=objs), goal=goal)


def test_classic_problems_fewest_moves():
    sus = spec([O("a", "cube"), O("b", "cube", (0, .1)), O("c", "cube", on="a")], [["on", "a", "b"], ["on", "b", "c"]])
    p = BP.plan(sus); assert p.cost == 3 and BP.simulate(sus, p.moves) == {"a": "b", "b": "c", "c": BP.TABLE}
    rev = spec([O("a", "cube"), O("b", "cube25", on="a"), O("c", "cube", on="b")], [["table", "c"], ["on", "b", "c"], ["on", "a", "b"]])
    assert BP.plan(rev).moves == [("c", BP.TABLE), ("b", "c"), ("a", "b")]
    swp = spec([O("b1", "cube4"), O("b2", "cube4", (0, .2)), O("x", "cube", on="b1"), O("y", "cube25", (0, .2), "b2")], [["on", "x", "b2"], ["on", "y", "b1"]])
    p = BP.plan(swp); assert p.cost == 3 and [s["pred"][0] for s in BP.to_steps(swp, p.moves)] == ["park", "on", "on"]


def test_already_satisfied_and_goal_on_table_costs_nothing():
    s = spec([O("a", "cube"), O("b", "cube", on="a")], [["on", "b", "a"], ["table", "a"]])
    assert BP.plan(s).moves == []


def test_heuristic_is_admissible_on_random_problems():
    """A* with the heuristic finds the same cost as plain BFS (h = 0) on random 4-object problems."""
    rng = np.random.default_rng(3); kinds = ["cube", "cube25", "cube2"]
    for t in range(25):
        ids = ["a", "b", "c", "d"]; order = list(rng.permutation(ids)); objs = []; below = None
        cut = int(rng.integers(0, 4))
        for i, x in enumerate(order):
            on = below if i > 0 and i != cut else None; objs.append(O(x, kinds[i % 3] if x != order[-1] else "cube", (0, 0.1*i), on)); below = x
        g = list(rng.permutation(ids)); goal = [["on", g[0], g[1]], ["on", g[1], g[2]], ["table", g[2]]]
        s = spec(objs, goal)
        if BP.validate(s): continue
        p = BP.plan(s); h0 = BP.heuristic
        try:
            BP.heuristic = lambda S, G: 0; q = BP.plan(s)
        finally: BP.heuristic = h0
        assert p.cost == q.cost, (objs, goal)
        final = BP.simulate(s, p.moves); assert all(final[x] == y for x, y in BP.goals(s).items())


def test_validate_rejects_bad_specs():
    e = BP.validate(spec([O("a", "cube", on="b"), O("b", "cube", on="a")], [["table", "a"]])); assert any("cycle" in x for x in e)
    e = BP.validate(spec([O("a", "cube"), O("b", "cube", on="a"), O("c", "cube", on="a")], [])); assert any("two objects start on a" in x for x in e)
    e = BP.validate(spec([O("a", "cube"), O("base", "cube4")], [["on", "base", "a"]])); assert any("no certified grasp" in x for x in e)
    e = BP.validate(spec([O("a", "cube"), O("b", "cube")], [["on", "a", "b"], ["on", "b", "a"]])); assert any("goal cycle" in x for x in e)
    objs = [O("a", "cube"), O("b", "cube", on="a"), O("c", "cube", on="b"), O("d", "cube", on="c"), O("e", "cube", (0, .1))]
    assert any("goal stack" in x for x in BP.validate(spec(objs, [["on", "e", "d"]])))


def test_unmovable_base_never_moves():
    s = spec([O("base", "cube4"), O("a", "cube", on="base"), O("b", "cube", (0, .2))], [["on", "b", "a"]])
    assert all(x != "base" for x, _ in BP.plan(s).moves)


def test_plans_enumerates_alternatives():
    rot = spec([O("bA", "cube4"), O("bB", "cube4", (0, .15)), O("bC", "cube4", (0, .3)), O("x", "cube", on="bA"), O("y", "cube", (0, .15), "bB"),
                O("z", "cube", (0, .3), "bC")], [["on", "x", "bB"], ["on", "y", "bC"], ["on", "z", "bA"]])
    ps = BP.plans(rot); opt = BP.plan(rot)
    assert ps[0] == list(opt.moves) and opt.cost == 4 and [len(p) for p in ps] == sorted(len(p) for p in ps) and len(ps) <= BP.PLANS_LIMIT
    assert {p[0][0] for p in ps if len(p) == 4} == {"x", "y", "z"}                  # any of the three may be the one parked
    assert len({tuple(p) for p in ps}) == len(ps)
    for p in ps: assert all(BP.simulate(rot, p)[x] == y for x, y in BP.goals(rot).items())


def test_symbolic_candidate_choice_is_geometric(monkeypatch):
    """Planner v2 keeps the first symbolic sequence whose geometric plan is clean; planner v1 always runs the optimum."""
    found = None
    monkeypatch.setenv("WIDE_PLAN", "2")
    for sd in (88, 89, 90, 91):
        for k in range(6, 28, 7):
            s = TR.gen_task_wide4(k, sd); r = TW.run_wide(s, plan_only=True, verbose=False)
            if r["sequence"]["candidate"] > 0: found = (s, r); break
        if found: break
    assert found, "no rotate3 task needed an alternative order on seeds 88-91"
    s, r = found; assert WP.check_plan(r, s, TW.nominal("right")) == [] and r["sequence"]["tried"] == r["sequence"]["candidate"] + 1
    r0 = TW.run_wide(s, plan_only=True, verbose=False, order=("sym", 0)); assert WP.plan_cost(r0)[:2] != (0, 0)
    monkeypatch.setenv("WIDE_PLAN", "1"); assert TW.run_wide(s, plan_only=True, verbose=False)["sequence"]["candidate"] == 0


def test_raised_picks_listed():
    s = spec([O("a", "cube"), O("b", "cube25", on="a"), O("c", "cube", on="b")], [["table", "c"], ["on", "b", "c"], ["on", "a", "b"]])
    assert BP.raised_picks(s, BP.plan(s).moves) == [(1, "c", "b", 3), (2, "b", "a", 2)]


def test_park_spot_far_first_and_corridors():
    nom = TW.nominal("right"); world = {"col": np.array([nom[0], nom[1], 0.7])}; half = lambda k: 0.015
    lim = (nom[1] - 0.5, nom[1] + 0.6)
    c = WP.park_spot(nom[:2], world, half, "x", [], nom, 0.17, lim)
    assert c is not None and c[1] - nom[1] == pytest.approx(0.17, abs=0.011)                   # the farthest spot inside the carry
    c2 = WP.park_spot(nom[:2], world, half, "x", [], nom, 0.17, lim, corridors=[(nom[1] + 0.12, nom[1] + 0.4)])
    assert c2 is not None and c2[1] < nom[1] + 0.12 - WP.CORRIDOR_PAD                          # out of the later carry's corridor
    assert WP.park_spot(nom[:2], world, half, "x", [], nom, 0.17, (nom[1] - 0.5, nom[1] + 0.05)) is None


@pytest.fixture(scope="module")
def plans_v2():
    old = os.environ.get("WIDE_PLAN"); os.environ["WIDE_PLAN"] = "2"
    try:
        out = []
        for k in range(12):
            s = TR.gen_task_wide4(k, 88); out.append((s, TW.run_wide(s, plan_only=True, verbose=False)))
        return out
    finally:
        if old is None: os.environ.pop("WIDE_PLAN", None)
        else: os.environ["WIDE_PLAN"] = old


def test_wide4_generator_deterministic_and_marked():
    a, b = TR.gen_task_wide4(5, 90), TR.gen_task_wide4(5, 90); assert a == b and a["shape"] == TR.WIDE4_SHAPES[5]
    assert {TR.gen_task_wide4(k, 90)["shape"] for k in range(len(TR.WIDE4_SHAPES))} == set(TR.WIDE4_SHAPES)
    for k in range(6):
        s = TR.gen_task_wide4(k, 91); assert s.get("uncertified_raised") and not BP.validate(s) and TW.on_table(s["scene"]["objects"][0])
    assert TW.GENERATORS["wide4"] is TR.gen_task_wide4


def test_wide4_plans_clean_and_symbolic(plans_v2):
    for s, r in plans_v2:
        assert not [x for x in r["steps"] if not x["ok"]], (s["name"], r["steps"])
        assert WP.check_plan(r, s, TW.nominal("right")) == [], s["name"]
        mv = [tuple(m) for m in r["sequence"]["moves"]]
        assert r["sequence"]["order"] == "symbolic" and r["sequence"]["cost"] == len(mv) >= len(BP.plan(s).moves)
        assert all(BP.simulate(s, mv)[x] == y for x, y in BP.goals(s).items())
        st = [p for p in r["plan"] if "station" in p]
        assert sum("raised_pick" in p for p in st) == len(BP.raised_picks(s, mv))
        kinds = {o["id"]: o["kind"] for o in s["scene"]["objects"]}          # 2026-11-23: certificates exist now (raised_cert.json); each pick
        assert all(p["raised_certified"] is TW.raised_certified(kinds[p["obj"]], p["raised_level"], side=p["hand"]) for p in st if "raised_pick" in p)   # records its hand's


def test_wide4_final_world_meets_goals(plans_v2):
    """plan_only world: every goal holds geometrically at the end (on: centred and resting; table: on the top; in: inside the region)."""
    for s, r in plans_v2:
        assert r["checks"] and all(c["ok"] for c in r["checks"]), (s["name"], r["checks"])


def test_raised_pick_refused_without_certificate(tmp_path, monkeypatch):
    s = TR.gen_task_wide4(0, 88)              # unstack2: the first move is a raised pick
    monkeypatch.setattr(TW, "RAISED_CERT", str(tmp_path/"none.json")); monkeypatch.delenv("WIDE_RAISED_PICK", raising=False)
    r = TW.run_wide(s, verbose=False)        # physics mode: refused before any walk or simulation
    assert not r["ok"] and r["steps"][0]["reasons"][0].startswith("raised pick not certified") and r["walks"] == []
    cert = tmp_path/"c.json"; cert.write_text(json.dumps(dict(combos={"cube:cube4": dict(kind="cube", level=2, n=10, passed=10, certified=True),
                                                                      "cube:cube": dict(kind="cube", level=2, n=10, passed=9, certified=False)})))
    assert TW.raised_certified("cube", 2, str(cert)) is False and TW.raised_certified("cube25", 2, str(cert)) is False
    cert.write_text(json.dumps(dict(combos={"cube:cube4": dict(kind="cube", level=2, n=10, passed=10, certified=True)})))
    assert TW.raised_certified("cube", 2, str(cert)) and not TW.raised_certified("cube", 3, str(cert))


def test_existing_generators_unchanged_by_rearrangement_path():
    """Tasks without stacked starts or 'table' goals still go through compile_goal (and the v2 order search)."""
    for g in ("wide", "wide3", "wide2"):
        for k in range(6): assert not BP.is_rearrangement(TW.GENERATORS[g](k, 88))


@pytest.fixture(scope="module")
def RP():
    cwd = os.getcwd(); os.chdir(os.path.join(V, "src"))
    try:
        sp = importlib.util.spec_from_file_location("raised_probe_t", os.path.join(V, "results/v101/grasp/raised_probe.py"))
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
    finally: os.chdir(cwd)


def test_raised_probe_geometry_and_verdict(RP):
    z0, ex = RP.column("cube", ("cube4", "cube"))
    assert z0 == pytest.approx(0.07) and [e["z"] for e in ex] == pytest.approx([0.02, 0.055])
    assert len(RP.runs()) == 80 and RP.entry("cube2", ("cube4",))[1]["z0"] == pytest.approx(0.04)
    w = {"extra_0": dict(pos=[0.3 + 0.002, -0.2, 0.68], up=1.0)}
    import engine.precision_pinch as PP
    ok, mv = RP.column_ok({"extra_0": dict(pos=[PP.OBJ_XY[0] + 0.004, PP.OBJ_XY[1] - 0.03, 0.68], up=1.0)}, ("cube4",), dict(dx=0.0, dy=-0.03))
    assert ok and mv == [pytest.approx(0.004)]
    assert RP.column_ok({"extra_0": dict(pos=[PP.OBJ_XY[0], PP.OBJ_XY[1], 0.66], up=0.5)}, ("cube4",), dict(dx=0.0, dy=0.0))[0] is False
    recs = [dict(obj="cube", sups=["cube4"], ok=True, column_ok=True) for _ in range(10)] + [dict(obj="cube", sups=["cube"], ok=True, column_ok=i != 3) for i in range(10)]
    v = RP.verdict(recs); assert v["cube:cube4"]["certified"] and not v["cube:cube"]["certified"] and v["cube:cube"]["level"] == 2


def test_raised_probe_dry_run():
    env = dict(os.environ, RAISED_PROBE_DRY="1")
    out = subprocess.run([sys.executable, "../results/v101/grasp/raised_probe.py", "cube:cube4/cube"], cwd=os.path.join(V, "src"), env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = out.stdout.splitlines(); assert sum(l.startswith("RUN") for l in lines) == 10 and '"z0": 0.07' in lines[0]


def test_corner4_plans_clean_and_flagged(monkeypatch):
    from engine import task_corner as TC
    monkeypatch.setenv("WIDE_PLAN", "2")
    for k in range(len(TC.CORNER4_PAIRS)):
        s = TC.gen_task_corner4(k, 88); r = TC.run_corner(s, plan_only=True, verbose=False)
        assert r["ok"] and not r["footprint_violations"], (s["name"], r["footprint_violations"])
        assert s == TC.gen_task_corner4(k, 88)
        ids = {o["id"] for o in s["scene"]["objects"]}; assert all(o["on"] in ids for o in s["scene"]["objects"] if "on" in o)
        assert bool(s.get("uncertified_raised")) == any(p["spec"].get("uncertified_raised") for p in s["parts"])
        assert any(sh in TR.WIDE4_SHAPES for sh in s["shape"].split("+")) == any(BP.is_rearrangement(p["spec"]) for p in s["parts"])


def test_region_spots_grid_tolerance_is_opt_in(monkeypatch):
    """A bin whose valid strip is 6 cm wide: without the tolerance the bound grid points drop out (no 3-spot set); with it, 3 spots."""
    nom = TW.nominal("right"); c0 = nom + np.array([-0.01, 0.34])
    monkeypatch.setattr(TW, "GRID_TOL", False); assert TW.region_spots(c0, 3, nom) == []
    monkeypatch.setattr(TW, "GRID_TOL", True); sp = TW.region_spots(c0, 3, nom)
    assert len(sp) == 3 and min(np.linalg.norm(a - b) for i, a in enumerate(sp) for b in sp[i + 1:]) >= TW.SPOT_GAP - 1e-9


def test_wide4r_right_hand_only(monkeypatch):
    monkeypatch.setenv("WIDE_PLAN", "2")
    for k in range(len(TR.WIDE4R_SHAPES)):
        s = TR.gen_task_wide4r(k, 90); assert s == TR.gen_task_wide4r(k, 90) and s["shape"] == TR.WIDE4R_SHAPES[k]
        r = TW.run_wide(s, plan_only=True, verbose=False); st = [p for p in r["plan"] if "station" in p]
        assert st and all(p["hand"] == "right" for p in st) and WP.check_plan(r, s, TW.nominal("right")) == []
        assert s.get("uncertified_raised") == bool(BP.raised_picks(s, BP.plan(s).moves)) and 1 <= s["draws"] <= TR.WIDE4R_DRAWS
