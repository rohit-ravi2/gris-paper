"""Wide planner v2 (engine.wide_plan) and generator v3: planning invariants on dev seeds (no physics; plan_only)."""
import numpy as np
import pytest
from engine import task_wide as TW, wide_plan as WP, precision_pinch as PP

NOM = np.array(PP.OBJ_XY)


@pytest.fixture
def v2(monkeypatch):
    monkeypatch.setenv("WIDE_PLAN", "2")


def _world(objs):
    return {k: np.array([NOM[0] + xy[0], NOM[1] + xy[1], PP.TOP + z]) for k, (xy, z) in objs.items()}


def test_tall_neighbour_needs_tall_clear():
    half = lambda k: 0.0125
    W = _world({"a": ((0.0, -0.3), 0.0125), "tower": ((0.0, 0.0), 0.0825), "low": ((0.0, 0.3), 0.0125)})
    assert WP.tall_columns(W, half, "a") == ["tower"]
    c_near = NOM + np.array([0.0, -0.065]); c_far = NOM + np.array([0.0, -0.085])
    assert WP.clearance(c_near, W, half, "a") < 0 <= WP.clearance(c_far, W, half, "a")
    # a low neighbour only needs the base 5 cm
    assert WP.clearance(NOM + np.array([0.0, 0.245]), W, half, "a") >= 0


def test_bare_base_is_not_tall():
    halfs = {"a": 0.01, "base": 0.02}
    W = _world({"a": ((0.0, -0.3), 0.01), "base": ((0.0, 0.0), 0.02)})
    assert WP.tall_columns(W, lambda k: halfs[k], "a") == []


def test_hop_chain2_spans_and_band():
    for L in (0.05, 0.17, 0.3, 0.6, 1.1):
        pos = NOM + np.array([0.0, -0.4]); tgt = pos + np.array([0.0, L])
        h = WP.hop_chain2(pos, tgt, NOM, lambda c: 1.0, TW.HOP_MAX)
        pts = [pos] + list(h) + [tgt]
        assert all(np.linalg.norm(pts[i + 1] - pts[i]) <= TW.HOP_MAX + 1e-9 for i in range(len(pts) - 1))
        assert all(abs(p[0] - NOM[0]) <= 0.02 + 1e-9 for p in h)
        assert all(np.linalg.norm(pts[i + 1] - pts[i]) >= WP.HOP_MIN - 1e-9 for i in range(len(pts) - 2))
        # never more relays than the greedy chain
        g = TW.hop_chain(pos, tgt, NOM, lambda c: True)
        assert len(h) <= len(g)


def test_hop_chain2_final_hop_onto_raised_support(monkeypatch):
    monkeypatch.setattr(WP, "FINAL_RULE", True)          # opt-in rule (WIDE_FINAL_RULE=1)
    pos = NOM + np.array([0.0, -0.5]); tgt = NOM + np.array([0.018, 0.25])
    h = WP.hop_chain2(pos, tgt, NOM, lambda c: 1.0, TW.HOP_MAX, raised=True)
    last = h[-1]
    assert np.linalg.norm(tgt - last) <= WP.FINAL_HOP_MAX + 1e-9
    assert abs(tgt[0] - last[0]) <= WP.FINAL_X_TOL + 1e-9


def test_hop_chain2_blocked_returns_none():
    pos = NOM + np.array([0.0, -0.4]); tgt = pos + np.array([0.0, 0.6])
    assert WP.hop_chain2(pos, tgt, NOM, lambda c: -1.0, TW.HOP_MAX) is None


def test_order_far_first_keeps_stacking():
    spec = dict(scene=dict(objects=[dict(id="p0", kind="cube", xy=[0, -0.3]), dict(id="p1", kind="cube", xy=[0, -0.2]), dict(id="q", kind="cube", xy=[0, -0.1]),
                                    dict(id="base", kind="cube4", xy=[0, 0.2]), dict(id="bin", kind="bin", xy=[0, 0.6])]),
                goal=[["on", "p1", "p0"], ["on", "p0", "base"], ["in", "q", "bin"]])
    objs = {o["id"]: o for o in spec["scene"]["objects"]}
    st = WP.order_far_first(TW.compile_goal(spec), objs)
    order = [s["obj"] for s in st]
    assert order.index("q") == 0                        # the bin is farthest: filled first
    assert order.index("p0") < order.index("p1")        # the stack still builds bottom-up


def test_blocker_move_forward_not_past_target():
    half = lambda k: 0.0125
    W = _world({"a": ((0.0, -0.24), 0.0125), "b": ((0.0, -0.05), 0.0125)})
    r = WP.blocker_move(W["a"][:2], NOM + np.array([0.0, 0.5]), "a", W, half, NOM, [], {"b": NOM[1] + 0.5}, {}, TW.HOP_MAX)
    assert r is not None and r[0] == "b" and r[1][1] > W["b"][1]
    # a blocker whose own target is behind it is not moved forward
    assert WP.blocker_move(W["a"][:2], NOM + np.array([0.0, 0.5]), "a", W, half, NOM, [], {"b": NOM[1] - 0.2}, {}, TW.HOP_MAX) is None


@pytest.mark.parametrize("seed", [89])
def test_v2_plans_wide_clean(v2, seed):
    for k in range(12):
        spec = TW.gen_task_wide(k, seed); r = TW.run_wide(spec, plan_only=True, verbose=False)
        assert not WP.check_plan(r, spec, NOM), (k, WP.check_plan(r, spec, NOM))


def _recorded_spec(task):
    import json, pathlib
    f = pathlib.Path(__file__).resolve().parents[1] / "results/v101/wide/dev_s88/wide_s88.jsonl"
    return next(json.loads(l)["spec"] for l in open(f) if json.loads(l)["task"] == task)


def test_v2_finds_wide88_3_tall_neighbour(v2, monkeypatch):
    # the dev failure the clearance rule comes from: v1 relays the last cube next to the 3-high stack, v2 does not (the RECORDED task:
    # the generator itself changed with the table-end fix)
    spec = _recorded_spec("wide88_3")
    monkeypatch.setenv("WIDE_PLAN", "1"); r1 = TW.run_wide(spec, plan_only=True, verbose=False)
    assert any("not clear" in b for b in WP.check_plan(r1, spec, NOM))
    monkeypatch.setenv("WIDE_PLAN", "2"); r2 = TW.run_wide(spec, plan_only=True, verbose=False)
    assert not WP.check_plan(r2, spec, NOM)


def test_gen3_deterministic_spaced_certified():
    from engine import catalog_ext as CX
    ok = {"cube", "cube25", "cube2", "cube4", "bin"} | set(CX.CERTIFIED)
    for k in range(18):
        a, b = TW.gen_task_wide3(k, 88), TW.gen_task_wide3(k, 88)
        assert a == b
        xy = [np.array(o["xy"]) for o in a["scene"]["objects"]]
        assert all(np.linalg.norm(xy[i] - xy[j]) >= 0.06 - 1e-9 for i in range(len(xy)) for j in range(i + 1, len(xy)))
        assert all(o["kind"] in ok for o in a["scene"]["objects"])
        assert 3 <= len(a["goal"]) <= 5
        TW.compile_goal(a)                                   # valid and acyclic


@pytest.mark.parametrize("seed", [91])
def test_v2_plans_wide3(v2, seed):
    for k in range(12):
        spec = TW.gen_task_wide3(k, seed); r = TW.run_wide(spec, plan_only=True, verbose=False)
        assert not [x for x in r["steps"] if not x["ok"]], (k, r["steps"])


# ------------------------------------------------------------------ two-way carries (left hand toward -y)
def test_nominal_and_window_mirror():
    r, l = TW.nominal("right"), TW.nominal("left")
    assert r[0] == l[0] and r[1] == -l[1] and r[1] < 0
    lo, hi = TW.y_window(None, "right"); lo2, hi2 = TW.y_window(None, "left")
    assert (lo2, hi2) == (-hi, -lo)


def test_carry_side():
    assert TW.carry_side([0, 0], [0, 0.2]) == "right" and TW.carry_side([0, 0], [0, -0.2]) == "left"


def test_station_for_left_mirrors_right():
    p = np.array([0.31, 0.10])
    sr = TW.station_for(p, TW.nominal("right"), "cube", "right"); sl = TW.station_for(np.array([0.31, -0.10]) * [1, -1] + [0, 0], TW.nominal("left"), "cube", "left")
    assert np.allclose(sr[0], sl[0]) and np.isclose(sr[1], -TW.station_for(np.array([0.31, -0.10]), TW.nominal("left"), "cube", "left")[1])


def test_wide2_plans_use_both_hands_the_right_way(v2):
    hands = set()
    for k in range(6):
        spec = TW.gen_task_wide2(k, 88); r = TW.run_wide(spec, plan_only=True, verbose=False)
        assert not WP.check_plan(r, spec, NOM), (k, WP.check_plan(r, spec, NOM))
        for p in r["plan"]:
            if "hand" in p:
                hands.add(p["hand"]); assert p["hand"] == TW.carry_side(p["pick"], p["setdown"])
    assert hands == {"left", "right"}


def test_blocker_moves_toward_its_own_target_when_that_is_the_other_way():
    half = lambda k: 0.0125
    # carry a: -0.30 -> +0.20; blocker b at -0.02 whose own target is at -0.40 (left hand): moved toward -y, out of the corridor
    W = _world({"a": ((0.0, -0.30), 0.0125), "b": ((0.0, -0.02), 0.0125)})
    r = WP.blocker_move(W["a"][:2], NOM + np.array([0.0, 0.20]), "a", W, half, NOM, [], {"b": NOM[1] - 0.40}, {}, TW.HOP_MAX)
    assert r is None or r[1][1] < W["a"][1] - WP.CLEAR_BASE + 1e-9      # only a spot outside the corridor (none fits here within one stance)
    W = _world({"a": ((0.0, -0.10), 0.0125), "b": ((0.0, -0.02), 0.0125)})
    r = WP.blocker_move(W["a"][:2], NOM + np.array([0.0, 0.30]), "a", W, half, NOM, [], {"b": NOM[1] - 0.40}, {}, TW.HOP_MAX)
    assert r is not None and r[0] == "b" and r[1][1] < W["a"][1] - WP.CLEAR_BASE


@pytest.mark.parametrize("gen", ["wide", "wide3", "wide2", "widemix"])
def test_generators_keep_every_object_on_the_table(gen):
    for seed in (81, 88, 89, 90):
        for k in range(24):
            spec = TW.GENERATORS[gen](k, seed)
            bad = [o["id"] for o in spec["scene"]["objects"] if o["kind"] not in ("ball", "target") and not TW.on_table(o)]
            assert not bad, (spec["name"], bad)


def test_off_table_task_is_refused():
    spec = dict(name="off", world="wide", scene=dict(objects=[dict(id="p0", kind="cube", xy=[0.0, 0.0]), dict(id="base", kind="cube4", xy=[0.0, 0.749])]), goal=[["on", "p0", "base"]])
    r = TW.run_wide(spec, plan_only=True, verbose=False)
    assert not r["ok"] and "off the table" in r["error"]


def test_yaw_risks_first_moves_only():
    from engine import wide_plan as WP
    spec = dict(scene=dict(objects=[dict(id="a", kind="cube", xy=[0, 0], yaw=40.0), dict(id="b", kind="cube2", xy=[0, 0], yaw=-20.0),
                                    dict(id="c", kind="block32", xy=[0, 0], yaw=-36.0)]))
    plan = [dict(step=1, obj="a", station=[0, 0], pick=[0.3, -0.3], setdown=[0.3, -0.14]),          # 40 deg, 16 cm: risk
            dict(step=2, obj="a", station=[0, 0], pick=[0.3, -0.14], setdown=[0.3, 0.02]),          # a's second move: not a first move
            dict(step=3, obj="b", station=[0, 0], pick=[0.3, 0.0], setdown=[0.3, 0.16]),            # 20 deg: inside the range
            dict(step=4, obj="c", station=[0, 0], pick=[0.3, 0.0], setdown=[0.3, 0.06])]            # 36 deg but a 6 cm carry
    assert WP.yaw_risks(dict(plan=plan), spec) == [(1, "cube", 40.0, 0.16)]
    assert WP.yaw_risks(dict(plan=plan), spec, carry_min=0.05) == [(1, "cube", 40.0, 0.16), (4, "block32", -36.0, 0.06)]
