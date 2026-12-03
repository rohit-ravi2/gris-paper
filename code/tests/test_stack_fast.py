"""engine.stack_stab fast path (FAST): the same values as the reference functions on randomised synthetic scenes, caches that never go
stale, the incremental column check incl. its fallbacks, and order pruning (wide_plan.search_order prune) that leaves the chosen order,
cost and every plan record unchanged. No plant."""
import json
import numpy as np
import pytest
from engine import stack_stab as S, task_wide as TW, wide_plan as WP

TOP = 0.64
KINDS = [("box", (0.0125, 0.0125, 0.0125), 0.04), ("box", (0.015, 0.015, 0.015), 0.06), ("box", (0.02, 0.02, 0.02), 0.12),
         ("box", (0.01, 0.02, 0.0125), 0.045), ("cylinder", (0.0125, 0.015, 0.0), 0.035)]


def body(i, kind, xy, z_bottom, yaw=0.0):
    sh, sz, m = kind; hz = sz[2] if sh == "box" else sz[1]
    return dict(id=i, xy=np.array(xy, float), zc=z_bottom + hz, hz=hz, shape=sh, size=sz, yaw_deg=yaw, mass=m)


def scene(rng, n_cols=3, max_h=3):
    """Random columns along the relay line, plus a lone moving object 'a' on the table."""
    out = []
    for c in range(n_cols):
        xy = np.array([rng.uniform(-0.03, 0.03), -0.25 + 0.12*c + rng.uniform(-0.02, 0.02)]); z = TOP
        for lv in range(rng.integers(1, max_h + 1)):
            k = KINDS[rng.integers(len(KINDS))]; b = body(f"c{c}_{lv}", k, xy + rng.uniform(-0.006, 0.006, 2), z, rng.choice([0.0, 0.0, 30.0]))
            out.append(b); z = b["zc"] + b["hz"]; xy = b["xy"]
    out.append(body("a", KINDS[rng.integers(len(KINDS))], [0.0, 0.25], TOP, rng.choice([0.0, 40.0])))
    return out


def xy_of(bs, i): return np.asarray(next(b for b in bs if b["id"] == i)["xy"], float)


@pytest.fixture(autouse=True)
def fresh():
    S.clear_cache(); yield; S.clear_cache()


def test_poly_dist_fast_matches():
    rng = np.random.default_rng(0)
    for _ in range(400):
        P = S.footprint(body("p", KINDS[rng.integers(5)], rng.uniform(-0.05, 0.05, 2), TOP, rng.uniform(0, 90)), pad=rng.uniform(0, 0.02))
        Q = S.footprint(body("q", KINDS[rng.integers(5)], rng.uniform(-0.05, 0.05, 2), TOP, rng.uniform(0, 90)))
        if rng.random() < 0.3: P = S.swept(P, rng.uniform(-0.1, 0.1, 2))
        assert S.poly_dist_fast(P, Q) == pytest.approx(S.poly_dist(P, Q), abs=1e-12)


def test_spot_margin_fast_equals_reference():
    rng = np.random.default_rng(1); n = 0
    for _ in range(30):
        bs = scene(rng)
        for _ in range(25):
            c = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.3, 0.2)])
            assert S.spot_margin_fast(bs, "a", c, TOP) == S.spot_margin_ref(bs, "a", c, TOP); n += 1
    assert n == 750 and S.STATS["spot_miss"] == 750


def test_spot_cache_hits_and_never_goes_stale():
    rng = np.random.default_rng(2); bs = scene(rng); c = [0.0, -0.05]
    m1 = S.spot_margin_fast(bs, "a", c, TOP); m2 = S.spot_margin_fast(bs, "a", c, TOP)
    assert m1 == m2 and S.STATS["spot_hit"] == 1
    moved = [dict(b, xy=b["xy"] + [0.0, 0.004]) if b["id"] == "c1_0" else b for b in bs]
    assert S.spot_margin_fast(moved, "a", c, TOP) == S.spot_margin_ref(moved, "a", c, TOP) and S.STATS["spot_miss"] == 2


def test_place_margin_fast_equals_reference():
    rng = np.random.default_rng(3); fast = 0
    for _ in range(60):
        bs = scene(rng, n_cols=2, max_h=3); onto = [b for b in bs if b["id"].startswith("c0_")][-1]["id"]
        for _ in range(6):
            land = xy_of(bs, onto) + rng.uniform(-0.02, 0.02, 2); yaw = rng.choice([None, 0.0])
            mr, pr, wr = S.place_margin_ref(bs, "a", land, onto, TOP, yaw_deg=yaw); mf, pf, wf = S.place_margin_fast(bs, "a", land, onto, TOP, yaw_deg=yaw)
            assert mf == mr and np.allclose(pf, pr) and wf == wr
    fast = S.STATS["place_fast"]; assert fast > 200          # the incremental path is the one exercised


def test_place_margin_fast_falls_back_where_inexact():
    base = body("base", KINDS[2], [0, 0], TOP); nb = body("nb", KINDS[2], [0.045, 0], TOP)       # two 4 cm bases side by side: a bridge
    a = body("a", ("box", (0.04, 0.0125, 0.0125), 0.05), [0, 0.2], TOP)
    for land in ([0.02, 0.0], [0.0, 0.0], [0.03, 0.005]):
        (mf, pf, wf), (mr, pr, wr) = S.place_margin_fast([base, nb, a], "a", land, "base", TOP), S.place_margin_ref([base, nb, a], "a", land, "base", TOP)
        assert mf == mr and np.allclose(pf, pr) and wf == wr
    assert S.STATS["place_full"] == 3 and S.STATS["place_fast"] == 0


def test_best_aim_same_either_way(monkeypatch):
    rng = np.random.default_rng(4)
    for _ in range(25):
        bs = scene(rng, n_cols=1, max_h=3); onto = bs[-2]["id"]; tgt = xy_of(bs, bs[0]["id"]); off = np.array([0.0, rng.uniform(0.0, 0.025)])
        monkeypatch.setattr(S, "FAST", False); r0 = S.best_aim(bs, "a", onto, tgt, off, TOP)
        monkeypatch.setattr(S, "FAST", True); r1 = S.best_aim(bs, "a", onto, tgt, off, TOP)
        assert r0 == r1


def test_partial_cost_is_a_lower_bound():
    r = dict(plan=[dict(station=1), dict(obj="x", fallback_v1=True), dict(station=1)], steps=[dict(ok=False)])
    assert WP.partial_cost(r) == (0, 1, 2, 0) and WP.plan_cost(r) == (1, 1, 2, 0) >= WP.partial_cost(r)


def test_search_order_prune_keeps_the_choice():
    steps = [dict(executor="place", obj=o, onto=t) for o, t in (("p0", "base"), ("p1", "p0"), ("q0", "b2"), ("q1", "q0"))]
    objs = {k: dict(xy=[0.0, y]) for k, y in (("p0", -0.1), ("p1", -0.2), ("q0", -0.15), ("q1", -0.25), ("base", 0.05), ("b2", 0.1))}
    rng = np.random.default_rng(5); table = {}
    def plan_fn(o, bound=None):
        k = tuple(o); table.setdefault(k, [int(rng.integers(0, 3)) for _ in o])
        plan = []
        for c in table[k]:
            if bound is not None and WP.partial_cost(dict(plan=plan)) >= bound: return dict(plan=plan, error="pruned")
            plan += [dict(station=1)] + [dict(obj="x", fallback_v1=True)]*c
        return dict(plan=plan, steps=[])
    a = WP.search_order(steps, objs, plan_fn); b = WP.search_order(steps, objs, plan_fn, prune=True)
    assert a == b


def test_run_wide_fast_and_reference_plans_identical(monkeypatch):
    """Planner v2 order search with the check: the reference functions and the fast path (caches, incremental check, pruning) give
    byte-identical plan records."""
    monkeypatch.setenv("WIDE_PLAN", "2"); monkeypatch.setattr(TW, "STACK_CHECK", True); monkeypatch.setattr(TW, "RELAY_LOOSE", False)
    monkeypatch.delenv("WIDE_YAW_ALIGN", raising=False)
    for spec in (TW.GENERATORS["wide"](3, 92), TW.GENERATORS["wide"](1, 92)):
        out = []
        for fast in (False, True):
            monkeypatch.setattr(S, "FAST", fast); S.clear_cache(); r = TW.run_wide(spec, plan_only=True, verbose=False)
            out.append(json.dumps(dict(plan=r["plan"], steps=r["steps"], seq=r.get("sequence"), walks=r.get("walk_plan")), default=float, sort_keys=True))
        assert out[0] == out[1]


def test_flag_off_no_pruning(monkeypatch):
    seen = []; orig = WP.search_order
    monkeypatch.setattr(WP, "search_order", lambda *a, **k: (seen.append(k.get("prune")), orig(*a, **k))[1])
    monkeypatch.setenv("WIDE_PLAN", "2"); monkeypatch.setattr(TW, "STACK_CHECK", False); monkeypatch.setattr(S, "FAST", True)
    TW.run_wide(TW.GENERATORS["wide"](3, 92), plan_only=True, verbose=False)
    assert seen == [False] and S.STATS["pruned"] == 0
