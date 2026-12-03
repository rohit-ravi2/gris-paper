"""WIDE_CHAIN_SEARCH (planner v1, opt-in): an exhaustive relay-chain search where the greedy hop_chain finds none, and a goal-order
search where the default order still cannot be planned. Written before the code (2026-11-22). Both act only where the default plan
fails, so every plan v1 already makes is unchanged with the flag on; with it off nothing changes at all. No plant."""
import json
import numpy as np
import pytest
from engine import task_wide as TW, wide_plan as WP, task_rearrange  # noqa: F401  (registers wide4)

NOM = TW.nominal("right")
# the 10 dev tasks planner v1 cannot plan today (9 'in: no relay chain' on bin tasks, 1 'on'); seeds < 100
UNPLANNABLE = [("wide", 98, 5), ("wide3", 92, 1), ("wide3", 92, 3), ("wide3", 92, 7), ("wide3", 97, 1), ("wide3", 97, 9), ("wide3", 98, 1),
               ("wide3", 98, 2), ("wide3", 98, 9), ("wide3", 99, 7)]
DEV = [(g, s, k) for g in ("wide", "wide3") for s in (92, 97, 98, 99) for k in range(12)]


def first_fail(r): return next((x for x in r["steps"] if not x["ok"]), None)


def plan(spec, flag, monkeypatch):
    monkeypatch.setattr(TW, "CHAIN_SEARCH", flag); r = TW.run_wide(spec, plan_only=True, verbose=False)
    return r, json.dumps(dict(plan=r["plan"], steps=r["steps"], seq=r.get("sequence"), walks=r.get("walk_plan")), default=float, sort_keys=True)


@pytest.fixture(autouse=True)
def v1(monkeypatch):
    monkeypatch.delenv("WIDE_PLAN", raising=False); monkeypatch.setattr(TW, "STACK_CHECK", False); monkeypatch.setattr(TW, "RELAY_LOOSE", False)


# ---------------------------------------------------------------- the chain search (pure)
def wall(y0, y1, xs=None):
    """free_ok that forbids a band of y (optionally only at some x offsets)."""
    return lambda c: not (y0 <= c[1] <= y1 and (xs is None or round(float(c[0] - NOM[0]), 3) in xs))


def check_chain(pos, tgt, hops, free_ok):
    pts = [np.asarray(pos)] + [np.asarray(h) for h in hops] + [np.asarray(tgt)]
    for a, b in zip(pts, pts[1:]):
        d = float(np.linalg.norm(b - a)); assert d <= TW.HOP_MAX + 1e-9 and (b[1] - a[1])*np.sign(tgt[1] - pos[1]) >= -1e-9
    for h in hops:
        assert free_ok(h) and abs(h[0] - NOM[0]) <= max(abs(v) for v in WP.X_SIDES) + 1e-9 and h[0] >= TW.TABLE_X_MIN
    for a, b in zip(pts[:-1], pts[1:-1]): assert np.linalg.norm(b - a) >= WP.HOP_MIN - 1e-9


def test_search_finds_what_greedy_misses():
    # wide98_5's last bin step, reduced: the pick is 1 mm off the nominal line, so greedy's 17 cm first reach is 17.0003 cm (too long);
    # its 16 cm one leaves the bin spot 17.07 cm away with every spot beyond blocked. Two shorter relays reach it.
    pos = np.array([NOM[0] + 0.001, -0.681]); tgt = np.array([NOM[0] - 0.016, -0.351]); free = wall(-0.481, -0.30)
    assert TW.hop_chain(pos, tgt, NOM, free) is None
    hops = TW.hop_chain_search(pos, tgt, NOM, free); assert hops is not None; check_chain(pos, tgt, hops, free)


def test_search_fewest_hops_then_central():
    pos, tgt = np.array([NOM[0], -0.30]), np.array([NOM[0], 0.10]); free = lambda c: True
    hops = TW.hop_chain_search(pos, tgt, NOM, free)
    assert len(hops) == 2 and all(abs(h[0] - NOM[0]) < 1e-9 for h in hops)        # 40 cm: two relays, on the nominal line when free
    hops = TW.hop_chain_search(pos, tgt, NOM, wall(-0.30, 0.10, xs={0.0}))
    assert len(hops) == 2 and all(abs(abs(h[0] - NOM[0]) - 0.01) < 1e-9 for h in hops)     # the line blocked: the nearest side offset


def test_search_none_when_no_chain():
    pos, tgt = np.array([NOM[0], -0.40]), np.array([NOM[0], 0.10])
    assert TW.hop_chain_search(pos, tgt, NOM, wall(-0.20, -0.02)) is None       # 18 cm blocked: wider than one carry
    assert TW.hop_chain_search(pos, np.array([NOM[0], -0.30]), NOM, lambda c: False) == []      # within one carry: no relay needed


def test_search_agrees_with_greedy_hop_count_when_both_find_one():
    rng = np.random.default_rng(0)
    for _ in range(40):
        obst = [np.array([NOM[0] + rng.uniform(-0.03, 0.03), rng.uniform(-0.35, 0.10)]) for _ in range(3)]
        free = lambda c: all(np.linalg.norm(np.asarray(c) - o) >= 0.05 for o in obst)
        pos, tgt = np.array([NOM[0], -0.45]), np.array([NOM[0], 0.15])
        g, s = TW.hop_chain(pos, tgt, NOM, free), TW.hop_chain_search(pos, tgt, NOM, free)
        if g is not None: assert s is not None and len(s) <= len(g)
        if s is not None: check_chain(pos, tgt, s, free)


# ---------------------------------------------------------------- run_wide wiring (plan level)
def test_flag_off_never_calls_the_search(monkeypatch):
    monkeypatch.setattr(TW, "hop_chain_search", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    for g, s, k in UNPLANNABLE[:3] + DEV[:6]:
        r, _ = plan(TW.GENERATORS[g](k, s), False, monkeypatch)


@pytest.mark.parametrize("g, s, k", UNPLANNABLE)
def test_flag_on_plans_the_unplannable(g, s, k, monkeypatch):
    spec = TW.GENERATORS[g](k, s)
    r0, _ = plan(spec, False, monkeypatch); assert first_fail(r0) is not None and first_fail(r0)["reasons"] == ["no relay chain"]
    r1, _ = plan(spec, True, monkeypatch); assert first_fail(r1) is None, first_fail(r1)
    seq = r1.get("sequence") or {}
    assert seq.get("chain_search") in ("chain", "order")
    if seq["chain_search"] == "order": assert seq["order"] != seq["default_order"] and seq["orders_tried"] >= 2


def test_flag_on_leaves_plannable_tasks_unchanged(monkeypatch):
    bad = {(g, s, k) for g, s, k in UNPLANNABLE}; n = 0
    for g, s, k in DEV:
        if (g, s, k) in bad: continue
        spec = TW.GENERATORS[g](k, s); _, a = plan(spec, False, monkeypatch); _, b = plan(spec, True, monkeypatch); assert a == b, spec["name"]; n += 1
    assert n == 86


def test_planner_v2_ignores_the_flag(monkeypatch):
    monkeypatch.setenv("WIDE_PLAN", "2")
    for g, s, k in (("wide3", 92, 1), ("wide", 92, 3)):
        spec = TW.GENERATORS[g](k, s); _, a = plan(spec, False, monkeypatch); _, b = plan(spec, True, monkeypatch); assert a == b


def test_executed_run_uses_the_searched_plan(monkeypatch):
    """An executed run (kinematic stand-in, exact landings) under the flag follows the plan-only plan, so a task v1 could not plan runs."""
    from engine import wide_kin as WK
    class Exact(WK.Kin):
        def landing(self, cls, yaw_deg, dt, side="right"): return np.zeros(2), 0.0
    spec = TW.GENERATORS["wide3"](1, 97)
    monkeypatch.setattr(TW, "CHAIN_SEARCH", True)
    with WK.patched(Exact(seed=0, eps=0.0)): r = TW.run_wide(spec, 1e-3, seed=0, verbose=False)
    assert first_fail(r) is None and r["ok"], first_fail(r)


def test_env_key_recorded():
    from engine import v1
    assert "WIDE_CHAIN_SEARCH" in open(v1.__file__).read()


# ---------------------------------------------------------------- rearrangements: the other symbolic sequences (2026-11-22)
def test_rearrangement_tries_other_symbolic_sequences(monkeypatch):
    """wide4_98_6 (rotate3): blocks_plan's first sequence has no relay chain for z onto bA; another sequence plans (as planner v2 picks).
    With the flag, v1 takes the cheapest clean sequence, only when the first one fails."""
    spec = TW.GENERATORS["wide4"](6, 98)
    r0, _ = plan(spec, False, monkeypatch); assert first_fail(r0)["reasons"] == ["no relay chain"]
    r1, _ = plan(spec, True, monkeypatch); assert first_fail(r1) is None
    q = r1["sequence"]; assert q["chain_search"] == "symbolic" and q["candidate"] != 0 and q["tried"] >= 2


def test_rearrangements_that_plan_are_unchanged(monkeypatch):
    for k in range(12):
        spec = TW.GENERATORS["wide4"](k, 92); _, a = plan(spec, False, monkeypatch); _, b = plan(spec, True, monkeypatch); assert a == b, spec["name"]
