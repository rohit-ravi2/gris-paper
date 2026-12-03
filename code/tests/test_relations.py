"""Spatial-relation goals (engine/relations.py, RELATIONS_EXPECTATIONS.md): the predicate checks, validation, the solver (every relation
met with its margins, clearance kept, unsolvable sets refused), run_wide wiring (steps onto solved spots, end checks, retries), generator
wide5, and nothing else changed. Written before the module (2026-11-22). Plan level and the scripted kinematic stand-in; no plant."""
import json
import numpy as np
import pytest
from engine import task_wide as TW, wide_kin as WK, task_rearrange  # noqa: F401

R = pytest.importorskip("engine.relations")
NOM = TW.nominal("right"); TOP = 0.64


def W(**kw): return {k: np.array([NOM[0] + v[0], NOM[1] + v[1], TOP + 0.015], float) for k, v in kw.items()}


half = lambda k: 0.015


# ---------------------------------------------------------------- checks
@pytest.mark.parametrize("g, world, ok", [
    (["near", "a", "b"], dict(a=[0, 0], b=[0, 0.09]), True), (["near", "a", "b"], dict(a=[0, 0], b=[0, 0.11]), False),
    (["near", "a", "b", 0.12], dict(a=[0, 0], b=[0, 0.115]), True),
    (["left_of", "a", "b"], dict(a=[0, 0.07], b=[0, 0]), True), (["left_of", "a", "b"], dict(a=[0, 0.05], b=[0, 0]), False),
    (["left_of", "a", "b"], dict(a=[0.05, 0.10], b=[0, 0]), False), (["right_of", "a", "b"], dict(a=[0, -0.08], b=[0, 0]), True),
    (["row", "a", "b", "c"], dict(a=[0, 0], b=[0.005, 0.07], c=[0, 0.145]), True), (["row", "a", "b", "c"], dict(a=[0, 0], b=[0, 0.07], c=[0, 0.16]), False),
    (["row", "a", "b", "c"], dict(a=[0, 0], b=[0.02, 0.07], c=[0, 0.14]), False),
    (["at", "a", 0.0, 0.2], dict(a=[0.01, 0.21]), True), (["at", "a", 0.0, 0.2], dict(a=[0.0, 0.23]), False),
    (["apart", "a", "b"], dict(a=[0, 0], b=[0, 0.16]), True), (["apart", "a", "b", 0.2], dict(a=[0, 0], b=[0, 0.16]), False)])
def test_checks(g, world, ok):
    assert R.check(g, W(**world), half, TOP)["ok"] is ok


def test_check_needs_objects_on_the_table():
    w = W(a=[0, 0], b=[0, 0.09]); w["a"][2] += 0.03
    assert not R.check(["near", "a", "b"], w, half, TOP)["ok"]


def test_validate():
    spec = dict(scene=dict(objects=[dict(id="a", kind="cube", xy=[0, 0]), dict(id="b", kind="cube", xy=[0, 0.2])]), goal=[["near", "a", "b"]])
    assert R.validate(spec) == [] and R.is_relational(spec)
    assert R.validate(dict(spec, goal=[["near", "a", "zz"]])) and R.validate(dict(spec, goal=[["at", "a", 0.0]])) and R.validate(dict(spec, goal=[["row", "a"]]))
    assert not R.is_relational(dict(spec, goal=[["on", "a", "b"]]))


# ---------------------------------------------------------------- solver
def scene(*objs, goal):
    return dict(name="t", world="wide", scene=dict(objects=[dict(id=i, kind="cube", xy=list(xy)) for i, xy in objs]), goal=goal)


def solved_world(spec, sol):
    w = {o["id"]: np.array([NOM[0] + o["xy"][0], NOM[1] + o["xy"][1], TOP + 0.015]) for o in spec["scene"]["objects"]}
    for k, xy in sol["targets"].items(): w[k][:2] = xy
    return w


@pytest.mark.parametrize("goal", [[["near", "a", "b"]], [["left_of", "a", "b"]], [["right_of", "b", "a"]], [["row", "b", "a", "c"]],
                                  [["at", "a", 0.0, 0.30]], [["apart", "a", "c", 0.25]], [["near", "a", "b"], ["left_of", "c", "a"]]])
def test_solver_meets_every_relation_with_clearance(goal):
    spec = scene(("a", (0.0, -0.30)), ("b", (0.01, 0.20)), ("c", (-0.01, -0.10)), goal=goal)
    sol = R.solve(spec, NOM); assert sol["why"] is None, sol["why"]
    w = solved_world(spec, sol)
    assert all(R.check(g, w, half, TOP)["ok"] for g in goal)
    ids = list(w)
    assert all(np.linalg.norm(w[i][:2] - w[j][:2]) >= 0.05 for i in ids for j in ids if i < j)
    assert all(abs(xy[0] - NOM[0]) <= 0.02 + 1e-9 for xy in sol["targets"].values())


def test_solver_orders_movers_by_dependency():
    spec = scene(("a", (0.0, -0.30)), ("b", (0.01, 0.20)), ("c", (-0.01, -0.10)), goal=[["left_of", "c", "a"], ["near", "a", "b"]])
    sol = R.solve(spec, NOM); assert sol["order"].index("a") < sol["order"].index("c")


def test_solver_refuses_the_unsolvable():
    spec = scene(("a", (0.0, -0.30)), ("b", (0.01, 0.20)), goal=[["near", "a", "b"], ["apart", "a", "b", 0.3]])
    sol = R.solve(spec, NOM); assert sol["why"] and "a" in sol["why"]


def test_solver_keeps_satisfied_movers_in_place():
    spec = scene(("a", (0.0, 0.10)), ("b", (0.0, 0.17)), goal=[["near", "a", "b"]])          # 7 cm: within the solver's 8 cm
    assert R.solve(spec, NOM)["targets"] == {}          # already near: nothing moves


# ---------------------------------------------------------------- run_wide wiring
@pytest.fixture
def v1(monkeypatch):
    monkeypatch.delenv("WIDE_PLAN", raising=False)
    for k in ("STACK_CHECK", "RELAY_LOOSE", "RECOVER", "CHAIN_SEARCH", "LANDING_CLEAR", "DROP_CHECK", "RELEASE_CHECK", "RESEAT", "RECOVER_REARR"): monkeypatch.setattr(TW, k, False)


def test_plan_only_steps_go_to_the_solved_spots(v1):
    spec = scene(("a", (0.0, -0.30)), ("b", (0.01, 0.20)), goal=[["near", "a", "b"]])
    r = TW.run_wide(spec, plan_only=True, verbose=False); sol = R.solve(spec, NOM)
    fin = [p for p in r["plan"] if "station" in p and p["onto"] == "@spot"]
    assert all(x["ok"] for x in r["steps"]) and len(fin) == 1          # the set-down is aimed so the expected landing (hand bias) is the spot
    assert np.allclose(np.asarray(fin[0]["setdown"]) - np.asarray(fin[0]["spot_aim"]), sol["targets"]["a"], atol=1e-4)


class Exact(WK.Kin):        # lands with exactly the hand's measured bias (what the spot aim corrects)
    def landing(self, cls, yaw_deg, dt, side="right"):
        from engine import wide_plan as WP
        return np.asarray(WP.landing_offset(side), float).copy()*(1.0 if side == "right" else 1.0), 0.0


@pytest.mark.parametrize("goal", [[["near", "a", "b"]], [["row", "b", "a", "c"]], [["left_of", "c", "a"]], [["at", "a", 0.0, 0.32]]])
def test_executed_relations_pass_on_the_stand_in(v1, goal):
    spec = scene(("a", (0.0, -0.30)), ("b", (0.01, 0.20)), ("c", (-0.01, -0.10)), goal=goal)
    with WK.patched(Exact(seed=0, eps=0.0)): r = TW.run_wide(spec, 1e-3, seed=0, verbose=False)
    assert r["ok"], (r["checks"], next((s for s in r["steps"] if not s["ok"]), None))
    assert [c["pred"] for c in r["checks"]] == goal


def test_executed_miss_fails_the_check(v1):
    spec = scene(("a", (0.0, -0.30)), ("b", (0.01, 0.20)), goal=[["at", "a", 0.0, 0.25]])
    class Off(Exact):
        def landing(self, cls, yaw_deg, dt, side="right"): return np.array([0.0, 0.038]), 0.0      # 3 cm past the aimed spot: the place step fails
    with WK.patched(Off(seed=0, eps=0.0)): r = TW.run_wide(spec, 1e-3, seed=0, verbose=False)
    assert not r["ok"]


def test_generator_wide5_plans(v1):
    G = TW.GENERATORS["wide5"]; n = ok = 0
    for s in (92, 97):
        for k in range(12):
            spec = G(k, s); assert R.is_relational(spec) and spec["name"] == f"wide5_{s}_{k}"
            r = TW.run_wide(spec, plan_only=True, verbose=False); n += 1; ok += all(x["ok"] for x in r["steps"])
    assert ok >= 0.85*n, (ok, n)


def test_existing_generators_unchanged(v1):
    from engine import v1 as V
    assert V.generator_hash_wide() == "425a47c84031385b"


def test_solver_refuses_an_at_spot_too_close_to_another_object():
    spec = scene(("a", (0.0, -0.30)), ("b", (0.01, 0.20)), goal=[["at", "a", 0.0, 0.25]])        # 5 cm from b: inside the 6 cm clearance
    assert R.solve(spec, NOM)["why"]


def test_retry_keeps_the_solved_spot(v1, monkeypatch):
    """A dropped relation set-down is retried at the solver's spot, aimed once (not the already aimed point aimed again)."""
    monkeypatch.setattr(TW, "RECOVER", True)
    spec = scene(("a", (0.0, -0.10)), ("b", (0.01, 0.20)), goal=[["at", "a", 0.0, 0.05]])
    class DropOnce(Exact):
        n = 0
        def place(self, name, *a, **k):
            r = super().place(name, *a, **k); DropOnce.n += 1
            if DropOnce.n == 1:
                tgt, dxy = np.array(r["place"]["target_xy"]), np.array(r["place"]["dxy"]); r["world"]["obj"]["pos"][:2] = (tgt - dxy).tolist(); r.update(ok=False, reasons=["dropped", "lift<9cm"])
            return r
    with WK.patched(DropOnce(seed=0, eps=0.0)): r = TW.run_wide(spec, 1e-3, seed=0, verbose=False)
    sd = [p["setdown"] for p in r["plan"] if "station" in p and p["onto"] == "@spot"]
    assert r["ok"] and len(sd) == 2 and np.allclose(sd[0], sd[1], atol=1e-4)
