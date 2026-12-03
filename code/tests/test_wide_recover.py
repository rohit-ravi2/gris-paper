"""engine.wide_recover + run_wide's WIDE_RECOVER wiring: the goal checks, measured supports, the retry rule, repairs (bottom-up, refusals,
budget), and scripted executed runs on the kinematic stand-in (a drop, a miss, a knocked tower, a tipped one); flag off and plan-only
runs unchanged. No plant."""
import json
import numpy as np
import pytest
from engine import wide_recover as R, task_wide as TW, wide_kin as WK, precision_pinch as PP

TOP = 0.64
H = {"a": 0.015, "b": 0.02, "c": 0.015, "d": 0.0125}
half = H.__getitem__
foot = lambda k: R.foot_r((H[k], H[k]), "box")


def W(**kw): return {k: np.array(v, float) for k, v in kw.items()}


def tower():        # b on the table, a on b, c on the table, d on c
    return W(b=[0.0, 0.0, TOP + 0.02], a=[0.0, 0.0, TOP + 0.04 + 0.015], c=[0.0, 0.2, TOP + 0.015], d=[0.0, 0.2, TOP + 0.03 + 0.0125])


GOALS = [["on", "a", "b"], ["on", "d", "c"]]


# ---------------------------------------------------------------- pure parts
def test_goal_check_rules():
    w = tower()
    assert R.goal_check(["on", "a", "b"], w, half, {}, TOP, None)["ok"]
    w["a"][:2] += [0.0, 0.021]; assert not R.goal_check(["on", "a", "b"], w, half, {}, TOP, None)["ok"]
    assert R.goal_check(["table", "b"], w, half, {}, TOP, None)["ok"] and not R.goal_check(["table", "a"], w, half, {}, TOP, None)["ok"]
    reg = {"bin": np.array([0.0, 0.2])}
    assert R.goal_check(["in", "c", "bin"], w, half, reg, TOP, (0.06, 0.04))["ok"] and R.goal_check(["hit", "x"], w, half, {}, TOP, None) is None


def test_supports_from_the_measured_scene():
    w = tower(); s = R.supports(w, half, foot, TOP)
    assert s == {"b": None, "a": "b", "c": None, "d": "c"} and R.loaded(s, "b") == ["a"] and R.loaded(s, "a") == []
    w["a"] = np.array([0.0, 0.08, TOP + 0.015]); assert R.supports(w, half, foot, TOP)["a"] is None        # fell to the table
    w["a"] = np.array([0.0, 0.08, TOP + 0.03]); assert R.supports(w, half, foot, TOP)["a"] == "?"          # leaning on nothing it stands on


def test_retryable():
    ok = lambda reasons, land=(0.0, 0.0, TOP + 0.015), up=1.0: R.retryable(reasons, land, up, 0.015, TOP, -0.1, -0.5, 0.5)[0]
    assert ok(["place_err>=2cm"]) and ok(["dropped", "lift<9cm"]) and ok(["place_err>=2cm", "not_on_support"])
    assert not ok(["tipped"]) and not ok(["place_err>=2cm", "tipped"]) and not ok(["hand_not_free"]) and not ok(["ik failure"]) and not ok([])
    assert not ok(["dropped"], up=0.9) and not ok(["dropped"], land=(0.0, 0.0, TOP + 0.05)) and not ok(["dropped"], land=(0.0, 0.49, TOP + 0.015))


def test_repairs_nothing_broken_and_pending():
    w = tower(); assert R.repairs(GOALS, {"a", "d"}, w, {}, half, foot, TOP, {}, 0) == ([], [], None)
    w["a"] = np.array([0.0, 0.08, TOP + 0.015])
    assert R.repairs(GOALS, {"d"}, w, {}, half, foot, TOP, {}, 0) == ([], [], None)          # a's goal never reached: not repaired
    assert R.repairs(GOALS, {"a", "d"}, w, {}, half, foot, TOP, {}, 0, pending={"a"}) == ([], [], None)


def test_repair_a_knocked_top():
    w = tower(); w["a"] = np.array([0.0, 0.08, TOP + 0.015])
    steps, broken, why = R.repairs(GOALS, {"a", "d"}, w, {}, half, foot, TOP, {}, 0)
    assert why is None and broken == [["on", "a", "b"]] and steps == [dict(executor="place", obj="a", onto="b", pred=["on", "a", "b"], recover="repair")]


def test_repair_order_is_bottom_up():
    goals = [["on", "a", "b"], ["on", "b", "c"]]
    w = W(c=[0.0, 0.2, TOP + 0.015], b=[0.0, 0.1, TOP + 0.02], a=[0.0, -0.1, TOP + 0.015])        # the tower b-a fell off c in two pieces
    steps, broken, why = R.repairs(goals, {"a", "b"}, w, {}, half, foot, TOP, {}, 0)
    assert why is None and [s["obj"] for s in steps] == ["b", "a"]


@pytest.mark.parametrize("case, frag", [("tipped", "not upright"), ("loaded", "stand on it"), ("budget", "budget"), ("again", "recoveries already"),
                                        ("raised", "not on the table top"), ("support_tipped", "support b is not upright")])
def test_repair_refusals(case, frag):
    w = tower(); w["a"] = np.array([0.0, 0.08, TOP + 0.015]); up, n, tot, goals = {}, {}, 0, GOALS
    if case == "tipped": up = {"a": 0.5}
    if case == "loaded": w["d"] = np.array([0.0, 0.08, TOP + 0.03 + 0.0125]); goals = [["on", "a", "b"]]      # d landed on the fallen a
    if case == "budget": tot = R.MAX_TOTAL
    if case == "again": n = {"a": R.MAX_PER_OBJ}
    if case == "raised": w["a"] = np.array([0.0, 0.2, TOP + 0.03 + 0.015]); w["d"] = np.array([0.0, 0.3, TOP + 0.0125]); goals = [["on", "a", "b"]]   # on c instead
    if case == "support_tipped": up = {"b": 0.6}
    steps, broken, why = R.repairs(goals, {"a", "d"} if case != "loaded" else {"a"}, w, up, half, foot, TOP, n, tot)
    assert steps == [] and broken and frag in why


# ---------------------------------------------------------------- executed runs on a scripted stand-in
SPEC = dict(name="rec2", shape="two_towers", world="wide", goal=[["on", "x", "base1"], ["on", "y", "base2"]],
            scene=dict(objects=[dict(id="x", kind="cube", xy=[0.0, -0.30]), dict(id="base1", kind="cube4", xy=[0.0, -0.10]),
                                dict(id="y", kind="cube", xy=[0.0, 0.05]), dict(id="base2", kind="cube4", xy=[0.0, 0.25])]))


class Scripted(WK.Kin):
    """Lands every set-down exactly (no draws); script[n](self, result, name) rewrites the n-th place step's outcome."""
    def __init__(self, script=None):
        super().__init__(seed=0, eps=0.0); self.script = script or {}; self.n = 0

    def landing(self, cls, yaw_deg, dt, side="right"):
        return np.zeros(2), float(yaw_deg)

    def place(self, name, *a, **k):
        r = super().place(name, *a, **k); self.n += 1
        if self.n in self.script: self.script[self.n](self, r, name)
        return r


def drop(kin, r, name):        # the object falls out of the hand at its pick spot, upright
    tgt, dxy = np.array(r["place"]["target_xy"]), np.array(r["place"]["dxy"])
    r["world"]["obj"]["pos"][:2] = (tgt - dxy).tolist(); r["world"]["obj"]["pos"][2] = PP.TOP + 0.015
    r.update(ok=False, reasons=["dropped", "lift<9cm"])


def knock(up=1.0):
    def f(kin, r, name):        # the highest neighbour (the finished tower's top) is knocked 7 cm along y onto the table
        w = r["world"]; ex = PP.OBJECTS[name]["extras"]; j = max(range(len(ex)), key=lambda j: w[f"extra_{j}"]["pos"][2])
        p = w[f"extra_{j}"]["pos"]; w[f"extra_{j}"].update(pos=[p[0], p[1] + 0.07, PP.TOP + ex[j]["size"][2]], up=up)
    return f


def run(kin, monkeypatch, recover):
    monkeypatch.setattr(TW, "RECOVER", recover); monkeypatch.setattr(TW, "STACK_CHECK", False); monkeypatch.setattr(TW, "RELAY_LOOSE", False)
    monkeypatch.delenv("WIDE_PLAN", raising=False)
    with WK.patched(kin): return TW.run_wide(SPEC, 1e-3, seed=0, verbose=False)


def place_steps(r): return [s["pred"] for s in r["steps"] if s["pred"][0] in ("on", "relay")]


def test_clean_run_is_the_same_with_and_without(monkeypatch):
    a, b = run(Scripted(), monkeypatch, False), run(Scripted(), monkeypatch, True)
    assert a["ok"] and b["ok"] and "recover" not in b
    strip = lambda r: json.dumps(dict(steps=r["steps"], checks=r["checks"], plan=r["plan"]), default=float, sort_keys=True)
    assert strip(a) == strip(b)


def test_dropped_goal_step_is_picked_again(monkeypatch):
    n0 = len(place_steps(run(Scripted(), monkeypatch, False)))
    off = run(Scripted({n0: drop}), monkeypatch, False); on = run(Scripted({n0: drop}), monkeypatch, True)
    assert not off["ok"] and on["ok"]
    assert [e["kind"] for e in on["recover"]] == ["retry"] and on["steps"][n0 - 1]["recover"] == "retry" and on["steps"][n0 - 1]["gate_reasons"] == ["dropped", "lift<9cm"]


def test_dropped_relay_replans_its_chain(monkeypatch):
    clean = run(Scripted(), monkeypatch, False); i = next(j for j, p in enumerate(place_steps(clean)) if p[0] == "relay") + 1
    on = run(Scripted({i: drop}), monkeypatch, True)
    assert on["ok"] and on["recover"][0]["kind"] == "retry"


def test_retry_budget_per_object(monkeypatch):
    n0 = len(place_steps(run(Scripted(), monkeypatch, False)))
    on = run(Scripted({n0 + j: drop for j in range(R.MAX_PER_OBJ + 1)}), monkeypatch, True)
    assert not on["ok"] and sum(e["kind"] == "retry" for e in on["recover"]) == R.MAX_PER_OBJ and "recoveries" in on["steps"][-1]["recover"]["refused"]


def test_knocked_tower_top_is_repaired(monkeypatch):
    clean = run(Scripted(), monkeypatch, False); n0 = len(place_steps(clean))
    off = run(Scripted({n0: knock()}), monkeypatch, False); on = run(Scripted({n0: knock()}), monkeypatch, True)
    assert not off["ok"] and on["ok"]
    rep = [e for e in on["recover"] if e["kind"] == "repair"]
    assert len(rep) == 1 and rep[0]["broken"] == [SPEC["goal"][0] if clean["steps"][0]["pred"] == SPEC["goal"][0] else SPEC["goal"][1]]


def test_tipped_tower_top_stops_at_once(monkeypatch):
    clean = run(Scripted(), monkeypatch, False); n0 = len(place_steps(clean))
    on = run(Scripted({n0: knock(up=0.4)}), monkeypatch, True)
    assert not on["ok"] and on["steps"][-1]["pred"] == ["recover"] and "not upright" in on["steps"][-1]["reasons"][0] and on["recover"][-1]["kind"] == "stop"


def test_plan_only_ignores_the_flag(monkeypatch):
    monkeypatch.delenv("WIDE_PLAN", raising=False); out = []
    for f in (False, True):
        monkeypatch.setattr(TW, "RECOVER", f); r = TW.run_wide(TW.GENERATORS["wide"](3, 92), plan_only=True, verbose=False)
        out.append(json.dumps(dict(plan=r["plan"], steps=r["steps"]), default=float, sort_keys=True))
    assert out[0] == out[1]


def test_stand_in_refuses_catch_and_throw():
    """wide_kin.patched must never run a physics skill in-process (a widemix survey did and hit MEMCAP_KILL at 797 MiB, 2026-11-22)."""
    from engine import task_ir as TI
    with WK.patched(Scripted()):
        with pytest.raises(NotImplementedError): TI._run_other(dict(executor="catch"), {}, 1e-3, 0)
