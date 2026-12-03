"""WIDE_RESEAT (needs WIDE_RECOVER and WIDE_STACK_CHECK): an executed set-down onto an object that the stack check refuses as unstable
because its support itself stands off-centre on the column below is not the end of the run: the support is picked and set down again
(aimed at the column's axis), then the step is planned again. Bounded by the recovery budget; a support with something else on it,
not upright, or on the table is not re-seated. Also: the stand-in's walk_pose (corner transits). Written before the code (2026-11-22).
Scripted kinematic stand-in (exact landings), raised picks as dev data (WIDE_RAISED_PICK=1). No plant."""
import numpy as np
import pytest
from engine import task_wide as TW, wide_kin as WK, wide_recover as WR, precision_pinch as PP, task_rearrange  # noqa: F401


class Scripted(WK.Kin):
    def __init__(self, script=None):
        super().__init__(seed=0, eps=0.0); self.script = script or {}; self.calls = []

    def landing(self, cls, yaw_deg, dt, side="right"):
        return np.zeros(2), 0.0

    def place(self, name, *a, **k):
        r = super().place(name, *a, **k); self.calls.append(name); i = len(self.calls)
        if i in self.script: self.script[i](self, r, name)
        return r


def shift(dy):
    def f(kin, r, name):        # the object lands dy along y (negative: short of its spot, against the carry), upright, still on its support
        r["world"]["obj"]["pos"][1] += dy; r["place"]["res_xy"][1] += dy; r["place"]["err_xy"] = float(np.hypot(*r["place"]["res_xy"]))
    return f


SPEC = TW.GENERATORS["wide"](1, 92)      # tower3_far: p0 onto base (a 3 cm cube), then p1 onto p0


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("WIDE_RAISED_PICK", "1"); monkeypatch.delenv("WIDE_PLAN", raising=False)
    for k in ("RELAY_LOOSE", "CHAIN_SEARCH", "LANDING_CLEAR", "DROP_CHECK", "RELEASE_CHECK", "RECOVER_REARR"): monkeypatch.setattr(TW, k, False)
    monkeypatch.setattr(TW, "STACK_CHECK", True); monkeypatch.setattr(TW, "RECOVER", True)


def run(kin, monkeypatch, reseat):
    monkeypatch.setattr(TW, "RESEAT", reseat)
    with WK.patched(kin): return TW.run_wide(SPEC, 1e-3, seed=0, verbose=False)


def p0_step(monkeypatch):
    r = run(Scripted(), monkeypatch, False); assert r["ok"]
    return next(i for i, s in enumerate(r["steps"]) if s["pred"] == ["on", "p0", "base"]) + 1


def test_off_centre_support_is_refused_without_reseat(monkeypatch):
    i = p0_step(monkeypatch); r = run(Scripted({i: shift(-0.011)}), monkeypatch, False)
    f = next(s for s in r["steps"] if not s["ok"]); assert f["pred"] == ["on", "p1", "p0"] and f["reasons"][0].startswith("unstable stack")


def test_reseat_recentres_the_support_and_the_run_passes(monkeypatch):
    i = p0_step(monkeypatch); kin = Scripted({i: shift(-0.011)}); r = run(kin, monkeypatch, True)
    assert r["ok"], next((s for s in r["steps"] if not s["ok"]), None)
    ev = [e for e in r["recover"] if e["kind"] == "reseat"]; assert len(ev) == 1 and ev[0]["obj"] == "p0" and ev[0]["onto"] == "base"
    preds = [s["pred"] for s in r["steps"]]; j = preds.index(["on", "p0", "base"])
    assert preds.count(["on", "p0", "base"]) == 2 and preds[-1] == ["on", "p1", "p0"]


def test_reseat_spends_the_budget(monkeypatch):
    i = p0_step(monkeypatch)
    script = {i: shift(-0.011)}
    for j in range(1, 6): script[i + j] = shift(-0.011)        # every re-seat lands off-centre again
    r = run(Scripted(script), monkeypatch, True)
    assert not r["ok"] and sum(e["kind"] == "reseat" for e in r.get("recover", [])) <= WR.MAX_PER_OBJ


def test_reseat_needs_recover_and_stack_check(monkeypatch):
    i = p0_step(monkeypatch); monkeypatch.setattr(TW, "RECOVER", False)
    r = run(Scripted({i: shift(-0.011)}), monkeypatch, True); assert not r["ok"] and "recover" not in r


def test_plan_only_unchanged(monkeypatch):
    out = []
    for f in (False, True):
        monkeypatch.setattr(TW, "RESEAT", f); r = TW.run_wide(SPEC, plan_only=True, verbose=False); out.append(repr((r["plan"], r["steps"])))
    assert out[0] == out[1]


def test_stand_in_walk_pose():
    k = WK.Kin(seed=3); r = k.walk_pose(0.2, -0.1, 30.0, 1e-3)
    assert r["ok"] and abs(r["measured"][0] - 0.2) < 0.02 and abs(r["dyaw_deg"] - 30.0) < 3.0 and set(r) >= {"request", "measured", "dyaw_deg", "err_mm"}


def test_env_key_recorded():
    from engine import v1
    assert "WIDE_RESEAT" in open(v1.__file__).read()
