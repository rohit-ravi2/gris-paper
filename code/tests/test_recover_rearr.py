"""WIDE_RECOVER_REARR (needs WIDE_RECOVER=1): retries for rearrangements (blocks_plan sequences: park / table / via / on / in steps). A
place step that dropped or missed its object, which then lies upright on the table, is queued again (park spots chosen again); goal
repairs and early stops stay off (a rearrangement breaks goals on purpose mid-sequence, e.g. the Sussman anomaly). Written before the
code (2026-11-22). Scripted kinematic stand-in (exact landings), raised picks as dev data (WIDE_RAISED_PICK=1). No plant."""
import json
import numpy as np
import pytest
from engine import task_wide as TW, wide_kin as WK, precision_pinch as PP, task_rearrange  # noqa: F401


class Scripted(WK.Kin):
    def __init__(self, script=None):
        super().__init__(seed=0, eps=0.0); self.script = script or {}; self.n = 0

    def landing(self, cls, yaw_deg, dt, side="right"):
        return np.zeros(2), float(yaw_deg)

    def place(self, name, *a, **k):
        r = super().place(name, *a, **k); self.n += 1
        if self.n in self.script: self.script[self.n](self, r, name)
        return r


def drop(kin, r, name):
    tgt, dxy = np.array(r["place"]["target_xy"]), np.array(r["place"]["dxy"])
    r["world"]["obj"]["pos"][:2] = (tgt - dxy + np.array([0.0, 0.07])).tolist(); r["world"]["obj"]["pos"][2] = PP.TOP + PP.OBJECTS[name]["size"][2]
    r.update(ok=False, reasons=["dropped", "lift<9cm"])


def knock_top(kin, r, name):
    w = r["world"]; ex = PP.OBJECTS[name]["extras"]; j = max(range(len(ex)), key=lambda j: w[f"extra_{j}"]["pos"][2])
    p = w[f"extra_{j}"]["pos"]; w[f"extra_{j}"].update(pos=[p[0], p[1] + 0.07, PP.TOP + ex[j]["size"][2]], up=1.0)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("WIDE_RAISED_PICK", "1"); monkeypatch.delenv("WIDE_PLAN", raising=False)
    for k in ("STACK_CHECK", "RELAY_LOOSE", "CHAIN_SEARCH", "LANDING_CLEAR", "DROP_CHECK", "RELEASE_CHECK"): monkeypatch.setattr(TW, k, False)


def run(spec, kin, monkeypatch, recover, rearr):
    monkeypatch.setattr(TW, "RECOVER", recover); monkeypatch.setattr(TW, "RECOVER_REARR", rearr)
    with WK.patched(kin): return TW.run_wide(spec, 1e-3, seed=0, verbose=False)


def place_preds(r): return [s["pred"] for s in r["steps"] if s["pred"][0] != "recover"]


@pytest.mark.parametrize("k", [0, 1, 5])      # unstack2, reverse3, sussman
def test_clean_runs_pass_and_are_unchanged(k, monkeypatch):
    spec = TW.GENERATORS["wide4"](k, 92)
    a = run(spec, Scripted(), monkeypatch, True, False); b = run(spec, Scripted(), monkeypatch, True, True)
    assert a["ok"] and b["ok"] and "recover" not in b
    assert json.dumps(a["steps"], default=float, sort_keys=True) == json.dumps(b["steps"], default=float, sort_keys=True)


def test_without_the_rearr_flag_recovery_stays_off(monkeypatch):
    spec = TW.GENERATORS["wide4"](0, 92); n = len(place_preds(run(spec, Scripted(), monkeypatch, True, False)))
    r = run(spec, Scripted({1: drop}), monkeypatch, True, False); assert not r["ok"] and "recover" not in r


@pytest.mark.parametrize("k, kind", [(0, "table"), (1, "on"), (5, "park")])
def test_a_dropped_step_is_queued_again(k, kind, monkeypatch):
    spec = TW.GENERATORS["wide4"](k, 92); clean = run(spec, Scripted(), monkeypatch, True, True)
    i = next(j for j, s in enumerate(clean["steps"]) if s["pred"][0] == kind) + 1
    off = run(spec, Scripted({i: drop}), monkeypatch, True, False); on = run(spec, Scripted({i: drop}), monkeypatch, True, True)
    assert not off["ok"] and on["ok"] and [e["kind"] for e in on["recover"]] == ["retry"]


def test_needs_recover(monkeypatch):
    spec = TW.GENERATORS["wide4"](0, 92)
    r = run(spec, Scripted({1: drop}), monkeypatch, False, True); assert not r["ok"] and "recover" not in r


def test_no_repairs_or_early_stops_in_rearrangements(monkeypatch):
    """Knocking a finished tower off mid-sequence: no repair queued and no early stop (the run ends on its own final checks)."""
    spec = TW.GENERATORS["wide4"](1, 92); clean = run(spec, Scripted(), monkeypatch, True, True); n = len(clean["steps"])
    r = run(spec, Scripted({n: knock_top}), monkeypatch, True, True)
    assert all(e["kind"] == "retry" for e in r.get("recover", [])) and r["steps"][-1]["pred"][0] != "recover"


def test_plan_only_ignores_it(monkeypatch):
    spec = TW.GENERATORS["wide4"](5, 92); out = []
    for f in (False, True):
        monkeypatch.setattr(TW, "RECOVER", f); monkeypatch.setattr(TW, "RECOVER_REARR", f)
        r = TW.run_wide(spec, plan_only=True, verbose=False); out.append(json.dumps(dict(plan=r["plan"], steps=r["steps"]), default=float, sort_keys=True))
    assert out[0] == out[1]


def test_env_key_recorded():
    from engine import v1
    assert "WIDE_RECOVER_REARR" in open(v1.__file__).read()
