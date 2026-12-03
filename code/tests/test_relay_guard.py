"""Loose-relay clearance guard (task_wide.RELAY_CLEAR_MIN), per-step scene poses (scene_poses / disturbed / scene_end), the guarded rerun
(results/v101/wide/ab_loose_guard.py: run list, expectations, preflight) and judge.judge_guard (BARS['guard']). No plant: the executed
path of run_wide is driven by engine.wide_kin."""
import importlib.util, json, os, sys
import numpy as np
import pytest
from engine import task_wide as TW, wide_plan as WP, wide_kin as K

HERE = os.path.dirname(os.path.abspath(__file__)); WIDE = os.path.join(HERE, "..", "results", "v101", "wide")
NOM = TW.nominal("right")
ST_RELAY = dict(executor="place", obj="p0", onto="@relay", relay_xy=[0.3, -0.1], pred=["relay", "p0"])


def _load(name, f):
    sys.path.insert(0, WIDE)
    spec = importlib.util.spec_from_file_location(name, os.path.join(WIDE, f)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@pytest.fixture(scope="module")
def G(): return _load("ab_loose_guard_t", "ab_loose_guard.py")


@pytest.fixture(scope="module")
def J(): return _load("judge_guard_t", "judge.py")


# ---------------------------------------------------------------- the guard
def test_guard_default():
    assert "WIDE_RELAY_CLEAR_MIN" in os.environ or TW.RELAY_CLEAR_MIN == pytest.approx(0.010)


def _acc(margin=None, others=None):
    from engine import precision_pinch as PP
    land = np.array([0.3, -0.079, PP.TOP + 0.01])
    return TW.relay_accept(ST_RELAY, ["place_err>=2cm"], land, [0.3, -0.1], others or {}, 0.01, [], NOM, (None if margin is None else (lambda c: margin)))


def test_guard_refuses_the_a_b_thin_landings(monkeypatch):
    monkeypatch.setattr(TW, "RELAY_CLEAR_MIN", 0.010)
    for m in (0.0046, 0.0028, 0.0099):          # wide92_3's two acceptances, and just inside the guard
        ok, d = _acc(m); assert not ok and "clearance" in d["refused"] and d["clear_mm"] == pytest.approx(1000*m)
    for m in (0.010, 0.0578, 0.2763):           # the boundary, and the A/B's other acceptances
        ok, d = _acc(m); assert ok and d["clear_mm"] == pytest.approx(1000*m)
    # v1 rule (no clear_fn): 5 cm from every object centre, then the guard
    assert not _acc(others={"q": [0.3, -0.079 + 0.0546, 0.0]})[0] and _acc(others={"q": [0.3, -0.079 + 0.0611, 0.0]})[0]


def test_guard_off_restores_the_a_b_rule(monkeypatch):
    monkeypatch.setattr(TW, "RELAY_CLEAR_MIN", 0.0)
    assert _acc(0.0046)[0] and _acc(0.0)[0] and not _acc(-0.0001)[0]


# ---------------------------------------------------------------- scene poses
def test_scene_poses_and_disturbed():
    sh = np.array([-0.1, 0.2, 0.0])
    w = dict(obj=dict(pos=[0.4, -0.1, 0.8], yaw_deg=3.0), extra_0=dict(pos=[0.2, 0.25, 0.79]), extra_1=dict(pos=[0.15, 0.3, 0.82], yaw_deg=-1.5))
    sc = TW.scene_poses(w, "a", ["b", "c"], sh)
    assert sc == {"a": [0.5, -0.3, 0.8, 3.0], "b": [0.3, 0.05, 0.79, 0.0], "c": [0.25, 0.1, 0.82, -1.5]}
    before = {"a": np.array([0.0, 0.0, 0.8]), "b": np.array([0.3, 0.05, 0.79]), "c": np.array([0.25, 0.1, 0.86])}
    assert TW.disturbed(before, sc, "a") == {"c": [0.0, -40.0]}          # the moved object is never counted; c fell 4 cm
    assert TW.disturbed(dict(before, b=np.array([0.296, 0.05, 0.79])), sc, "a") == {"c": [0.0, -40.0]}     # 4 mm < DISTURB_TOL
    assert TW.disturbed(dict(before, b=np.array([0.29, 0.05, 0.79])), sc, "a")["b"] == [10.0, 0.0]
    assert TW.disturbed({}, sc, "a") == {}


class Kin(K.Kin):
    """Deterministic landing (+8 mm along the carry); bump: {step: dx} shifts extra_0 by dx after that step (a knocked neighbour)."""
    def __init__(self, bump=None):
        super().__init__(model=dict(landing={}, setdown=dict(mu=[0.0, 0.008], sd=[0.0, 0.0], delta=0.0011, eps=0.0)), seed=0, eps=0.0, walk_sd=0.0)
        self.bump = bump or {}; self.n = 0
    def landing(self, cls, yaw_deg, dt, side="right"): return np.array([0.0, 0.008]), 0.0
    def place(self, *a, **k):
        r = super().place(*a, **k); self.n += 1
        if self.n in self.bump and "extra_0" in r["world"]: r["world"]["extra_0"]["pos"][0] += self.bump[self.n]
        return r


def _run(spec, kin, monkeypatch, loose=True):
    monkeypatch.setattr(TW, "RELAY_LOOSE", loose); monkeypatch.setattr(TW, "SQUARE_UP", False); monkeypatch.delenv("WIDE_YAW_ALIGN", raising=False)
    with K.patched(kin): return TW.run_wide(spec, 1e-3, seed=0, verbose=False)


def test_executed_path_records_scene_with_consistent_frames(monkeypatch):
    """wide92_3 on the kinematic stand-in (it never moves a neighbour): every executed step carries the whole scene, the moved object's
    scene pose is where the run's world puts it, and nothing is recorded as disturbed (a frame error would show here)."""
    spec = TW.GENERATORS["wide"](3, 92); ids = {o["id"] for o in spec["scene"]["objects"]}
    r = _run(spec, Kin(), monkeypatch)
    ex = [s for s in r["steps"] if "scene" in s]; assert ex and len(ex) == len([s for s in r["steps"] if s.get("place")])
    for s in ex: assert set(s["scene"]) == ids and s["disturbed"] == {}
    last = ex[-1]
    for k, p in last["scene"].items(): assert np.allclose(p[:3], r["scene_end"][k], atol=1e-3)
    assert r["relay_clear_min"] == TW.RELAY_CLEAR_MIN


def test_disturbed_names_the_step_that_moved_a_neighbour(monkeypatch):
    spec = TW.GENERATORS["wide"](3, 92)
    r = _run(spec, Kin(bump={2: 0.012}), monkeypatch)
    d = {s["step"]: s["disturbed"] for s in r["steps"] if s.get("disturbed")}
    assert list(d) == [2] and len(d[2]) == 1 and list(d[2].values())[0][0] == pytest.approx(12.0, abs=0.2)
    moved = r["steps"][1]["pred"][1]; assert moved not in d[2]


def test_plan_only_records_no_scene(monkeypatch):
    monkeypatch.setattr(TW, "RELAY_LOOSE", True)
    r = TW.run_wide(TW.GENERATORS["wide"](3, 92), plan_only=True, verbose=False)
    assert "scene_end" not in r and not any("scene" in s for s in r.get("steps", []))


# ---------------------------------------------------------------- the rerun
def test_run_list_matches_the_a_b(G):
    rows = G.prior_rows(); acc = G.accepted_runs(rows)
    assert acc == sorted((t, d) for t, d, a in G.RUNS if a == "guard") and len(acc) == 7
    exp = {(t, d): G.expected(G.prior(rows, t, d), a) for t, d, a in G.RUNS if a == "guard"}
    assert {k for k, v in exp.items() if v == "refuse"} == {("wide92_3", "0.001"), ("wide92_3", "0.0005")}
    assert G.expected(G.prior(rows, "wide92_3", "0.001"), "diag") == "same"


def _isolate(monkeypatch):
    """set_arm writes the module values and the env directly: register them so the test restores them."""
    monkeypatch.setattr(TW, "RELAY_LOOSE", False); monkeypatch.setattr(TW, "RELAY_CLEAR_MIN", 0.010)
    for k in ("WIDE_RELAY_LOOSE", "WIDE_RELAY_CLEAR_MIN"): monkeypatch.delenv(k, raising=False)


def test_set_arm(G, monkeypatch):
    _isolate(monkeypatch); G.set_arm("diag"); assert TW.RELAY_LOOSE and TW.RELAY_CLEAR_MIN == 0.0 and os.environ["WIDE_RELAY_CLEAR_MIN"] == "0"
    G.set_arm("guard"); assert TW.RELAY_CLEAR_MIN == 0.010 and os.environ["WIDE_RELAY_CLEAR_MIN"] == "0.01"


def test_preflight_passes_on_the_committed_data(G, monkeypatch):
    _isolate(monkeypatch)
    for k in ("WIDE_PLAN", "PLACE_AIM", "WIDE_SQUARE_UP", "PICK_YAW_HALF", "PICK_YAW_ALIGN"): monkeypatch.delenv(k, raising=False)
    assert G.preflight() == []
    monkeypatch.setenv("PLACE_AIM", "1"); assert any("PLACE_AIM" in b for b in G.preflight())
    rows = G.prior_rows(); rows["wide92_8"] = json.loads(json.dumps(rows["wide92_8"])); rows["wide92_8"]["runs"]["loose1_0.001"]["loose"] = []
    monkeypatch.delenv("PLACE_AIM"); assert any("accepted runs" in b for b in G.preflight(rows))


# ---------------------------------------------------------------- the judge
def _guard_rows(G, ok_of=None):
    """Synthetic guard rows that follow the guard's expectation (ok_of overrides {(task, dt): ok})."""
    rows = G.prior_rows(); out = []
    for t, d, a in G.RUNS:
        p = G.prior(rows, t, d); e = G.expected(p, a)
        ok = (False if e == "refuse" else p["loose1_ok"]) if a == "guard" else p["loose1_ok"]
        ok = (ok_of or {}).get((t, d, a), ok)
        loose = [dict(step=3, refused="clearance 4.6 mm < 10", clear_mm=4.6)] if e == "refuse" else [l for l in p["loose1_loose"] if "refused" not in l]
        out.append(dict(guard_run=True, task=t, dt=d, arm=a, ok=ok, prior=p, expected=e, loose=loose, checks=None, disturbed={"4": {"p0": [12.0, 0.0]}} if a == "diag" else {}))
    return out


def test_judge_guard(G, J):
    ab = list(G.prior_rows().values())
    v = J.judge_guard(_guard_rows(G) + ab)
    assert v["adopt_guarded_default"] and not v["regressions"] and not v["thin_acceptances"] and not v["unexpected"] and not v["losses"]
    assert v["pooled"] == dict(loose0=9, guarded=15) and v["every_cell_ge"] and v["diagnostic"][0]["disturbed"] == {"4": {"p0": [12.0, 0.0]}}
    v = J.judge_guard(_guard_rows(G, {("wide92_8", "0.001", "guard"): False}) + ab)
    assert not v["adopt_guarded_default"] and v["regressions"] == [("wide92_8", "0.001")] and not v["killed"] and v["unexpected"] == [("wide92_8", "0.001")]
    v = J.judge_guard(_guard_rows(G, {("wide92_8", "0.001", "guard"): False, ("wide92_1", "0.0005", "guard"): False}) + ab)
    assert v["killed"] and v["losses"] == [] and v["pooled"]["guarded"] == 13
    g = _guard_rows(G); g[0]["loose"] = [dict(step=5, off_mm=21.7, clear_mm=8.0)]
    assert J.judge_guard(g + ab)["thin_acceptances"] == [("wide99_3", "0.0005")] and not J.judge_guard(g + ab)["adopt_guarded_default"]
    assert not J.judge_guard(_guard_rows(G)[:-2] + ab)["adopt_guarded_default"]          # a guarded run missing


def test_guard_arms_diag_runs_only_the_diagnostic(G, monkeypatch, tmp_path):
    """GUARD_ARMS=diag (logs/robot_slot_diag.sh): one run, wide92_3 1e-3 under the A/B's rule, into diag.jsonl; guard.jsonl untouched."""
    import types
    seen = []
    stub = types.SimpleNamespace(wait_mem=lambda: None, peak=lambda: 1.0, mem_ok=lambda: (True, 2.5, 50), SWAP0=2.5, SWAP_GROW_MAX=0.2, HARNESS=())
    monkeypatch.setitem(sys.modules, "ab_plan2", stub); monkeypatch.setattr(G, "preflight", lambda: []); monkeypatch.setattr(G, "_drop_plant_cache", lambda: None)
    monkeypatch.setattr(G.TW, "run_wide", lambda spec, dt, **k: (seen.append((spec["name"], dt, G.TW.RELAY_CLEAR_MIN)), dict(ok=True, steps=[]))[1])
    monkeypatch.setenv("GUARD_ARMS", "diag"); monkeypatch.setattr(sys, "argv", ["x", str(tmp_path)])
    G.main()
    assert seen == [("wide92_3", 0.001, 0.0)] and not (tmp_path / "guard.jsonl").exists()
    rows = [json.loads(l) for l in open(tmp_path / "diag.jsonl")]
    assert [(r["task"], r["dt"], r["arm"], r["clear_min"]) for r in rows] == [("wide92_3", "0.001", "diag", 0.0)]
    monkeypatch.setenv("GUARD_ARMS", "bogus")
    with pytest.raises(SystemExit) as e: G.main()
    assert e.value.code == 3
