"""precision_pinch SLIM PLANT (one plant per place child): the plant is built from the same q0 and gets the same settle torques as the
full path, S0 and the bare robot are not kept, and the bare robot's torques come from a keyed disk cache. Stubbed throw.setup: no model
is compiled here (the memory and physics equivalence are measured in the sizing pilot, logs/robot_slot_column2.sh)."""
import types
import numpy as np
import pytest
from engine import precision_pinch as PP, wide_iso as WI


@pytest.fixture
def stub(monkeypatch, tmp_path):
    cache, calls = {}, []
    def setup(robot, start=None, mjcf=None, ball=True, tag=None, **kw):
        calls.append(dict(start=None if start is None else np.array(start), mjcf=mjcf, tag=tag, cached=len(cache)))
        S = dict(q0=np.array([0.1, 0.2, 0.3]) if start is None else np.array(start), m=types.SimpleNamespace(opt=types.SimpleNamespace(noslip_iterations=0, enableflags=0)))
        if mjcf is None: S["settle_cert_tau"] = np.array([1.5, -2.25, 1/3])
        cache[(mjcf, None if start is None else np.asarray(start).tobytes(), tag)] = S; return S
    monkeypatch.setattr(PP.T, "setup", setup); monkeypatch.setattr(PP.T, "_CACHE", cache)
    monkeypatch.setattr(PP, "scene", lambda name, pert=None: "scene_x.xml")
    monkeypatch.setattr(PP.BI, "apply_dt", lambda S, dt: None); monkeypatch.setattr(PP.BI, "settle", lambda S: None)
    monkeypatch.setitem(PP.W.SCENE_DIRS, "G1H", str(tmp_path)); monkeypatch.setitem(PP.BI.ROBOTS["G1H"], "settle_feedforward", True)
    monkeypatch.setattr(PP, "SIDE", "right")
    return types.SimpleNamespace(cache=cache, calls=calls, dir=tmp_path)


def test_slim_builds_the_same_plant_and_keeps_only_it(stub, monkeypatch):
    monkeypatch.setattr(PP, "SLIM", False); S_full = PP.plant("cube", 1e-3); full_calls = list(stub.calls); n_full = len(stub.cache)
    stub.cache.clear(); stub.calls.clear()
    monkeypatch.setattr(PP, "SLIM", True); S_slim = PP.plant("cube", 1e-3)
    assert n_full == 3 and list(stub.cache.values()) == [S_slim]                   # full keeps S0, S, Sb; slim keeps S only
    assert np.array_equal(S_slim["q0"], S_full["q0"]) and np.array_equal(S_slim["settle_tau_ff"], S_full["settle_tau_ff"])
    plant_call = [c for c in stub.calls if c["tag"] is not None][0]
    assert plant_call["cached"] == 0 and np.array_equal(plant_call["start"], [c for c in full_calls if c["tag"] is not None][0]["start"])   # S0 gone before S compiles


def test_bare_torques_cached_on_disk(stub, monkeypatch):
    monkeypatch.setattr(PP, "SLIM", True); PP.plant("cube", 1e-3); n1 = sum(c["mjcf"] is None for c in stub.calls)
    stub.cache.clear(); stub.calls.clear(); S = PP.plant("cube", 5e-4)
    assert n1 == 1 and sum(c["mjcf"] is None for c in stub.calls) == 0                # second plant: no bare-robot compile
    assert S["settle_tau_ff"].tolist() == [1.5, -2.25, 1/3]                            # exact float round trip
    assert len(list(stub.dir.glob("settle_tau_*.json"))) == 1


def test_infeasible_certificate_cached_as_none(stub, monkeypatch, tmp_path):
    monkeypatch.setattr(PP, "SLIM", True)
    real = PP.T.setup
    monkeypatch.setattr(PP.T, "setup", lambda *a, **k: {kk: v for kk, v in real(*a, **k).items() if kk != "settle_cert_tau"})
    assert PP.bare_settle_tau({}, "x.xml", str(tmp_path)) is None and PP.bare_settle_tau({}, "x.xml", str(tmp_path)) is None


def test_tau_key(monkeypatch):
    monkeypatch.setattr(PP, "SIDE", "right")
    k = PP._tau_key({}, "a.xml"); assert k == PP._tau_key({}, "b.xml")                 # right hand: the bare robot does not depend on the scene
    assert k != PP._tau_key(dict(site="left_palm"), "a.xml")
    monkeypatch.setattr(PP.mujoco, "__version__", "0.0.0"); assert k != PP._tau_key({}, "a.xml")
    monkeypatch.setattr(PP, "SIDE", "left"); monkeypatch.setattr(PP.mujoco, "__version__", PP.mujoco.__version__)
    assert PP._tau_key({}, "a.xml") != PP._tau_key({}, "b.xml")                         # left: Sb is built on the scene


def test_tau_key_needs_every_source_file(monkeypatch):
    monkeypatch.setattr(PP, "TAU_CACHE_FILES", PP.TAU_CACHE_FILES + ("no_such_file.py",))
    with pytest.raises(FileNotFoundError): PP._tau_key({}, "a.xml")


def test_default_off_and_children_on(monkeypatch):
    assert "\nSLIM = False\n" in open(PP.__file__).read()                              # off by default (in-process benches untouched)
    seen = {}
    for a in ("TABLE_DX", "TABLE_DY", "TABLE_HY", "TABLE_CY", "EXTRA_TABLES"): monkeypatch.setattr(PP, a, getattr(PP, a))     # the child sets them
    monkeypatch.setattr(PP, "SLIM", False); monkeypatch.setattr(PP, "SIDE", "right"); monkeypatch.delenv("PLANT_SLIM", raising=False)
    from engine import object_path as OP
    monkeypatch.setattr(OP, "execute", lambda *a, **k: seen.update(slim=PP.SLIM) or {"ok": True})
    monkeypatch.setenv("PLACE", "0,0")
    WI._place_child(dict(name="cube3", entry=PP.OBJECTS["cube3"], table=(PP.TABLE_DX, PP.TABLE_DY, PP.TABLE_HY, PP.TABLE_CY), place="0,0.16", plan={}, dt=1e-3, seed=0, pert=None, record=None))
    assert seen["slim"] is True
    monkeypatch.setenv("PLANT_SLIM", "0"); monkeypatch.setattr(PP, "SLIM", False)
    WI._place_child(dict(name="cube3", entry=PP.OBJECTS["cube3"], table=(PP.TABLE_DX, PP.TABLE_DY, PP.TABLE_HY, PP.TABLE_CY), place="0,0.16", plan={}, dt=1e-3, seed=0, pert=None, record=None))
    assert seen["slim"] is False


def _pilot():
    import importlib.util, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "v101", "grasp", "slim_pilot.py")
    spec = importlib.util.spec_from_file_location("slim_pilot_t", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_pilot_verdict():
    P = _pilot(); ref = {c: dict(ok=True, res_xy=[0.001, 0.008], child_peak_mib=870.0) for c in P.CASES}
    rec = lambda c, **kw: dict(dict(kind=c[0], yaw_deg=c[1], carry=c[2], dt=c[3], ok=True, res_xy=[0.001, 0.00805], child_peak_mib=600.0), **kw)
    v = P.verdict([rec(c) for c in P.CASES], ref); assert v["equivalent"] and v["sized"] and v["complete"] and v["child_peak_max_mib"] == 600.0
    v = P.verdict([rec(c) for c in P.CASES[:-1]] + [rec(P.CASES[-1], res_xy=[0.001, 0.0083])], ref); assert not v["equivalent"]    # 0.3 mm off
    v = P.verdict([rec(c) for c in P.CASES[:-1]] + [rec(P.CASES[-1], ok=False)], ref); assert not v["equivalent"]
    v = P.verdict([rec(c) for c in P.CASES[:-1]] + [rec(P.CASES[-1], child_peak_mib=760.0)], ref); assert v["equivalent"] and not v["sized"]
    v = P.verdict([rec(c) for c in P.CASES[:3]], ref); assert not v["complete"]


def test_pilot_cases_are_the_heaviest_recorded():
    import os
    P = _pilot(); p = os.path.join(os.path.dirname(P.__file__), "yaw_place_probe.jsonl")
    if not os.path.exists(p): pytest.skip("probe records not in this tree")
    ref = P.reference(p); assert all(c in ref for c in P.CASES)
    for dt in (1e-3, 5e-4):
        top = sorted([k for k in ref if k[3] == dt], key=lambda k: -ref[k]["child_peak_mib"])[:3]
        assert set(top) == {c for c in P.CASES if c[3] == dt}
