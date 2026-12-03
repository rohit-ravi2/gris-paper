"""Tests for engine/cloth_attach.py (declared cloth grasp attachment).
Run: PYTHONPATH=src .venv/bin/python tests/test_cloth_attach.py      (about 3-4 min; the probe tests simulate a few seconds)"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, mujoco
from engine import cloth_attach as A

_CACHE = {}


def _probe(grasp, T_end, attach=True, seed=0, dt=0.001):
    key = (grasp, T_end, attach, seed, dt)
    if key not in _CACHE: _CACHE[key] = A.probe2(grasp, seed, 0.20, dt, attach=attach, T_end=T_end)
    return _CACHE[key]


# ------------------------------------------------------------------ pure parts
def test_hull_sdist_box():
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom name="b" type="box" size="0.01 0.02 0.03"/></worldbody></mujoco>')
    P = A.hull_planes(m, 0); X = np.array([[0, 0, 0], [0.015, 0, 0], [0, 0, 0.04], [0.009, 0, 0]])
    s = A.hull_sdist(P, np.zeros(3), np.eye(3).ravel(), X)
    assert np.allclose(s, [-0.01, 0.005, 0.01, -0.001]), s


def test_layers_and_sustained():
    assert A.layers_of(np.array([]), 0.003, 4) == 0
    assert A.layers_of(np.array([0.0, 0.001, 0.002]), 0.003, 4) == 1
    assert A.layers_of(np.array([0.0, 0.006, 0.012]), 0.003, 4) == 3
    assert A.layers_of(np.arange(10)*0.01, 0.003, 4) == 4
    assert abs(A.sustained([0.2]*10 + [0.0] + [0.2]*3) - 0.1) < 1e-9
    assert A.sustained([0.2]*9) < 0.1 - 1e-9 and A.sustained([0.05]*50) == 0


def _fake(att, **kw):
    me = dict(g=0.002, N=[2.0, 2.0], mu=0.8, N_req=0.3, enc=np.array([1, 2, 3]), layers=1)
    me.update(kw); return att.condition(me)


def test_condition_logic():
    class Dummy: pass
    att = Dummy(); att.P = dict(A.ATT); att.r = 0.003; att.condition = A.Attachment.condition.__get__(att)
    assert _fake(att) == (True, [])
    assert "no_cloth_between" in _fake(att, enc=np.array([], int))[1]
    assert "no_pad_contact" in _fake(att, mu=None, N_req=None, N=[0.0, 0.0])[1]
    assert "squeeze_thumb" in _fake(att, N=[0.0, 2.0])[1]                    # one pad only
    assert "squeeze_index" in _fake(att, N=[2.0, 0.1])[1]
    assert "gap" in _fake(att, g=0.0095)[1] and _fake(att, g=0.0095, layers=2)[0]   # 1 layer: <= 6 + 3 mm; 2 layers: <= 15 mm
    assert "beyond_rating" in _fake(att, N_req=19.0, N=[20.0, 20.0])[1]


def test_slot_pool_and_transplant_patch():
    xml = A.slot_xml(3, "a", "b")
    m = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><body name="a"><freejoint/><geom size="0.01"/></body>'
                                       f'<body name="b" pos="0 0 1"><freejoint/><geom size="0.01"/></body></worldbody>{xml}</mujoco>')
    d = mujoco.MjData(m)
    assert m.neq == 3 and all(m.eq_type[i] == A.EQ_CONNECT for i in range(3)) and not d.eq_active.any()
    from engine import laundry_world as L
    A.install(fix=False)
    assert L.transplant is not A._PATCHED["transplant"]


def test_sealed_draws():
    a, b = A.sealed_draws(), A.sealed_draws()
    assert a == b and [x["seed"] for x in a] == list(range(300, 320))
    for x in a:
        v = x["variant"]
        assert 0.7 <= v["size"] <= 1.3 and 0.15 <= v["areal_density"] <= 0.40 and 0.5 <= v["bend"] <= 2.0
        assert 0.6 <= v["friction"] <= 1.0 and 0.8 <= v["solref"] <= 1.25 and 0.75 <= v["radius"] <= 1.25


def test_hook_verdict():
    good = dict(blowup_t=None, dropped=False, strain_sustained_s=0.05, pen_p95_mm=1.0, pen_max_mm=2.0)
    assert A.hook_verdict(good) == (True, [])
    assert A.hook_verdict(dict(good, dropped=True))[1] == ["dropped"]
    assert A.hook_verdict(dict(good, strain_sustained_s=0.1))[1] == ["strain_sustained"]
    assert A.hook_verdict(dict(good, slip_hold_mm=40.0, extrusion_mm=80.0))[0]        # hook rule: slip and settling never fail


# ------------------------------------------------------------------ simulated (cloth-only probe, Dex3 distal meshes)
def test_engages_only_with_cloth_between_under_squeeze():
    r = _probe("pinch", 1.2); s = r["attach_summary"]
    assert s["n_engage"] >= 1, s
    e = s["events"][0]
    assert e["ev"] == "engage" and e["n_enc"] >= 1 and e["N_T"] >= e["N_req"] and e["N_I"] >= e["N_req"]
    assert e["N_req"] < A.ATT["F_rated"]
    # before the fingers reach the cloth nothing is met
    assert s["t_first_met"] > 0.1 + 0.05


def test_never_engages_through_air():
    s = _probe("air", 1.2)["attach_summary"]
    assert s["n_cond_met"] == 0 and s["n_engage"] == 0, s


def test_never_engages_with_one_pad():
    r = _probe("one_pad", 1.2); s = r["attach_summary"]
    assert s["n_engage"] == 0 and s["n_cond_met"] == 0, s
    assert r["fn_squeeze"] > 0.1, "the index does press the cloth"


def test_disabled_attachment_never_welds():
    s = _probe("pinch", 1.2, attach=False)["attach_summary"]
    assert s["n_cond_met"] > 0 and s["n_engage"] == 0


def test_releases_when_hand_opens_and_reports_forces():
    r = _probe("open", 4.6); s = r["attach_summary"]
    eng = [e for e in s["events"] if e["ev"] == "engage"]; rel = [e for e in s["events"] if e["ev"] == "release"]
    assert eng and rel, s["events"]
    T_open = 0.1 + 0.7 + 0.3 + 2.0 + 1.0
    assert any(e["t"] >= T_open for e in rel) and not s["engaged_at_end"]
    assert any(w in ("gap", "squeeze_thumb", "squeeze_index", "welded_not_between", "no_pad_contact") for w in s["release_reasons"])
    assert r["dropped"], "after the release the towel falls back to the table"
    assert s["weld_F_max_N"] > 0 and 0 < s["weld_load_over_rated_cap_max"] <= 1.0 and s["rated_cap_N"] > 20


def test_deterministic():
    a = A.probe2("pinch", 1, 0.20, 0.001, attach=True, T_end=1.0); b = A.probe2("pinch", 1, 0.20, 0.001, attach=True, T_end=1.0)
    assert a["state_hash"] == b["state_hash"] and a["attach_summary"]["events"] == b["attach_summary"]["events"]


if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            t0 = time.time()
            try: f(); print("ok  ", k, f"{time.time() - t0:.1f}s", flush=True)
            except Exception as e:
                import traceback; fails += 1; print("FAIL", k, repr(e)); traceback.print_exc()
    print("FAILED" if fails else "ALL OK", fails); sys.exit(1 if fails else 0)
