"""engine.drop_check (dynamic set-down check: a MuJoCo drop test of the column, no robot) and its WIDE_DROP_CHECK wiring in run_wide:
scene selection, physical sanity on synthetic towers, the recorded set-downs (the wide92_3 fall and the 9 that stood), re-aim and
refusal, flag off untouched. Tiny models only (a few free boxes on a table top; no plant)."""
import json, os
import numpy as np
import pytest
from engine import drop_check as DC, stack_stab as SS, task_wide as TW, wide_plan as WP, task_rearrange  # noqa: F401

TOP = 0.64
HERE = os.path.dirname(os.path.abspath(__file__)); WIDE = os.path.join(HERE, "..", "results", "v101", "wide")


def B(i, xy, half, z_bottom, m=0.06, yaw=0.0):
    return dict(id=i, xy=np.array(xy, float), zc=z_bottom + half[2], hz=half[2], shape="box", size=tuple(half), yaw_deg=yaw, mass=m)


def tower(off0=0.002, off1=0.001):
    """A 4 cm base, two 3 cm cubes on it (offset along y, a few degrees of yaw as measured stacks have), and the arriving 3 cm cube 'a'
    elsewhere. (Exactly coincident boxes are degenerate for MuJoCo's box-box collider: test_degenerate_alignment_is_nudged.)"""
    base = B("base", [0.30, 0.0], (0.02, 0.02, 0.02), TOP, m=0.12); p0 = B("p0", [0.30, off0], (0.015,)*3, TOP + 0.04, yaw=2.0)
    p1 = B("p1", [0.30, off0 + off1], (0.015,)*3, TOP + 0.07, yaw=-3.0); a = B("a", [0.30, -0.3], (0.015,)*3, TOP)
    return [base, p0, p1, a]


def test_scene_for_keeps_the_column_and_near_objects():
    bs = tower() + [B("far", [0.30, 0.4], (0.015,)*3, TOP), B("near", [0.30, 0.08], (0.015,)*3, TOP)]
    ids = {b["id"] for b in DC.scene_for(bs, "a", [0.30, 0.0], "p1")}
    assert ids == {"a", "base", "p0", "p1", "near"}


def test_a_gentle_drop_on_a_centred_tower_holds():
    r = DC.drop(DC.scene_for(tower(), "a", [0.30, 0.0], "p1"), "a", [0.30, 0.0], "p1", TOP, (0.0, 0.0))
    assert r["ok"] and r["moved"] == {} and r["tipped"] == []


def test_degenerate_alignment_is_nudged():
    """A column of exactly coincident boxes (plan-only worlds can be) blows up in MuJoCo's box-box collider even on a vertical drop;
    drop() nudges the release by NUDGE along the carry when the landing coincides with its support."""
    base = B("base", [0.30, 0.0], (0.02, 0.02, 0.02), TOP, m=0.12); p0 = B("p0", [0.30, 0.0], (0.015,)*3, TOP + 0.04)
    p1 = B("p1", [0.30, 0.0], (0.015,)*3, TOP + 0.07); a = B("a", [0.30, -0.3], (0.015,)*3, TOP)
    assert DC.drop([base, p0, p1, a], "a", [0.30, 0.0], "p1", TOP, (0.0, 0.0))["ok"]


def test_fast_lateral_release_knocks_the_tower():
    assert not DC.check(tower(), "a", [0.30, 0.0], "p1", TOP, carry=(0, 1), v_ref=DC.V_MAX)["ok"]
    assert DC.check(tower(), "a", [0.30, 0.0], "p1", TOP, carry=(0, 1), v_ref=0.02)["ok"]


def test_overhang_lowers_the_margin():
    m_c = DC.margin(tower(), "a", [0.30, 0.0], "p1", TOP, carry=(0, 1))
    m_o = DC.margin(tower(0.010, 0.004), "a", [0.30, 0.016], "p1", TOP, carry=(0, 1))
    assert m_o < m_c


def recorded():
    """The 10 recorded onto-object set-downs with a scene before them (guard runs at both dt and the diagnostic, wide92_3 guard runs
    excluded as duplicates of the diagnostic's first steps): (name, bodies, a, onto, tgt, off, carry, fell)."""
    out = []
    for f in ("ab_guard/wide92_1_guard_0.0005.json", "ab_guard/wide92_9_guard_0.001.json", "ab_guard/wide99_3_guard_0.0005.json", "ab_guard_diag/wide92_3_diag_0.001.json"):
        d = json.load(open(os.path.join(WIDE, f))); r = d["run"]; objs = {o["id"]: o for o in d["spec"]["scene"]["objects"]}; prev = None
        for s in r["steps"]:
            if s["pred"][0] == "on" and s.get("scene") and prev is not None:
                q = next(x for x in r["plan"] if x.get("step") == s["step"])
                bs = [dict(id=k, xy=np.array(v[:2]), zc=v[2], hz=TW.half_z(objs[k]["kind"]), shape=TW.geom(objs[k]["kind"])[0], size=TW.geom(objs[k]["kind"])[1],
                           yaw_deg=v[3], mass=float(TW.CATALOG[objs[k]["kind"]]["mass"])) for k, v in prev.items()]
                out.append((f"{f}:{s['step']}", bs, s["pred"][1], s["pred"][2], np.array(q["setdown"]), np.asarray(WP.landing_offset(q["hand"]), float),
                            (0.0, 1.0 if q["setdown"][1] >= q["pick"][1] else -1.0), bool(s.get("disturbed"))))
            if s.get("scene"): prev = s["scene"]
    return out


def test_recorded_fall_has_the_lowest_margin_and_nothing_recorded_is_refused():
    """Record: the fall has the lowest drop margin but 9 successes sit within 0.01-0.34 m/s of it, so V_REF stays below all of them:
    the check refuses no recorded set-down (and so does not catch wide92_3)."""
    rows = recorded(); assert len(rows) == 10 and sum(r[-1] for r in rows) == 1
    m = {r[0]: DC.margin(r[1], r[2], r[4] + r[5], r[3], TOP, carry=r[6]) for r in rows}
    fall = next(r[0] for r in rows if r[-1])
    assert m[fall] == min(m.values()) and min(v for k, v in m.items() if k != fall) - m[fall] < 0.02 and min(m.values()) >= DC.V_REF
    assert all(DC.aim(r[1], r[2], r[4], r[5], r[3], TOP, carry=r[6])["nominal_ok"] for r in rows)


def cyl(i, xy, r, hz, zb, m=0.03): return dict(id=i, xy=np.array(xy, float), zc=zb + hz, hz=hz, shape="cylinder", size=(r, hz, 0.0), yaw_deg=0.0, mass=m)


def narrow():
    """Two 2.5 cm cylinders on a 3 cm cube, and a heavy 4 cm block arriving: a column that does not survive V_REF off-centre."""
    return [B("base", [0.30, 0.0], (0.015, 0.015, 0.015), TOP), cyl("c0", [0.30, 0.002], 0.0125, 0.015, TOP + 0.03), cyl("c1", [0.30, 0.003], 0.0125, 0.015, TOP + 0.06),
            B("a", [0.3, -0.3], (0.02, 0.02, 0.02), TOP, m=0.12)]


def test_reaim_restores_the_margin_inside_the_static_margin():
    bs = narrow(); c = np.array([0.30, 0.003]); off = np.array([0.0, 0.004])
    assert not DC.check(bs, "a", c + off, "c1", TOP, carry=(0, 1))["ok"]
    res = DC.aim(bs, "a", c, off, "c1", TOP, carry=(0, 1))
    assert res["ok"] and not res["nominal_ok"] and 0 < np.linalg.norm(res["d"]) <= SS.AIM_MAX + 1e-9
    land = c + np.asarray(res["d"]) + off
    assert SS.place_margin(bs, "a", land, "c1", TOP)[0] >= SS.STAB_MIN and DC.check(bs, "a", land, "c1", TOP, carry=(0, 1))["ok"]


def test_aim_keeps_nominal_when_it_passes():
    bs = tower(); assert DC.aim(bs, "a", np.array([0.30, 0.003]), np.array([0.0, 0.0]), "p1", TOP, carry=(0, 1))["d"] == [0.0, 0.0]


def test_aim_refuses_when_nothing_passes():
    res = DC.aim(tower(), "a", np.array([0.30, 0.0]), np.zeros(2), "p1", TOP, carry=(0, 1), v_ref=DC.V_MAX)
    assert not res["ok"] and res["d"] is None and res["fails"]


# ---------------------------------------------------------------- run_wide wiring
@pytest.fixture
def v1(monkeypatch):
    monkeypatch.delenv("WIDE_PLAN", raising=False)
    for k in ("STACK_CHECK", "RELAY_LOOSE", "RECOVER", "CHAIN_SEARCH", "LANDING_CLEAR"): monkeypatch.setattr(TW, k, False)


TOWER4 = ("wide", 92, 9)          # tower4: three set-downs onto objects


def test_flag_off_never_calls_the_drop_test(v1, monkeypatch):
    monkeypatch.setattr(TW, "DROP_CHECK", False); monkeypatch.setattr(DC, "drop", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    g, s, k = TOWER4; TW.run_wide(TW.GENERATORS[g](k, s), plan_only=True, verbose=False)


def test_flag_on_records_every_onto_object_set_down(v1, monkeypatch):
    monkeypatch.setattr(TW, "DROP_CHECK", True)
    g, s, k = TOWER4; r = TW.run_wide(TW.GENERATORS[g](k, s), plan_only=True, verbose=False)
    onto = [p for p in r["plan"] if "station" in p and p["onto"] not in ("@relay", "@park")]
    assert onto and all("drop" in p and p["drop"]["ok"] and p["drop"]["margin"] >= DC.V_REF for p in onto) and all(x["ok"] for x in r["steps"])


def test_flag_on_refuses_when_no_aim_passes(v1, monkeypatch):
    monkeypatch.setattr(TW, "DROP_CHECK", True); monkeypatch.setattr(DC, "aim", lambda *a, **k: dict(ok=False, d=None, nominal_ok=False, fails=[{"dir": [0, 1]}], v_ref=DC.V_REF))
    g, s, k = TOWER4; r = TW.run_wide(TW.GENERATORS[g](k, s), plan_only=True, verbose=False)
    f = next(x for x in r["steps"] if not x["ok"]); assert f["reasons"][0].startswith("dynamic:")


def test_flag_on_applies_the_aim(v1, monkeypatch):
    monkeypatch.setattr(TW, "DROP_CHECK", True); calls = []
    def fake(bs, a, tgt, off, onto, top, **k):
        calls.append(np.array(tgt)); return dict(ok=True, d=[0.0, 0.004], nominal_ok=False, fails=[], v_ref=DC.V_REF)
    monkeypatch.setattr(DC, "aim", fake)
    g, s, k = TOWER4; r = TW.run_wide(TW.GENERATORS[g](k, s), plan_only=True, verbose=False)
    onto = [p for p in r["plan"] if "station" in p and p["onto"] not in ("@relay", "@park")]
    assert len(calls) == len(onto) and all(abs(p["setdown"][1] - (c[1] + 0.004)) < 1e-4 for p, c in zip(onto, calls))


def test_env_key_recorded():
    from engine import v1
    assert "WIDE_DROP_CHECK" in open(v1.__file__).read()
