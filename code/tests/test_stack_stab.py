"""engine.stack_stab on synthetic towers (analytic margins), and its wiring into task_wide.run_wide (WIDE_STACK_CHECK): re-aim, refusal,
square-up re-plan, relay spots, loose acceptance, and the flag-off path untouched. No plant (plan-only runs and engine.wide_kin)."""
import numpy as np
import pytest
from engine import stack_stab as S, task_wide as TW, wide_plan as WP, wide_kin as K

TOP = 0.64


def box(i, xy, h, z_bottom, m, yaw=0.0, hy=None):
    return dict(id=i, xy=np.array(xy, float), zc=z_bottom + h, hz=h, shape="box", size=(h, h if hy is None else hy, h), yaw_deg=yaw, mass=m)


def tower(dx1=0.005, dx2=0.02):
    """base (cube4, 120 g) on the table, c1 and c2 (cube, 60 g) stacked, offset along x."""
    base = box("base", [0, 0], 0.02, TOP, 0.12); c1 = box("c1", [dx1, 0], 0.015, TOP + 0.04, 0.06); c2 = box("c2", [dx2, 0], 0.015, TOP + 0.07, 0.06)
    return [base, c1, c2]


# ---------------------------------------------------------------- geometry
def test_polygons():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert np.allclose(S.convex_hull(np.vstack([sq, [[0.5, 0.5]]])), sq) and S.area(sq) == pytest.approx(1.0)
    ov = S.clip(sq, sq + [0.5, 0.25]); assert S.area(ov) == pytest.approx(0.5*0.75)
    assert len(S.clip(sq, sq + [2.0, 0.0])) == 0
    assert S.signed_inside([0.5, 0.2], sq) == pytest.approx(0.2) and S.signed_inside([1.3, 0.5], sq) == pytest.approx(-0.3) and S.signed_inside([2, 2], sq) == pytest.approx(-np.sqrt(2))
    assert S.poly_dist(sq, sq + [1.5, 0]) == pytest.approx(0.5) and S.poly_dist(sq, sq + [0.8, 0]) == pytest.approx(-0.2) and S.poly_dist(sq, sq + [2, 2]) == pytest.approx(np.sqrt(2))
    cyl = dict(shape="cylinder", size=(0.0125, 0.015), xy=[0, 0])
    ri, ro = np.linalg.norm(S.footprint(cyl, inner=True)[0]), np.linalg.norm(S.footprint(cyl)[0])
    assert ri == pytest.approx(0.0125) and ro == pytest.approx(0.0125/np.cos(np.pi/S.CYL_N))
    rot = S.footprint(box("r", [0, 0], 0.01, TOP, 0.02, yaw=45.0)); assert np.max(np.abs(rot[:, 0])) == pytest.approx(0.01*np.sqrt(2))


def test_supports_and_columns():
    t = tower(); sup = S.supports(t, TOP)
    assert sup == {"base": [], "c1": ["base"], "c2": ["c1"]} and S.column_members(t, TOP) == {"base", "c1", "c2"}
    assert S.supports([box("f", [0, 0], 0.01, TOP + 0.05, 0.02)], TOP) == {"f": None}            # in the air
    bridge = [box("l", [-0.02, 0], 0.01, TOP, 0.02), box("r", [0.02, 0], 0.01, TOP, 0.02), box("top", [0, 0], 0.01, TOP + 0.02, 0.02, hy=0.01)]
    bridge[2]["size"] = (0.03, 0.01, 0.01); assert sorted(S.supports(bridge, TOP)["top"]) == ["l", "r"]
    assert S.column_members([box("lone", [0, 0], 0.01, TOP, 0.02)], TOP) == set()


# ---------------------------------------------------------------- stability (analytic)
def test_tower_margins_analytic():
    st = {x["id"]: x["margin"] for x in S.stability(tower(), TOP)}
    # c2 on c1: contact x in [0.005, 0.02], COM 0.02 -> 0; c1 on base: contact [-0.01, 0.02], COM(c1, c2) 0.0125 -> 7.5 mm;
    # base on the table: COM of all (0.12*0 + 0.06*0.005 + 0.06*0.02)/0.24 = 6.25 mm -> 13.75 mm
    assert st == pytest.approx({"base": 0.01375, "c1": 0.0075, "c2": 0.0})
    st = {x["id"]: x["margin"] for x in S.stability(tower(dx2=0.03), TOP)}
    assert st["c2"] == pytest.approx(-0.01) and st["c1"] == pytest.approx(0.02 - 0.0175)       # c2 past c1's edge falls
    assert {x["id"] for x in S.stability([box("lone", [0, 0], 0.01, TOP, 0.02)], TOP)} == set()  # a lone object on the table: nothing to topple


def test_bridge_is_stable_between_its_supports():
    l, r = box("l", [-0.02, 0], 0.01, TOP, 0.02), box("r", [0.02, 0], 0.01, TOP, 0.02)
    top = box("top", [0, 0], 0.01, TOP + 0.02, 0.02); top["size"] = (0.03, 0.01, 0.01)
    m = {x["id"]: x["margin"] for x in S.stability([l, r, top], TOP)}["top"]
    assert m == pytest.approx(0.01)        # the contact hull spans x -0.03..0.03, y -0.01..0.01: the COM at the centre is 1 cm from the y edges


def test_place_margin_over_the_landing_ring():
    base, c1, _ = tower(); a = box("a", [0.1, 0], 0.015, TOP, 0.06)
    m, worst_p, worst = S.place_margin([base, a], "a", [0, 0], "base", TOP, r=0.006)
    assert m == pytest.approx(0.014, abs=1e-4) and worst["id"] == "a"        # a 6 mm off on a 4 cm base: 20 - 6 mm
    assert S.place_margin([base, a], "a", [0, 0], "base", TOP, r=0.0)[0] == pytest.approx(0.015)      # centred: a's own half width


def test_best_aim_re_aims_and_refuses():
    base, c1, _ = tower(dx1=0.012); a = box("c2", [0.15, 0], 0.015, TOP, 0.06); bs = [base, c1, a]
    ok0 = S.best_aim(bs, "c2", "c1", [0.012, 0], [0.0, 0.0], TOP); assert ok0["ok"] and ok0["d"] == [0.0, 0.0]          # centred: no change
    r = S.best_aim(bs, "c2", "c1", [0.0, 0.0], [0.02, 0.0], TOP)          # commanded at the base axis, landing +20 mm (a rotated pick)
    assert r["nominal"] < S.STAB_MIN and r["ok"] and r["d"][0] < 0 and r["margin"] >= S.STAB_MIN
    land = np.array([0.02 + r["d"][0], r["d"][1]]); assert np.linalg.norm(land - [0.012, 0]) <= S.GOAL_TOL - S.LAND_R + 1e-9
    m_chk = S.place_margin(bs, "c2", land, "c1", TOP)[0]; assert m_chk == pytest.approx(r["margin"])
    bad = S.best_aim(bs, "c2", "c1", [0.0, 0.0], [0.02, 0.0], TOP, aim_max=0.002); assert not bad["ok"] and bad["margin"] < S.STAB_MIN


# ---------------------------------------------------------------- disturbance
def test_path_margin_columns_and_lone_objects():
    t = tower(dx1=0.0, dx2=0.0) + [box("c3", [0, 0], 0.015, TOP + 0.10, 0.06)]
    t = [dict(b, xy=b["xy"] + [0.0, 0.10]) for b in t]           # a 4-high column at y = +10 cm, top at TOP + 0.13
    a = box("a", [0.0, -0.10], 0.0125, TOP, 0.04)
    # carry along y from -10 cm to +20 cm at the pick + 10 cm lift: it passes through the column's upper levels
    pm = S.path_margin(t + [a], "a", [0.0, -0.10], [0.0, 0.20], TOP, TOP, top=TOP)
    assert pm["margin"] < 0 and pm["id"] in ("c2", "c3") and pm["phase"] == "carry"
    # the same carry beside a 3-high column (top TOP + 0.10, level with the carried object's bottom) passes over it
    t3 = [b for b in t if b["id"] != "c3"]; assert S.path_margin(t3 + [a], "a", [0.0, -0.10], [0.0, 0.20], TOP, TOP, top=TOP, phases=("carry",))["margin"] > 0
    # far enough: landing 12 cm short of the column's centre, carried along x
    pm = S.path_margin(t + [a], "a", [-0.1, -0.02], [0.0, -0.02], TOP, TOP, top=TOP); assert pm["margin"] > 0
    lone = box("n", [0.0, 0.05], 0.0125, TOP, 0.04)
    # a lone neighbour 5 cm from the landing: only the closed fingers count, need 0 -> clear; a column member there is not
    assert S.spot_margin([lone, a], "a", [0.0, 0.0], TOP) > 0
    col = [box("nb", [0.0, 0.055], 0.02, TOP, 0.12), box("nt", [0.0, 0.055], 0.0125, TOP + 0.04, 0.04)]
    assert S.spot_margin(col + [a], "a", [0.0, 0.0], TOP) < 0 and S.spot_margin(col + [a], "a", [0.0, -0.03], TOP) > 0


def test_swept_hull():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert S.area(S.swept(sq, [2, 0])) == pytest.approx(3.0) and S.area(S.swept(sq, [1, 1])) == pytest.approx(3.0)


# ---------------------------------------------------------------- run_wide wiring
TOWER3 = {"name": "t_tower3", "shape": "tower3", "world": "wide", "scene": {"objects": [
    {"id": "p0", "kind": "cube", "xy": [0.0, -0.10]}, {"id": "p1", "kind": "cube", "xy": [0.0, -0.20]},
    {"id": "base", "kind": "cube4", "xy": [0.0, 0.07]}]}, "goal": [["on", "p1", "p0"], ["on", "p0", "base"]]}


def _plan(spec, monkeypatch, on=True, loose=False):
    monkeypatch.setattr(TW, "STACK_CHECK", on); monkeypatch.setattr(TW, "RELAY_LOOSE", loose); monkeypatch.setattr(TW, "SQUARE_UP", False)
    monkeypatch.delenv("WIDE_YAW_ALIGN", raising=False); monkeypatch.delenv("PLACE_AIM", raising=False)
    return TW.run_wide(spec, plan_only=True, verbose=False)


def test_flag_off_never_calls_the_check(monkeypatch):
    def boom(*a, **k): raise AssertionError("stack_stab called with WIDE_STACK_CHECK off")
    for f in ("best_aim", "path_margin", "spot_margin", "place_margin"): monkeypatch.setattr(TW.SS, f, boom)
    for spec in [TOWER3] + [TW.GENERATORS["wide"](k, s) for s, k in ((92, 3), (92, 9), (99, 3))]:
        r = _plan(spec, monkeypatch, on=False); assert not any("stack" in p for p in r["plan"])


def test_plan_records_stack_margins(monkeypatch):
    r = _plan(TOWER3, monkeypatch)
    onto = [p for p in r["plan"] if "station" in p and p["onto"] in ("base", "p0")]
    assert [p["onto"] for p in onto] == ["base", "p0"] and all(p["stack"]["margin"] >= S.STAB_MIN and p["stack"]["path"] >= 0 for p in onto)
    assert all("stack" in p for p in r["plan"] if "station" in p)


def test_large_offset_is_re_aimed_or_refused(monkeypatch):
    # 18 mm along the carry: p0 would stand 18 +- 6 mm off a 4 cm base (margin -4 mm); column aim keeps the next level from adding to it
    monkeypatch.setattr(WP, "landing_offset", lambda side="right": np.array([0.0, 0.018]))
    r = _plan(TOWER3, monkeypatch)
    first = [p for p in r["plan"] if "station" in p and p["onto"] == "base"][0]
    assert first["stack"]["nominal"] < S.STAB_MIN <= first["stack"]["margin"] and first["stack"]["aim"][1] <= -0.007
    assert np.allclose(first["setdown"], TW.nominal("right") + np.array([0.0, 0.07]) + first["stack"]["aim"], atol=1e-3)     # the base + the correction
    assert all(s.get("ok", True) for s in r["steps"])
    orig = S.best_aim; monkeypatch.setattr(S, "best_aim", lambda *a, **k: orig(*a, **dict(k, aim_max=0.0)))      # TW.SS is this module
    monkeypatch.setattr(WP, "landing_offset", lambda side="right": np.array([0.0, 0.03]))
    r = _plan(TOWER3, monkeypatch); f = next(s for s in r["steps"] if not s.get("ok", True))
    assert "unstable stack" in f["reasons"][0] and f["stack"]["margin"] < S.STAB_MIN


def test_neighbour_column_refuses_the_approach(monkeypatch):
    """Two bases 5.5 cm apart: after p0 stands on b1, p1's set-down onto b2 passes the (b1, p0) column inside DISTURB_MIN."""
    spec = {"name": "t_two", "shape": "two", "world": "wide", "scene": {"objects": [
        {"id": "p0", "kind": "cube", "xy": [0.0, -0.12]}, {"id": "p1", "kind": "cube", "xy": [0.0, -0.22]},
        {"id": "b1", "kind": "cube4", "xy": [0.0, 0.02]}, {"id": "b2", "kind": "cube4", "xy": [0.0, 0.075]}]}, "goal": [["on", "p0", "b1"], ["on", "p1", "b2"]]}
    off = _plan(spec, monkeypatch, on=False)
    r = _plan(spec, monkeypatch); f = next((s for s in r["steps"] if not s.get("ok", True)), None)
    assert f is not None and "approach disturbs" in f["reasons"][0] and f["stack"]["path_id"] in ("b1", "p0")
    assert all(s.get("ok", True) for s in off["steps"])          # the plain planner does not see it


def test_relay_spots_keep_off_columns(monkeypatch):
    """Every relay spot of a stack-check plan keeps the column margin at its descent (or the chain is flagged as a fallback)."""
    for s, k in ((92, 3), (92, 9), (99, 3)):
        spec = TW.GENERATORS["wide"](k, s); r = _plan(spec, monkeypatch)
        rel = [p for p in r["plan"] if "station" in p and p["onto"] == "@relay"]
        assert rel and all("spot" in p["stack"] for p in rel)
        assert all(p["stack"]["spot"] >= 0 for p in rel) or any(p.get("stack_fallback") for p in r["plan"])


def test_square_up_re_plan_for_a_toppling_rotated_pick(monkeypatch):
    """loose relays on: a rotated pick whose extra offset would topple the column gets a square-up relay instead of a refusal."""
    spec = {"name": "t_rot", "shape": "rot", "world": "wide", "scene": {"objects": [
        {"id": "p0", "kind": "cube", "xy": [0.0, -0.07], "yaw": 40.0}, {"id": "base", "kind": "cube4", "xy": [0.0, 0.09]}]}, "goal": [["on", "p0", "base"]]}
    monkeypatch.setattr(TW, "yaw_align_for", lambda *a, **k: False)
    monkeypatch.setattr(WP, "expected_offset", lambda fold: 0.040 if abs(fold) > 20 else 0.008)     # rotated: 32 mm extra, off the base however aimed
    r = _plan(spec, monkeypatch, loose=True)
    assert any(p.get("square_up") and "stack" in p for p in r["plan"]) and all(s.get("ok", True) for s in r["steps"])
    r = _plan(spec, monkeypatch, loose=False); f = next(s for s in r["steps"] if not s.get("ok", True))
    assert "unstable stack" in f["reasons"][0]


def test_executed_path_with_the_check(monkeypatch):
    """wide_kin execution with the check on: every set-down onto an object carries its stack record and keeps the margin."""
    monkeypatch.setattr(TW, "STACK_CHECK", True); monkeypatch.setattr(TW, "RELAY_LOOSE", False); monkeypatch.delenv("WIDE_YAW_ALIGN", raising=False)
    class Kin(K.Kin):
        def __init__(self): super().__init__(model=dict(landing={}, setdown=dict(mu=[0.0, 0.008], sd=[0.0, 0.0], delta=0.0011, eps=0.0)), seed=0, eps=0.0, walk_sd=0.0)
        def landing(self, cls, yaw_deg, dt, side="right"): return np.array([0.0, 0.008]), 0.0
    with K.patched(Kin()): r = TW.run_wide(TOWER3, 1e-3, seed=0, verbose=False)
    onto = [p for p in r["plan"] if "station" in p and p["onto"] in ("base", "p0")]
    assert r["ok"], K.first_fail(r)
    assert len(onto) == 2 and all(p["stack"]["margin"] >= S.STAB_MIN for p in onto)
