"""engine.release_check (the fingers at release: their low points hang ~1.5 mm above the carried object's bottom, out to ~3 cm along
the pinch axis, so on a set-down onto a column they sit just above any top that reaches past the object's faces) and its
WIDE_RELEASE_CHECK wiring: footprints from results/v101/grasp/fingertips.json, depth over tops near the landing height, a re-aim that
reduces it on fragile columns (never a refusal), records, flag off untouched. Written before the module (2026-11-22). No plant."""
import json, os
import numpy as np
import pytest
from engine import release_check as RC, stack_stab as SS, task_wide as TW, task_rearrange  # noqa: F401

TOP = 0.64


def B(i, xy, half, z_bottom, yaw=0.0, m=0.06):
    return dict(id=i, xy=np.array(xy, float), zc=z_bottom + half[2], hz=half[2], shape="box", size=tuple(half), yaw_deg=yaw, mass=m)


def column(yaw_top=0.0, off=(0.0, 0.0)):
    base = B("base", [0.30, 0.0], (0.02, 0.02, 0.02), TOP, m=0.12); p0 = B("p0", [0.30, 0.0], (0.015,)*3, TOP + 0.04, yaw=yaw_top)
    a = B("a", [0.30 + off[0], -0.3 + off[1]], (0.015,)*3, TOP)
    return [base, p0, a]


def test_footprints_load_and_are_symmetric_enough():
    F = RC.footprints()
    assert {"cube2", "cube25", "cube3"} <= set(F) and all(0.0 < f["lowest_mm"] < 3.0 for f in F.values())
    P = np.array(F["cube3"]["points"]); assert P[:, 0].min() < -0.015 and P[:, 0].max() > 0.015          # both fingers beside the faces


def test_tips_mirror_for_the_left_hand_and_rotate_with_yaw():
    r = RC.tips("cube3", "right", [0.0, 0.0], 0.0); l = RC.tips("cube3", "left", [0.0, 0.0], 0.0)
    assert np.allclose(np.sort(r[:, 1]), np.sort(-l[:, 1]))
    q = RC.tips("cube3", "right", [0.0, 0.0], 90.0); assert np.allclose(np.sort(q[:, 1]), np.sort(r[:, 0]), atol=1e-9)


def test_depth_over_a_wide_base_and_none_over_a_small_top():
    bs = column(); d = RC.depth(bs, "a", "cube3", "right", [0.30, 0.0], 0.0, "base")
    assert d["depth"] > 0.003 and d["id"] == "base"           # a 4 cm base reaches 5 mm past a 3 cm cube's faces: the fingers sit over it
    small = [B("s", [0.30, 0.0], (0.0125,)*3, TOP), B("a", [0.30, -0.3], (0.015,)*3, TOP)]
    assert RC.depth(small, "a", "cube3", "right", [0.30, 0.0], 0.0, "s")["depth"] < 0


def test_yaw_mismatch_puts_fingers_over_an_equal_top():
    d0 = RC.depth(column(0.0), "a", "cube3", "right", [0.30, 0.0], 0.0, "p0")["depth"]
    d1 = RC.depth(column(30.0), "a", "cube3", "right", [0.30, 0.0], 0.0, "p0")["depth"]
    assert d1 > d0 and d1 > 0


def test_tops_far_below_or_above_the_landing_are_ignored():
    bs = column(); bs.append(B("tall", [0.30, 0.045], (0.015, 0.015, 0.05), TOP))     # a tall neighbour: its top is 10 cm up
    d = RC.depth(bs, "a", "cube3", "right", [0.30, 0.0], 0.0, "p0"); assert d["id"] != "tall"


def test_aim_reduces_the_depth_inside_the_limits():
    bs = column(20.0); land = np.array([0.30, 0.0]); r = RC.aim(bs, "a", "cube3", "right", land, np.zeros(2), 0.0, "p0", TOP)
    assert r["depth"] <= r["nominal"] and np.linalg.norm(r["d"]) <= SS.AIM_MAX + 1e-9
    if r["d"] != [0.0, 0.0]:
        assert r["depth"] < r["nominal"] and SS.place_margin(bs, "a", land + np.asarray(r["d"]), "p0", TOP)[0] >= SS.STAB_MIN


def test_aim_keeps_nominal_when_nothing_is_under_the_fingers():
    small = [B("b", [0.30, 0.0], (0.02, 0.02, 0.02), TOP), B("s", [0.30, 0.0], (0.0125,)*3, TOP + 0.04), B("a", [0.30, -0.3], (0.015,)*3, TOP)]
    r = RC.aim(small, "a", "cube3", "right", np.array([0.30, 0.0]), np.zeros(2), 0.0, "s", TOP); assert r["d"] == [0.0, 0.0] and r["nominal"] < 0


def test_unknown_class_has_no_footprint():
    assert RC.depth(column(), "a", "block32", "right", [0.30, 0.0], 0.0, "p0") is None


# ---------------------------------------------------------------- run_wide wiring
@pytest.fixture
def v1(monkeypatch):
    monkeypatch.delenv("WIDE_PLAN", raising=False)
    for k in ("STACK_CHECK", "RELAY_LOOSE", "RECOVER", "CHAIN_SEARCH", "LANDING_CLEAR", "DROP_CHECK"): monkeypatch.setattr(TW, k, False)


TOWER4 = ("wide", 92, 9)


def test_flag_off_never_calls_it(v1, monkeypatch):
    monkeypatch.setattr(TW, "RELEASE_CHECK", False); monkeypatch.setattr(RC, "depth", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    g, s, k = TOWER4; TW.run_wide(TW.GENERATORS[g](k, s), plan_only=True, verbose=False)


def test_flag_on_records_and_never_refuses(v1, monkeypatch):
    g, s, k = TOWER4; spec = TW.GENERATORS[g](k, s)
    monkeypatch.setattr(TW, "RELEASE_CHECK", False); r0 = TW.run_wide(spec, plan_only=True, verbose=False)
    monkeypatch.setattr(TW, "RELEASE_CHECK", True); r1 = TW.run_wide(spec, plan_only=True, verbose=False)
    onto = [p for p in r1["plan"] if "station" in p and p["onto"] not in ("@relay", "@park")]
    assert onto and all("release" in p for p in onto) and all(x["ok"] for x in r1["steps"]) and len(r1["steps"]) == len(r0["steps"])
    fragile = [p for p in onto if p["release"].get("fragile")]
    assert fragile and all(p["release"]["depth"] <= p["release"]["nominal"] + 1e-12 for p in fragile)


def test_flag_on_applies_the_aim_on_fragile_columns_only(v1, monkeypatch):
    monkeypatch.setattr(TW, "RELEASE_CHECK", True); seen = []
    def fake(bs, a, cls, side, tgt, off, yaw, onto, top, **k):
        seen.append(onto); return dict(d=[0.0, 0.002], nominal=0.001, depth=-0.001, id="x")
    monkeypatch.setattr(RC, "aim", fake)
    g, s, k = TOWER4; r = TW.run_wide(TW.GENERATORS[g](k, s), plan_only=True, verbose=False)
    fr = [p for p in r["plan"] if "station" in p and (p.get("release") or {}).get("fragile")]
    assert seen and len(seen) == len(fr) and all(p["release"]["aim"] == [0.0, 0.002] for p in fr)


def test_env_key_recorded():
    from engine import v1
    assert "WIDE_RELEASE_CHECK" in open(v1.__file__).read()
