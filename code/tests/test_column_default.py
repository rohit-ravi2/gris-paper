"""Column aim as the default (2026-11-21, adopted after AB_COLUMN_PREREG.md: seeds 97 + 98, pooled 4 -> 8, 0 losses). Plan-level only."""
import pytest
from engine import task_wide as TW, wide_plan as WP


@pytest.mark.parametrize("env,on", [({}, True), ({"WIDE_COLUMN_AIM": "1"}, True), ({"WIDE_COLUMN_AIM": "0"}, False), ({"PLACE_AIM": "1"}, False),
                                    ({"PLACE_AIM": "0"}, True), ({"WIDE_COLUMN_AIM": "0", "PLACE_AIM": "1"}, False)])
def test_default_rule(env, on):
    assert TW.column_aim_default(env) is on


def test_never_combined_with_place_aim():
    with pytest.raises(AssertionError): TW.column_aim_default({"WIDE_COLUMN_AIM": "1", "PLACE_AIM": "1"})


def test_wide_plan_follows_task_wide(monkeypatch):
    monkeypatch.setattr(TW, "COLUMN_AIM", True); assert WP.column_aim() is True
    monkeypatch.setattr(TW, "COLUMN_AIM", False); monkeypatch.setenv("WIDE_COLUMN_AIM", "1"); assert WP.column_aim() is False    # the import-time resolution rules


def _spec():
    return dict(name="coldef", world="wide", scene=dict(objects=[dict(id="base", kind="cube4", xy=[0.0, 0.10]), dict(id="p0", kind="cube", xy=[0.0, 0.108], on="base"),
                                                                dict(id="x", kind="cube25", xy=[0.0, -0.02]), dict(id="y", kind="cube25", xy=[0.05, -0.02])]),
                goal=[["on", "x", "p0"]])


def test_default_targets_the_column_base_only_above_level_two(monkeypatch):
    monkeypatch.setenv("WIDE_PLAN", "2"); monkeypatch.setattr(TW, "COLUMN_AIM", TW.column_aim_default({}))
    r = TW.run_wide(_spec(), plan_only=True, verbose=False); nom = TW.nominal("right")
    sd = [p["setdown"] for p in r["plan"] if p.get("onto") == "p0"][0]
    assert sd[1] - nom[1] == pytest.approx(0.10, abs=1e-4)                      # x onto p0 (on base): the base's axis, not p0's (+8 mm)
    spec = dict(name="coldef2", world="wide", scene=dict(objects=[dict(id="base", kind="cube4", xy=[0.0, 0.10]), dict(id="x", kind="cube25", xy=[0.0, -0.02])]), goal=[["on", "x", "base"]])
    r1 = TW.run_wide(spec, plan_only=True, verbose=False); monkeypatch.setattr(TW, "COLUMN_AIM", False); r0 = TW.run_wide(spec, plan_only=True, verbose=False)
    t = lambda r: [p["setdown"] for p in r["plan"] if p.get("onto") == "base"][0]
    assert t(r1) == pytest.approx(t(r0))                                         # onto an object on the table: unchanged


def test_ab_column_runner_still_switches_both(monkeypatch):
    import importlib.util, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "v101", "wide", "ab_column.py")
    spec = importlib.util.spec_from_file_location("ab_col_t", p); AC = importlib.util.module_from_spec(spec); spec.loader.exec_module(AC)
    monkeypatch.delenv("WIDE_COLUMN_AIM", raising=False)
    AC.set_arm(0); assert TW.COLUMN_AIM is False and WP.column_aim() is False and os.environ["WIDE_COLUMN_AIM"] == "0"
    AC.set_arm(1); assert TW.COLUMN_AIM is True and WP.column_aim() is True
