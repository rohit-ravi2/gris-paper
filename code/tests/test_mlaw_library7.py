"""library7 (reduced support, inclines) on the bundled toy_quad3; vacuity: holding the start posture fails every one."""
import os, pytest
from movement_law.runner import run_episode
from movement_law.certify.vacuity import vacuity
from movement_law.skills.catalog import form_of
from movement_law import skills as S

SK = ("lift_foot", "step_in_place", "stand_on_slope")
MEN = os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "models", "menagerie"))


@pytest.mark.parametrize("skill", SK)
def test_verified_on_toy_quad3(skill):
    r = vacuity("toy_quad3", skill); assert r["verified"], r


def test_forms():
    assert form_of(S.get("lift_foot")) == "quadruped" and form_of(S.get("step_in_place")) == "quadruped" and form_of(S.get("stand_on_slope")) == "legged"


def test_slope_refuses_when_legs_cannot_level():
    r = run_episode("toy_quad3", "stand_on_slope", params=dict(slope=0.5, slope_min=0.45))
    assert not r["ok"] and r.get("construction_error")


@pytest.mark.skipif(not MEN, reason="Menagerie models not fetched")
@pytest.mark.parametrize("skill", SK)
def test_go2(skill):
    r = run_episode("unitree_go2", skill); assert r["ok"], r["reasons"]
