"""library6 (holonomic mobile manipulators) on the bundled toy_mobile_manip; Tidybot cross-check when Menagerie is fetched."""
import os, pytest
from movement_law.runner import run_episode
from movement_law.skills.catalog import form_of
from movement_law import skills as S

SK = ("reach_while_moving", "mm_reach", "mm_pick_place", "deliver", "fetch", "mm_press_button")
MEN = os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "models", "menagerie"))


@pytest.mark.parametrize("skill", SK)
def test_passes_on_toy_mobile_manip(skill):
    r = run_episode("toy_mobile_manip", skill); assert r["ok"], r["reasons"]


def test_forms_are_mobile_manip():
    assert all(form_of(S.get(s)) == "mobile_manip" for s in SK)


def test_reach_while_moving_needs_the_base():
    r = run_episode("toy_mobile_manip", "reach_while_moving"); assert r["episode_info"]["arm_only_miss_m"] >= 0.02 and r["metrics"]["base_travel_m"] >= 0.1


@pytest.mark.skipif(not MEN, reason="Menagerie models not fetched")
@pytest.mark.parametrize("skill", ["reach_while_moving", "mm_reach", "mm_pick_place"])
def test_tidybot(skill):
    r = run_episode("stanford_tidybot", skill); assert r["ok"], r["reasons"]
