"""fetch ported to a real mobile manipulator (stanford_tidybot): the whole-body IK drives TidyBot's base into the cube unless the
base-footprint standoff (library6._plan_standoff) backs it off; on toy_mobile_manip the standoff never engages, so its plan is unchanged."""
import os, pytest
from movement_law.runner import run_episode
from movement_law.certify.vacuity import vacuity, NULLS

MEN = os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "models", "menagerie"))


def test_toy_standoff_never_engages():
    r = run_episode("toy_mobile_manip", "fetch"); assert r["ok"], r["reasons"]; assert r["episode_info"]["standoff_fixes"] == 0


@pytest.mark.skipif(not MEN, reason="Menagerie models not fetched")
def test_tidybot_fetch_with_standoff():
    r = run_episode("stanford_tidybot", "fetch"); assert r["ok"], r["reasons"]; assert r["episode_info"]["standoff_fixes"] >= 1


@pytest.mark.skipif(not MEN, reason="Menagerie models not fetched")
def test_tidybot_fetch_non_vacuous():
    r = vacuity("stanford_tidybot", "fetch")
    assert r["skill_ok"] and r["non_vacuous"] and r["verified"] and set(r["nulls"]) == set(NULLS), r


@pytest.mark.skipif(not MEN, reason="Menagerie models not fetched")
def test_tidybot_without_standoff_fails():
    # a margin so negative the standoff never engages: the base runs into the cube, so the standoff is load-bearing
    r = run_episode("stanford_tidybot", "fetch", params={"standoff_margin": -10.0})
    assert r["episode_info"]["standoff_fixes"] == 0 and not r["ok"]
