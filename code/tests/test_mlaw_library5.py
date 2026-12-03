"""library5 (arm cells): each passes one nominal episode on a body; Menagerie-only passes are gated on the fetched models."""
import os, pytest
from movement_law.runner import run_episode
from movement_law.certify.vacuity import vacuity

MEN = os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "models", "menagerie"))
TOY = [("toy_arm", s) for s in ("track_target", "hold_payload", "stack_tower", "sort", "tap_sequence", "draw_line", "press_button")]
MENAGERIE = [("franka_emika_panda", "unstack"), ("trossen_vx300s", "reach_around")]


@pytest.mark.parametrize("body,skill", TOY)
def test_cell_passes_on_toy(body, skill):
    r = run_episode(body, skill); assert r["ok"], r["reasons"]


@pytest.mark.skipif(not MEN, reason="Menagerie models not fetched")
@pytest.mark.parametrize("body,skill", MENAGERIE)
def test_cell_passes_on_menagerie(body, skill):
    r = run_episode(body, skill); assert r["ok"], r["reasons"]


def test_reach_around_refuses_wall_contact_on_toy_arm():
    """toy_arm's forearm clips the wall: the goal reports it instead of passing."""
    r = run_episode("toy_arm", "reach_around"); assert not r["ok"] and any("touched the world" in x for x in r["reasons"])


@pytest.mark.parametrize("skill", ["press_button", "tap_sequence"])
def test_non_vacuous(skill):
    assert vacuity("toy_arm", skill)["non_vacuous"]
