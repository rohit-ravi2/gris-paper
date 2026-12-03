"""library10: arm skills on a two-arm body (form dual_arm), on the bundled toy_dual_arm; ALOHA when Menagerie is fetched."""
import os, pytest
from movement_law.runner import run_episode
from movement_law.certify.vacuity import vacuity
from movement_law.skills.catalog import form_of
from movement_law import skills as S

TOY = ("reach_dual", "pick_place_dual", "press_dual", "wipe_dual")
MEN = os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "models", "menagerie"))


def test_wrapped_forms():
    from movement_law.skills.library10 import WRAPPED
    for n in WRAPPED:
        sk = S.get(f"{n}_dual"); assert form_of(sk) == "dual_arm" and "multi_root" in sk.requires


@pytest.mark.parametrize("skill", TOY)
def test_verified_on_toy_dual_arm(skill):
    r = vacuity("toy_dual_arm", skill); assert r["verified"], r


def test_arm_choice_and_goal_effector():
    """arm='right' works with the right arm and the goal measures the right effector (the left arm is held)."""
    r = run_episode("toy_dual_arm", "reach_dual", params=dict(arm="right")); assert r["ok"], r["reasons"]
    assert r["episode_info"]["arm"] == "right"


def test_single_arm_body_cannot_run_dual():
    assert not S.get("reach_dual").can_run(__import__("movement_law.spec", fromlist=["load_body"]).load_body("toy_arm"))[0]


@pytest.mark.skipif(not MEN, reason="Menagerie models not fetched")
@pytest.mark.parametrize("skill", ["reach_dual", "push_object_dual", "trace_path_dual"])
def test_aloha(skill):
    r = run_episode("aloha", skill); assert r["ok"], r["reasons"]
