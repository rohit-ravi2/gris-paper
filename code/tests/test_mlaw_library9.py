"""library9: arm skills wrapped for legged bodies (form legged_arm), on the bundled toy_legged_arm; Spot arm when Menagerie is fetched."""
import os, pytest
from movement_law.certify.vacuity import vacuity
from movement_law.skills.catalog import form_of
from movement_law import skills as S

TOY = ("reach_legged", "lift_hold_legged", "press_legged", "trace_path_legged")
MEN = os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "models", "menagerie"))


def test_wrapped_forms():
    from movement_law.skills.library9 import WRAPPED
    for n in WRAPPED:
        sk = S.get(f"{n}_legged"); assert form_of(sk) == "legged_arm" and sk.effect == S.get(n).effect and "stable_base" not in sk.requires


@pytest.mark.parametrize("skill", TOY)
def test_verified_on_toy_legged_arm(skill):
    r = vacuity("toy_legged_arm", skill); assert r["verified"], r


def test_settled_start_matches_stance():
    """the wrapper plans from the settled stance: the start keyframe is replaced by it (Scene._key_override)."""
    from movement_law.skills.library9 import settled
    from movement_law.spec import load_body
    b = load_body("toy_legged_arm"); s = settled(b); assert s._key_override is not None and abs(s._key_override[2] - 0.2696) < 0.03
    assert not hasattr(b, "_key_override")


@pytest.mark.skipif(not MEN, reason="Menagerie models not fetched")
@pytest.mark.parametrize("skill", ["reach_legged", "pick_place_legged", "lift_hold_legged", "turn_lever_legged"])
def test_spot_arm(skill):
    r = vacuity("boston_dynamics_spot_arm", skill); assert r["verified"], r
