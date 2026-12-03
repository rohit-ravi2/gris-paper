"""library8 (dexterous hands) on the bundled toy_hand; LEAP (the graded PORT-1 hand) and Allegro when Menagerie is fetched."""
import os, pytest
from movement_law.certify.vacuity import vacuity
from movement_law.skills.catalog import form_of
from movement_law import skills as S
from movement_law.spec import load_body

SK = ("finger_reach", "finger_press")
MEN = os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "models", "menagerie"))


@pytest.mark.parametrize("skill", SK)
def test_verified_on_toy_hand(skill):
    r = vacuity("toy_hand", skill); assert r["verified"], r


def test_forms():
    assert all(form_of(S.get(s)) == "dex_hand" for s in SK)


def test_hand_tips_follow_declared_axis():
    import mujoco as mj
    from movement_law.construct.hand import Hand
    b = load_body("toy_hand"); m = b.model(); d = mj.MjData(m); mj.mj_forward(m, d); h = Hand(b, m, d)
    assert set(h.fingers) == {"index", "middle", "thumb"} and all(F["axis_src"] == "declared" for F in h.fingers.values())
    assert all(abs(F["tip_local"][0] - 0.0295) < 0.002 for F in h.fingers.values())     # capsule 0.022 + radius 0.0075 along +x


@pytest.mark.skipif(not MEN, reason="Menagerie models not fetched")
@pytest.mark.parametrize("body", ["leap_hand_right", "wonik_allegro_right"])
@pytest.mark.parametrize("skill", SK)
def test_real_hands(body, skill):
    r = vacuity(body, skill); assert r["verified"], r
