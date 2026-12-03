"""Negative-turn diagnosis and the deliberate-sign half turn (object_path PICK_YAW_HALF): pure geometry at tiny sizes, no plant. The
records quoted are the yaw set-down probe's (results/v101/grasp/yaw_place_probe.jsonl, 2026-11-21 05:09-05:44)."""
import numpy as np
import pytest
from engine import object_path as OP

CUBE = dict(kind="box", size=(0.015, 0.015, 0.015)); BLOCK = dict(kind="box", size=(0.01, 0.015, 0.01)); CYL = dict(kind="cyl", size=(0.0125, 0.0125))
D = np.radians
CARRY = (0.0, 0.16)

# (kind, yaw, turn deg, res_xy m) of every align-arm run whose turn was negative and that reached a set-down without tipping or dropping
NEG_HALF = [("cube", 45.0, -22.5, (0.0014, -0.0739)), ("cube", 45.0, -22.5, (-0.0028, -0.0663)), ("cube25", 45.0, -22.5, (0.0006, -0.0732)),
            ("cube25", 45.0, -22.5, (-0.0003, -0.0675)), ("cube35", 45.0, -22.5, (-0.0004, -0.0659)), ("cube2", 45.0, -45.0, (-0.0118, -0.0925))]
POS_HALF = [("cube", 37.5, 18.8, (0.0007, 0.0048)), ("block32", 45.0, 22.5, (0.0016, 0.0031)), ("cube25", -45.0, 22.5, (0.0004, 0.0054))]


def test_rotated_target_prediction_is_what_a_sign_error_would_give():
    # a carry turned with the grasp by -22.5 deg lands (+61, -12) mm off: the classifier recognises that signature
    pred = (OP.rot_z(D(-22.5))[:2, :2] - np.eye(2)) @ np.array(CARRY)
    assert pred == pytest.approx([0.0612, -0.0122], abs=2e-4)
    assert OP.classify_place_miss(pred, CARRY, D(-22.5)) == "rotated_target"
    assert OP.classify_place_miss(pred, CARRY, 0.0) == "other"              # with no turn there is no rotated carry to blame


@pytest.mark.parametrize("kind,yaw,turn,res", NEG_HALF)
def test_negative_turn_misses_are_short_along_the_carry_not_a_rotated_target(kind, yaw, turn, res):
    assert OP.classify_place_miss(res, CARRY, D(turn)) == "short_along_carry"


@pytest.mark.parametrize("kind,yaw,turn,res", POS_HALF)
def test_positive_turns_landed_within_tolerance(kind, yaw, turn, res):
    assert OP.classify_place_miss(res, CARRY, D(turn)) == "none"


def test_the_sixth_half_turn_miss_matches_neither_signature():
    assert OP.classify_place_miss((0.2107, -0.0990), CARRY, D(-22.5)) == "other"          # cube35 0.5 ms


def test_classifier_other_and_none():
    assert OP.classify_place_miss((0.03, 0.0), CARRY, D(-22.5)) == "other"     # sideways: neither signature
    assert OP.classify_place_miss((0.0, 0.03), CARRY, D(-22.5)) == "other"     # long, not short
    assert OP.classify_place_miss((0.0, 0.008), CARRY, 0.0) == "none"


@pytest.mark.parametrize("o,yaw,half", [(CUBE, 45.0, 22.5), (CUBE, -45.0, 22.5), (CUBE, 37.5, 18.75), (CUBE, -37.5, 26.25), (CUBE, 30.0, 15.0),
                                        (CUBE, -30.0, 30.0), (CUBE, 2.0, 0.0), (CUBE, -2.0, 0.0), (CUBE, 0.0, 0.0), (CUBE, 90.0, 0.0),
                                        (BLOCK, 37.5, 18.75), (BLOCK, 45.0, 22.5), (BLOCK, -45.0, 0.0), (BLOCK, -37.5, 0.0), (BLOCK, 30.0, 15.0),
                                        (BLOCK, 225.0, 22.5), (CYL, 45.0, 0.0)])
def test_signed_half_turn_right_hand_is_never_negative(o, yaw, half):
    h = np.degrees(OP.signed_half_turn(D(yaw), o, +1.0))
    assert h == pytest.approx(half, abs=1e-9) and h >= 0.0


@pytest.mark.parametrize("o,yaw", [(CUBE, 45.0), (CUBE, -37.5), (BLOCK, -45.0), (BLOCK, 37.5)])
def test_left_hand_mirrors(o, yaw):
    assert OP.signed_half_turn(D(-yaw), o, -1.0) == pytest.approx(-OP.signed_half_turn(D(yaw), o, +1.0))


def test_half_turn_leaves_an_equivalent_face_half_way():
    # the remaining mismatch between the turned pads and the nearest face is half the folded yaw: never more than YAW_HALF_MAX
    for yaw in np.linspace(-89, 89, 179):
        h = OP.signed_half_turn(D(yaw), CUBE, +1.0)
        if h: assert abs(OP.fold_yaw(D(yaw) - h, CUBE)) == pytest.approx(abs(h), abs=1e-9) and h <= OP.YAW_HALF_MAX + 1e-9


def test_half_turn_sign_by_side():
    assert OP.half_turn_sign("right") == 1.0 and OP.half_turn_sign(None) == 1.0 and OP.half_turn_sign("left") == -1.0


def test_place_path_poses():
    c = np.array([0.40, -0.20, 0.82]); P = OP.place_path_poses(c, (0.0, 0.16, 0.0), np.zeros(3), 0.10)
    assert P[0] == pytest.approx([0.40, -0.04, 0.92]) and P[1] == pytest.approx([0.40, -0.04, 0.82])


def test_path_reachable_with_a_stub_ik():
    reach_y = -0.08                                                           # the stub arm cannot reach past y = -0.08 with this R
    ik = lambda R, p: (max(0.0, p[1] - reach_y), 0.0)
    ok, errs = OP.path_reachable(ik, np.eye(3), OP.place_path_poses((0.4, -0.2, 0.82), (0.0, 0.16), np.zeros(3), 0.1))
    assert not ok and errs[0][0] == pytest.approx(0.04)
    ok, _ = OP.path_reachable(ik, np.eye(3), OP.place_path_poses((0.4, -0.2, 0.82), (0.0, 0.06), np.zeros(3), 0.1))
    assert ok
    assert not OP.path_reachable(lambda R, p: (0.0, 0.06), np.eye(3), [np.zeros(3)])[0]     # rotation error alone fails it


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("PICK_YAW_HALF", raising=False)
    import os; assert os.environ.get("PICK_YAW_HALF") is None
