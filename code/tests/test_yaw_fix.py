"""object_path yaw fixes (PICK_YAW_ALIGN, PLACE_INHAND): pure geometry at tiny sizes, no plant. The physics test is the yaw set-down
probe (results/v101/wide/YAW_PLACE_PREREG.md)."""
import numpy as np
import pytest
from engine import object_path as OP

CUBE = dict(kind="box", size=(0.015, 0.015, 0.015)); BLOCK = dict(kind="box", size=(0.01, 0.015, 0.01)); CYL = dict(kind="cyl", size=(0.0125, 0.0125))
D = np.radians


def test_yaw_of_and_rot_z():
    for a in (-170, -45, 0, 12.5, 40.8, 179):
        assert OP.yaw_of(OP.rot_z(D(a))) == pytest.approx(D(a)) and OP.yaw_of(OP.rot_z(D(a)).ravel()) == pytest.approx(D(a))


@pytest.mark.parametrize("o,yaw,turn", [(CUBE, 40.0, 40.0), (CUBE, 50.0, -40.0), (CUBE, -45.0, -45.0), (CUBE, 95.0, 5.0), (BLOCK, 40.8, 40.8),
                                        (BLOCK, 100.0, -80.0), (BLOCK, -170.0, 10.0), (CYL, 40.0, 0.0)])
def test_fold_yaw_smallest_equivalent_turn(o, yaw, turn):
    assert np.degrees(OP.fold_yaw(D(yaw), o)) == pytest.approx(turn, abs=1e-9)


def _closing_axis(R):
    return (np.asarray(R) @ np.array([1.0, 0.0, 0.0]))[:2]          # the hand's x as the pads' opposition axis (any fixed hand axis works)


@pytest.mark.parametrize("o,yaw", [(CUBE, 40.0), (CUBE, 50.0), (CUBE, -37.6), (BLOCK, 40.8), (BLOCK, 100.0), (BLOCK, -33.2)])
def test_rotated_grasp_closes_square_on_the_faces(o, yaw):
    """A grasp planned on the object at yaw 0 (opposition along world x = a face normal), turned by fold_yaw, has its opposition
    axis along a face normal of the object at `yaw` (same line, either sign), and its centre turns with the object about the object's centre."""
    R0 = np.eye(3); centre = np.array([0.30, -0.24, 0.66]); cw0 = centre + np.array([0.004, -0.002, 0.008])
    R, cw = OP.rotate_grasp(R0, cw0, centre, OP.fold_yaw(D(yaw), o))
    ax = _closing_axis(R); normals = [OP.rot_z(D(yaw))[:2, 0], OP.rot_z(D(yaw))[:2, 1]]
    assert max(abs(float(ax @ n)) for n in (normals if o["size"][0] == o["size"][1] else normals[:1])) == pytest.approx(1.0, abs=1e-9)
    assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)
    assert np.linalg.norm((cw - centre)[:2]) == pytest.approx(np.linalg.norm((cw0 - centre)[:2])) and cw[2] == pytest.approx(cw0[2])


def test_rotate_grasp_identity_and_about_centre():
    R0 = OP.rot_z(0.3); c = np.array([0.3, 0.1, 0.7])
    R, cw = OP.rotate_grasp(R0, c, c, 0.9); assert np.allclose(cw, c) and np.allclose(R, OP.rot_z(1.2))
    R, cw = OP.rotate_grasp(R0, c + [0.01, 0, 0], c, 0.0); assert np.allclose(R, R0) and np.allclose(cw, c + [0.01, 0, 0])
    _, cw = OP.rotate_grasp(R0, c + [0.01, 0, 0], c, np.pi/2); assert np.allclose(cw, c + [0, 0.01, 0])


def test_inhand_xy():
    ref = np.array([0.001, -0.002, 0.03])                          # obj - grasp reference at the end of the descent
    assert np.allclose(OP.inhand_xy(ref, [0.311, 0.020, 0.75], [0.31, 0.01, 0.72]), [0.0, 0.012])


def test_shift_place_events_moves_only_carry_end_and_lower():
    P = lambda x, y, z: np.array([x, y, z]); R = np.eye(3)
    ev = [("end", (P(0, 0, 1), R), (P(0, 0, 1), R), None, 0.5, None), ("carry", (P(0, 0, 1), R), (P(0, 0.16, 1), R), None, 2.0, "arrived"),
          ("lower", (P(0, 0.16, 1), R), (P(0, 0.16, 0.8), R), None, 1.5, "placed"), ("open", ("hold_pose", None), ("hold_pose", None), None, 0.8, "free")]
    out = OP.shift_place_events(ev, [0.001, 0.012])
    assert np.allclose(out[1][1][0], ev[1][1][0]) and np.allclose(out[1][2][0], [-0.001, 0.148, 1])          # the carry starts where it did
    assert np.allclose(out[2][1][0], [-0.001, 0.148, 1]) and np.allclose(out[2][2][0], [-0.001, 0.148, 0.8])
    assert out[0] is ev[0] and out[3] is ev[3]


def test_flags_default_off(monkeypatch):
    monkeypatch.delenv("PICK_YAW_ALIGN", raising=False); monkeypatch.delenv("PLACE_INHAND", raising=False)
    import os
    assert os.environ.get("PICK_YAW_ALIGN") != "1" and os.environ.get("PLACE_INHAND") != "1" and OP.YAW_ALIGN_MIN == pytest.approx(D(5.0))
