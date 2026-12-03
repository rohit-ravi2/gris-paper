"""WIDE_TABLE_TRUE=1 (2026-11-23, opt-in; written before the code; TABLE_PREREG.md): the executor's route check guards the table tops the
step's scene actually built (precision_pinch.scene: the main top shifted by TABLE_DX/DY/CY and TABLE_HY long, plus the corner world's
EXTRA_TABLES, yawed), not the nominal top. Off: the route check is the nominal top exactly as before. The planner keeps the nominal top
(a class's plan is derived once and cached by name). No rollout."""
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from engine import object_path as OP, precision_pinch as PP, world as W

TOP = PP.TOP


def pts(*xy, z=TOP - 0.01): return np.array([[x, y, z] for x, y in xy], float)


@pytest.fixture
def world(monkeypatch):
    def set_(dx=0.0, dy=0.0, hy=0.30, cy=0.0, extra=()):
        monkeypatch.setattr(PP, "TABLE_DX", dx); monkeypatch.setattr(PP, "TABLE_DY", dy); monkeypatch.setattr(PP, "TABLE_HY", hy); monkeypatch.setattr(PP, "TABLE_CY", cy)
        monkeypatch.setattr(PP, "EXTRA_TABLES", list(extra))
    return set_


def nominal_check(P):        # the route check as it was (object_path, before 2026-11-23)
    return ((np.abs(P[:, 0] - OP.TABLE_C[0]) < OP.TABLE_H[0] + 0.005) & (np.abs(P[:, 1] - OP.TABLE_C[1]) < OP.TABLE_H[1] + 0.005) & (P[:, 2] < TOP + 0.005) & (P[:, 2] > TOP - 0.045))


def test_off_is_the_nominal_check_whatever_the_world(world):
    world(dx=-0.03, dy=-0.2, hy=0.6, cy=0.1, extra=[dict(pos=[0.0, 0.7], half=[0.3, 0.2], yaw=0.5)])
    rng = np.random.default_rng(0); P = np.c_[rng.uniform(0.0, 1.0, 400), rng.uniform(-1.0, 1.0, 400), rng.uniform(TOP - 0.06, TOP + 0.02, 400)]
    assert (OP.route_on_table(P, true=False) == nominal_check(P)).all()


def test_on_follows_the_shifted_top(world):
    world(dx=-0.03, dy=-0.2, hy=0.6, cy=0.1)          # centre (0.42, -0.25), half (0.20, 0.60): x 0.22..0.62, y -0.85..0.35
    P = pts((0.23, 0.0), (0.24, -0.6), (0.50, 0.30), (0.50, 0.40), (0.218, 0.0), (0.30, -0.80), (0.50, 0.0))
    assert OP.route_on_table(P, true=True).tolist() == [True, True, True, False, True, True, True]          # margin 5 mm: x from 0.215, y to 0.355
    assert OP.route_on_table(P, true=False).tolist() == [False, False, False, False, False, False, True]    # the nominal top: x 0.245..0.655, y -0.455..0.155


def test_on_includes_the_corner_tables(world):
    world(extra=[dict(pos=[0.0, 0.7], half=[0.3, 0.2], yaw=np.pi/2)])     # rotated 90 deg: x -0.2..0.2, y 0.4..1.0
    P = pts((0.15, 0.95), (0.25, 0.70), (0.0, 0.45))
    assert OP.route_on_table(P, true=True).tolist() == [True, False, True]
    assert not OP.route_on_table(pts((0.15, 0.95), z=TOP + 0.05), true=True).any() and not OP.route_on_table(pts((0.15, 0.95), z=TOP - 0.06), true=True).any()


def test_on_matches_the_scene_the_step_builds(world, tmp_path, monkeypatch):
    """The checked tops are the scene's table bodies (pos, half sizes, yaw) for a shifted wide-world step with a corner table."""
    world(dx=0.02, dy=-0.15, hy=0.6, cy=0.05, extra=[dict(pos=[0.1, 0.8], half=[0.25, 0.15], yaw=0.3)])
    monkeypatch.setitem(W.SCENE_DIRS, "G1H", str(tmp_path)); root = ET.parse(PP.scene("cube3")).getroot()
    tops = []
    for b in root.iter("body"):
        if (b.get("name") or "").startswith("table"):
            g = next(iter(b.iter("geom"))); q = [float(v) for v in (b.get("quat") or "1 0 0 0").split()]
            tops.append(([float(v) for v in b.get("pos").split()][:2], [float(v) for v in g.get("size").split()][:2], 2*np.arctan2(q[3], q[0])))
    assert [(np.round(c, 6).tolist(), np.round(h, 6).tolist(), round(float(y), 6)) for c, h, y in OP.table_tops()] == [(np.round(c, 6).tolist(), np.round(h, 6).tolist(), round(float(y), 6)) for c, h, y in tops]


def test_env_key_recorded():
    from engine import v1
    assert "WIDE_TABLE_TRUE" in open(v1.__file__).read()
