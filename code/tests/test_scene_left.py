"""precision_pinch.scene builds a left-hand scene from scratch on the installed mujoco (3.2.7: MjSpec has find_body, no body()).
REL s97 on rohit-pc (f2db1435) stopped with AttributeError("mujoco._specs.MjSpec object has no attribute body") at the first left-hand
scene that was not cached yet (2026-11-23). Builds into a temporary scene directory, so nothing cached is read or written. No rollout."""
import os
import xml.etree.ElementTree as ET
import pytest
from engine import precision_pinch as PP, world as W


def build(tmp_path, monkeypatch, side):
    monkeypatch.setattr(PP, "SIDE", side); monkeypatch.setattr(PP, "MIRROR", -1.0 if side == "left" else 1.0)
    monkeypatch.setitem(W.SCENE_DIRS, "G1H", str(tmp_path))
    path = PP.scene("cube3"); assert path.startswith(str(tmp_path))
    return ET.parse(path).getroot()


def test_left_scene_builds_uncached(tmp_path, monkeypatch):
    root = build(tmp_path, monkeypatch, "left")
    wrist = next(b for b in root.iter("body") if b.get("name") == "left_wrist_yaw_link")
    assert [s.get("name") for s in wrist.findall("site")].count("left_palm") == 1


def test_right_scene_has_no_left_palm(tmp_path, monkeypatch):
    root = build(tmp_path, monkeypatch, "right")
    assert not any(s.get("name") == "left_palm" for s in root.iter("site"))


def test_route_checks_guard_the_table_the_scene_builds(tmp_path, monkeypatch):
    """object_path's table (route and pre-grasp clearance checks) is the scene's table for either hand (2026-11-23: it was the right
    hand's at y -0.15 for both, so the left hand's route crossed the real table at +0.15 and the arm jammed: LEFT_PREREG.md)."""
    import json, subprocess, sys
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
    for side in ("left", "right"):
        c = json.loads(subprocess.run([sys.executable, "-c", "from engine import object_path as OP; import json; print(json.dumps(OP.TABLE_C.tolist() + OP.TABLE_H.tolist()))"],
                                      cwd=src, env=dict(os.environ, PINCH_SIDE=side, PYTHONPATH=src), capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
        (tmp_path / side).mkdir(); root = build(tmp_path / side, monkeypatch, side)
        tb = next(b for b in root.iter("body") if b.get("name") == "table"); g = next(x for x in tb.iter("geom") if x.get("name") == "table_top")
        pos = [float(v) for v in tb.get("pos").split()]; size = [float(v) for v in g.get("size").split()]
        assert c[:2] == pytest.approx(pos[:2], abs=1e-9) and c[2:] == pytest.approx(size[:2], abs=1e-9), (side, c, pos, size)
