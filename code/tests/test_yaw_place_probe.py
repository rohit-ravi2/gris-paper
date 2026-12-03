"""results/v101/grasp/yaw_place_probe.py: the run list and the in-hand turn (folded by the kind's symmetry)."""
import importlib.util, os
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="module")
def Y():
    spec = importlib.util.spec_from_file_location("yaw_place_t", os.path.join(HERE, "..", "results", "v101", "grasp", "yaw_place_probe.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_runs(Y):
    r = Y.runs(["cube", "block32"]); assert len(r) == 2*5*2*2 + 2*(2*3*2) and len(set(r)) == len(r)
    base = [x for x in r if x[0] == "base"]; fix = [x for x in r if x[0] != "base"]
    assert {x[2] for x in base} == {0.0, 30.0, 37.5, 45.0, -45.0} and {x[3] for x in base} == {0.06, 0.16}
    assert {x[0] for x in fix} == {"align", "inhand"} and {x[2] for x in fix} == {37.5, 45.0, -45.0} and {x[3] for x in fix} == {0.16}
    assert len(Y.runs(["block32", "block42", "cube", "cube2", "cube25", "cube35"])) == 192


def test_turned_folds_symmetry(Y):
    assert Y.turned(40.8, {"obj": {"yaw_deg": -4.0}}, "block32") == (-4.0, -44.8)        # 180-deg symmetric block
    assert Y.turned(37.5, {"obj": {"yaw_deg": -50.0}}, "cube") == (-50.0, 2.5)             # square: -87.5 folds to +2.5
    assert Y.turned(0.0, {}, "cube") == (None, None)
