"""results/v101/wide/ab_loose.py (selection, arms) and judge.judge_ab_loose (the bar in judge.BARS['loose']): plan level and synthetic rows."""
import importlib.util, os, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); WIDE = os.path.join(HERE, "..", "results", "v101", "wide")


def _load(name, f):
    sys.path.insert(0, WIDE)
    spec = importlib.util.spec_from_file_location(name, os.path.join(WIDE, f)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@pytest.fixture(scope="module")
def A(): return _load("ab_loose_t", "ab_loose.py")


@pytest.fixture(scope="module")
def J(): return _load("judge_loose_t", "judge.py")


def test_set_arm_and_selection_on_the_stage1_seed(A, monkeypatch):
    monkeypatch.delenv("WIDE_PLAN", raising=False); monkeypatch.delenv("WIDE_YAW_ALIGN", raising=False)
    A.set_arm(1); assert A.TW.RELAY_LOOSE and os.environ["WIDE_RELAY_LOOSE"] == "1"
    A.set_arm(0); assert not A.TW.RELAY_LOOSE and os.environ["WIDE_RELAY_LOOSE"] == "0"
    sel = {}
    for k in (3, 4, 5, 7, 9):
        s, info = A.select(A.TW.GENERATORS["wide"](k, 99)); sel[k] = s
        if s: assert all(abs(y) > 33 for *_, y in info["loose0"]["rotated"]) and info["loose1"]["plannable"]
    assert sel == {3: True, 4: False, 5: True, 7: True, 9: True} and not A.TW.RELAY_LOOSE          # the prereg's stage-1 tasks; arm left off


def test_rotated_first_moves(A):
    spec = dict(scene=dict(objects=[dict(id="p0", kind="cube", yaw=40.0), dict(id="p1", kind="cube", yaw=10.0), dict(id="p2", kind="cyl25", yaw=80.0)]))
    res = dict(plan=[dict(step=1, obj="p0", onto="@relay", station=[0, 0]), dict(step=2, obj="p0", onto="@relay", station=[0, 0]),
                     dict(step=3, obj="p1", onto="@relay", station=[0, 0]), dict(step=4, obj="p2", onto="@relay", station=[0, 0])])
    assert A.rotated_first_moves(res, spec) == [(1, "p0", "cube", 40.0)]                          # first move only; cylinders have no yaw


def R(task, l0, l1, dt="0.001", f0=None, f1=None, loose=(), replans=0):
    return dict(task=task, selected=True, runs={f"loose0_{dt}": dict(ok=l0, fail=f0), f"loose1_{dt}": dict(ok=l1, fail=f1, loose=list(loose), replans=replans)})


MISS = dict(step=1, pred=["relay", "p0"], reasons=["place_err>=2cm"])


def test_judge(J):
    v = J.judge_ab_loose([R("wide99_3", False, True, f0=MISS, loose=[dict(step=1, off_mm=21.0)], replans=1), R("wide99_5", True, True), dict(task="wide99_0", selected=False, runs={})])
    assert v["adopt_loose_default"] and v["gains"] == [("wide99_3", "0.001")] and v["not_selected"] == 1
    assert v["record"] == dict(relay_miss=dict(loose0=1, loose1=0), accepted=1, refused=0, replans=1)
    v = J.judge_ab_loose([R("wide99_3", False, True), R("wide99_5", True, False, f1=dict(step=3, pred=["on", "p1", "p0"], reasons=["tipped"]))])
    assert not v["adopt_loose_default"] and v["losses"] == [("wide99_5", "0.001")] and not v["stage2_allowed"] and not v["killed_no_loss"]
    v = J.judge_ab_loose([R("wide99_3", True, True), R("wide99_5", False, False)]); assert v["no_gain_no_loss"] and not v["adopt_loose_default"]
    v = J.judge_ab_loose([R("wide99_3", True, False), R("wide99_5", True, False)]); assert v["killed_no_loss"]
    v = J.judge_ab_loose([R("wide99_3", False, True), R("wide92_1", True, True, dt="0.0005"), R("wide92_2", True, False, dt="0.0005")])
    assert not v["every_cell_ge"] and not v["adopt_loose_default"]                                  # a cell going down blocks adoption


def test_judge_refusals_are_recorded(J):
    v = J.judge_ab_loose([R("wide99_3", False, False, f0=MISS, f1=MISS, loose=[dict(step=1, refused="clearance -3.0 mm < 0", off_mm=22.0)])])
    assert v["record"]["refused"] == 1 and v["record"]["relay_miss"] == dict(loose0=1, loose1=1)
