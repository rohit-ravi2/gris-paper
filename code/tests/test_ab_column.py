"""results/v101/wide/ab_column.py: arm switching (parent constant + child environment), level >= 3 selection, losses, dry run refusals."""
import importlib.util, os, subprocess, sys
import pytest
from engine import task_wide as TW

HERE = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(HERE, "..")


@pytest.fixture(scope="module")
def AC():
    spec = importlib.util.spec_from_file_location("ab_column_t", os.path.join(V, "results", "v101", "wide", "ab_column.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_set_arm_sets_parent_and_children(AC, monkeypatch):
    monkeypatch.setattr(TW, "COLUMN_AIM", False); monkeypatch.delenv("WIDE_COLUMN_AIM", raising=False)
    AC.set_arm(1); assert TW.COLUMN_AIM is True and os.environ["WIDE_COLUMN_AIM"] == "1"
    AC.set_arm(0); assert TW.COLUMN_AIM is False and os.environ["WIDE_COLUMN_AIM"] == "0"


def test_losses(AC):
    row = dict(runs={"col0_0.001": dict(ok=True), "col1_0.001": dict(ok=False), "col0_0.0005": dict(ok=False), "col1_0.0005": dict(ok=True)})
    assert AC.losses_in(row) == [1e-3]


def test_selection_on_seed97(AC, monkeypatch):
    """Plan-level facts stated in AB_COLUMN_PREREG.md (seed 97: k 1, 3, 7, 9 selected; tower4 tasks have level-4 set-downs)."""
    monkeypatch.delenv("WIDE_PLAN", raising=False); monkeypatch.delenv("PLACE_AIM", raising=False)
    sel = {}
    for k in (0, 1, 3):
        s_, info = AC.select(TW.GENERATORS["wide"](k, 97)); sel[k] = (s_, info)
    assert not sel[0][0] and sel[1][0] and sel[3][0] and sel[3][1]["col0"]["high"]
    assert sel[3][1]["col0"]["top_risks"] or sel[3][1]["col0"]["stack_risks"]
    assert not sel[3][1]["col1"]["top_risks"] and not sel[3][1]["col1"]["stack_risks"]


def test_refuses_release_seed_and_place_aim():
    py = os.path.join(V, "results", "v101", "wide", "ab_column.py"); env = dict(os.environ, AB_COLUMN_DRY="1")
    r = subprocess.run([sys.executable, py, "wide", "100", "0", "1", "/dev/null"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "dev seeds only" in r.stderr
    r = subprocess.run([sys.executable, py, "wide", "97", "0", "1", "/dev/null"], env=dict(env, PLACE_AIM="1"), capture_output=True, text=True)
    assert r.returncode != 0 and "never combined" in r.stderr
