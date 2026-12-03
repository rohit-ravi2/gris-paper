"""calib_setdown.py rows (scene before each executed onto-object set-down, label, features) and judge.judge_calib (BARS['calib']). The
guard runs serve as the fixture (13 rows, the wide92_3 fall). Tiny drop models only; no plant."""
import importlib.util, json, os, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); WIDE = os.path.join(HERE, "..", "results", "v101", "wide")


def _load(name, f):
    sys.path.insert(0, WIDE)
    spec = importlib.util.spec_from_file_location(name, os.path.join(WIDE, f)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@pytest.fixture(scope="module")
def CS(): return _load("calib_setdown_t", "calib_setdown.py")


@pytest.fixture(scope="module")
def J(): return _load("judge_calib_t", "judge.py")


def test_rows_of_the_diagnostic(CS):
    rows = CS.rows_of(os.path.join(WIDE, "ab_guard_diag", "wide92_3_diag_0.001.json"))
    assert [(r["step"], r["obj"], r["onto"]) for r in rows] == [(2, "p0", "base"), (6, "p1", "p0"), (8, "p2", "p1")]
    assert [r["disturbed"] for r in rows] == [False, False, True] and rows[2]["fell"] and rows[2]["level"] == 4
    assert all(r["drop"] is not None and r["static"] is not None and r["release0"] is not None for r in rows)


def test_start_scene_stacks(CS):
    from engine import task_wide as TW
    spec = dict(scene=dict(objects=[dict(id="b", kind="cube4", xy=[0, 0.1]), dict(id="a", kind="cube", xy=[0, 0.1], on="b")]))
    sc = CS.start_scene(spec); assert abs(sc["a"][2] - (0.64 + 0.04 + 0.015)) < 1e-9 and sc["b"][3] == 0.0


def test_main_writes_every_row(CS, tmp_path, monkeypatch):
    out = tmp_path / "c.jsonl"; monkeypatch.setattr(sys, "argv", ["x", str(out), os.path.join(WIDE, "ab_guard"), os.path.join(WIDE, "ab_guard_diag")])
    CS.main(); rows = [json.loads(l) for l in open(out)]
    assert len(rows) == 13 and sum(r["disturbed"] for r in rows) == 1


def row(d, drop, static=0.01, rel=0.0, level=3):
    return dict(disturbed=d, fell=d, drop=drop, static=static, release0=rel, release_yaw=rel, level=level, run="r", step=1, obj="a", onto="b")


def test_judge_calib_insufficient(J):
    v = J.judge_calib([row(True, 0.2)] + [row(False, 0.5)]*10)
    assert v["insufficient"] and not any(f["candidate_gate"] for f in v["features"].values()) and v["features"]["drop"]["auc"] == 1.0


def test_judge_calib_candidate_gate(J):
    rows = [row(True, 0.10 + 0.01*i) for i in range(4)] + [row(False, 0.30 + 0.01*i) for i in range(30)] + [row(False, 0.12)]
    v = J.judge_calib(rows); f = v["features"]["drop"]
    assert not v["insufficient"] and f["candidate_gate"] and f["auc"] >= 0.75 and f["separating"]["caught"] >= 0.5 and f["separating"]["false_alarm"] <= 0.10
    assert not v["features"]["static"]["candidate_gate"]          # all ties: auc 0.5


def test_judge_calib_direction_for_release(J):
    rows = [row(True, 0.5, rel=0.004) for _ in range(3)] + [row(False, 0.5, rel=-0.002) for _ in range(20)]
    v = J.judge_calib(rows); assert v["features"]["release0"]["candidate_gate"] and v["features"]["release0"]["separating"]["threshold"] == pytest.approx(0.004)
