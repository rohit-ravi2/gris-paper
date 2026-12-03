"""Capacity LP: an analytic two-joint pinch, and the logged 8.297 N pose."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import force_max as fm
from handlaw.capacity import check_finger_forcerange, max_force
from handlaw.constants import TAU_MAX_NM
from handlaw.plant import build, index_maps, mount_quat

PAD3 = ROOT / "results" / "handlaw" / "force" / "handlaw_force_pad3.json"
LOGGED_T = 8.297313721282142
GRASP = {"a": ("th_ds_collision_3",), "b": ("if_ds_collision_1",)}


def _frame(n):
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return n, t1, t2


def _row(name, n, pos, jac_cols, mu=0.5, nv=2):
    n, t1, t2 = _frame(n)
    jac = np.zeros((3, nv))
    for d, col in jac_cols.items():
        jac[:, d] = np.asarray(col, dtype=float)
    return {"name": name, "n": n, "t1": t1, "t2": t2,
            "pos": np.asarray(pos, dtype=float), "jac": jac, "mu": mu}


def _antipodal():
    # Joint 0 arm 20 mm, joint 1 arm 40 mm. Joint 1 binds at tau/0.04.
    rows = [
        _row("a", [1.0, 0.0, 0.0], [-0.01, 0.0, 0.0], {0: [0.02, 0.0, 0.0]}),
        _row("b", [-1.0, 0.0, 0.0], [0.01, 0.0, 0.0], {1: [-0.04, 0.0, 0.0]}),
    ]
    lim = np.array([TAU_MAX_NM, TAU_MAX_NM])
    groups = {"a": {"a"}, "b": {"b"}}
    return rows, lim, groups


def test_analytic_pinch_binds_the_longer_arm():
    rows, lim, groups = _antipodal()
    sol = max_force(rows, lim, mode="pinch", groups=groups, dof_names={0: "j0", 1: "j1"})
    assert sol["ok"]
    assert abs(sol["t"] - TAU_MAX_NM / 0.04) < 1e-6
    assert abs(sol["utilization"][0] - 0.5) < 1e-6
    assert abs(sol["utilization"][1] - 1.0) < 1e-6
    assert sol["saturated_names"] == ["j1"]
    assert abs(sol["participation"] - 1.8) < 1e-6


def test_grip_is_the_sum_and_a_lower_stop_moves_the_binder():
    rows, lim, groups = _antipodal()
    grip = max_force(rows, lim, mode="grip", groups=groups)
    assert grip["ok"]
    assert abs(grip["t"] - 2.0 * TAU_MAX_NM / 0.04) < 1e-6
    # Lower stop on joint 1 drops tau <= +cap. The pinch then rises to joint 0.
    passive = np.array([0, -1])
    freed = max_force(rows, lim, mode="pinch", groups=groups, passive=passive)
    assert freed["ok"]
    assert abs(freed["t"] - TAU_MAX_NM / 0.02) < 1e-6
    assert freed["utilization"][1] > 1.5


def test_pull_adds_the_two_normal_caps():
    rows = [
        _row("a", [0.0, 0.0, 1.0], [-0.01, 0.0, 0.0], {0: [0.0, 0.0, 0.02]}),
        _row("b", [0.0, 0.0, 1.0], [0.01, 0.0, 0.0], {1: [0.0, 0.0, 0.02]}),
    ]
    lim = np.array([TAU_MAX_NM, TAU_MAX_NM])
    sol = max_force(rows, lim, mode="pull", direction=[0.0, 0.0, 1.0])
    assert sol["ok"]
    assert abs(sol["t"] - 2.0 * TAU_MAX_NM / 0.02) < 1e-4


def test_finger_actuators_are_clamped_at_load():
    m, _, _ = build(fm.DEV_BOX, mount_quat(), dt=0.001)
    ok, msg = check_finger_forcerange(m)
    assert ok, msg


def test_logged_pad_pinch_replays():
    logged = json.loads(PAD3.read_text())
    m, d, _ = build(fm.DEV_BOX, mount_quat(), dt=0.001)
    maps = index_maps(m)
    lim = fm.limits_of(m, maps)
    fm.set_hand(
        m, d, maps, fm.ARM0, np.array(logged["q"]), logged["yaw"],
        np.array(logged["world"]), np.array(logged["quat"]),
    )
    names = set(GRASP["a"]) | set(GRASP["b"])
    rows = fm.gather(m, d, maps, names, fm.DEV_BOX["mu"], min_dist=-0.004)
    rows = [r for r in rows if r["name"] in names]
    assert any(r["name"] in GRASP["a"] for r in rows)
    assert any(r["name"] in GRASP["b"] for r in rows)
    dof_names = {maps["dof"][n]: n for n in maps["dof"]}
    sol = max_force(rows, lim, mode="pinch", groups=GRASP, mu_scale=1.0, dof_names=dof_names)
    assert sol["ok"]
    assert abs(sol["t"] - LOGGED_T) < 1e-3
    assert "if_mcp" in sol["saturated_names"]
    assert "th_cmc" in sol["saturated_names"]
    assert abs(abs(sol["tau"][maps["dof"]["if_mcp"]]) - TAU_MAX_NM) < 1e-6
    assert abs(abs(sol["tau"][maps["dof"]["th_cmc"]]) - TAU_MAX_NM) < 1e-6
    assert abs(sol["moment_arm"][maps["dof"]["if_mcp"]] - 0.02506566248304787) < 1e-4
    assert abs(sol["friction_ratio_max"] - logged["friction_ratio_max"]) < 1e-3
