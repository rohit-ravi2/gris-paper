"""Fast tests for engine/cloth_substrate.py (cloth substrate decision).
Run: PYTHONPATH=src .venv/bin/python tests/test_cloth_substrate.py   (also works with .venv-mjnew/bin/python)"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from engine import cloth_substrate as CS

GOOD = dict(blowup_t=None, held_contact=True, clear=True, slip_hold_mm=1.0, extrusion_mm=4.0, pen_p95_mm=1.0, pen_max_mm=2.0, strain_max=0.05)


def test_draws_fixed_and_in_range():
    a, b = CS.draw(0), CS.draw(0)
    assert a == b, "draws must be deterministic"
    assert CS.draw(0) != CS.draw(1)
    for s in CS.SEEDS:
        d = CS.draw(s)
        assert 0.05 <= d["fold_x"] <= 0.12 and -0.08 <= d["along"] <= 0.08 and -0.15 <= d["yaw"] <= 0.15 and 0.001 <= d["clr"] <= 0.003


def test_battery_is_the_preregistered_one():
    J = CS.battery_jobs("o1")
    assert len(J) == 64 and len(set(J)) == 64
    assert {j[1] for j in J} == set(CS.GRASPS) and {j[3] for j in J} == {0.20, 0.40} and {j[4] for j in J} == {0.001, 0.0005}


def test_wilson():
    lo, hi = CS.wilson(8, 8); assert abs(lo - 0.676) < 0.002 and hi == 1.0
    lo, hi = CS.wilson(0, 8); assert lo == 0.0 and abs(hi - 0.324) < 0.002
    lo, hi = CS.wilson(4, 8); assert abs(lo + hi - 1.0) < 1e-3


def test_pass_rule():
    assert CS.verdict(GOOD) == (True, [])
    cases = {"blowup": dict(blowup_t=0.3), "contact_lost": dict(held_contact=False), "not_clear": dict(clear=False),
             "slip_hold_mm": dict(slip_hold_mm=5.0), "extrusion_mm": dict(extrusion_mm=15.0), "pen_p95": dict(pen_p95_mm=3.01),
             "pen_max": dict(pen_max_mm=6.5), "strain": dict(strain_max=0.11)}
    for name, ch in cases.items():
        ok, f = CS.verdict(dict(GOOD, **ch)); assert not ok and f == [name], (name, f)
    # boundaries that pass: pen exactly at the limits, strain exactly 0.10, slip just under 5
    assert CS.verdict(dict(GOOD, pen_p95_mm=3.0, pen_max_mm=6.0, strain_max=0.10, slip_hold_mm=4.99))[0]
    # missing metrics fail
    ok, f = CS.verdict(dict(GOOD, slip_hold_mm=None, pen_p95_mm=None)); assert not ok and "slip_hold_mm" in f and "pen_p95" in f


def test_summary_pass_logic():
    # a grasp passes only with 8/8 at BOTH dt
    mk = lambda k1, k2: [dict(dt=0.001, n=8, holds=k1), dict(dt=0.0005, n=8, holds=k2)]
    assert CS.grasp_passes(mk(8, 8))
    assert not CS.grasp_passes(mk(8, 7)) and not CS.grasp_passes(mk(7, 8))
    assert not CS.grasp_passes(mk(8, 8)[:1])                            # a missing dt never passes


def test_finger_rotations_proper():
    u = np.array([np.cos(0.1), np.sin(0.1), 0.0]); c = np.array([-np.sin(0.1), np.cos(0.1), 0.0])
    for t in CS.TIPS:
        R = CS._rot_finger(t, u); assert abs(np.linalg.det(R) - 1) < 1e-9 and np.allclose(R.T @ R, np.eye(3))
        assert np.allclose(R[:, CS.TIPS[t]["long"]], [0, 0, -1]) and np.allclose(R[:, CS.TIPS[t]["palm"]], u)
    R = CS._rot_hook(u, c); assert abs(np.linalg.det(R) - 1) < 1e-9


def test_probe_deterministic():
    t0 = time.time()
    a = CS.probe("trap", 99, 0.20, 0.001, T_end=0.4); b = CS.probe("trap", 99, 0.20, 0.001, T_end=0.4)
    assert a["trace"] == b["trace"] and a["strain_max"] == b["strain_max"] and a["n_vin_sq"] == b["n_vin_sq"] if "n_vin_sq" in a else True
    assert a["holds"] is False and "contact_lost" in a["fail"]          # a truncated run can never pass
    print(f"  probe x2 in {time.time() - t0:.1f} s (MuJoCo {CS.MJV}, notes {a['model_notes']})")


if __name__ == "__main__":
    t0 = time.time()
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
    print(f"all passed in {time.time() - t0:.1f} s")
