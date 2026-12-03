"""Scorer for the 9.330 s continuation. No MuJoCo. Run: python3 tests/test_p3_collapse.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.p3_collapse import interpret_collapse


def test_a_failed_replay_blocks_every_force_name():
    got = interpret_collapse(False, 10.0, 10.0, 0.0, 0.0, 6.0)
    assert got["survived"] == ("snapshot_unfaithful",)


def test_a_shared_unload_is_not_a_timestep_split():
    got = interpret_collapse(True, 9.5, 9.4, 0.0, 0.0, 0.1)
    assert got["survived"] == ("collapse_reproduced", "collapse_shared")


def test_a_horizon_split_above_5_n_is_timestep_divergence():
    got = interpret_collapse(True, 9.5, 0.2, 0.0, -0.04, -9.3)
    assert got["survived"] == ("collapse_reproduced", "timestep_divergence")
    assert "collapse_shared" not in got["survived"]


def test_both_large_drops_still_split_when_the_gap_exceeds_5_n():
    got = interpret_collapse(True, 14.0, 8.0, 0.0, 0.0, 6.0)
    assert "collapse_reproduced" in got["survived"]
    assert "timestep_divergence" in got["survived"]
    assert "collapse_shared" not in got["survived"]


def test_a_fine_drop_under_8_n_with_a_small_split_adds_only_a_note():
    got = interpret_collapse(True, 9.5, 4.6, 0.0, 0.0, 4.9)
    assert got["survived"] == ("collapse_reproduced",)
    assert got["notes"]


def test_no_drop_and_no_split_is_unresolved():
    got = interpret_collapse(True, 1.0, 1.0, 0.0, 0.0, 0.2)
    assert got["survived"] == ("unresolved",)


def test_the_first_step_gate_is_strict():
    quiet = interpret_collapse(True, 1.0, 1.0, 2.0, 0.0, 0.0)
    assert "immediate_numerical" not in quiet["survived"]
    loud = interpret_collapse(True, 9.5, 9.5, 0.0, 2.1, 0.0)
    assert "immediate_numerical" in loud["survived"]
    assert "collapse_shared" in loud["survived"]


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception as exc:
            failed += 1
            print("FAIL", fn.__name__, type(exc).__name__, exc)
    print(f"{len(tests) - failed} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run()
