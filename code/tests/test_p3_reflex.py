"""Frozen reflex-card rules. Run: .venv/bin/python tests/test_p3_reflex.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine import p3_reflex as R


def _row(ok=True, lost=False, tangent=0.001, fn=18.0, t_on=4.5, slip_t=None, rating=0.0):
    trace = [dict(t=t, fn=fn) for t in (5.7, 8.7, 9.0, 9.5, 10.0)]
    rtrace = []
    if slip_t is not None:
        rtrace.append(dict(t=slip_t, slip=1))
    return dict(ok=ok, measure=dict(
        contact_lost=lost, intact_tangent_m=tangent, trace=trace, reflex_trace=rtrace,
        reflex_summary=dict(t_on=t_on, at_rating_frac=rating),
    ))


def _doc(rows):
    return dict(rows=rows)


def _off():
    return [_row() | dict(label=lab, dt=dt) for lab in ("nominal", "P3") for dt in (0.001, 0.0005)]


def test_rescue_requires_both_timesteps_and_nominal():
    rows = [_row() | dict(label=lab, dt=dt) for lab in ("nominal", "P3") for dt in (0.001, 0.0005)]
    out = R.interpret(_doc(rows), _off())
    assert out["survived"] == ["rescues_margin"]


def test_late_slip_is_not_a_rescue():
    rows = []
    for lab in ("nominal", "P3"):
        for dt in (0.001, 0.0005):
            if lab == "P3" and dt == 0.001:
                rows.append(_row(ok=False, lost=True, tangent=0.0065, slip_t=9.40) | dict(label=lab, dt=dt))
            else:
                rows.append(_row(slip_t=9.0) | dict(label=lab, dt=dt))
    out = R.interpret(_doc(rows), _off())
    assert "activates_after_slip" in out["survived"]
    assert "timestep_still_splits" in out["survived"]
    assert "rescues_margin" not in out["survived"]


def test_early_slip_that_still_loses_is_a_response():
    rows = []
    for lab in ("nominal", "P3"):
        for dt in (0.001, 0.0005):
            fail = lab == "P3" and dt == 0.001
            rows.append(_row(ok=not fail, lost=fail, tangent=0.01 if fail else 0.001, slip_t=8.0) | dict(label=lab, dt=dt))
    out = R.interpret(_doc(rows), _off())
    assert "responds_but_loses" in out["survived"]
    assert "activates_after_slip" not in out["survived"]


def test_missing_engagement_is_its_own_mechanism():
    rows = [_row(t_on=None, ok=False, lost=True, tangent=0.01) | dict(label="P3", dt=0.001)]
    rows += [_row() | dict(label=lab, dt=dt) for lab, dt in (("P3", 0.0005), ("nominal", 0.001), ("nominal", 0.0005))]
    out = R.interpret(_doc(rows), _off())
    assert "never_engages" in out["survived"]
    assert "responds_but_loses" not in out["survived"]


def test_nominal_regression_is_recorded():
    rows = [_row(ok=False, lost=True, tangent=0.02) | dict(label="nominal", dt=0.001)]
    rows += [_row() | dict(label=lab, dt=dt) for lab, dt in (("nominal", 0.0005), ("P3", 0.001), ("P3", 0.0005))]
    out = R.interpret(_doc(rows), _off())
    assert "nominal_worse" in out["survived"]
    assert "rescues_margin" not in out["survived"]


def test_twice_the_force_is_excessive_when_the_gate_passes():
    off = _off()
    rows = [_row(fn=40.0) | dict(label=lab, dt=dt) for lab in ("nominal", "P3") for dt in (0.001, 0.0005)]
    out = R.interpret(_doc(rows), off)
    assert out["survived"] == ["excessive_force"]


def test_saturation_with_a_loss_is_not_called_a_rescue():
    rows = []
    for lab in ("nominal", "P3"):
        for dt in (0.001, 0.0005):
            fail = lab == "P3" and dt == 0.001
            rows.append(_row(ok=not fail, lost=fail, tangent=0.01 if fail else 0.001, fn=50.0, slip_t=9.5, rating=0.8) | dict(label=lab, dt=dt))
    out = R.interpret(_doc(rows), _off())
    assert "saturated_and_loses" in out["survived"]
    assert "excessive_force" not in out["survived"]
    assert "rescues_margin" not in out["survived"]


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
