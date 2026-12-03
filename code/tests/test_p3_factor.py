"""Frozen factorial rules. Run: .venv/bin/python tests/test_p3_factor.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine import p3_factor as F


def _row(cell, dt, ok=True, mass=0.005, mu=0.8, fn=18.0, ft=3.0):
    return dict(cell=cell, dt=dt, ok=ok, measure=dict(
        contact_lost=not ok, intact_tangent_m=0.01 if not ok else 0.001,
        obj_mass=mass, obj_mu=mu,
        events=[dict(kind="hold_0.5s", fn=fn, ft=ft, contacts=[dict(mu=mu, fn=fn)])],
    ))


def _both(fail_1=True, fail_5=False):
    def one(dt, fail):
        return dict(label="P3", dt=dt, ok=not fail, measure=dict(
            contact_lost=fail, intact_tangent_m=0.01 if fail else 0.001, events=[]))
    return [one(0.001, fail_1), one(0.0005, fail_5)]


def _cells(pose=False, mass=False, fric=False, fric5=False):
    rows = []
    spec = {"pose": (0.005, 0.8, pose), "mass": (0.00625, 0.8, mass), "friction": (0.005, 0.64, fric)}
    for name, (m, mu, fail1) in spec.items():
        rows.append(_row(name, 0.001, ok=not fail1, mass=m, mu=mu, ft=6.0 if name == "friction" else 3.0))
        fail5 = fric5 if name == "friction" else False
        rows.append(_row(name, 0.0005, ok=not fail5, mass=m, mu=mu))
    return rows


def test_friction_cell_is_the_cause_when_it_alone_fails():
    out = F.interpret(dict(rows=_cells(fric=True)), _both())
    assert "friction_only" in out["survived"]
    assert "timestep_persists" in out["survived"]
    assert "mass_only" not in out["survived"]
    assert out["classes"]["friction_1ms"]["approximate"] is True


def test_pose_failure_outranks_the_later_cells():
    out = F.interpret(dict(rows=_cells(pose=True, fric=True)), _both())
    assert "pose_sufficient" in out["survived"]
    assert "friction_only" not in out["survived"]


def test_only_the_combination_is_both_required():
    out = F.interpret(dict(rows=_cells()), _both())
    assert out["survived"] == ["both_required", "timestep_persists"]


def test_a_wrong_mass_is_not_a_cause():
    rows = _cells(fric=True)
    rows[0]["measure"]["obj_mass"] = 0.009
    out = F.interpret(dict(rows=rows), _both())
    assert out["survived"] == ["plant_mismatch"]
    assert "friction_only" not in out["survived"]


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
