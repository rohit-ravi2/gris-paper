"""Stage-1 and branch reductions. No MuJoCo and no stored P3 file."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.contact_response import interpret_branches
from engine.p3_contact import assemble_branch_report, ctrls_after, trace_between


def _sample(t, dist, fn, ident="thumb|obj"):
    return dict(t=t, contacts=[dict(id=ident, dist_m=dist, fn=fn)])


def test_the_snapshot_row_is_not_replayed():
    trace = [dict(t=9.3, ctrl=[1], qpos=[0], fn=1.0), dict(t=9.301, ctrl=[2], qpos=[0], fn=1.0)]
    rows = trace_between(trace, 9.3, 9.301)
    assert [r["t"] for r in rows] == [9.301]
    assert ctrls_after(trace, 9.3, 1) == [[2]]
    assert ctrls_after(trace, 9.3, 2) is None


def test_a_missing_snapshot_withholds_force_names():
    report = assemble_branch_report(False, True, None, [], [])
    got = interpret_branches(report)
    assert got["survived"] == ("snapshot_unfaithful",)


def test_the_larger_timestep_split_is_the_one_that_is_named():
    timesteps = [
        dict(first_step_dt_n=0.1, horizon_dt_n=0.2),
        dict(first_step_dt_n=-3.0, horizon_dt_n=0.4),
    ]
    report = assemble_branch_report(True, True, None, timesteps, [dict(warm_n=0.1)])
    assert report["first_step_dt_n"] == -3.0
    assert interpret_branches(report)["survived"] == ("immediate_numerical",)


def test_opposing_normals_can_still_report_a_stiff_contact():
    separation = dict(
        axes=dict(mean_decompression_norm=0.1),
        trials=[dict(scale_m=5e-5, contacts_stable=True, per_contact=[dict(dfn=-6.0), dict(dfn=-6.0)])],
    )
    report = assemble_branch_report(True, True, separation, [dict(first_step_dt_n=0.0, horizon_dt_n=0.0)], [])
    names = interpret_branches(report)["survived"]
    assert "separation_confounded" in names
    assert "local_contact_stiff" in names


def test_a_lost_contact_does_not_invent_a_stiffness():
    separation = dict(
        axes=dict(mean_decompression_norm=0.9),
        trials=[dict(scale_m=5e-5, contacts_stable=False, per_contact=[dict(dfn=None)])],
    )
    report = assemble_branch_report(True, True, separation, [dict(first_step_dt_n=0.0, horizon_dt_n=0.0)], [])
    assert report["per_contact"] == []
    assert interpret_branches(report)["survived"] == ("unresolved",)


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
