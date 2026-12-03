"""Contact-response reconstruction. The live MuJoCo check needs the project venv."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.contact_response import (
    CHAR_T0,
    CHAR_T1,
    FAIL_T0,
    FAIL_T1,
    SOLIMP,
    SOLREF,
    fit_gain,
    impedance,
    interpret_branches,
    interpret_stored,
    reconstruct_window,
    reference_acceleration,
    reference_gains,
    regularization,
)


def _series(pairs):
    return [dict(fn=fn, aref=aref) for fn, aref in pairs]


def _hold(n, fn, aref):
    return _series([(fn, aref)] * n)


def test_impedance_matches_the_published_shape():
    # Halfway through the width is the declared midpoint, power 2.
    imp, slope = impedance(SOLIMP, -0.0005, 0.0)
    assert abs(imp - 0.9945) < 1e-12
    assert slope != 0.0
    deep, deep_slope = impedance(SOLIMP, -0.002, 0.0)
    assert abs(deep - 0.999) < 1e-12
    assert deep_slope == 0.0
    try:
        impedance((0.99, 0.999, -1.0, 0.5, 2.0), -0.0001)
        raise AssertionError("a negative width must fail")
    except ValueError:
        pass


def test_reference_acceleration_matches_the_3_2_7_formula():
    # pos -0.1 mm, vel -0.01 m/s. Numbers locked to mj_referenceConstraint.
    got = reference_acceleration(-0.0001, -0.01, SOLREF, SOLIMP, 0.001)
    assert abs(got["aref"] - 11.206025) < 1e-4
    assert abs(got["K"] - 62625.18775) < 1e-2
    assert abs(got["B"] - 500.5005) < 1e-3
    assert got["aref"] > 0.0
    k, b, tau = reference_gains((0.001, 1.0), SOLIMP, 0.001, refsafe=True)
    assert abs(tau - 0.002) < 1e-15
    assert b > 0.0 and k > 0.0
    try:
        reference_gains((-1.0, -1.0), SOLIMP, 0.001)
        raise AssertionError("direct solref is not the grasp contract")
    except ValueError:
        pass


def test_regularization_does_not_invent_inertia():
    imp, _ = impedance(SOLIMP, -0.001, 0.0)
    r = regularization(imp, 0.02)
    assert r > 0.0
    try:
        regularization(imp, None)
        raise AssertionError("missing diagApprox must stay missing")
    except ValueError:
        pass


def test_reconstruct_uses_the_declared_velocity_window_and_skips_gaps():
    samples = []
    for i in range(0, 80):
        t = 9.20 + i * 0.001
        dist = -0.0001
        samples.append(dict(t=t, contacts=[dict(id="a|obj", dist_m=dist, fn=12.0)]))
    # A second contact appears only at the end, so those samples are incomplete.
    samples[-1]["contacts"].append(dict(id="b|obj", dist_m=-0.0001, fn=12.0))
    out = reconstruct_window(samples, 0.001, CHAR_T0, CHAR_T1)
    assert out["n_used"] >= 30
    assert out["n_missing"] >= 1
    assert abs(out["rows"][0]["vel_mps"]) < 1e-12
    try:
        reconstruct_window([dict(t=9.2, contacts=[dict(id="a", fn=1.0)])], 0.001, 9.2, 9.3)
        raise AssertionError("a row without dist_m must fail")
    except ValueError:
        pass


def test_gain_is_through_origin_and_the_failing_row_is_not_the_fit():
    friction = _hold(40, 10.0, 2.0)
    fine = _hold(40, 10.0, 2.0)
    fail = _series([(20.0, 4.0)] * 20 + [(10.0, 2.0)] * 20)
    got = interpret_stored(friction, fine, fail, 0.0)
    assert got["survived"] == ("compliant_predicts",)
    assert abs(got["gain"] - 5.0) < 1e-9
    # Same passing rows, but the failure unloads without an aref change.
    fail_flat = _series([(20.0, 4.0)] * 20 + [(10.0, 4.0)] * 20)
    coupled = interpret_stored(friction, fine, fail_flat, 0.0)
    assert coupled["survived"] == ("coupled_response",)
    # The other passing row does not share the gain.
    fine_bad = _hold(40, 0.0, 2.0)
    rejected = interpret_stored(friction, fine_bad, fail, 0.0)
    assert rejected["survived"] == ("local_model_rejected",)
    assert interpret_stored(friction, fine, fail, 0.5)["survived"] == ("telemetry_insufficient",)
    short = interpret_stored(friction[:5], fine, fail, 0.0)
    assert short["survived"] == ("telemetry_insufficient",)
    small = _series([(10.0, 2.0)] * 20 + [(9.0, 2.0)] * 20)
    assert interpret_stored(friction, fine, small, 0.0)["survived"] == ("window_miss",)
    # A negative gain would fit this pair. It is rejected, not clamped.
    neg_f = _hold(40, 10.0, -2.0)
    neg_fine = _hold(40, 10.0, -2.0)
    neg_fail = _series([(20.0, -4.0)] * 20 + [(10.0, -2.0)] * 20)
    rejected_sign = interpret_stored(neg_f, neg_fine, neg_fail, 0.0)
    assert rejected_sign["survived"] == ("local_model_rejected",)
    assert rejected_sign["gain"] < 0.0


def test_half_millisecond_grid_finds_the_declared_window():
    samples = []
    for i in range(0, 400):
        t = round(9.20 + i * 0.0005, 6)
        samples.append(dict(t=t, contacts=[dict(id="a|obj", dist_m=-0.0001, fn=10.0)]))
    out = reconstruct_window(samples, 0.0005, 9.20, 9.36)
    assert out["n_window"] == 321
    assert out["n_missing"] == 40
    assert out["n_used"] == 281


def test_branches_withhold_force_claims_when_restore_fails():
    bad = interpret_branches(dict(fidelity_ok=False, per_contact=[], mean_decompression_norm=0.0))
    assert bad["survived"] == ("snapshot_unfaithful",)
    opposed = interpret_branches(dict(
        fidelity_ok=True, mean_decompression_norm=0.05, contacts_stable=True,
        per_contact=[dict(dfn=-8.0), dict(dfn=-7.0)],
        first_step_dt_n=0.1, horizon_dt_n=0.2, warm_n=0.0,
    ))
    assert "separation_confounded" in opposed["survived"]
    assert "local_contact_stiff" in opposed["survived"]
    soft = interpret_branches(dict(
        fidelity_ok=True, mean_decompression_norm=0.9, contacts_stable=True,
        per_contact=[dict(dfn=-0.2), dict(dfn=-0.1)],
        first_step_dt_n=3.0, horizon_dt_n=9.0, warm_n=0.0,
    ))
    assert soft["survived"] == ("local_contact_soft", "immediate_numerical")
    horizon = interpret_branches(dict(
        fidelity_ok=True, mean_decompression_norm=0.9, contacts_stable=True,
        per_contact=[dict(dfn=-2.0)],
        first_step_dt_n=0.2, horizon_dt_n=6.0, warm_n=0.0,
    ))
    assert horizon["survived"] == ("timestep_divergence",)
    quiet = interpret_branches(dict(
        fidelity_ok=True, mean_decompression_norm=0.9, contacts_stable=True,
        per_contact=[dict(dfn=-2.0)],
        first_step_dt_n=0.2, horizon_dt_n=0.4, warm_n=0.1,
    ))
    assert quiet["survived"] == ("unresolved",)


def test_live_mujoco_aref_matches_the_constraint():
    try:
        import mujoco
        import numpy as np
    except ImportError:
        return
    xml = """
    <mujoco>
      <option timestep="0.001" gravity="0 0 0" cone="pyramidal"/>
      <worldbody>
        <geom name="floor" type="plane" size="1 1 0.1" solref="0.004 1" solimp="0.99 0.999 0.001 0.5 2"/>
        <body pos="0 0 0.05">
          <freejoint/>
          <geom type="sphere" size="0.05" mass="0.2" condim="4" friction="0.8 0.003 0.0001"
                solref="0.004 1" solimp="0.99 0.999 0.001 0.5 2"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    d.qpos[2] = 0.0499
    d.qpos[3] = 1
    d.qvel[2] = -0.01
    mujoco.mj_forward(m, d)
    c = d.contact[0]
    adr = int(c.efc_address)
    assert adr >= 0
    assert int(d.nefc) == 2 * (int(c.dim) - 1)
    got = reference_acceleration(float(d.efc_pos[adr]), float(d.efc_vel[adr]), SOLREF, SOLIMP, 0.001)
    assert abs(got["aref"] - float(d.efc_aref[adr])) < 1e-8
    kb = np.array(d.efc_KBIP[adr])
    assert abs(got["K"] - float(kb[0])) < 1e-6
    assert abs(got["B"] - float(kb[1])) < 1e-6
    assert abs(got["imp"] - float(kb[2])) < 1e-8
    fv = np.zeros(6)
    mujoco.mj_contactForce(m, d, 0, fv)
    assert fv[0] > 0.0
    assert abs(fv[0] - float(d.efc_force[adr])) > 1e-6
    # Resultant versus one edge. R is available here and matches the formula.
    r = regularization(got["imp"], float(d.efc_diagApprox[adr]))
    assert abs(r - float(d.efc_R[adr])) < 1e-8
    from engine.contact_response import constraint_row, contact_edges
    row = constraint_row(d, adr)
    assert abs(row["vel_from_jacobian_mps"] - row["vel_mps"]) < 1e-8
    assert abs(row["aref"] - float(d.efc_aref[adr])) < 1e-8
    edges = contact_edges(m, d, 0)
    assert edges["active"] is True
    assert edges["nedge"] == int(d.nefc)
    assert abs(edges["normal"][2]) > 0.9
    assert len(edges["generalized_force"]) == int(m.nv)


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
