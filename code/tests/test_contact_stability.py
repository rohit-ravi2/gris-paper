"""Analytical contact-margin checks. No MuJoCo. Run: python3 tests/test_contact_stability.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.contact_stability import (
    classify_contacts, classify_transition, diagnose_retention, event_timeline, hand_frame_slip,
    interpret_transition, margin, retention_windows, update_loss_streak, world_displacement,
)


def test_probe_onset_sits_on_the_pyramidal_limit():
    # The p3_hold probe slid at Ft/N 0.2667 for mu 0.8 and condim 4.
    # The stick limit is mu/(condim-1) = 0.2666..., so the margin at onset is about zero.
    limit = 0.8 / 3
    assert abs(margin(2.0, limit * 2.0, 0.8, 4) ) < 1e-9
    assert margin(2.0, 0.035, 0.8, 4) > 0


def test_coulomb_is_optimistic_for_the_condim4_contract():
    # Ft/N = 0.5 is inside mu=0.8 and outside mu/3.
    row = classify_contacts([dict(fn=2.0, ft=1.0)], mu=0.8, condim=4)
    assert row["status"] == "insufficient_wrench"
    assert row["coulomb_disagrees"] is True
    assert row["approximate"] is True


def test_summed_force_hides_one_sliding_contact():
    contacts = [dict(fn=1.0, ft=0.5), dict(fn=17.0, ft=0.1)]
    row = classify_contacts(contacts, mu=0.64, condim=4)
    assert row["summed_stick_margin"] > 0
    assert row["summed_hides_a_violation"] is True
    assert row["status"] == "insufficient_wrench"


def test_missing_contact_is_not_a_wrench():
    row = classify_contacts([], mu=0.8, condim=4)
    assert row["status"] == "no_contact"
    assert "does not apply" in row["reason"]


def test_saturation_is_separate_from_a_feasible_margin():
    inside = classify_contacts([dict(fn=9.0, ft=1.0)], mu=0.8, condim=4, actuator_at_limit=True)
    outside = classify_contacts([dict(fn=2.0, ft=1.0)], mu=0.8, condim=4, actuator_at_limit=True)
    assert inside["status"] == "actuator_saturation"
    assert inside["per_contact"][0]["stick_margin"] > 0
    assert outside["status"] == "actuator_saturation"
    assert outside["per_contact"][0]["stick_margin"] < 0


def test_carried_object_is_not_in_grasp_slip():
    # The hand moves the object 31 mm in the world. The hand-frame delta stays at zero.
    assert abs(world_displacement((0.31, 0.0, 0.64), (0.0, 0.0, 0.64)) - 0.31) < 1e-12
    slip = hand_frame_slip((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert slip["tangent_m"] == 0.0
    assert slip["separation_m"] == 0.0


def test_tangent_is_orthogonal_to_the_contact_normal():
    slip = hand_frame_slip((0.003, 0.004, 0.020), (0.0, 0.0, 2.0))
    assert abs(slip["separation_m"] - 0.020) < 1e-12
    assert abs(slip["tangent_m"] - 0.005) < 1e-12


def test_one_empty_sample_is_not_contact_loss():
    streak, lost = update_loss_streak(0, 0)
    assert streak == 1 and lost is False
    streak, lost = update_loss_streak(0, streak)
    assert streak == 2 and lost is True
    streak, lost = update_loss_streak(1, streak)
    assert streak == 0 and lost is False
    try:
        update_loss_streak(0, 0, samples=1)
        raise AssertionError("a one-sample loss rule must be rejected")
    except ValueError:
        pass


def test_quiet_hold_and_shake_stay_separate():
    row = retention_windows(0.00006, 0.0065, True, 9.72, 8.7)
    assert row["quiet_pass"] is True
    assert row["shake_pass"] is False
    assert row["both_pass"] is False
    early = retention_windows(0.006, 0.006, True, 7.0, 8.7)
    assert early["quiet_pass"] is False


def test_positive_margin_plus_slip_is_not_a_wrench_failure():
    # Margin at mu 0.8, condim 4, N=10, Ft=1 is positive (limit 2.67). The object still slid.
    row = diagnose_retention([dict(fn=10.0, ft=1.0)], 0.8, 4, tangent_m=0.002, contact_lost=False)
    assert "wrench_not_realized" in row["labels"]
    assert "approximation_invalid" in row["labels"]
    assert "insufficient_wrench" not in row["labels"]
    assert row["certifies"] is False


def test_outside_the_stick_limit_is_an_insufficient_wrench():
    row = diagnose_retention([dict(fn=2.0, ft=1.0)], 0.8, 4, tangent_m=0.006, contact_lost=False)
    assert "insufficient_wrench" in row["labels"]
    assert any("Coulomb" in n for n in row["notes"])


def test_missing_contact_is_not_called_a_friction_failure():
    row = diagnose_retention([], 0.8, 4, tangent_m=0.010, contact_lost=True)
    assert row["labels"] == ["no_contact"]
    assert "insufficient_wrench" not in row["labels"]


def test_saturation_topology_delay_and_timestep_stay_visible():
    row = diagnose_retention(
        [dict(fn=9.0, ft=1.0)], 0.8, 4, tangent_m=0.0, contact_lost=False,
        actuator_at_limit=True, n_contacts_prev=2, command_lag_s=0.08, timesteps_disagree=True,
    )
    for name in ("wrench_available", "actuator_saturation", "topology_change", "tracking_delay", "timestep_disagreement"):
        assert name in row["labels"]
    assert row["certifies"] is False
    assert any("not certification" in n for n in row["notes"])


def test_a_missing_normal_is_rejected():
    try:
        hand_frame_slip((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        raise AssertionError("a zero normal must fail")
    except ValueError:
        pass


def test_negative_friction_is_rejected():
    try:
        margin(1.0, 0.1, -0.2, 4)
        raise AssertionError("negative friction must fail")
    except ValueError:
        pass


def _loaded(t, fn, **extra):
    row = dict(t=t, fn=fn, contacts=[dict(id="a", fn=fn / 2.0, ft=0.2), dict(id="b", fn=fn / 2.0, ft=0.2)])
    row.update(extra)
    return row


def test_published_normal_drop_is_detected_and_the_friction_dip_is_not():
    # Numbers from the stored 1 ms traces. The friction cell dips and recovers.
    # The combined cell falls by about a third and stays down. Sample period is 0.1 s.
    p3 = [
        _loaded(9.2, 24.307), _loaded(9.3, 25.275), _loaded(9.4, 16.865), _loaded(9.5, 16.488),
    ]
    friction = [
        _loaded(9.2, 24.259), _loaded(9.3, 25.160), _loaded(9.4, 22.394),
        _loaded(9.5, 23.248), _loaded(9.6, 26.300),
    ]
    fail = event_timeline(p3, sample_dt=0.1)
    twin = event_timeline(friction, sample_dt=0.1)
    assert fail["events"]["force_reduction"] == 9.4
    assert twin["events"]["force_reduction"] is None


def test_a_five_percent_wiggle_and_a_one_sample_dip_are_not_a_collapse():
    wiggle = [_loaded(t, 20.0 + (0.5 if i % 2 else -0.5)) for i, t in enumerate((1.0, 1.1, 1.2, 1.3))]
    assert event_timeline(wiggle, 0.1)["events"]["force_reduction"] is None
    dip = [_loaded(1.0, 25.0), _loaded(1.1, 10.0), _loaded(1.2, 24.0), _loaded(1.3, 24.0)]
    assert event_timeline(dip, 0.1)["events"]["force_reduction"] is None


def test_event_order_uses_time_at_both_sample_periods():
    def rows(dt):
        return [
            _loaded(0.0, 20.0, tangent_m=0.0, point_shift=0.0),
            _loaded(dt, 20.0, tangent_m=0.0, point_shift=0.0),
            _loaded(2 * dt, 20.0, tangent_m=0.0006, point_shift=0.003),
            _loaded(3 * dt, 20.0, tangent_m=0.0007, point_shift=0.003),
            _loaded(4 * dt, 12.0, tangent_m=0.001, point_shift=0.003),
            _loaded(5 * dt, 12.0, tangent_m=0.001, point_shift=0.003),
        ]
    for dt in (0.001, 0.0005):
        samples = []
        for row in rows(dt):
            shift = row.pop("point_shift")
            for c in row["contacts"]:
                c["point"] = (shift, 0.0, 0.0)
                c["normal"] = (0.0, 0.0, 1.0)
            samples.append(row)
        ev = event_timeline(samples, sample_dt=dt)["events"]
        assert ev["contact_migration"] == 2 * dt
        assert ev["force_reduction"] == 4 * dt
        assert ev["contact_migration"] < ev["force_reduction"]


def test_empty_switching_and_unsorted_samples():
    assert event_timeline([], 0.001)["notes"] == ["empty"]
    blink = [
        _loaded(0.0, 10.0),
        dict(t=0.01, fn=0.0, contacts=[]),
        _loaded(0.02, 10.0),
        _loaded(0.03, 10.0),
    ]
    # Rewrite ids for the blink sample's neighbors. One empty sample is not loss.
    assert event_timeline(blink, 0.01)["events"]["contact_loss"] is None
    switching = []
    for i, t in enumerate((0.0, 0.01, 0.02, 0.03, 0.04)):
        ident = "a" if i % 2 == 0 else "b"
        switching.append(dict(t=t, contacts=[dict(id=ident, fn=10.0, ft=1.0)]))
    switched = event_timeline(switching, 0.01)
    assert switched["events"]["contact_loss"] is None
    assert any("chatter" in n for n in switched["notes"])
    try:
        event_timeline([_loaded(1.0, 1.0), _loaded(0.5, 1.0)], 0.1)
        raise AssertionError("unsorted samples must fail")
    except ValueError:
        pass


def test_migration_before_the_drop_supports_geometry_when_the_twin_stays_put():
    def scenario(migrate):
        rows = []
        for i, t in enumerate((9.2, 9.25, 9.3, 9.35, 9.4, 9.45)):
            fn = 25.0 if t < 9.4 else 15.0
            shift = 0.004 if migrate and t >= 9.3 else 0.0
            row = _loaded(t, fn, tangent_m=0.0006 if t >= 9.4 else 0.0, pad_err_m=0.004, niter=11)
            for c in row["contacts"]:
                c["point"] = (shift, 0.0, 0.0)
                c["normal"] = (0.0, 0.0, 1.0)
            rows.append(row)
        return event_timeline(rows, sample_dt=0.05)
    fail = scenario(True)
    twin = scenario(False)
    got = classify_transition(fail, twin)
    assert got["status"]["H1_geometric"] == "supported"
    assert got["status"]["H2_tracking"] == "falsified"
    assert got["status"]["H3_redistribution"] == "falsified"
    assert got["status"]["H4_numerical"] == "falsified"
    assert got["status"]["H5_coupled"] == "not_tested"
    # Same migration on the twin is not a discriminator.
    shared = classify_transition(fail, scenario(True))
    assert shared["status"]["H1_geometric"] == "inconclusive"
    # Force drop with no earlier migration falsifies geometry.
    late = scenario(False)
    # Plant a migration after the drop by editing a copy of the failing events.
    follow = scenario(False)
    follow["events"]["contact_migration"] = 9.5
    follow["unavailable"] = [u for u in follow["unavailable"] if u != "contact_migration"]
    assert classify_transition(follow, twin)["status"]["H1_geometric"] == "falsified"


def test_a_tied_sample_does_not_invent_an_order():
    rows = [_loaded(9.3, 25.0, tangent_m=0.0), _loaded(9.4, 15.0, tangent_m=0.001), _loaded(9.5, 14.0, tangent_m=0.001)]
    for row in rows:
        for c in row["contacts"]:
            c["point"] = (0.0, 0.0, 0.0)
    # Migration and the drop share the 9.4 sample, so the order is unresolved at 0.1 s.
    rows[1]["contacts"][0]["point"] = (0.003, 0.0, 0.0)
    rows[2]["contacts"][0]["point"] = (0.003, 0.0, 0.0)
    fail = event_timeline(rows, sample_dt=0.1)
    twin = event_timeline([
        _loaded(9.3, 25.0), _loaded(9.4, 24.0), _loaded(9.5, 24.0),
    ], sample_dt=0.1)
    assert fail["events"]["force_reduction"] == 9.4
    assert fail["events"]["contact_migration"] == 9.4
    assert classify_transition(fail, twin)["status"]["H1_geometric"] == "inconclusive"


def test_tracking_growth_before_the_drop_supports_the_actuator_hypothesis():
    rows = []
    for t, fn, pad in ((9.2, 25.0, 0.004), (9.25, 25.0, 0.004), (9.3, 25.0, 0.006), (9.35, 25.0, 0.006),
                       (9.4, 15.0, 0.006), (9.45, 15.0, 0.006)):
        rows.append(_loaded(t, fn, pad_err_m=pad, joint_err_rad=0.0))
    fail = event_timeline(rows, 0.05)
    twin_rows = [_loaded(t, 25.0, pad_err_m=0.004, joint_err_rad=0.0) for t in (9.2, 9.25, 9.3, 9.35, 9.4, 9.45)]
    twin = event_timeline(twin_rows, 0.05)
    # The twin has no force reduction, so classify needs a force time on the failure only.
    assert fail["events"]["tracking_growth"] == 9.3
    assert fail["events"]["force_reduction"] == 9.4
    got = classify_transition(fail, twin)
    assert got["status"]["H2_tracking"] == "supported"
    assert got["status"]["H1_geometric"] == "inconclusive"  # points were not measured


def _obs_row(ok, lost, loss_t, mass, mu, intact=0.001):
    events = [] if loss_t is None else [dict(kind="contact_loss", t=loss_t)]
    return dict(ok=ok, measure=dict(
        contact_lost=lost, intact_tangent_m=intact, obj_mass=mass, obj_mu=mu, events=events,
    ))


def _matching_rows():
    fail = _obs_row(False, True, 9.72, 0.00625, 0.64, intact=0.0065)
    twin = _obs_row(True, False, None, 0.005, 0.64)
    fine = _obs_row(True, False, None, 0.00625, 0.64)
    return fail, twin, fine


def _lead_timelines():
    fail_rows = []
    for t, fn, shift in (
        (9.20, 25.0, 0.0), (9.25, 25.0, 0.0), (9.30, 25.0, 0.004), (9.35, 25.0, 0.004),
        (9.40, 15.0, 0.004), (9.45, 15.0, 0.004),
    ):
        row = _loaded(t, fn, tangent_m=0.0, pad_err_m=0.0, joint_err_rad=0.0, niter=11)
        for c in row["contacts"]:
            c["point"] = (shift, 0.0, 0.0)
            c["normal"] = (0.0, 0.0, 1.0)
        fail_rows.append(row)
    twin_rows = []
    for t in (9.20, 9.25, 9.30, 9.35, 9.40, 9.45):
        row = _loaded(t, 25.0, tangent_m=0.0, pad_err_m=0.0, joint_err_rad=0.0, niter=11)
        for c in row["contacts"]:
            c["point"] = (0.0, 0.0, 0.0)
            c["normal"] = (0.0, 0.0, 1.0)
        twin_rows.append(row)
    return event_timeline(fail_rows, 0.05), event_timeline(twin_rows, 0.05)


def test_transition_names_a_geometric_lead_only_when_the_stored_gates_match():
    fail, twin, fine = _matching_rows()
    fail_tl, twin_tl = _lead_timelines()
    got = interpret_transition(fail, twin, fine, fail_tl, twin_tl)
    assert got["survived"] == ["geometric_leads"]
    assert "order_unresolved" not in got["survived"]
    assert got["status"]["H5_coupled"] == "not_tested"


def test_a_plant_or_gate_mismatch_blocks_the_ordering_claim():
    fail, twin, fine = _matching_rows()
    fail_tl, twin_tl = _lead_timelines()
    fail["measure"]["obj_mass"] = 0.005
    planted = interpret_transition(fail, twin, fine, fail_tl, twin_tl)
    assert planted["survived"] == ["plant_mismatch"]
    assert planted["status"] is None
    fail, twin, fine = _matching_rows()
    fail["measure"]["events"] = [dict(kind="contact_loss", t=9.00)]
    early = interpret_transition(fail, twin, fine, fail_tl, twin_tl)
    assert early["survived"] == ["control_changed"]
    fail, twin, fine = _matching_rows()
    twin["ok"] = False
    twin["measure"]["contact_lost"] = True
    other = interpret_transition(fail, twin, fine, fail_tl, twin_tl)
    assert other["survived"] == ["control_changed"]
    fail, twin, fine = _matching_rows()
    fine["measure"]["intact_tangent_m"] = 0.005
    edge = interpret_transition(fail, twin, fine, fail_tl, twin_tl)
    assert edge["survived"] == ["control_changed"]


def test_loss_time_tolerance_is_0_15_s_and_an_absent_drop_is_not_an_order():
    fail, twin, fine = _matching_rows()
    fail["measure"]["events"] = [dict(kind="contact_loss", t=9.72 + 0.15)]
    fail_tl, twin_tl = _lead_timelines()
    assert "control_changed" not in interpret_transition(fail, twin, fine, fail_tl, twin_tl)["survived"]
    fail["measure"]["events"] = [dict(kind="contact_loss", t=9.72 + 0.15 + 1e-4)]
    assert interpret_transition(fail, twin, fine, fail_tl, twin_tl)["survived"] == ["control_changed"]
    fail, twin, fine = _matching_rows()
    flat = event_timeline([
        _loaded(9.2, 25.0), _loaded(9.3, 25.0), _loaded(9.4, 24.5),
    ], 0.1)
    quiet = event_timeline([
        _loaded(9.2, 25.0), _loaded(9.3, 25.0), _loaded(9.4, 25.0),
    ], 0.1)
    missing = interpret_transition(fail, twin, fine, flat, quiet)
    assert missing["survived"] == ["drop_not_reproduced"]
    assert "H5" not in " ".join(missing["survived"])


def test_no_discriminating_lead_is_order_unresolved():
    fail, twin, fine = _matching_rows()
    rows = []
    for t, fn in ((9.2, 25.0), (9.3, 25.0), (9.4, 15.0), (9.5, 15.0)):
        row = _loaded(t, fn, tangent_m=0.0, pad_err_m=0.0, joint_err_rad=0.0, niter=11)
        for c in row["contacts"]:
            c["point"] = (0.0, 0.0, 0.0)
            c["normal"] = (0.0, 0.0, 1.0)
        rows.append(row)
    # Migration after the drop falsifies geometry. The twin has no migration.
    rows[3]["contacts"][0]["point"] = (0.004, 0.0, 0.0)
    fail_tl = event_timeline(rows, 0.1)
    twin_rows = []
    for t in (9.2, 9.3, 9.4, 9.5):
        row = _loaded(t, 25.0, tangent_m=0.0, pad_err_m=0.0, joint_err_rad=0.0, niter=11)
        for c in row["contacts"]:
            c["point"] = (0.0, 0.0, 0.0)
            c["normal"] = (0.0, 0.0, 1.0)
        twin_rows.append(row)
    twin_tl = event_timeline(twin_rows, 0.1)
    got = interpret_transition(fail, twin, fine, fail_tl, twin_tl)
    assert got["status"]["H1_geometric"] == "falsified"
    assert got["survived"] == ["order_unresolved"]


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
