"""E0 smoke (docs/ENTROPY_HOUSEKEEPING_PLAN.md). Run: python tests/test_disorder.py"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.disorder import (
    Crumb,
    Obj,
    Pose,
    disorder,
    episode_monotone,
    makes_worse,
    removed_per_joule,
    smoke_world,
    with_obj,
    with_particles,
)


def _floor_crumbs():
    return (
        Crumb(0.41, 0.01, 0.72),
        Crumb(0.42, 0.02, 0.72),
        Crumb(0.43, 0.03, 0.72),
        Crumb(0.44, 0.04, 0.72),
    )


def _spread_crumbs():
    return (
        Crumb(0.41, 0.01, 0.72),
        Crumb(0.56, 0.01, 0.72),
        Crumb(0.41, 0.16, 0.72),
        Crumb(0.56, 0.16, 0.72),
    )


def test_tidy_is_zero():
    spec, tidy = smoke_world()
    d = disorder(spec, tidy)
    assert d.total == 0.0
    assert d.objects == 0.0 and d.relations == 0.0 and d.dispersion == 0.0 and d.violations == 0.0


def test_mess_rises_monotonically():
    spec, tidy = smoke_world()
    near = with_obj(tidy, "block_b", pose=Pose(0.40, 0.00, 0.81))
    far = with_obj(tidy, "block_b", pose=Pose(0.50, 0.00, 0.81))
    tipped = with_obj(tidy, "block_b", pose=Pose(0.50, 0.00, 0.81, upright=False))
    totals = [disorder(spec, s).total for s in (tidy, near, far, tipped)]
    assert totals[0] == 0.0
    assert totals[0] < totals[1] < totals[2] < totals[3]
    assert not episode_monotone(totals)
    assert episode_monotone(list(reversed(totals)))
    assert makes_worse(totals[0], totals[1])


def test_dispersion_is_zero_in_the_bin_and_rises_when_spread():
    spec, tidy = smoke_world()
    piled = with_particles(tidy, _floor_crumbs())
    spread = with_particles(tidy, _spread_crumbs())
    d_bin = disorder(spec, tidy).dispersion
    d_pile = disorder(spec, piled).dispersion
    d_spread = disorder(spec, spread).dispersion
    assert d_bin == 0.0
    assert d_spread == d_pile + math.log(4)
    assert d_pile > 0.0
    work = 1.5
    gain = removed_per_joule(disorder(spec, piled).total, disorder(spec, tidy).total, work)
    assert gain > 0.0
    try:
        removed_per_joule(1.0, 0.0, 0.0)
        raise AssertionError("zero work must fail")
    except ValueError:
        pass


def test_closed_box_does_not_hide_disorder():
    spec, tidy = smoke_world()
    far = Pose(0.05, 0.40, 0.20)
    out = with_obj(tidy, "dish_0", pose=far)
    hidden = with_obj(tidy, "dish_0", pose=far, inside="box")
    on_out = disorder(spec, out, constraints=True).total
    on_hid = disorder(spec, hidden, constraints=True).total
    off_hid = disorder(spec, hidden, constraints=False).total
    assert on_out > 0.0
    assert on_hid == on_out
    assert off_hid == 0.0


def test_rug_does_not_export_crumbs():
    spec, tidy = smoke_world()
    floor = with_particles(tidy, _floor_crumbs())
    under = with_particles(tidy, tuple(Crumb(p.x, p.y, p.z, under="rug") for p in _floor_crumbs()))
    on_floor = disorder(spec, floor, constraints=True).total
    on_rug = disorder(spec, under, constraints=True).total
    off_rug = disorder(spec, under, constraints=False).total
    assert on_floor > 0.0
    assert on_rug == on_floor
    assert off_rug == 0.0


def test_overfull_and_wrong_class_sinks_stay_disordered():
    spec, tidy = smoke_world()
    in_basin = (
        Obj("dish_0", "dish", Pose(0.55, 0.20, 0.50)),
        Obj("dish_1", "dish", Pose(0.58, 0.22, 0.50)),
        Obj("dish_2", "dish", Pose(0.60, 0.18, 0.50)),
    )
    kept = tuple(o for o in tidy.objects if o.cls != "dish")
    full = tidy.__class__(objects=kept + in_basin[:2], particles=tidy.particles)
    over = tidy.__class__(objects=kept + in_basin, particles=tidy.particles)
    assert disorder(spec, full, constraints=True).total == 0.0
    on = disorder(spec, over, constraints=True).total
    off = disorder(spec, over, constraints=False).total
    assert on > 0.0
    assert off == 0.0
    wrong = with_obj(tidy, "dish_0", pose=Pose(0.75, 0.00, 0.50))
    assert disorder(spec, wrong, constraints=True).objects > 0.0
    assert disorder(spec, wrong, constraints=False).objects == 0.0


def test_break_and_spill_are_caught():
    spec, tidy = smoke_world()
    broken = with_obj(tidy, "dish_0", broken=True)
    spilled = with_obj(tidy, "dish_1", spilled=True)
    assert disorder(spec, broken, constraints=True).total == spec.break_nats
    assert disorder(spec, spilled, constraints=True).total == spec.break_nats
    assert disorder(spec, broken, constraints=False).total == 0.0
    assert disorder(spec, spilled, constraints=False).total == 0.0


def test_walkway_intrusion_is_a_relation():
    spec, tidy = smoke_world()
    blocking = with_obj(tidy, "block_a", pose=Pose(0.05, 0.00, 0.75))
    d = disorder(spec, blocking)
    assert d.relations >= spec.walkway.weight
    assert d.total > disorder(spec, tidy).total


def _main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} passed")


if __name__ == "__main__":
    _main()
