"""library17 (step 5 force + tool batch): each new behaviour passes on a dev seed, both do-nothing nulls fail, ranges draw inside bounds."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S

NEW = ("squeeze", "scoop", "regrasp")
BODY = {"regrasp": "toy_mobile_manip"}        # needs jaw roll; toy_arm has none (see test below)


@pytest.mark.parametrize("name", NEW)
def test_new_behaviour_verified_and_non_vacuous(name):
    r = vacuity(BODY.get(name, "toy_arm"), name)
    assert r["skill_ok"] and r["non_vacuous"] and r["verified"] and set(r["nulls"]) == set(NULLS), r


@pytest.mark.parametrize("name", NEW)
def test_new_behaviour_has_ranges(name):
    sk = S.get(name); assert sk.ranges
    for seed in (0, 3):
        p = S.generate(sk, seed)
        for k, rg in sk.ranges.items():
            if isinstance(rg, tuple): assert rg[0] <= p[k] <= rg[1]


def test_distinct_effects():
    effs = {(S.get(n).effect, S.get(n).contact_mode) for n in NEW}
    variant = lambda s, n: s == n or s.startswith(n + "_") or s.startswith("mm_" + n)  # form variants re-host the behaviour
    others = {(s.effect, s.contact_mode) for s in S.list_skills() if not any(variant(s.name, n) for n in NEW)}
    assert len(effs) == len(NEW) and not effs & others


def test_squeeze_needs_force_control():
    """The same plan with a plain position close (what lift_hold does) saturates the jaws and fails the band: the behaviour is
    the force regulation, not the lift."""
    from movement_law.runner import run_episode
    from movement_law.skills.library import PlanRunner
    from movement_law.skills.manip import Manip
    from movement_law.spec import load_body
    b = load_body("toy_arm")
    r = run_episode(b, "squeeze", controller_factory=lambda m, d, e: PlanRunner(Manip(b, m, d), e.controller.factory(m, d).plan))
    assert not r["ok"] and r["metrics"]["peak_grip_n"] > 2.0, r["metrics"]


def test_scoop_never_touches_the_ball():
    from movement_law.runner import run_episode
    r = run_episode("toy_arm", "scoop")
    assert r["ok"] and r["metrics"]["max_robot_touch_n"] == 0.0, r["metrics"]


def test_regrasp_refuses_without_jaw_roll():
    from movement_law.runner import run_episode
    r = run_episode("toy_arm", "regrasp")
    assert not r["ok"] and r.get("construction_error") and "no roll" in r["reasons"][0], r["reasons"]
