"""library34 (strict-keep behaviour, arm): pump_swing passes on a dev seed on the toy arm, Franka and vx300s, both do-nothing nulls
fail, ranges draw inside bounds, its (effect, contact mode) pair is new, and touching the bob all the time is not passed."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S
from movement_law.runner import run_episode

BODIES = {"pump_swing": ("toy_arm", "franka_emika_panda", "trossen_vx300s")}
NEW = tuple(BODIES)


@pytest.mark.parametrize("name,body", [(n, b) for n, bs in BODIES.items() for b in bs])
def test_new_behaviour_verified_and_non_vacuous(name, body):
    r = vacuity(body, name)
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
    others = {(s.effect, s.contact_mode) for s in S.list_skills() if s.name not in NEW}
    assert len(effs) == len(NEW) and not effs & others


def test_constant_contact_is_not_passed():
    """the end state is a FREE swing, not a motion driven by the robot: a pump that never retreats (it pushes on every phase and
    never stops) keeps touching the bob and must fail the touch limit"""
    r = run_episode("toy_arm", "pump_swing", params={"amp_tau": 1e-6, "stop_ratio": 1e3, "end_frac": 50.0, "v_eps": 1e3})
    assert not r["ok"], r.get("metrics")
