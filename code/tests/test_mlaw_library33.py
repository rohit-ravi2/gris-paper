"""library33 (new distinct behaviour, arm): wall_lift passes on a dev seed on the toy arm and on Franka, both do-nothing nulls
fail, ranges draw inside bounds, its (effect, contact mode) pair is new, and a sticky wall (no friction margin) is not passed."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S
from movement_law.runner import run_episode

BODIES = {"wall_lift": ("toy_arm", "franka_emika_panda")}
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


def test_sticky_wall_is_not_passed():
    """the goal needs the box held by the effector against a slippery wall: with wall friction as high as the effector's the
    skill must fail (toy) or refuse to build (no lift margin), never pass"""
    for body in ("toy_arm", "franka_emika_panda"):
        r = run_episode(body, "wall_lift", params={"mu_wall": 1.0})
        assert not r["ok"], (body, r.get("metrics"), r.get("reasons"))
