"""library31 (new distinct behaviour, dual_arm): bimanual_rotate passes on a dev seed on the toy dual arm and on ALOHA, both
do-nothing nulls fail, ranges draw inside bounds, its (effect, contact mode) pair is new."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S

BODIES = {"bimanual_rotate": ("toy_dual_arm", "aloha")}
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
