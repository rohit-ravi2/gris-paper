"""library28 (widened forms, arm): shelf_place passes on a dev seed, both do-nothing nulls fail, ranges draw inside bounds;
cross-body on the xArm7 (no toy body passes: see the parked register); a top-down place meets the ceiling and fails."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law.runner import run_episode
from movement_law import skills as S

NEW = ("shelf_place",)


@pytest.mark.parametrize("name", NEW)
def test_new_behaviour_verified_and_non_vacuous(name):
    r = vacuity("franka_emika_panda", name)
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
    variant = lambda s, n: s == n or s.startswith(n + "_") or s.startswith("mm_" + n)
    others = {(s.effect, s.contact_mode) for s in S.list_skills() if not any(variant(s.name, n) for n in NEW)}
    assert len(effs) == len(NEW) and not effs & others


def test_in_catalog():
    from movement_law.skills import catalog as C
    assert any(r[0] == n for r in C.T for n in NEW)


def test_on_xarm7():
    r = run_episode("ufactory_xarm7", "shelf_place"); assert r["ok"], r["reasons"]


def test_top_down_place_fails():
    r = run_episode("franka_emika_panda", "shelf_place", params=dict(route="top")); assert not r["ok"], r["metrics"]
    assert r["metrics"]["inside"] is False
