"""library19 (legged whole-body batch 2, engineering only): foot_push passes on a dev seed, both do-nothing nulls fail, ranges draw inside bounds;
cross-body regressions: the legged batch runs on real Menagerie quadrupeds, including one that faces -x (ANYmal C)."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law.runner import run_episode
from movement_law import skills as S

NEW = ("foot_push",)


@pytest.mark.parametrize("name", NEW)
def test_new_behaviour_verified_and_non_vacuous(name):
    r = vacuity("toy_quad", name)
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


@pytest.mark.parametrize("body,skill", [("unitree_go2", "foot_push"), ("unitree_go2", "sit_down"),
                                        ("anybotics_anymal_c", "sit_down"), ("anybotics_anymal_c", "stand_up")])
def test_cross_body(body, skill):
    r = run_episode(body, skill); assert r["ok"], r.get("failures")


def test_sit_lowers_the_rear_on_a_minus_x_facing_body():
    """ANYmal C's base faces world -x; the sit search must lower its hind end, not bow forward."""
    r = run_episode("anybotics_anymal_c", "sit_down"); assert r["ok"] and r["metrics"]["rear_down_rad"] > 0.15, r["metrics"]
