"""library21 (legged stance, engineering only): kick_object passes on a dev seed, both do-nothing nulls fail, ranges draw inside
bounds; cross-body on Go2; the same motion done slowly (a push that keeps contact) fails the goal; ANYmal C refuses at construction."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law.runner import run_episode
from movement_law import skills as S

NEW = ("kick_object",)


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


def test_kick_on_go2():
    r = run_episode("unitree_go2", "kick_object"); assert r["ok"] and r["metrics"]["kick_range_m"] > r["episode_info"]["r_min"], r["metrics"]


def test_slow_sweep_is_a_push_not_a_kick():
    r = run_episode("toy_quad", "kick_object", params=dict(kick_s=1.2))
    assert not r["ok"] and r["metrics"]["kick_range_m"] < r["episode_info"]["r_min"], r["metrics"]


def test_anymal_refuses():
    r = run_episode("anybotics_anymal_c", "kick_object"); assert not r["ok"] and "construction failed" in r["reasons"][0], r["reasons"]
