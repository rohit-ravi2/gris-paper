"""library22 (legged whole-body, engineering only): jump passes on a dev seed, both do-nothing nulls fail, ranges draw inside
bounds; cross-body on Go2; a slow extension (stand tall) never leaves the ground; ANYmal C refuses (cannot extend feet-fixed)."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law.runner import run_episode
from movement_law import skills as S

NEW = ("jump",)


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


def test_jump_on_go2():
    r = run_episode("unitree_go2", "jump"); assert r["ok"] and r["metrics"]["flight_s"] >= 0.06, r["metrics"]


def test_slow_extension_never_flies():
    r = run_episode("toy_quad", "jump", params=dict(push_s=0.8)); assert not r["ok"] and r["metrics"]["flight_s"] < 0.06, r["metrics"]


def test_anymal_refuses():
    r = run_episode("anybotics_anymal_c", "jump"); assert not r["ok"] and "construction failed" in r["reasons"][0], r["reasons"]
