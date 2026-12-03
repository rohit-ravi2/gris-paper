"""library20 (dynamic capture, arm form): catch_object passes on a dev seed, both do-nothing nulls fail, ranges draw inside
bounds; cross-body on Franka (tendon jaws, palm 10 cm above the pads); a late close drops the cube (the timing is load-bearing)."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law.runner import run_episode
from movement_law import skills as S

NEW = ("catch_object",)


@pytest.mark.parametrize("name", NEW)
def test_new_behaviour_verified_and_non_vacuous(name):
    r = vacuity("toy_arm", name)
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


def test_catch_on_franka():
    r = run_episode("franka_emika_panda", "catch_object"); i = r["episode_info"]
    assert r["ok"] and r["metrics"]["pre_launch_touch_n"] == 0.0 and r["metrics"]["flight_peak_speed"] > 1.0, r["metrics"]
    assert 0.03 < i["jaw_close_s"] < 0.3, i            # measured in the rehearsal, not declared


def test_late_close_drops_it():
    r = run_episode("toy_arm", "catch_object", params=dict(close_lead_s=-0.25))
    assert not r["ok"] and r["metrics"]["world_touch_t"] is not None, r["metrics"]
