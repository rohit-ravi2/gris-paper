"""library18 (step 5 legged whole-body batch, engineering only): each new behaviour passes on a dev seed, both do-nothing nulls fail, ranges draw inside bounds."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S

NEW = ("sit_down", "stand_up")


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
    variant = lambda s, n: s == n or s.startswith(n + "_") or s.startswith("mm_" + n)  # form variants re-host the behaviour
    others = {(s.effect, s.contact_mode) for s in S.list_skills() if not any(variant(s.name, n) for n in NEW)}
    assert len(effs) == len(NEW) and not effs & others


def test_crouch_is_not_a_sit():
    """Lowering level with the feet in place (crouch) carries nothing on the seat: the sit goal is a different effect."""
    from movement_law.runner import run_episode
    from movement_law import goals as G
    r = run_episode("toy_quad", "crouch"); assert r["ok"]
    sk = S.get("sit_down"); ep = sk.episode(__import__("movement_law.spec", fromlist=["load_body"]).load_body("toy_quad"), None, dt=1e-3, seed=0, perturbation="nominal")
    assert isinstance(ep.goal, G.Sitting) and ep.goal.params["load_frac"] > 0.1


def test_stand_up_starts_seated():
    from movement_law.runner import run_episode
    r = run_episode("toy_quad", "stand_up"); i = r["episode_info"]
    assert r["ok"] and i["seat_com_z"] < i["stand_com_z"] - 0.03, i
