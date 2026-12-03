"""library36 (strict-keep behaviour, arm): spin_up passes on a dev seed on the toy arm, Franka and vx300s, both do-nothing nulls fail,
ranges draw inside bounds, its (effect, contact mode) pair is new, and a bar that is turned to an angle and left, or carried round
while touched, is not passed."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S
from movement_law.runner import run_episode

BODIES = {"spin_up": ("toy_arm", "franka_emika_panda", "trossen_vx300s")}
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


def _judge(hist):
    from movement_law import goals as G
    g = G.SpinRate(obj="spin", joint="spin_hinge", rate=2.0, window_s=2.0, touch_frac=0.3); g.reset(); g.h = hist
    class D: time = hist[-1][0]
    return g.evaluate(None, D, None)


def test_angle_or_carried_is_not_passed():
    """a sustained free rate passes; a bar turned to an angle and left (constant angle) fails; the same rate while held fails"""
    ts = [i * 0.01 for i in range(1001)]
    assert _judge([(t, 3.0 * t, False) for t in ts])[0]
    assert not _judge([(t, min(3.0 * t, 2.0), False) for t in ts])[0]
    assert not _judge([(t, 3.0 * t, True) for t in ts])[0]
