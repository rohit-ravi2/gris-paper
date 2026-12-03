"""library35 (strict-keep behaviour, arm): damp_swing passes on a dev seed on the toy arm, Franka and vx300s, both do-nothing nulls
fail, ranges draw inside bounds, its (effect, contact mode) pair is new, and a bob held still (touched) is not passed."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S
from movement_law.runner import run_episode

BODIES = {"damp_swing": ("toy_arm", "franka_emika_panda", "trossen_vx300s")}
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


def _judge(hist, peak0):
    from movement_law import goals as G
    g = G.SwingDamped(obj="pend", joint="pend_hinge", amp0_min=0.24, start_s=1.5, eps=0.02, hold_s=1.5); g.reset(); g.h = hist; g.peak0 = peak0
    class D: time = hist[-1][0]
    return g.evaluate(None, D, None)


def test_held_still_is_not_passed():
    """at rest is not enough: a bob held still by the robot (touched) fails; the same rest released passes; a bob that never
    swung fails"""
    ts = [i * 0.01 for i in range(1001)]
    assert not _judge([(t, 0.001, True) for t in ts], 0.3)[0]
    assert _judge([(t, 0.001, False) for t in ts], 0.3)[0]
    assert not _judge([(t, 0.001, False) for t in ts], 0.05)[0]
