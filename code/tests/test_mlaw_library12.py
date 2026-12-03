"""library12 (step 5 batch 2): each new behaviour passes on a dev seed, both do-nothing nulls fail, ranges draw inside bounds."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S

NEW = ("pivot_object", "hook_pull", "open_door", "balance_object")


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
    variant = lambda s, n: s == n or s.startswith(n + "_") or s.startswith("mm_" + n)      # form variants re-host the behaviour
    others = {(s.effect, s.contact_mode) for s in S.list_skills() if not any(variant(s.name, n) for n in NEW)}
    assert len(effs) == len(NEW) and not effs & others


def test_tray_scene_object():
    from movement_law.scene import Scene
    from movement_law.spec import load_body
    sc = Scene(load_body("toy_arm")).add_tray("tray", (0.4, 0.0, 0.002), (0.05, 0.05))
    m = sc.compile(); assert "tray" in sc.objects() and m.nbody >= 2
