"""library30 (new distinct behaviours, widened forms): each passes on a dev seed on a toy body and on one real Menagerie body
where one exists, both do-nothing nulls fail, ranges draw inside bounds, (effect, contact mode) pairs are new; plus
discrimination checks that the goals reject a plausible but wrong behaviour."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law.runner import run_episode
from movement_law import skills as S

BODIES = {"face_target": ("toy_quadrotor", "skydio_x2"), "terrain_follow": ("toy_quadrotor", "skydio_x2"),
          "square_to_wall": ("toy_arm", "franka_emika_panda"), "brake_at_mark": ("toy_diffdrive",),
          "body_track": ("toy_quad", "unitree_go2"), "carry_loaded": ("toy_mobile_manip", "stanford_tidybot"),
          "glide_orbit": ("toy_planar", "stanford_tidybot")}
NEW = tuple(BODIES)
CASES = [(n, b) for n, bs in BODIES.items() for b in bs]


@pytest.mark.parametrize("name,body", CASES)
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


def test_carry_loaded_rushed_carry_spills():
    r = run_episode("stanford_tidybot", "carry_loaded", params=dict(carry_s=1.0))
    assert not r["ok"] and any("payload" in w for w in r["reasons"]), r["reasons"]
