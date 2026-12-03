"""library41 shovel_dig (object-awareness, second showcase): the 'dig' affordance is derived from the shovel's geometry (and it
is not read as a striking tool), the aware controller moves >= k_min grains on a dev seed on toy_arm, both do-nothing nulls fail,
the object-blind controller (same controller, massless spec, no predicted load) fails, the grasp is chosen for the loaded tool,
Franka refuses (body limit: its jaw squeeze), and ranges draw inside bounds."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S
from movement_law.runner import run_episode
from movement_law.spec import load_body


def test_dig_derived_not_strike():
    ep = S.get("shovel_dig").episode(load_body("toy_arm"), {}, dt=1e-3, seed=0, perturbation="nominal")
    aff = ep.info["spec"]["affordances"]
    assert aff["dig"] == "derived" and "strike" not in aff and "hook" not in aff     # the neck carries the blade: not a prong
    assert ep.info["predicted_load"]["n"] >= 1 and ep.info["grasp"]["feasible"]


def test_verified_and_non_vacuous_toy():
    r = vacuity("toy_arm", "shovel_dig")
    assert r["skill_ok"] and r["non_vacuous"] and r["verified"] and set(r["nulls"]) == set(NULLS), r


def test_object_blind_controller_fails():
    a = run_episode("toy_arm", "shovel_dig", dict(aware=True)); u = run_episode("toy_arm", "shovel_dig", dict(aware=False))
    assert a["ok"] and not u["ok"] and u["metrics"].get("grains_in_tray", 0) < a["metrics"]["grains_in_tray"], (a["metrics"], u["metrics"])


def test_grasp_for_the_loaded_tool():
    a = S.get("shovel_dig").episode(load_body("toy_arm"), {}, dt=1e-3, seed=0, perturbation="nominal")
    u = S.get("shovel_dig").episode(load_body("toy_arm"), dict(aware=False), dt=1e-3, seed=0, perturbation="nominal")
    assert a.info["grasp_s"] > u.info["grasp_s"] + 0.1


def test_franka_body_limit_refuses():
    from movement_law.skills.base import ConstructionError
    with pytest.raises(ConstructionError, match="body limit"):
        S.get("shovel_dig").episode(load_body("franka_emika_panda"), {}, dt=1e-3, seed=0, perturbation="nominal")


def test_ranges():
    sk = S.get("shovel_dig"); assert sk.ranges
    for seed in (0, 3):
        p = S.generate(sk, seed)
        for k, rg in sk.ranges.items():
            if isinstance(rg, tuple): assert rg[0] <= p[k] <= rg[1]
