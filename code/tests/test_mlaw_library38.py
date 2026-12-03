"""library38 hammer_nails (#101, object-awareness showcase): passes on a dev seed on toy_arm, both do-nothing nulls fail, the
object-blind controller (same controller, massless-tool spec) fails, the hammer's strike affordance is derived, Franka refuses
(body limit: 0.40 N jaw squeeze), ranges draw inside bounds, and a press is not counted as blows."""
import pytest
from movement_law.certify.vacuity import vacuity, NULLS
from movement_law import skills as S
from movement_law.runner import run_episode
from movement_law.spec import load_body

NEW = ("hammer_nails",)


def test_verified_and_non_vacuous_toy():
    r = vacuity("toy_arm", "hammer_nails")
    assert r["skill_ok"] and r["non_vacuous"] and r["verified"] and set(r["nulls"]) == set(NULLS), r


def test_object_blind_controller_fails():
    a = run_episode("toy_arm", "hammer_nails", dict(aware=True)); u = run_episode("toy_arm", "hammer_nails", dict(aware=False))
    assert a["ok"] and not u["ok"] and u["metrics"].get("depth_mm", 0.0) < a["metrics"]["depth_mm"] - 10.0, (a["metrics"], u["metrics"])


def test_strike_derived_and_grasp_toward_head():
    ep = S.get("hammer_nails").episode(load_body("toy_arm"), {}, dt=1e-3, seed=0, perturbation="nominal")
    assert ep.info["spec"]["affordances"]["strike"] == "derived"
    assert "hook" not in ep.info["spec"]["affordances"]                 # the block head is not a slender crossbar
    assert ep.info["grasp"]["feasible"] and ep.info["grasp"]["s"] > 0.15
    ub = S.get("hammer_nails").episode(load_body("toy_arm"), dict(aware=False), dt=1e-3, seed=0, perturbation="nominal")
    assert ub.info["grasp"]["s"] < 0.05


def test_franka_body_limit_refuses():
    from movement_law.skills.base import ConstructionError
    with pytest.raises(ConstructionError, match="body limit"):
        S.get("hammer_nails").episode(load_body("franka_emika_panda"), {}, dt=1e-3, seed=0, perturbation="nominal")


def test_ranges():
    sk = S.get("hammer_nails"); assert sk.ranges
    for seed in (0, 3):
        p = S.generate(sk, seed)
        for k, rg in sk.ranges.items():
            if isinstance(rg, tuple): assert rg[0] <= p[k] <= rg[1]


def test_distinct_effects():
    effs = {(S.get(n).effect, S.get(n).contact_mode) for n in NEW}
    others = {(s.effect, s.contact_mode) for s in S.list_skills() if s.name not in NEW}
    assert len(effs) == len(NEW) and not effs & others


def _judge(monkeypatch, **state):
    from movement_law.goals import more16
    from movement_law.goals import NailDriven
    monkeypatch.setattr(more16, "contacts_between", lambda m, d, a, b: (1, None) if a == "robot" else (0, None))
    g = NailDriven(obj="nail", tool="hammer", joint="nail_slide", depth=0.015, n_max=8, press_max_s=0.25, gap_s=0.05); g.reset()
    class Ctx: robot_geoms = "robot"; object_geoms = {"hammer": "tool", "nail": "nail"}; world_geoms = "world"
    g.ctx = Ctx(); g.depth = 0.02
    for k, v in state.items(): setattr(g, k, v)
    return g.evaluate(None, None, None)


def test_press_is_not_blows(monkeypatch):
    assert _judge(monkeypatch, strikes=6, longest=0.03)[0]                        # blows: pass
    ok, _, why = _judge(monkeypatch, strikes=1, longest=0.9); assert not ok and any("press" in w for w in why)
    ok, _, why = _judge(monkeypatch, strikes=12, longest=0.03); assert not ok           # too many blows
    ok, _, why = _judge(monkeypatch, strikes=6, longest=0.03, depth=0.01); assert not ok
