"""Task-instance generators: deterministic, ranged, held-out seeds refused outside a preregistered run."""
import pytest
from movement_law import skills as S


def _gen_skills():
    return [s for s in S.list_skills() if s.backend == "movement_law" and getattr(s.build, "__module__", "").startswith("movement_law.")]


def test_every_generic_skill_has_ranges():
    missing = [s.name for s in _gen_skills() if not s.ranges]
    assert not missing, missing


def test_deterministic_and_seed_sensitive():
    for s in _gen_skills():
        a, b, c = S.generate(s, 3), S.generate(s, 3), S.generate(s, 4)
        assert a == b, s.name
        assert a != c, s.name


def test_draws_inside_ranges():
    for s in _gen_skills():
        for i in range(20):
            p = S.generate(s, i)
            for k, r in s.ranges.items():
                if isinstance(r, (list, tuple)) and len(r) == 2 and all(isinstance(x, (int, float)) for x in r):
                    v = p[k]
                    vs = v if isinstance(v, (list, tuple)) else [v]
                    assert all(min(r) - 1e-12 <= x <= max(r) + 1e-12 for x in vs), (s.name, k, v, r)


def test_heldout_refused():
    s = S.get("reach")
    with pytest.raises(ValueError):
        S.generate(s, S.HELDOUT_MIN)
    assert S.generate(s, S.HELDOUT_MIN, allow_heldout=True)


def test_generated_episode_runs_on_toy():
    from movement_law.runner import run_episode
    r = run_episode("toy_arm", "reach", instance=7)
    assert r["instance"] == 7 and r["ok"], r["reasons"]
    with pytest.raises(ValueError):
        run_episode("toy_arm", "reach", instance=1000)


def test_certify_generated_records_instances(tmp_path):
    from movement_law.certify import certify_skill, validate as validate_certificate
    c = certify_skill("toy_arm", "reach", str(tmp_path), seeds=(0, 1), perturbations=["nominal"], tg1=False, generated=True)
    assert c["grid"]["generated"] is True and c["grid"]["heldout"] is False
    ps = [r["params"] for r in c["runs"]]
    assert ps[0] != ps[1] or len(ps) > 2
    assert validate_certificate(c) == []
    with pytest.raises(ValueError):
        certify_skill("toy_arm", "reach", str(tmp_path / "h"), seeds=(1000,), perturbations=["nominal"], tg1=False, generated=True)
