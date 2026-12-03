"""The left hand's set-down bias: object_path.aim_bias (mirror prior, measured override), setdown_model.mirror_test and
results/v101/grasp/left_bias.py on synthetic left-certification records."""
import importlib.util, json, os
import numpy as np
import pytest
from engine import object_path as OP, setdown_model as SM, wide_plan as WP

HERE = os.path.dirname(os.path.abspath(__file__))


def test_aim_bias_prior_and_override(monkeypatch):
    for k in ("PLACE_AIM", "PLACE_AIM_BIAS", "PLACE_AIM_BIAS_LEFT"): monkeypatch.delenv(k, raising=False)
    assert OP.aim_bias("right") == pytest.approx(OP.AIM_BIAS) and OP.aim_bias("left") == pytest.approx([OP.AIM_BIAS[0], -OP.AIM_BIAS[1]])
    assert OP.aim_offset("left") == pytest.approx([0, 0, 0])                      # off unless PLACE_AIM=1
    monkeypatch.setenv("PLACE_AIM", "1"); assert OP.aim_offset("left") == pytest.approx([-0.0008, 0.008, 0.0])
    monkeypatch.setenv("PLACE_AIM_BIAS_LEFT", "0.0020,-0.0050")
    assert OP.aim_offset("left") == pytest.approx([-0.002, 0.005, 0.0]) and OP.aim_offset("right") == pytest.approx([-0.0008, -0.008, 0.0])
    monkeypatch.delenv("PLACE_AIM"); assert WP.landing_offset("left") == pytest.approx([0.002, -0.005])


def test_mirror_test_verdicts():
    rng = np.random.default_rng(1); mu = (0.0008, 0.008)
    same = rng.normal(mu, (0.002, 0.002), size=(60, 2)); assert SM.mirror_test(same, mu)["verdict"] == "mirror"
    off = rng.normal((0.0008, 0.002), (0.002, 0.002), size=(60, 2)); t = SM.mirror_test(off, mu)
    assert t["verdict"] == "measured" and t["bias_left_scene"][1] == pytest.approx(-0.002, abs=8e-4)       # left scene frame: y mirrored
    assert SM.mirror_test(same[:2], mu)["verdict"] == "undecided"
    noisy = rng.normal(mu, (0.008, 0.008), size=(8, 2)); assert SM.mirror_test(noisy, mu)["verdict"] == "undecided"


def test_left_bias_script(tmp_path):
    spec = importlib.util.spec_from_file_location("left_bias_t", os.path.join(HERE, "..", "results/v101/grasp/left_bias.py"))
    LB = importlib.util.module_from_spec(spec); spec.loader.exec_module(LB)
    rng = np.random.default_rng(2); recs = []
    for i in range(30):
        recs.append(dict(kind="cube", dt=1e-3, stage="place", ok=True, aim="0", res_xy=rng.normal((0.0008, 0.003), 0.0015, 2).tolist(), side="left"))
    recs += [dict(kind="cube", dt=1e-3, stage="place", ok=False, aim="0", res_xy=[0.0, 0.05], side="left"),       # failed: not counted
             dict(kind="cube", dt=1e-3, stage="place", ok=True, aim="1", res_xy=[0.0, 0.0], side="left"),          # aimed: not counted
             dict(kind="cube", dt=1e-3, pert=dict(dx=0, dy=0), ok=True, side="left")]                              # pick record
    p = tmp_path/"certify_left_x.jsonl"; p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    t = LB.decide([str(p)]); assert t["n"] == 30 and t["verdict"] == "measured" and t["env"].startswith("PLACE_AIM_BIAS_LEFT=0.00") and t["per_kind_n"] == {"cube": 30}
