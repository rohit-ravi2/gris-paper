"""Certifier: schema, decision rule, TG-1 reporting, certifying another system's trajectory and policy, CLI."""
import json, copy, numpy as np, pytest


def _cert(tmp_path, body="toy_arm", skill="reach", **kw):
    from movement_law.certify import certify_skill
    kw.setdefault("seeds", (0,)); kw.setdefault("perturbations", ("nominal",))
    return certify_skill(body, skill, str(tmp_path / f"{body}_{skill}"), **kw)


def test_certificate_valid_and_two_timesteps(tmp_path):
    from movement_law.certify import validate
    c = _cert(tmp_path)
    assert validate(c) == [] and c["certified"]
    assert c["grid"]["dts"] == [1e-3, 5e-4] and {r["dt"] for r in c["runs"]} == {1e-3, 5e-4}
    assert c["tg1"]["mode"] == "body-spec" and c["tg1"]["gating"] is False and c["tg1"]["records"] == 2
    assert set(c["tg1"]["verdicts"]) <= {"PASS-CLEAN", "PASS-THIN", "FAIL"}
    on_disk = json.load(open(tmp_path / "toy_arm_reach" / "certificate.json"))
    assert on_disk["certified"] and (tmp_path / "toy_arm_reach" / "REPORT.md").read_text().startswith("# CERTIFIED")


def test_validator_catches_tampering(tmp_path):
    from movement_law.certify import validate
    c = _cert(tmp_path)
    bad = copy.deepcopy(c); bad["runs"][0]["ok"] = False
    assert any("disagree" in p for p in validate(bad))
    bad = copy.deepcopy(c); del bad["runs"][0]
    assert any("grid needs" in p for p in validate(bad))
    bad = copy.deepcopy(c); bad["schema"] = "x"
    assert validate(bad)


def test_thrust_only_body_is_not_covered_never_pass(tmp_path):
    c = _cert(tmp_path, "toy_quadrotor", "hover", dts=(1e-3,))
    assert c["tg1"]["verdicts"] == {"NOT-COVERED": 1} and c["tg1"]["not_covered"] and c["tg1"]["k1_errors"] == []


def test_tg1_gate_option_gates(tmp_path):
    c = _cert(tmp_path, dts=(1e-3,), tg1_gate=True)
    assert c["tg1"]["gating"] is True and c["certified"] == (c["tg1"]["fail_records"] == 0)


def test_grid_guard(tmp_path):
    from movement_law.certify import certify_skill
    with pytest.raises(ValueError, match="max_runs"):
        certify_skill("toy_arm", "reach", str(tmp_path / "x"), seeds=range(10), max_runs=4)


def test_certify_external_trajectory(tmp_path):
    """record the skill's own commands, hand them over as an external open-loop trajectory: it certifies; a corrupted one does not."""
    from movement_law.runner import run_episode
    from movement_law.certify import certify_trajectory
    from movement_law.spec import load_body
    r = run_episode("toy_arm", "reach", dt=1e-3, record_every_s=0.001)
    A = r["_trace"].arrays(); ctrl = A["ctrl"][1:]
    names = [a.name for a in load_body("toy_arm").actuators()]
    c = certify_trajectory("toy_arm", "reach", ctrl, 1e-3, str(tmp_path / "traj"), names=names, source="recorded", dts=(1e-3,), seeds=(0,), perturbations=("nominal",))
    assert c["subject"]["kind"] == "trajectory" and c["certified"], c["summary"]
    c2 = certify_trajectory("toy_arm", "reach", ctrl * 0.5, 1e-3, str(tmp_path / "traj2"), names=names, dts=(1e-3,), seeds=(0,), perturbations=("nominal",))
    assert not c2["certified"]


def test_certify_external_policy_zero_fails(tmp_path):
    from movement_law.certify import certify_policy
    c = certify_policy("toy_diffdrive", "drive_to", lambda obs: np.zeros(2), str(tmp_path / "pol"), source="zeros", dts=(1e-3,), seeds=(0,), perturbations=("nominal",))
    assert c["subject"]["kind"] == "policy" and not c["certified"] and "REPORT.md"


def test_cli_end_to_end(tmp_path, capsys):
    from movement_law import mlaw
    assert mlaw.main(["list-skills", "--body", "toy_arm"]) == 0
    assert mlaw.main(["run", "toy_arm", "reach"]) == 0
    out = tmp_path / "c"
    assert mlaw.main(["certify", "toy_arm", "reach", "--out", str(out), "--seeds", "0", "--perturbations", "nominal"]) == 0
    assert mlaw.main(["validate-cert", str(out / "certificate.json")]) == 0
    assert mlaw.main(["add-body", __import__("movement_law.spec", fromlist=["load_body"]).load_body("toy_quad").mjcf, "--out", str(tmp_path / "d" / "body.yaml")]) == 0
    assert mlaw.main(["run", "toy_arm", "nope"]) == 1
    capsys.readouterr()
