"""Aligned-pick certification path (certify.py CERT_YAW_ALIGN -> CERTIFIED_yaw_align.json -> catalog_ext.yaw_align_certified ->
task_wide.yaw_align_for -> wide_plan.yaw_risks): run list, verdict, lookup, gate. Tiny sizes, no plant, no physics."""
import importlib.util, json, os, subprocess, sys
import numpy as np
import pytest
from engine import catalog_ext as CX, task_wide as TW, wide_plan as WP

HERE = os.path.dirname(os.path.abspath(__file__)); CERT = os.path.join(HERE, "..", "results", "v101", "grasp", "certify.py")
GEOM = dict(cube=dict(kind="box", size=(0.015, 0.015, 0.015)), block32=dict(kind="box", size=(0.01, 0.015, 0.01)))


@pytest.fixture(scope="module")
def C():
    spec = importlib.util.spec_from_file_location("certify_ya", CERT); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_jobs_yaw_align(C):
    J = C.jobs_yaw_align("cube", (30.0, -45.0))
    assert len(J) == 2*4*len(C.PERTS) and [j[0] for j in J[:20]] == ["pick"]*10 + ["place"]*10
    assert {round(float(np.degrees(j[2]["yaw"])), 6) for j in J} == {30.0, -45.0} and all(j[3] == "0.0,0.16" for j in J if j[0] == "place")
    p, pl = C.mirror(J[35][2], J[35][3], -1.0); assert J[35][0] == "place" and p["yaw"] == pytest.approx(-J[35][2]["yaw"]) and pl == "0.0,-0.16"      # the left hand mirrors yaw


def _recs(C, kind, yd, fail=0, res_y=0.008, turn=None, drop=0):
    want = abs(float(np.degrees(__import__("engine.object_path", fromlist=["x"]).fold_yaw(np.radians(yd), GEOM[kind]))))
    out = []
    for i, (stage, dt, pt, pl) in enumerate(C.jobs_yaw_align(kind, (yd,))):
        out.append(dict(kind=kind, yaw_deg=yd, stage=stage, dt=dt, pert={k: pt[k] for k in ("dx", "dy")}, ok=i >= fail,
                        res_xy=[0.0, res_y] if stage == "place" else None, yaw_turn_deg=np.sign(yd)*want if turn is None else turn))
    return out[drop:]


def test_verdict_bands(C):
    ok = sum((_recs(C, "cube", y) for y in (30.0, 45.0, -45.0)), [])
    v = C.yaw_align_verdict(ok, GEOM); assert v["cube"]["band_deg"] == 45.0 and v["cube"]["certified"]
    v = C.yaw_align_verdict(_recs(C, "cube", 30.0) + _recs(C, "cube", 45.0, fail=1) + _recs(C, "cube", -45.0), GEOM)
    assert v["cube"]["band_deg"] == 30.0 and v["cube"]["per_yaw"]["45"]["why"] == ["failed 1"]
    v = C.yaw_align_verdict(_recs(C, "cube", 30.0, res_y=0.015) + _recs(C, "cube", 45.0) + _recs(C, "cube", -45.0), GEOM)
    assert v["cube"]["band_deg"] is None and not v["cube"]["certified"]                    # set-down off the bias at the smallest yaw
    v = C.yaw_align_verdict(_recs(C, "cube", 30.0) + _recs(C, "cube", 45.0) + _recs(C, "cube", -45.0, turn=-22.5), GEOM)
    assert v["cube"]["band_deg"] == 30.0 and "turn fallback" in v["cube"]["per_yaw"]["-45"]["why"]      # a half turn is another grasp
    v = C.yaw_align_verdict(_recs(C, "cube", 30.0, drop=1) + _recs(C, "cube", 45.0) + _recs(C, "cube", -45.0), GEOM)
    assert not v["cube"]["certified"] and v["cube"]["per_yaw"]["30"]["why"] == ["runs 19/20"]


def test_verdict_folds_by_symmetry(C):
    """block32 at 100 deg folds to -80 deg: the arm must reach an 80 deg turn; a cube at 50 deg folds to -40."""
    v = C.yaw_align_verdict(_recs(C, "block32", 100.0, turn=-80.0), GEOM, yaws=(100.0,)); assert v["block32"]["per_yaw"]["100"]["ok"]
    v = C.yaw_align_verdict(_recs(C, "block32", 100.0, turn=-40.0), GEOM, yaws=(100.0,)); assert not v["block32"]["per_yaw"]["100"]["ok"]


def test_catalog_lookup(tmp_path):
    f = tmp_path/"CERTIFIED_yaw_align.json"; f.write_text(json.dumps(dict(cube=dict(band_deg=45.0, certified=True), block32=dict(band_deg=None, certified=False))))
    assert CX.yaw_align_band("cube", path=str(f)) == 45.0 and CX.yaw_align_band("block32", path=str(f)) is None and CX.yaw_align_band("cube2", path=str(f)) is None
    assert CX.yaw_align_certified("cube", -44.9, path=str(f)) and not CX.yaw_align_certified("cube", 45.1, path=str(f))
    assert not CX.yaw_align_certified("cube", 10.0, path=str(tmp_path/"missing.json"))


def test_task_wide_gate(tmp_path, monkeypatch):
    f = tmp_path/"c.json"; f.write_text(json.dumps(dict(cube=dict(band_deg=30.0, certified=True))))
    monkeypatch.delenv("WIDE_YAW_ALIGN", raising=False); monkeypatch.delenv("WIDE_YAW_ALIGN_DEV", raising=False)
    assert not TW.yaw_align_for("cube", 20.0, path=str(f))                                  # off by default
    monkeypatch.setenv("WIDE_YAW_ALIGN", "1")
    assert TW.yaw_align_for("cube", 20.0, path=str(f)) and not TW.yaw_align_for("cube", 40.0, path=str(f)) and not TW.yaw_align_for("cube", 3.0, path=str(f))
    assert not TW.yaw_align_for("block32", 20.0, path=str(f))
    monkeypatch.setenv("WIDE_YAW_ALIGN_DEV", "1"); assert TW.yaw_align_for("cube", 40.0, path=str(f)) and TW.yaw_align_for("block32", 20.0, path=str(f))


def test_yaw_risks_skip_aligned_moves():
    spec = dict(scene=dict(objects=[dict(id="a", kind="cube", xy=[0, 0], yaw=40.0), dict(id="c", kind="block32", xy=[0, 0], yaw=-36.0)]))
    plan = [dict(step=1, obj="a", station=[0, 0], pick=[0.3, -0.3], setdown=[0.3, -0.14]), dict(step=2, obj="c", station=[0, 0], pick=[0.3, 0.0], setdown=[0.3, 0.16])]
    assert len(WP.yaw_risks(dict(plan=plan), spec, aligned=lambda k, y, h: False)) == 2
    assert WP.yaw_risks(dict(plan=plan), spec, aligned=lambda k, y, h: k == "cube") == [(2, "block32", -36.0, 0.16)]


def test_dry_run_lists_aligned_jobs():
    env = dict(os.environ, CERT_YAW_ALIGN="30,-45", CERT_DRY="1"); src = os.path.join(HERE, "..", "src")
    r = subprocess.run([sys.executable, CERT, "cube"], cwd=src, env=env, capture_output=True, text=True, timeout=300)
    lines = [l for l in r.stdout.splitlines() if l.startswith("JOB")]
    assert r.returncode == 0 and len(lines) == 40 and all(" align " in l and "certify_yaw_align.jsonl" in l for l in lines)
    assert not os.path.exists(os.path.join(HERE, "..", "results", "v101", "grasp", "CERTIFIED_yaw_align.json"))    # a dry run writes nothing


def test_half_mode_expected_turns(C):
    assert C.expected_turn_deg(45.0, GEOM["cube"], "half") == pytest.approx(22.5) and C.expected_turn_deg(-45.0, GEOM["cube"], "half") == pytest.approx(22.5)
    assert C.expected_turn_deg(-37.5, GEOM["cube"], "half") == pytest.approx(26.25) and C.expected_turn_deg(-45.0, GEOM["block32"], "half") == 0.0
    assert C.expected_turn_deg(-45.0, GEOM["cube"], "align") == pytest.approx(-45.0)


def test_half_mode_verdict(C):
    def recs(kind, yd, turn):
        return [dict(r, yaw_turn_deg=turn) for r in _recs(C, kind, yd)]
    v = C.yaw_align_verdict(recs("cube", 45.0, 22.5) + recs("cube", -45.0, 22.5), GEOM, yaws=(45.0, -45.0), mode="half")
    assert v["cube"]["band_deg"] == 45.0 and v["cube"]["per_yaw"]["-45"]["want_deg"] == 22.5
    v = C.yaw_align_verdict(recs("cube", 45.0, -22.5), GEOM, yaws=(45.0,), mode="half")          # a clockwise turn is not the signed half
    assert not v["cube"]["per_yaw"]["45"]["ok"] and "turn not the signed half" in v["cube"]["per_yaw"]["45"]["why"]
    v = C.yaw_align_verdict(recs("cube", 45.0, 0.0), GEOM, yaws=(45.0,), mode="half"); assert "turn fallback" in v["cube"]["per_yaw"]["45"]["why"]
    v = C.yaw_align_verdict(recs("block32", -45.0, 0.0), GEOM, yaws=(-45.0,), mode="half"); assert v["block32"]["per_yaw"]["-45"]["ok"]   # no turn wanted
    v = C.yaw_align_verdict(recs("block32", -45.0, -45.0), GEOM, yaws=(-45.0,), mode="half"); assert not v["block32"]["per_yaw"]["-45"]["ok"]


def test_dry_run_lists_half_jobs():
    env = dict(os.environ, CERT_YAW_HALF="45,-45", CERT_DRY="1"); env.pop("CERT_YAW_ALIGN", None); src = os.path.join(HERE, "..", "src")
    r = subprocess.run([sys.executable, CERT, "cube"], cwd=src, env=env, capture_output=True, text=True, timeout=300)
    lines = [l for l in r.stdout.splitlines() if l.startswith("JOB")]
    assert r.returncode == 0 and len(lines) == 40 and all(" half " in l and "certify_yaw_half.jsonl" in l for l in lines)
    assert not os.path.exists(os.path.join(HERE, "..", "results", "v101", "grasp", "CERTIFIED_yaw_half.json"))
