"""results/v101/grasp/yaw_turn_probe.py (run list) and judge.judge_yaw_turn (the bar in judge.BARS['yaw_turn']), on tiny synthetic records."""
import importlib.util, os
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ["block32", "block42", "cube", "cube2", "cube25", "cube35"]


def _load(name, *path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "..", *path)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@pytest.fixture(scope="module")
def Y(): return _load("yaw_turn_t", "results", "v101", "grasp", "yaw_turn_probe.py")


@pytest.fixture(scope="module")
def J(): return _load("judge_yt", "results", "v101", "wide", "judge.py")


def test_runs(Y):
    r = Y.runs(KINDS); assert len(r) == 152 and len(set(r)) == len(r)
    assert sum(x[0] == "base" for x in r) == 72 == sum(x[0] == "half" for x in r)
    d = [x for x in r if x[0] == "diag"]; assert len(d) == 8 and {x[1] for x in d} == set(Y.DIAG_KINDS) and {x[2] for x in d} == {45.0}
    assert {x[3] for x in r} == {0.16} and Y.ARMS["half"] == {"PICK_YAW_HALF": "1"} and Y.ARMS["diag"] == {"PICK_YAW_ALIGN": "1"}
    assert len(Y.runs(["block32"])) == 24                                  # no diag runs on blocks


def R(arm, kind="cube", yaw=45.0, dt=0.001, ok=True, res=(0.0, 0.008), turn=0.0, **kw):
    return dict(arm=arm, kind=kind, yaw_deg=yaw, carry=0.16, dt=dt, ok=ok, res_xy=list(res), yaw_turn_deg=turn, **kw)


def test_candidate(J):
    recs = [R("base", ok=False, res=(0, 0.021)), R("half", res=(0, 0.005), turn=22.5),
            R("base", kind="block32", yaw=-45.0), R("half", kind="block32", yaw=-45.0)]          # an unturned control, identical
    v = J.judge_yaw_turn(recs)["half"]
    assert v["candidate"] and v["gains"] and not v["losses"] and v["turned"] == 1 and v["controls"] == 1 and not v["controls_differ"]
    assert v["dev_mm"] == pytest.approx(1.5) and v["base_dev_mm"] == pytest.approx(6.5)


def test_one_loss_or_a_negative_turn_or_dev_blocks_it(J):
    base = [R("base", ok=False, res=(0, 0.021)), R("base", yaw=37.5)]
    assert not J.judge_yaw_turn(base + [R("half", turn=22.5), R("half", yaw=37.5, ok=False, res=(0, 0.03), turn=18.8)])["half"]["candidate"]
    v = J.judge_yaw_turn(base + [R("half", turn=-22.5), R("half", yaw=37.5, turn=18.8)])["half"]
    assert not v["candidate"] and v["negative_turns"] == [("cube", 45.0, 0.16, 0.001)]
    assert not J.judge_yaw_turn(base + [R("half", res=(0, 0.019), turn=22.5), R("half", yaw=37.5, res=(0, 0.0), turn=18.8)])["half"]["candidate"]   # dev 9.5 mm
    assert not J.judge_yaw_turn([R("base"), R("half", turn=22.5)])["half"]["candidate"]                        # equal failures: no strict gain


def test_controls_and_path_fallbacks_recorded(J):
    v = J.judge_yaw_turn([R("base"), R("half", res=(0, 0.0105), path_check=[dict(ok=False)])])["half"]
    assert v["controls_differ"] == [("cube", 45.0, 0.16, 0.001)] and v["path_fallbacks"] == [("cube", 45.0, 0.16, 0.001)]


def test_diagnosis(J):
    short = [R("diag", res=(0.001, -0.07), turn=-22.5, carry_residual_mm=68.0), R("diag", dt=0.0005, res=(-0.003, -0.066), turn=-22.5, carry_residual_mm=64.0)]
    d = J.judge_yaw_turn(short)["diag"]; assert d["reach_confirmed"] and d["short"] == 2 and not d["rotated_target"]
    d = J.judge_yaw_turn(short[:1] + [R("diag", dt=0.0005, res=(0.0, -0.07), turn=-22.5, carry_residual_mm=2.0)])["diag"]
    assert not d["reach_confirmed"]                                                           # one short run with the carry settled: rejected
    assert not J.judge_yaw_turn([R("diag", res=(0.0, 0.008), turn=-22.5)])["diag"]["reach_confirmed"]     # no short run: nothing confirmed
    rot = R("diag", res=(0.0612, -0.0122), turn=-22.5, carry_residual_mm=1.0)
    assert J.judge_yaw_turn([rot])["diag"]["rotated_target"] == [("cube", 45.0, 0.16, 0.001)]


def test_on_the_yaw_set_down_probe_records(J):
    import json
    p = os.path.join(HERE, "..", "results", "v101", "grasp", "yaw_place_probe.jsonl")
    if not os.path.exists(p): pytest.skip("probe records not in this tree")
    al = [dict(json.loads(l), arm="diag") for l in open(p) if l.strip() and json.loads(l)["arm"] == "align"]
    d = J.judge_yaw_turn(al)["diag"]
    assert d["short"] >= 6 and not d["rotated_target"] and not d["reach_confirmed"]            # residual not recorded then: undecided, as the prereg says


def test_intended_turns_are_the_prereg_table(Y):
    sq = {30.0: 15.0, 37.5: 18.75, 45.0: 22.5, -30.0: 30.0, -37.5: 26.25, -45.0: 22.5}
    for k in ("cube", "cube2", "cube25", "cube35"):
        for yd, t in sq.items(): assert Y.intended_turn(k, yd) == pytest.approx(t, abs=0.01), (k, yd)
    for k in ("block32", "block42"):
        assert [Y.intended_turn(k, yd) for yd in Y.YAWS] == pytest.approx([15.0, 18.75, 22.5, 0.0, 0.0, 0.0], abs=0.01)
    t = [Y.intended_turn(x[1], x[2]) for x in Y.runs(KINDS) if x[0] == "half"]
    assert sum(14.9 <= v <= 22.6 for v in t) == 44 and sum(26.2 <= v <= 30.1 for v in t) == 16 and sum(v == 0 for v in t) == 12 and min(t) >= 0


def test_preflight(Y, tmp_path, monkeypatch):
    monkeypatch.setattr(Y.CX, "YAW_OK", list(KINDS)); monkeypatch.setattr(Y.os.path, "exists", lambda p, _e=os.path.exists: True if "/plan_" in str(p) else _e(p))
    for k in ("PICK_YAW_ALIGN", "PICK_YAW_HALF", "PLACE_INHAND", "PLACE_AIM", "PLANT_SLIM"): monkeypatch.delenv(k, raising=False)
    out = tmp_path / "yaw_turn_probe.jsonl"
    assert Y.preflight(KINDS, str(out)) == []
    out.write_text("\n"); assert Y.preflight(KINDS, str(out)) == []                       # blank: nothing recorded yet
    out.write_text('{"arm": "base"}\n'); assert any("_attic" in b for b in Y.preflight(KINDS, str(out)))
    out.unlink(); monkeypatch.setenv("PICK_YAW_HALF", "1"); assert any("flags" in b for b in Y.preflight(KINDS, str(out)))
    monkeypatch.delenv("PICK_YAW_HALF"); monkeypatch.setenv("PLANT_SLIM", "0"); assert any("PLANT_SLIM" in b for b in Y.preflight(KINDS, str(out)))
    monkeypatch.delenv("PLANT_SLIM"); assert any("yaw-certified" in b for b in Y.preflight(KINDS[:2], str(out)))


def _world(Y, outcome):
    """A full synthetic probe (152 records) whose every run follows `outcome(arm, kind, yaw, dt, turn) -> (ok, res_xy, extra)`."""
    recs = []
    for arm, k, yd, c, dt in Y.runs(KINDS):
        t = Y.intended_turn(k, yd) if arm == "half" else (-22.5 if arm == "diag" else 0.0)
        ok, res, extra = outcome(arm, k, yd, dt, t); recs.append(dict(R(arm, kind=k, yaw=yd, dt=dt, ok=ok, res=res, turn=t), **extra))
    return recs


def test_expectations_all_met_on_the_expected_world(Y):
    def as_expected(arm, k, yd, dt, t):
        if arm == "diag": return False, (0.0, -0.07), dict(carry_residual_mm=70.0)
        if arm == "half" and t: return True, (0.0, 0.005), {}
        fail = (abs(yd) == 37.5 and dt == 1e-3) or (yd == 45.0 and k in ("cube", "cube2") and dt == 1e-3) or (yd == 45.0 and k == "cube35" and dt == 5e-4)   # 6+6+3 = 15, mirrored
        return (not fail), ((0.0, 0.021) if fail else (0.0, 0.009)), {}
    e = Y.expectations(_world(Y, as_expected))
    assert e["complete"] and e["met"] == e["of"] == 15, {k: v for k, v in e["items"].items() if not v["met"]}


def test_expectations_record_misses(Y):
    def worse(arm, k, yd, dt, t):
        if arm == "diag": return False, (0.0, -0.07), dict(carry_residual_mm=None)          # short, but the carry settled
        if arm == "half" and t >= 26: return False, (0.0, -0.05), dict(path_check=[dict(ok=False)])
        return True, (0.0, 0.009), {}
    it = Y.expectations(_world(Y, worse))["items"]
    assert not it["diag_reach_confirmed"]["met"] and not it["diag_short_residual_60_to_90mm"]["met"]
    assert not it["half_big_turns_12_of_16_in_8pm5"]["met"] and not it["half_big_turn_fallbacks_0_to_4"]["met"] and not it["half_no_losses"]["met"]
    assert not it["base_fails_9_to_15"]["met"] and it["base_mirror_3mm_in_20_of_24"]["met"] and it["half_controls_identical"]["met"]


def test_base_reference_is_the_yaw_probe(Y):
    import json
    p = os.path.join(HERE, "..", "results", "v101", "grasp", "yaw_place_probe.jsonl")
    if not os.path.exists(p): pytest.skip("probe records not in this tree")
    b = [json.loads(l) for l in open(p) if l.strip() and json.loads(l)["arm"] == "base"]
    assert {yd: sum(not r["ok"] for r in b if r["yaw_deg"] == yd and r["carry"] == 0.16) for yd in Y.BASE_REF_FAILS} == Y.BASE_REF_FAILS


def test_carry_end_recorded():
    from engine import object_path as OP
    src = open(OP.__file__).read()
    assert 'stats["carry_end_mm"]' in src and 'carry_end_mm=stats.get("carry_end_mm")' in src
