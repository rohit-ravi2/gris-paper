"""MATRIX-2 grader v2 on synthetic records only (no rollout, nothing held out is drawn)."""
import json, os, sys, pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "matrix2"))
import grade as G

BARS = json.load(open(Path(__file__).resolve().parents[1] / "tools" / "matrix2" / "bars.json"))
TOK = "a" * 64


def rec(**kw):
    r = dict(body="panda", skill="reach", status="done", n_runs=12, n_ok=12, instances=[2000, 2001, 2002], heldout_token_sha256=TOK,
             repeat_equal=True, step_digest_equal=True, null_screen=dict(n=48, passed=0, complete=True), openloop=dict(n=8, passed=3),
             tg1_verdicts={"PASS": 12}, support="fixed_base", effect="relocate:effector", contact_mode="none")
    r.update(kw); return r


def L(**kw): return G.label(rec(**kw), BARS, TOK)


def test_certified_needs_every_gate():
    assert L() == "CERTIFIED"


def test_reserved_heldout_token_and_range():
    assert L(heldout_token_sha256="b" * 64) == "INVALID"
    assert L(heldout_token_sha256=None) == "INVALID"
    assert L(instances=[1000, 1001, 1002]) == "INVALID"     # MATRIX-1 instances are spent
    assert L(instances=[0, 1]) == "INVALID"


def test_repeat_equal_required():
    r = rec(); r.pop("repeat_equal"); assert G.label(r, BARS, TOK) == "UNCHECKED"
    r = rec(); r.pop("step_digest_equal"); assert G.label(r, BARS, TOK) == "UNCHECKED"
    assert L(repeat_equal=False) == "NONDET" and L(step_digest_equal=False) == "NONDET"


def test_full_null_screen_is_a_gate():
    assert L(null_screen=dict(n=48, passed=1, complete=True)) == "VACUOUS"
    assert L(null_screen=dict(n=4, passed=0, complete=False)) == "UNCHECKED"
    assert L(null_screen=None) == "UNCHECKED"


def test_openloop_replay_gate():
    assert L(openloop=dict(n=8, passed=8)) == "OPENLOOP"
    assert L(openloop=None) == "UNCHECKED"


def test_tg1_not_covered_fixed():
    assert G.tg(rec(tg1_verdicts={"NOT-COVERED": 12})) == "NOT-COVERED"     # MATRIX-1 said CLEAN here
    assert G.tg(rec(tg1_verdicts={"NOT-COVERED": 3, "FAIL": 1})) == "FAIL"
    assert G.tg(rec(tg1_verdicts={"PASS": 5, "PASS-THIN": 1})) == "THIN"


def test_partial_refused_fail():
    assert L(n_ok=9) == "PARTIAL"
    assert L(n_ok=0, construction_error=True) == "REFUSED"
    assert L(n_ok=2) == "FAIL"


def test_bars_hash_refusal(tmp_path):
    p = Path(__file__).resolve().parents[1] / "tools" / "matrix2" / "bars.json"
    with pytest.raises(SystemExit): G.load_bars(str(p), "0" * 64)
    assert G.load_bars(str(p), G.sha256_file(str(p)))["version"].startswith("matrix2")


def test_tier_and_behaviour_counts():
    recs = [rec(body=f"b{i}", support=s) for i, s in enumerate(["fixed_base", "legged", "aerial", "wheeled"] * 8)] + [rec(body="toy_arm")]
    g = G.grade(recs, BARS, TOK)
    assert g["counts"]["CERTIFIED"] == 33 and g["tier"]["tier"] == "Strong" and g["distinct_behaviours_certified"] == 1
