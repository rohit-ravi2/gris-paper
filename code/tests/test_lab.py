"""Harry's refusals, the rule language, and the hash-chained ledger. No simulation."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from engine import lab as L

TOOLS = {"t": dict(fn=lambda p, a: dict(x=1.0, y=0.0), max_runs=10, cost_s=1, outputs=("x", "y"),
                   params={"grip": ("choice", ("search", "rated")), "suite": ("choice", ("dev", "sealed"))},
                   count=lambda p: 4, doc="")}


def card(**kw):
    c = dict(id="c1", question="q", tool="t", params=dict(grip="rated", suite="dev"), touches=[], both_dt=True,
             budget_runs=8, hypotheses=[dict(name="a", rule="x > 0.5"), dict(name="b", rule="x <= 0.5")])
    c.update(kw)
    return c


def test_accepts_clean_card():
    d = L.harry(card(), TOOLS, ledger=[])
    assert d["accepted"], d


def test_refuses_frozen_touch():
    d = L.harry(card(touches=["pad_height"]), TOOLS, ledger=[])
    assert not d["accepted"] and "pad_height" in d["reasons"][0]


def test_refuses_one_timestep():
    assert not L.harry(card(both_dt=False), TOOLS, ledger=[])["accepted"]


def test_refuses_single_hypothesis():
    assert not L.harry(card(hypotheses=[dict(name="a", rule="x > 0")]), TOOLS, ledger=[])["accepted"]


def test_refuses_unknown_output_and_code_in_rule():
    d = L.harry(card(hypotheses=[dict(name="a", rule="z > 0"), dict(name="b", rule="__import__('os')")]), TOOLS, ledger=[])
    assert not d["accepted"] and len(d["reasons"]) == 2


def test_refuses_object_keyed_param_and_bad_choice():
    d = L.harry(card(params=dict(grip="sphere15", suite="dev")), TOOLS, ledger=[], object_names=("sphere15",))
    assert not d["accepted"] and any("names one object" in r for r in d["reasons"])


def test_refuses_over_budget_and_rerun():
    assert not L.harry(card(budget_runs=2), TOOLS, ledger=[])["accepted"]
    ran = [dict(kind="result", card_id="c1")]
    assert not L.harry(card(), TOOLS, ledger=ran)["accepted"]


def test_rule_evaluation():
    assert L.evaluate("x > 0.5 and abs(y) < 1", dict(x=1.0, y=-0.5))
    assert not L.evaluate("min(x, y) > 0", dict(x=1.0, y=0.0))


def test_chain_detects_edit():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "l.jsonl")
        L.append(dict(kind="accepted", card_id="a"), p)
        L.append(dict(kind="result", card_id="a", survived=["x"]), p)
        assert L.verify_chain(p) == (True, None)
        text = open(p).read().replace('"survived": ["x"]', '"survived": ["y"]')
        open(p, "w").write(text)
        assert L.verify_chain(p)[0] is False



def test_summary_separates_unsupported():
    from engine import lab_tools as T
    rows = [dict(obj="disc", cond="nom", dt=dt, ok=False, hold=False, unsupported=True) for dt in T.DTS]
    rows += [dict(obj="cube2", cond="nom", dt=dt, ok=True, hold=True, c_err_mm=1.0, pre_mm=2.0) for dt in T.DTS]
    out = T._summary(rows, T.OBJECT_NAMES)
    assert out["pass_frac"] == 0.5 and out["supported_pass_frac"] == 1.0 and out["n_unsupported_objects"] == 1
    assert out["obj_disc"] == 0.0 and out["obj_pen"] == -1.0


def test_sealed_suite_refuses_candidate_frozen_after_opening():
    from engine import lab_tools as T
    ctl = dict(grip="rated", track="baseline", approach="vertical", ff="off", body_ik="on")
    dev = dict(id="cand", tool="grasp_suite", params=dict(ctl, suite="dev"))
    other = dict(id="base", tool="grasp_suite", params=dict(grip="search", track="baseline", suite="sealed_v2", candidate="x"))
    ledger = [dict(seq=0, kind="accepted", card_id="base", card=other),
              dict(seq=1, kind="accepted", card_id="cand", card=dev),
              dict(seq=2, kind="result", card_id="cand")]
    reasons = T._grasp_check(dict(ctl, suite="sealed_v2", candidate="cand"), ledger)
    assert any("frozen after sealed_v2" in r for r in reasons)
    ledger[0]["seq"], ledger[1]["seq"] = 1, 0
    assert not T._grasp_check(dict(ctl, suite="sealed_v2", candidate="cand"), sorted(ledger, key=lambda e: e["seq"]))


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            n += 1
    print(f"{n} passed")
