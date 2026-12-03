"""Checks for the task-law unit test and the physical-effect interface.

The ordering numbers are the ones already measured. The reach checks read the stored
workspace file and compare the adapter to it. Neither check launches a search.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_order
from adapter import MovementLawAdapter


def check_order():
    out = probe_order.run()
    ind = out["train_induction"]
    assert list(ind["plan"]) == ["K", "F", "B"], ind["plan"]
    assert ind["necessary"] == [["K", "B"]], ind["necessary"]
    summary = out["summary"]
    assert summary["order_imitation"]["surface"]["n_ok"] == 8
    assert summary["order_imitation"]["surface"]["mean_cost"] == 6.3472
    assert summary["order_imitation"]["mechanism"]["n_ok"] == 0
    assert summary["induction_frozen"]["surface"]["n_ok"] == 8
    assert summary["induction_frozen"]["surface"]["mean_cost"] == 4.7401
    assert summary["induction_frozen"]["mechanism"]["n_ok"] == 0
    assert summary["induction_revised"]["mechanism"]["n_ok"] == 8
    assert summary["induction_revised"]["mechanism"]["mean_cost"] == 4.7401
    assert summary["induction_revised"]["surface"]["n_ok"] == 0
    assert summary["coordinate_imitation"]["surface"]["n_ok"] == 0
    body = summary["rules_only"]["body_refuses_bundle_budget_4"]
    plain = summary["rules_only"]["can_bundle_budget_4"]
    assert body["mechanism_tries"] == 1
    assert plain["mechanism_tries"] == 3
    assert body["surface_tries"] == 4
    print("order ok", ind["plan"], ind["necessary"], "travel", summary["induction_frozen"]["surface"]["mean_cost"])


def check_adapter():
    ad = MovementLawAdapter()
    called = []

    def runner(request):
        called.append(request)
        return dict(valid=True, reasons=[])

    unknown = ad.estimate_feasibility(dict(kind="serve", target=[0.5, -0.2, 0.6]))
    assert unknown["status"] == "UNSUPPORTED", unknown
    joints = ad.estimate_feasibility(dict(kind="reach", target=[0.5, -0.2, 0.6], joints=[0.0]))
    assert joints["status"] == "UNSUPPORTED", joints
    rule = ad.estimate_feasibility(dict(kind="reach", target=[0.5, -0.2, 0.6], task_rule="K before B"))
    assert rule["status"] == "UNSUPPORTED", rule
    assert rule["facts"] == []
    assert "K before B" not in str(rule["reason"])
    skipped = ad.execute_verified(dict(kind="serve"), runner=runner)
    assert skipped["ran"] is False and called == []

    # Every stored target is classified from its own rows, at both timesteps.
    seen = {}
    for t in ad.targets:
        pos = t["hands"][0]["pos"]
        rec = ad.estimate_feasibility(dict(kind="reach", target=pos))
        rows = [r for r in ad.rows if r["id"] == t["id"]]
        by = {}
        for r in rows:
            by.setdefault(r["dt"], []).append(r["ok"])
        both = all(by[0.001]) and all(by[0.0005])
        expect = "executed" if both else "failed"
        assert rec["status"] == expect, (t["id"], rec["status"], by)
        seen[expect] = seen.get(expect, 0) + 1
        if expect == "failed":
            explained = ad.explain_failure(rec)
            assert explained["reasons"]
    assert seen["executed"] > 0 and seen["failed"] > 0, seen

    # Past the static screen, off every stored point: not a refusal.
    past = ad.estimate_feasibility(dict(kind="reach", target=[0.80, -0.20, 0.90]))
    assert past["status"] == "feasible-but-unverified", past
    fact = past["facts"][0]
    assert fact["refuses"] is False
    assert fact["max_m"] == 0.7
    assert fact["screen"]["1ms"] == dict(n=10, n_ok=7)
    assert fact["screen"]["0_5ms"] == dict(n=10, n_ok=6)

    # A point on two rays at once is not assigned to either.
    corner = ad.estimate_feasibility(dict(kind="reach", target=[0.20, -0.20, 0.60]))
    assert corner["status"] == "feasible-but-unverified"
    assert corner["facts"][0]["key"] is None

    # The close-cube palm target is not on a measured ray. The screen does not refuse it.
    cube = ad.estimate_feasibility(dict(kind="reach", target=[0.16, -0.30, 0.73]))
    assert cube["status"] == "feasible-but-unverified", cube
    assert cube["facts"][0]["key"] is None

    ran = ad.execute_verified(dict(kind="reach", target=[0.80, -0.20, 0.90]),
                              runner=lambda request: dict(valid=False, reasons=["NOT_REACHED"]))
    assert ran["ran"] is True and ran["status"] == "failed"
    assert ad.explain_failure(ran)["reasons"] == ["NOT_REACHED"]
    print("adapter ok", seen, "screen", ad.screen)


def check_land():
    import land_request
    decision = land_request.choose()
    assert decision["sign"] == -1.0, decision["gap_rad"]
    assert decision["gap_rad"] > 0.2
    clipped = decision["clipped"]
    assert clipped["request"]["name"] == "torso_push"
    assert abs(clipped["request"]["delta"] + 0.10) < 1e-12
    assert clipped["status"] == "failed" and clipped["ran"] is False
    assert clipped["facts"][0]["clipped"] is True
    assert abs(clipped["facts"][0]["after"] - (-0.20)) < 1e-6
    selected = decision["selected"]
    assert selected["request"]["name"] == "waist_fly"
    assert abs(selected["request"]["delta"] + 0.15) < 1e-12
    assert selected["status"] == "feasible-but-unverified" and selected["ran"] is False
    assert selected["facts"][0]["clipped"] is False
    assert selected["facts"][0]["when"] == "flight"
    baseline = decision["baseline"]
    assert baseline["request"]["name"] == "kcp"
    assert abs(baseline["request"]["delta"] - 0.30) < 1e-12
    assert baseline["facts"][0]["when"] == "after_touchdown"
    assert baseline["facts"][0]["clipped"] is False
    joints = land_request.classify(dict(kind="land", name="kcp", delta=0.30, joints=[0.0]))
    assert joints["status"] == "UNSUPPORTED" and joints["facts"] == []
    rule = land_request.classify(dict(kind="land", name="kcp", delta=0.30, task_rule="land upright"))
    assert rule["status"] == "UNSUPPORTED" and rule["facts"] == []
    assert "land upright" not in str(rule["reason"])
    for name, delta in (("torso_dip", -0.10), ("t_ramp", 0.03), ("lean_dip", -0.03), ("k_e", 0.20)):
        rec = land_request.classify(dict(kind="land", name=name, delta=delta))
        assert rec["status"] == "failed" and rec["ran"] is False, (name, rec["status"])
        assert rec["facts"][0]["kind"] == "stored"
    ke = land_request.classify(dict(kind="land", name="k_e", delta=0.20))
    c07 = next(f for f in ke["facts"] if f["trial"] == "C07" and f["dt"] == 0.001)
    assert abs(c07["td_rod"] - c07["td_rod_counted"]) < 1e-9
    same = ad_land()
    assert same["status"] == selected["status"] and same["request"] == selected["request"]
    print("land request ok", "gap", round(decision["gap_rad"], 3),
          "clipped", clipped["facts"][0]["after"], "selected", selected["request"])
    plan = land_request.assert_phase_c_plan()
    again = land_request.choose()
    assert again["selected"]["request"] == selected["request"]
    print("phase c plan", plan["expert"]["name"], round(plan["expert"]["delta"], 6),
          "absorb", plan["task"]["delta"], "feedback", round(plan["feedback"]["delta"], 6))


def ad_land():
    ad = MovementLawAdapter()
    return ad.estimate_feasibility(dict(kind="land", name="waist_fly", delta=-0.15))


def check_strike():
    import json
    import math
    import strike_request as SR

    ad = MovementLawAdapter()
    assert "strike" in ad.available_effects()
    assert "land" in ad.available_effects()
    rule_text = "ball stays in the cone"
    rule = ad.estimate_feasibility(dict(kind="strike", effector="right_palm", target=list(SR.NOMINAL_POS), task_rule=rule_text))
    assert rule["status"] == "UNSUPPORTED" and rule["facts"] == [], rule
    assert rule_text not in str(rule["reason"])
    assert rule["ran"] is False
    joints = ad.estimate_feasibility(dict(kind="strike", effector="right_palm", target=list(SR.NOMINAL_POS), joints=[0.0]))
    assert joints["status"] == "UNSUPPORTED" and joints["facts"] == []
    unknown = ad.estimate_feasibility(dict(kind="strike", effector="nose", target=list(SR.NOMINAL_POS)))
    assert unknown["status"] == "UNSUPPORTED"
    assert "nose" not in str(unknown["reason"])
    missing = ad.estimate_feasibility(dict(kind="strike", effector="right_palm"))
    assert missing["status"] == "failed" and missing["ran"] is False

    nominal = ad.estimate_feasibility(dict(kind="strike", effector="right_palm", target=list(SR.NOMINAL_POS), aim=(0.1, -0.2)))
    perturbed = ad.estimate_feasibility(dict(kind="strike", effector="right_palm", target=list(SR.perturbed_pos())))
    assert nominal["status"] == "feasible-but-unverified", nominal
    assert perturbed["status"] == "feasible-but-unverified", perturbed
    assert nominal["ran"] is False and "cone" not in str(nominal).lower()
    assert "aim" not in nominal["facts"][0]

    failed_at = None
    reached_at = None
    for t in ad.targets:
        pos = t["hands"][0]["pos"]
        rec = ad.estimate_feasibility(dict(kind="reach", target=pos))
        if rec["status"] == "failed" and failed_at is None:
            failed_at = pos
        if rec["status"] == "executed" and reached_at is None:
            reached_at = pos
    assert failed_at is not None and reached_at is not None
    refused = ad.estimate_feasibility(dict(kind="strike", effector="right_palm", target=failed_at))
    assert refused["status"] == "failed" and refused["ran"] is False, refused
    held = ad.estimate_feasibility(dict(kind="strike", effector="right_palm", target=reached_at))
    assert held["status"] == "feasible-but-unverified", held
    assert any(f.get("kind") == "stored_reach" and f.get("status") == "executed" for f in held["facts"])

    far = ad.estimate_feasibility(dict(kind="strike", effector="right_palm", target=[1.50, -0.25, 0.70]))
    assert far["status"] == "feasible-but-unverified", far
    assert far["facts"][0]["refuses"] is False

    assert SR.perturbed_pos()[2] == SR.NOMINAL_POS[2] + SR.SHIFT[2]
    assert abs(SR.sphere_clearance() - 0.03) < 1e-9
    assert SR.sphere_clearance() > 0.02
    led = json.load(open(SR.ledger_path()))
    z = led["z"]
    n = 171
    assert abs(SR.amp_from_z(z[n]) - led["result"]["amp"]) < 1e-12
    lo, hi = SR.LEDGER_TSCALE_RANGE
    assert abs(SR.tscale_from_z(z[n + 1], lo, hi) - led["result"]["tscale"]) < 1e-12
    assert abs(SR.tscale_from_z(z[n + 1], 0.57, 1.17) - led["result"]["tscale"]) > 1e-3
    step = SR.expert_step(led["result"]["tscale"])
    assert abs(step["prior"] - SR.prior_tscale()) < 1e-15
    assert step["delta"] < 0
    assert abs(step["after"] - (step["stored"] + SR.QUARTER * (step["prior"] - step["stored"]))) < 1e-12
    straight = SR.aim_from((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    assert abs(straight[0]) < 1e-12 and abs(straight[1]) < 1e-12
    side = SR.aim_from((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert abs(side[1] - math.pi / 2) < 1e-12
    up = SR.aim_from((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert abs(up[0] - math.pi / 2) < 1e-12 and abs(up[1]) < 1e-12
    capped = SR.cap_aim((0.0, 0.0), (1.0, -1.0))
    assert abs(capped[0] - SR.AIM_CAP) < 1e-12 and abs(capped[1] + SR.AIM_CAP) < 1e-12
    revised, proposed, changed = SR.revise_aim((0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert changed and abs(revised[0] - SR.AIM_CAP) < 1e-12
    assert abs(proposed[0] - math.pi / 2) < 1e-12
    assert SR.contact_geometry(SR.BALL_RADIUS + SR.PALM_RADIUS)
    assert not SR.contact_geometry(SR.BALL_RADIUS + SR.PALM_RADIUS + 1e-4)
    print("strike request ok", "clearance", round(SR.sphere_clearance(), 3),
          "prior tscale", round(step["prior"], 4), "delta", round(step["delta"], 6),
          "after", round(step["after"], 6))


if __name__ == "__main__":
    check_order()
    check_adapter()
    check_land()
    check_strike()
