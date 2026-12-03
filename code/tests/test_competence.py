"""Effect-family ledger. No MuJoCo. Run: python3 tests/test_competence.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.competence import (
    Card,
    Experiment,
    Ledger,
    TaskChange,
    catalog,
    check_prediction_edit,
    classify_artifact,
    close_card,
    compose,
    cover,
    growth,
    harry,
    household_tasks,
    impulse_tasks,
    launch_allowed,
    open_cards,
    propose,
    ready_cards,
    recognize,
    repertoire,
    reusable,
    stage_report,
    transition,
)


def test_impulse_shares_a_name_and_has_no_verified_construction():
    g = growth(impulse_tasks())
    assert g["n_tasks"] == 3
    assert g["vocabulary_new"] == 0
    assert g["physical_verified"] == 0
    assert g["reusable_constructions"] == 0
    assert g["executable_tasks"] == 0
    assert "impulse" in g["missing"]


def test_a_second_place_task_adds_no_family():
    from engine.competence import Capability
    extra = household_tasks()[:1] + (
        TaskChange("put_block_on_shelf", "A rigid block rests on the shelf.", ("contact", "relocate")),
    )
    first, second = growth(household_tasks()[:1]), growth(extra)
    assert first["n_families"] == second["n_families"]
    assert first["missing"] == second["missing"]
    shared = Capability("contact", "pinch_vertical_face", "verified", "rigid", "synthetic",
                        tasks_passed=("put_cube_on_tray", "put_block_on_shelf"))
    caps = tuple(c for c in repertoire() if c.family != "contact") + (shared,)
    assert len(reusable(caps)) == 1
    alone = Capability("contact", "pinch_vertical_face", "verified", "rigid", "synthetic",
                       tasks_passed=("put_cube_on_tray",))
    caps1 = tuple(c for c in repertoire() if c.family != "contact") + (alone,)
    assert reusable(caps1) == ()


def test_jar_and_cloth_are_missing_families():
    by = {t.name: cover(t) for t in household_tasks()}
    assert "constrained_rotation" in by["open_jar"]["missing"]
    assert "deformable" in by["fold_shirt"]["missing"]
    assert by["fold_shirt"]["executable"] is False
    assert by["make_breakfast"]["executable"] is False
    home = growth(household_tasks())
    assert home["one_for_one"] is False
    assert home["n_new"] >= 4
    assert home["executable_tasks"] == 0
    assert "transform" in home["not_effects"]
    assert "transform" not in home["missing"]


def test_symbolic_cook_does_not_cover_a_rigid_task():
    rigid = TaskChange("heat_by_contact", "A rigid object changes state by contact alone.", ("transform",), "rigid")
    row = cover(rigid)
    assert "transform" in row["missing"]


def test_compose_does_not_invent_a_controller():
    ok = compose(("contact", "relocate"))
    assert ok["order_ok"] and ok["invented"] is False and ok["executable"] is False
    assert "contact" in ok["missing"]
    bad = compose(("relocate",))
    assert bad["order_ok"] is False
    jar = compose(("contact", "constrained_rotation"))
    assert jar["order_ok"] and "constrained_rotation" in jar["missing"] and jar["invented"] is False


def test_missing_effect_is_not_relabelled():
    fold = next(t for t in household_tasks() if t.name == "fold_shirt")
    cube = next(t for t in household_tasks() if t.name == "put_cube_on_tray")
    assert recognize(fold)["decision"] == "missing_family"
    assert "deformable" in recognize(fold)["missing"]
    assert recognize(cube)["decision"] == "missing_family"
    assert "contact" in recognize(cube)["missing"]
    home = growth(household_tasks())
    assert "join_separate" in home["not_effects"]
    assert "transform" in home["not_effects"]
    assert "relocate" in home["not_effects"]
    assert "join_separate" not in home["missing"]


def test_harry_refuses_goalpost_moves():
    base = next(e.card for e in catalog() if e.card.name == "approach_swept")
    moved = Card(base.name, base.question, base.mechanisms, base.measurement,
                 base.touches + ("pad_height",), tim=base.tim)
    assert harry(moved)["accepted"] is False
    forced = Card(base.name, base.question, base.mechanisms, base.measurement,
                  ("force_existing_family",), tim=base.tim)
    assert harry(forced)["accepted"] is False
    discount = Card("cheap_dump", "price", ("underpriced_legal", "constraint_leak"),
                    "rerun", ("action_price",), cost_rule="discount_0.3", tim="search")
    assert harry(discount)["accepted"] is False
    no_dt = Card(base.name, base.question, base.mechanisms, base.measurement, tim=base.tim, both_dt=False)
    assert harry(no_dt)["accepted"] is False
    try:
        Card("one", "q", ("only_one",), "m", tim="t")
        raise AssertionError("a single mechanism must not be a card")
    except ValueError:
        pass


def test_open_cards_are_the_preregistered_queue():
    cards = open_cards()
    assert [c.name for c in cards] == []
    history = {e.card.name: e for e in catalog()}
    assert history["p3_transition"].state == "inconclusive"
    assert history["p3_transition"].survived == ("order_unresolved",)
    assert "geometric_leads" not in history["p3_transition"].survived
    assert history["p3_hold"].state == "completed"
    assert history["dump_price"].state == "completed"
    assert history["dump_price"].survived == ("underpriced_legal",)
    assert "constraint_leak" not in history["dump_price"].survived
    assert history["approach_side"].state == "inconclusive"
    assert history["p3_contact_response"].state == "completed"
    assert history["p3_contact_response"].survived == (
        "coupled_response", "separation_confounded", "local_contact_soft",
    )
    assert "compliant_predicts" not in history["p3_contact_response"].survived
    assert history["approach_swept"].state == "completed"
    assert history["approach_swept"].survived == (
        "destination_infeasible", "sphere_regression",
    )
    assert "swept_path_clears" not in history["approach_swept"].survived
    assert harry(history["approach_swept"].card)["accepted"]
    assert "pad_height" not in history["approach_swept"].card.touches
    assert "p3_transition" not in [c.name for c in cards]
    assert "p3_contact_response" not in [c.name for c in cards]
    assert "approach_swept" not in [c.name for c in cards]
    assert history["p3_collapse_window"].state == "completed"
    assert history["p3_collapse_window"].survived == ("collapse_reproduced", "collapse_shared")
    assert "timestep_divergence" not in history["p3_collapse_window"].survived
    assert "p3_collapse_window" not in [c.name for c in cards]
    assert harry(history["p3_collapse_window"].card)["accepted"]
    led = Ledger()
    assert propose(led) is None
    close_card(led, history["p3_collapse_window"].card, ())
    assert led.entries[-1].payload["none_survived"] is True
    assert propose(led) is None
    assert launch_allowed(led, "p3_contact_response")["allowed"] is False
    assert launch_allowed(led, "approach_swept")["allowed"] is False
    assert launch_allowed(led, "p3_collapse_window")["allowed"] is False
    try:
        led.rewrite(0, survived=())
        raise AssertionError("rewrite must fail")
    except PermissionError:
        pass
    try:
        close_card(led, history["p3_collapse_window"].card, ("invented_mechanism",))
        raise AssertionError("unknown mechanism must fail")
    except ValueError:
        pass


def test_lifecycle_keeps_history_out_of_the_queue():
    assert transition("preregistered", "running") == "running"
    assert transition("running", "falsified") == "falsified"
    assert transition("running", "invalidated") == "invalidated"
    assert transition("running", "inconclusive") == "inconclusive"
    assert transition("proposed", "cancelled") == "cancelled"
    try:
        transition("completed", "preregistered")
        raise AssertionError("a completed card must not reopen")
    except ValueError:
        pass
    try:
        check_prediction_edit("running", "gain is through origin", "gain may have an intercept")
        raise AssertionError("a running card must keep its prediction")
    except PermissionError:
        pass
    assert check_prediction_edit("preregistered", "a", "a") == "a"
    sample = Card("sample_contact", "q", ("compliant_predicts", "coupled_response"), "m", tim="t")
    done = Experiment(sample, "completed", survived=("compliant_predicts",), predictions_frozen=True)
    waiting = Experiment(
        Card("later", "q", ("one", "two"), "m", tim="t"),
        "preregistered", depends_on=("sample_contact",), predictions_frozen=True,
    )
    blocked = Experiment(
        Card("after_bad", "q", ("one", "two"), "m", tim="t"),
        "preregistered", depends_on=("dropped",), predictions_frozen=True,
    )
    dropped = Experiment(
        Card("dropped", "q", ("one", "two"), "m", tim="t"),
        "invalidated", predictions_frozen=True,
    )
    assert [c.name for c in ready_cards((done, waiting))] == ["later"]
    assert ready_cards((dropped, blocked)) == ()
    try:
        ready_cards((done, done))
        raise AssertionError("a second version must not overwrite")
    except ValueError:
        pass
    assert classify_artifact(None) == "absent"
    assert classify_artifact({"rows": [1]}) == "partial"
    assert classify_artifact({"interpretation": {"survived": []}}) == "complete"
    assert classify_artifact({"invalidated": True, "interpretation": {}}) == "invalidated"
    assert launch_allowed(Ledger(), "p3_transition")["allowed"] is False
    assert launch_allowed(Ledger(), "p3_contact_response")["allowed"] is False
    assert launch_allowed(Ledger(), "approach_swept")["allowed"] is False
    assert launch_allowed(Ledger(), "p3_collapse_window")["allowed"] is False


def test_stages_past_discovery_are_not_started():
    rep = stage_report()
    assert rep["next_card"] is None
    assert rep["stages"]["04_household_sim"].startswith("not started")
    assert rep["stages"]["05_open_ended"].startswith("not started")
    assert rep["impulse"]["physical_verified"] == 0
    assert rep["impulse"]["reusable_constructions"] == 0
    assert rep["household"]["n_new"] > 0
    assert rep["household"]["executable_tasks"] == 0
    assert all(c.family in {
        "impulse", "sustained_force", "contact", "relocate", "support", "absorb",
        "constrained_rotation", "deformable", "transfer", "transform", "join_separate",
    } for c in repertoire())


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception as exc:
            failed += 1
            print("FAIL", fn.__name__, type(exc).__name__, exc)
    print(f"{len(tests) - failed} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run()
