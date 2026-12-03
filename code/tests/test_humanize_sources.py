"""Translators of external task libraries onto the G1 (BEHAVIOR-1K, LIBERO, RoboCasa): grounding, roles, the receptacle rule,
layout, and the ast reading of RoboCasa success checks. No physics; the planner is not called."""
import ast, os, tempfile
import pytest
from movement_law.humanize import b1k_wide as W

BDDL = """(define (problem toy-0) (:domain behavior-1k)
 (:objects toy.n.01_1 toy.n.01_2 toy.n.01_3 - toy.n.01  box.n.01_1 box.n.01_2 - box.n.01  floor.n.01_1 - floor.n.01
           plate.n.01_1 - plate.n.01  apple.n.01_1 - apple.n.01  table.n.02_1 - table.n.02  agent.n.01_1 - agent.n.01)
 (:init (ontop toy.n.01_1 floor.n.01_1) (ontop toy.n.01_2 floor.n.01_1) (ontop toy.n.01_3 floor.n.01_1)
        (ontop box.n.01_1 floor.n.01_1) (ontop apple.n.01_1 table.n.02_1) (ontop plate.n.01_1 table.n.02_1)
        (inroom floor.n.01_1 living_room) (inroom table.n.02_1 dining_room) (ontop agent.n.01_1 floor.n.01_1))
 (:goal (and (forall (?toy.n.01 - toy.n.01) (exists (?box.n.01 - box.n.01) (inside ?toy.n.01 ?box.n.01)))
             (ontop ?apple.n.01_1 ?plate.n.01_1)))"""


def _write(txt):
    d = tempfile.mkdtemp(); p = os.path.join(d, "problem0.bddl"); open(p, "w").write(txt); return p


def test_ground_forall_exists():
    objs, init, goal = W.parse(_write(BDDL))
    lits = W.ground(goal, objs)
    inside = [l for l in lits if l[1] == "inside"]
    assert len(inside) == 3 and {l[2][1] for l in inside} == {"box.n.01_1"}          # exists: one recorded choice (the first)
    assert (False, "ontop", ["apple.n.01_1", "plate.n.01_1"]) in lits                  # ?-prefixed instance names resolve


def test_translate_roles_and_layout():
    t = W.translate("toy", path=_write(BDDL))
    assert ["on", "apple.n.01_1", "plate.n.01_1"] in t["goals"]                        # movable support -> base
    assert all(g[0] == "in" for g in t["goals"] if g[1].startswith("toy"))
    assert t["region_kind"]["box.n.01_1"] == "bin" and "container_as_open_bin" in t["subs"]
    spec = W.layout_v2(t, sp=0.10)
    ids = {o["id"] for o in spec["scene"]["objects"]}
    assert all(a in ids for g in spec["goal"] for a in g[1:])
    assert "proxy_scale" in spec["b1k"]["substitutions"]


def test_vacuous_literal_dropped():
    txt = BDDL.replace("(ontop ?apple.n.01_1 ?plate.n.01_1)", "(ontop ?apple.n.01_1 ?table.n.02_1)")
    t = W.translate("toy", path=_write(txt))
    assert any("apple" in v for v in t["vacuous"]) and not any(g[1].startswith("apple") for g in t["goals"])


def test_receptacle_receiving_two_objects_becomes_region():
    goals = [["on", "a", "board"], ["on", "b", "board"], ["on", "c", "plate"]]; rk = {}; subs = set()
    W.multi_base_to_region(goals, rk, subs)
    assert goals[0][0] == goals[1][0] == "in" and goals[2][0] == "on" and rk["board"] == "target" and "receptacle_as_region" in subs


def test_large_container_split_into_regions():
    txt = BDDL.replace("toy.n.01_1 toy.n.01_2 toy.n.01_3 - toy.n.01", "toy.n.01_1 toy.n.01_2 toy.n.01_3 toy.n.01_4 toy.n.01_5 - toy.n.01")
    t = W.translate("toy", path=_write(txt))
    assert len({g[2] for g in t["goals"] if g[1].startswith("toy")}) == 2 and "large_place_as_several_regions" in t["subs"]


def test_proxy_kinds_are_certified_pinch_kinds():
    from engine import catalog_ext as CX
    ok = {"cube", "cube25", "cube2"} | set(CX.CERTIFIED)
    for n in ("pen", "bottle", "book", "apple", "toy_figure", "mug"):
        assert W.proxy_kind(n) in ok


def test_robocasa_check_literals():
    from movement_law.humanize import robocasa as R
    src = '''
def _check_success(self):
    a = OU.check_obj_in_receptacle(self, "egg1", "saucepan")
    b = OU.obj_inside_of(self, "milk", self.fridge)
    c = self.stove.is_burner_on("front_left")
    d = OU.gripper_obj_far(self, obj_name="saucepan")
    return a and b and c and d and self.fridge.is_closed(env=self)
'''
    fn = ast.parse(src).body[0]; lits = R.check_literals(fn)
    kinds = {(l[1], tuple(l[2])) for l in lits}
    assert ("on", ("egg1", "saucepan")) in kinds and ("inside", ("milk", "fridge")) in kinds
    assert any(l[1] == "press" for l in lits) and any(l[1] == "open" and l[0] for l in lits)       # is_closed -> close (neg open)


def test_robocasa_unknown_helper_refused():
    from movement_law.humanize import robocasa as R
    fn = ast.parse("def _check_success(self):\n    return OU.check_something_new(self, 'x')\n").body[0]
    with pytest.raises(W.Unsupported):
        R.check_literals(fn)


def test_libero_owner_and_goal_parse():
    from movement_law.humanize import libero as L
    objs = {"bowl_1": "bowl"}; fix = {"wooden_cabinet_1": "wooden_cabinet", "kitchen_table": "kitchen_table"}
    assert L.owner("wooden_cabinet_1_top_region", objs, fix) == ("wooden_cabinet_1", "top_region")
    assert L.owner("bowl_1", objs, fix) == ("bowl_1", "")


def test_report_rerun_supersedes_and_both_dt():
    import json
    from movement_law.humanize import b1k_report as R
    seg = [dict(kind="wide", spec={"goal": [["on", "a", "b"]]})]
    def rec(d, dt, ok, segs=seg): return dict(activity="x", dt=dt, ok=ok, segments=[dict(kind="wide", ok=ok)], plan=dict(segments=segs))
    a, b, c = tempfile.mkdtemp(), tempfile.mkdtemp(), tempfile.mkdtemp()
    json.dump(rec(a, 0.001, False), open(f"{a}/x_0.001.json", "w")); json.dump(rec(b, 0.001, True), open(f"{b}/x_0.001.json", "w"))
    json.dump(rec(c, 0.0005, True), open(f"{c}/x_0.0005.json", "w"))
    recs = R.load([a, b, c]); s = R.summary(recs)
    assert s["by_source"]["BEHAVIOR-1K"] == "1/1" and s["both_dt"]["BEHAVIOR-1K"]["both"] == 1
    json.dump(rec(c, 0.0005, True, segs=[dict(kind="wide", spec={"goal": []})]), open(f"{c}/x_0.0005.json", "w"))
    s = R.summary(R.load([a, b, c])); assert s["both_dt"]["BEHAVIOR-1K"] == dict(both=0, fine_run=1, plan_changed=1)


def test_nextto_three_objects_one_anchor_becomes_region():
    txt = BDDL.replace("(ontop ?apple.n.01_1 ?plate.n.01_1)", "").replace(
        "(forall (?toy.n.01 - toy.n.01) (exists (?box.n.01 - box.n.01) (inside ?toy.n.01 ?box.n.01)))",
        "(forall (?toy.n.01 - toy.n.01) (nextto ?toy.n.01 ?table.n.02_1))")
    t = W.translate("toy", path=_write(txt))
    assert all(g[0] == "in" and g[2] == "table.n.02_1" for g in t["goals"]) and "nextto_as_region" in t["subs"]


def test_support_that_is_itself_placed_is_a_moved_container():
    # two objects onto the plate make it a region; the plate itself goes into a box -> a moved container (fill + carry segments)
    txt = BDDL.replace("(ontop ?apple.n.01_1 ?plate.n.01_1)", "(ontop ?apple.n.01_1 ?plate.n.01_1) (ontop ?toy.n.01_1 ?plate.n.01_1) (inside ?plate.n.01_1 ?box.n.01_2)").replace(
        "(forall (?toy.n.01 - toy.n.01) (exists (?box.n.01 - box.n.01) (inside ?toy.n.01 ?box.n.01)))", "")
    with pytest.raises(W.Unsupported, match="container is itself moved"):
        W.translate("toy", path=_write(txt))


def test_robocasa_unrolls_loop_built_names():
    from movement_law.humanize import robocasa as R
    src = '''
def _check_success(self):
    vegetables = ["veg1", "veg2"]
    on = all(OU.check_obj_in_receptacle(self, v, "cutting_board") for v in vegetables)
    ice = all([OU.obj_inside_of(self, f"ice_cube{i}", self.blender) for i in range(self.n)])
    return on and ice
'''
    fn = ast.parse(src).body[0]
    with pytest.raises(W.Unsupported):
        R.check_literals(fn)
    lits = R.check_literals(R.unroll(fn, {"n": 2}))
    assert {tuple(l[2]) for l in lits} == {("veg1", "cutting_board"), ("veg2", "cutting_board"), ("ice_cube0", "blender"), ("ice_cube1", "blender")}
