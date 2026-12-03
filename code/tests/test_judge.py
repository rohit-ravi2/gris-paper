"""results/v101/wide/judge.py on synthetic records: the pre-registered bars, applied as written."""
import importlib.util, os
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="module")
def J():
    spec = importlib.util.spec_from_file_location("judge_t", os.path.join(HERE, "..", "results", "v101", "wide", "judge.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def _ab(task, v1, v2):
    return dict(task=task, runs={"v1_0.001": dict(ok=v1[0]), "v1_0.0005": dict(ok=v1[1]), "v2_0.001": dict(ok=v2[0]), "v2_0.0005": dict(ok=v2[1])})


def test_ab_adopts_on_a_clean_gain(J):
    v = J.judge_ab_plan2([_ab("wide94_0", (1, 1), (1, 1)), _ab("wide94_3", (0, 0), (1, 0))])
    assert v["adopt_v2_default"] and v["pooled"] == dict(v1=2, v2=3) and v["gains"] == [("wide94_3", "0.001")] and v["stage2_allowed"]


def test_ab_one_loss_blocks_adoption_and_stage2(J):
    v = J.judge_ab_plan2([_ab("wide94_0", (1, 1), (1, 0)), _ab("wide94_3", (0, 0), (1, 1))])
    assert not v["adopt_v2_default"] and v["losses"] == [("wide94_0", "0.0005")] and not v["stage2_allowed"] and not v["killed_no_loss"]


def test_ab_ties_do_not_adopt(J):
    assert not J.judge_ab_plan2([_ab("wide94_0", (1, 0), (1, 0))])["adopt_v2_default"]


def _p(obj, top, aim, dt, dy, ok, ry):
    return dict(obj=obj, top=top, aim=aim, dt=dt, pert=dict(dx=0.0, dy=dy), ok=ok, res_xy=[0.0008, ry])


def test_probe_mechanism_and_effect(J):
    recs = []
    for aim, ry in ((0, 0.008), (1, 0.0005)):
        for i, dy in enumerate((0.0, -0.01, -0.02, -0.03, -0.05)):
            recs.append(_p("cube2", "cube2", aim, 1e-3, dy, ok=(aim == 1 or i > 1), ry=ry + 0.001*(i - 2)))
            recs.append(_p("cube", "cube25", aim, 1e-3, dy, ok=True, ry=ry))
    v = J.judge_stack_probe(recs)
    assert v["H1"] and v["shift_mm"] == pytest.approx(7.5) and v["H2"]["cube2_top"] == dict(off=2, on=0, n=5, expect="off 3-8, on <= 2")
    assert not v["kill4_mechanism_wrong"] and not v["losses"] and v["stageB_allowed"]


def test_probe_kills(J):
    recs = [_p("cube2", "cube2", a, 1e-3, dy, ok=(a == 0), ry=0.008) for a in (0, 1) for dy in (0.0, -0.03)]
    v = J.judge_stack_probe(recs)
    assert v["kill4_mechanism_wrong"] and v["kill5_losses"] and len(v["losses"]) == 2 and not v["stageB_allowed"]


def _p2(obj, top, arm, dt, dy, ok, ry):
    return dict(obj=obj, top=top, arm=arm, dt=dt, pert=dict(dx=0.0, dy=dy), ok=ok, res_top_xy=[0.0008, ry])


def test_probe2_adopts_column_when_it_centres_and_never_loses(J):
    recs = []
    for i, dy in enumerate((0.0, -0.01, -0.02, -0.03, -0.05)):
        for dt in (1e-3, 5e-4):
            recs += [_p2("cube2", "cube2", "plain", dt, dy, ok=i > 1, ry=0.008), _p2("cube2", "cube2", "column", dt, dy, ok=True, ry=0.0005),
                     _p2("cube2", "cube2", "aim", dt, dy, ok=True, ry=-0.0002)]
    v = J.judge_stack_probe2(recs)
    assert v["adopt_column"] and v["cube2_top_failures"] == dict(plain=4, column=0, aim=0) and v["res_top_y_mm"]["column"] == pytest.approx(0.5)
    recs[1] = dict(recs[1], ok=False); recs[0] = dict(recs[0], ok=True)            # column now loses where plain passed
    v = J.judge_stack_probe2(recs); assert not v["adopt_column"] and v["losses_column_vs_plain"]


def test_probe2_uninformative_without_the_class(J):
    recs = [_p2("cube2", "cube2", a, 1e-3, dy, ok=True, ry=0.008 if a == "plain" else 0.0) for a in ("plain", "column", "aim") for dy in (0.0, -0.03)]
    v = J.judge_stack_probe2(recs); assert v["uninformative"] and not v["adopt_column"]


def _col(task, c0, c1, high=(), fail_step=None, selected=True):
    run = lambda ok: dict(ok=ok, fail=None if ok else dict(step=fail_step, pred=["on", "a", "b"], reasons=["tipped"]))
    return dict(task=task, selected=selected, plan=dict(col0=dict(high=list(high))),
                runs={"col0_0.001": run(c0[0]), "col0_0.0005": run(c0[1]), "col1_0.001": run(c1[0]), "col1_0.0005": run(c1[1])})


def test_column_ab_bar(J):
    v = J.judge_ab_column([_col("wide97_3", (0, 0), (1, 1), high=[9], fail_step=9), _col("wide97_1", (1, 1), (1, 1)), _col("wide97_0", (1, 1), (1, 1), selected=False)])
    assert v["adopt_column_default"] and v["pooled"] == dict(col0=2, col1=4) and v["not_selected"] == 1 and v["high_setdown_failures"] == dict(col0=2, col1=0)
    v = J.judge_ab_column([_col("wide97_1", (1, 1), (1, 1)), _col("wide97_3", (0, 1), (0, 1))])
    assert not v["adopt_column_default"] and v["no_gain_no_loss"] and v["stage2_allowed"]          # equal: stays opt-in, recorded
    v = J.judge_ab_column([_col("wide97_1", (1, 1), (1, 0)), _col("wide97_3", (0, 0), (1, 1))])
    assert not v["adopt_column_default"] and not v["stage2_allowed"] and v["losses"] == [("wide97_1", "0.0005")]
    v = J.judge_ab_column([_col("wide97_1", (1, 0), (0, 1)), _col("wide98_1", (1, 1), (1, 1))])       # a cell goes down: no adoption
    assert not v["every_cell_ge"] and not v["adopt_column_default"]


def _yp(kind, yd, carry, dt, ok, ry, turned=0.0):
    return dict(kind=kind, yaw_deg=yd, carry=carry, dt=dt, ok=ok, res_xy=[0.0, ry], turned_deg=turned)


def test_yaw_place_bands_and_hypotheses(J):
    recs = []
    for dt in (1e-3, 5e-4):
        for yd in (0.0, 30.0): recs += [_yp("cube", yd, c, dt, True, 0.008) for c in (0.06, 0.16)]
        for yd in (37.5, 45.0, -45.0):
            recs += [_yp("cube", yd, 0.16, dt, yd != 37.5, 0.021, turned=40.0), _yp("cube", yd, 0.06, dt, True, 0.009, turned=40.0)]
    v = J.judge_yaw_place(recs)
    assert v["per_kind"]["cube"]["0.16"]["band_deg"] == 30.0 and v["per_kind"]["cube"]["0.06"]["band_deg"] == 45.0
    assert v["H1_failing_range"] and v["H2_short_hop_fix"] is True and v["turned_deg_hi_mean"] == 40.0
    same = [dict(r, res_xy=[0.0, 0.021]) if r["carry"] == 0.06 and abs(r["yaw_deg"]) >= 37.5 else r for r in recs]
    assert J.judge_yaw_place(same)["H2_short_hop_fix"] is False                                  # the offset comes from the pick
    assert not J.judge_yaw_place([dict(r, ok=False) if r["yaw_deg"] == 0.0 else r for r in recs])["H1_failing_range"]


def test_yaw_place_fix_arms(J):
    base = [dict(_yp("cube", yd, 0.16, dt, ok, ry), arm="base", inhand_xy=[0.0, ih]) for dt in (1e-3, 5e-4)
            for yd, ok, ry, ih in ((0.0, True, 0.008, 0.0), (30.0, True, 0.008, 0.0), (45.0, False, 0.021, 0.013), (-45.0, True, 0.018, 0.010))]
    align = [dict(_yp("cube", yd, 0.16, dt, True, 0.009), arm="align", yaw_turn_deg=yd) for dt in (1e-3, 5e-4) for yd in (45.0, -45.0)]
    inh = [dict(_yp("cube", 45.0, 0.16, dt, True, 0.010), arm="inhand") for dt in (1e-3, 5e-4)] + \
          [dict(_yp("cube", -45.0, 0.16, 1e-3, False, 0.030), arm="inhand")]                                    # a loss: base passed there
    v = J.judge_yaw_place(base + align + inh)
    assert v["fixes"]["align"]["candidate"] and v["fixes"]["align"]["gains"] and v["fixes"]["align"]["turn_fallbacks"] == 0
    assert not v["fixes"]["inhand"]["candidate"] and v["fixes"]["inhand"]["losses"] == [("cube", -45.0, 0.16, 1e-3)]
    assert v["inhand_offline_dev_mm"] == pytest.approx(0.0, abs=0.1)                  # res_y - inhand_y = 8 mm in every high-yaw base run
    assert v["per_kind"]["cube"]["0.16"]["band_deg"] == 30.0 and v["n"] == len(base) + len(align) + len(inh)
