"""engine.setdown_model (landing model + edge-loss calibration) and results/v101/wide/predict_setdowns.py: closed forms, the record
harvest on synthetic benches, the fit/test split, the stored model's provenance, and prediction scoring."""
import importlib.util, json, math, os
import numpy as np
import pytest
from engine import setdown_model as SM

HERE = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(HERE, "..")
MODEL = dict(pooled=dict(mu=[0.0008, 0.008], sd=[0.002, 0.0018], n=400), dt={"0.001": dict(mu=[0.0007, 0.0079], sd=[0.002, 0.0018], n=200),
             "0.0005": dict(mu=[0.0008, 0.0081], sd=[0.002, 0.0018], n=200)}, delta=0.001, eps=0.007)


def test_closed_forms():
    assert SM.p_inside(0.01, 0.0, 1e-9) == pytest.approx(1.0) and SM.p_inside(0.01, 0.02, 0.0) == 0.0
    assert SM.p_inside(0.01, 0.0, 0.01) == pytest.approx(0.6827, abs=1e-4)
    assert SM.p_off((0.01, 0.01), (0.0, 0.01), (1e-6, 0.002)) == pytest.approx(0.5, abs=1e-3)          # centred on the edge
    assert SM.p_off((0.01, 0.01), (0.0, 0.003), (0.002, 0.002)) == pytest.approx(SM.p_off((0.01, 0.01), (0.0, -0.003), (0.002, 0.002)))


def test_poisson_binomial_matches_binomial():
    p, n, k = 0.2, 12, 4
    ge = sum(math.comb(n, j)*p**j*(1 - p)**(n - j) for j in range(k, n + 1)); le = sum(math.comb(n, j)*p**j*(1 - p)**(n - j) for j in range(k + 1))
    hi, lo = SM.poisson_binom_tail([p]*n, k); assert hi == pytest.approx(ge) and lo == pytest.approx(le)


def test_risk_ordering_aim_and_mirror():
    ps = [SM.p_fail_onto(k, MODEL) for k in ("cube2", "cube25", "cube", "cube4")]
    assert ps == sorted(ps, reverse=True) and ps[0] > 0.2 and ps[3] < 0.01
    assert SM.p_fail_onto("cube2", MODEL, aim=True) < 0.02                                    # the aim takes the bias out
    assert SM.p_fail_onto("cube2", MODEL, side="left") == pytest.approx(SM.p_fail_onto("cube2", MODEL))
    assert SM.p_fail_onto("cube2", dict(MODEL, delta=0.0)) < SM.p_fail_onto("cube2", MODEL)   # the edge shrink only adds risk
    assert SM.p_fail_onto("cube2", MODEL, dt=5e-4) > SM.p_fail_onto("cube2", MODEL, dt=1e-3)   # per-dt centre (8.1 vs 7.9 mm)


def _bench(tmp_path, name, steps_by_run, objs):
    rec = dict(task=name, spec=dict(scene=dict(objects=[dict(id=i, kind=k) for i, k in objs.items()])),
               runs=[dict(dt=dt, steps=st) for dt, st in steps_by_run])
    p = tmp_path/f"{name}.jsonl"; p.write_text(json.dumps(rec) + "\n"); return str(p)


def _st(i, pred, ok, why=(), res=None, tgt=(0.3, 0.0)):
    s = dict(step=i, pred=pred, ok=ok, reasons=list(why), place_dxy=[0.0, 0.1, 0.0], place=dict(target_xy=list(tgt)))
    if res is not None: s["world"] = dict(obj=dict(pos=[tgt[0] + res[0], tgt[1] + res[1], 0.7]))
    return s


def test_harvest_levels_classes_and_dedup(tmp_path):
    objs = dict(a="cube", b="cube25", c="cube2", d="cube2")
    steps = [_st(1, ["on", "b", "a"], True, res=(0.001, 0.008)), _st(2, ["on", "c", "b"], False, ("place_err>=2cm", "tipped")),
             _st(3, ["relay", "d"], True, res=(0.0, 0.007)), _st(4, ["on", "d", "a"], False, ("dropped", "lift<9cm", "tipped"))]
    f = _bench(tmp_path, "t0", [(1e-3, steps)], objs); g = _bench(tmp_path, "t0dup", [(1e-3, steps)], objs)
    rows = SM.harvest([f, f.replace("t0", "t0")])                                          # the same file twice: deduplicated
    assert [(r["lvl"], r["top"], r["off"], r["pick_fail"]) for r in rows] == [(2, "cube", False, False), (3, "cube25", True, False),
                                                                           (1, None, False, False), (2, "cube", False, True)]
    assert rows[0]["res"] == pytest.approx([0.001, 0.008]) and rows[1]["res"] is None
    assert len(SM.harvest([f, g])) == 8                                                     # other task names are other records


def test_fit_recovers_and_split_is_disjoint():
    rng = np.random.default_rng(0); rows = []
    for i in range(300):
        dt = (1e-3, 5e-4)[i % 2]; e = [rng.normal(0.001, 0.002), rng.normal(0.008, 0.0018)]
        rows.append(dict(lvl=2, top=("cube", "cube4")[i % 2], res=e, ok=True, off=False, pick_fail=False, hand="right", dt=dt, src="x"))
    rows += [dict(lvl=3, top="cube2", res=None, ok=i % 4 != 0, off=i % 4 == 0, pick_fail=False, hand="right", dt=1e-3, src=f"s{i % 3}") for i in range(40)]
    M = SM.fit(rows)
    assert M["pooled"]["mu"] == pytest.approx([0.001, 0.008], abs=4e-4) and M["pooled"]["sd"][1] == pytest.approx(0.0018, abs=3e-4)
    assert not any(SM.is_fit(r) and SM.is_test(r) for r in rows) and sum(map(SM.is_test, rows)) == 40
    d = SM.fit_delta(rows, M); assert 0.0 <= d <= 0.004
    assert SM.p_fail_onto("cube2", dict(M, delta=d)) == pytest.approx(0.25, abs=0.08)       # the fitted edge reproduces the 1/4 failure rate
    cv = SM.cv_delta(rows); assert len(cv["folds"]) == 3 and sum(c["n"] for c in cv["per_top"]) == 40


def test_stored_model_reproduces_from_records():
    """results/v101/wide/setdown_model.json is what the harvest + fit of the benched records gives (provenance)."""
    stored = json.load(open(os.path.join(V, "results/v101/wide/setdown_model.json")))
    rows = SM.harvest(SM.default_paths()); M = SM.fit(rows)
    if len(rows) != stored["n_rows"]: pytest.skip(f"records changed since the model was stored ({len(rows)} vs {stored['n_rows']} rows)")
    assert M["pooled"] == stored["model"]["pooled"] and SM.fit_delta(rows, M) == pytest.approx(stored["model"]["delta"])
    pure = {c["top"]: c for c in stored["pure_test"]}; cv = {c["top"]: c for c in stored["cv"]["per_top"]}
    assert pure["cube2"]["observed"] == 8 and pure["cube2"]["expected"] < cv["cube2"]["expected"]   # the stated finding: the pure model under-predicts


@pytest.fixture(scope="module")
def PS():
    spec = importlib.util.spec_from_file_location("predict_setdowns_t", os.path.join(V, "results/v101/wide/predict_setdowns.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_score_probe(PS):
    pred = dict(probe=dict(runs=[dict(obj="cube2", top="cube2", aim=a, dt=1e-3, pert=dict(dx=0.0, dy=dy), p_fail=p)
                                 for a, p in ((0, 0.3), (1, 0.01)) for dy in (0.0, -0.03)]))
    rows = [dict(obj="cube2", top="cube2", aim=0, dt=1e-3, pert=dict(dx=0.0, dy=0.0), ok=False, reasons=["tipped"]),
            dict(obj="cube2", top="cube2", aim=0, dt=1e-3, pert=dict(dx=0.0, dy=-0.03), ok=False, reasons=["dropped"]),       # pick failure: not scored
            dict(obj="cube2", top="cube2", aim=1, dt=1e-3, pert=dict(dx=0.0, dy=0.0), ok=True, reasons=[]),
            dict(obj="cube2", top="cube2", aim=1, dt=1e-3, pert=dict(dx=0.0, dy=-0.03), ok=True, reasons=[], harness_error=True)]
    s = PS.score(pred, rows); assert (s["n"], s["observed"], s["expected"]) == (2, 1, 0.31)


def test_score_plans_and_run_files(PS, tmp_path):
    pred = dict(plans=[dict(task="wide94_1", arms={"v1_aim0_0.001": dict(steps=[[2, "cube2", 0.3], [3, "cube", 0.01]]),
                                                   "v2_aim1_0.001": dict(steps=[[2, "cube2", 0.02]])})])
    run = dict(steps=[dict(step=1, ok=True), dict(step=2, ok=False, reasons=["place_err>=2cm", "tipped"])])     # step 3 never ran
    (tmp_path/"wide94_1_v1_0.001.json").write_text(json.dumps(dict(spec={}, run=run)))
    (tmp_path/"wide94_1_aim1_0.001.json").write_text(json.dumps(dict(spec={}, run=dict(steps=[dict(step=2, ok=True)]))))
    (tmp_path/"ab_wide_s94.jsonl").write_text("")
    rows = PS.run_files(str(tmp_path)); assert sorted(r[1] for r in rows) == ["aim1", "v1"]
    s = PS.score(pred, rows, wide_plan=2); assert (s["n"], s["observed"], s["expected"], s["unmatched"]) == (2, 1, 0.32, [])


def test_inside_face_is_yaw_aware():
    assert SM.inside_face((0.014, 0.0), (0, 0), (0.015, 0.015), 0.0) and not SM.inside_face((0.016, 0.0), (0, 0), (0.015, 0.015), 0.0)
    assert SM.inside_face((0.020, 0.0), (0, 0), (0.015, 0.015), np.radians(45))          # a corner points along x at 45 deg (21.2 mm)
    assert not SM.inside_face((0.014, 0.0), (0, 0), (0.015, 0.015), 0.0, shrink=0.002)


def test_p_fail_stack_terms():
    col = [dict(kind="cube", xy=(0.0, 0.0), yaw=0.0, mass=0.06), dict(kind="cube2", xy=(0.0, 0.0), yaw=0.0, mass=0.02)]
    a = SM.p_fail_stack(col, dict(kind="block42", mass=0.045), MODEL, n=3000)
    assert a["p_fail"] == pytest.approx(SM.p_fail_onto("cube2", MODEL), abs=0.03) and a["p_stack"] < 0.01       # centred: edge term only
    off = [col[0], dict(col[1], xy=(0.0, 0.009))]
    b = SM.p_fail_stack(off, dict(kind="block42", mass=0.045), MODEL, n=3000, delta_stack=0.003)
    assert b["p_stack"] > 0.3 and b["p_fail"] > a["p_fail"] + 0.3                         # the offset support adds whole-stack losses
    assert SM.p_fail_stack(off, dict(kind="block42", mass=0.045), MODEL, aim=True, n=3000, delta_stack=0.003)["p_fail"] < 0.05
