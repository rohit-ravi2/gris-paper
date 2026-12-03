"""Set-down aim correction (object_path.aim_offset) and the planner's top-margin risk (wide_plan.top_margin / plan_risks): no physics."""
import json, os
import numpy as np
import pytest
from engine import object_path as OP, task_wide as TW, wide_plan as WP

HERE = os.path.dirname(os.path.abspath(__file__))


def test_aim_off_by_default(monkeypatch):
    monkeypatch.delenv("PLACE_AIM", raising=False)
    assert np.all(OP.aim_offset("right") == 0) and np.all(OP.aim_offset("left") == 0)


def test_aim_cancels_the_bias_and_mirrors_for_the_left(monkeypatch):
    monkeypatch.setenv("PLACE_AIM", "1"); monkeypatch.delenv("PLACE_AIM_BIAS", raising=False)
    r, l = OP.aim_offset("right"), OP.aim_offset("left")
    assert np.allclose(r, [-0.0008, -0.0080, 0.0]) and np.allclose(l, [-0.0008, +0.0080, 0.0])
    monkeypatch.setenv("PLACE_AIM_BIAS", "0.001,0.005")
    assert np.allclose(OP.aim_offset("right"), [-0.001, -0.005, 0.0])


def test_margin_orders_the_benched_tops(monkeypatch):
    """Uncorrected, the margins follow the benched failure rates (cube2 8/30 > cube25 2/30 > cube 1/34 > cube4); only cube2 and cube25
    fall under TOP_MARGIN_MIN. With PLACE_AIM every top is above it."""
    monkeypatch.delenv("PLACE_AIM", raising=False)
    m = {k: WP.top_margin(k) for k in ("cube2", "cube25", "cube", "cube4")}
    assert m["cube2"] < m["cube25"] < m["cube"] < m["cube4"]
    assert m["cube2"] == pytest.approx(0.002) and m["cube25"] == pytest.approx(0.0045)
    assert {k for k, v in m.items() if v < WP.TOP_MARGIN_MIN} == {"cube2", "cube25"}
    monkeypatch.setenv("PLACE_AIM", "1")
    assert all(WP.top_margin(k) >= WP.TOP_MARGIN_MIN for k in ("cube2", "cube25", "cube", "cube4", "block32", "block42", "cyl25"))


def test_left_margin_is_the_mirror(monkeypatch):
    monkeypatch.delenv("PLACE_AIM", raising=False)
    assert WP.top_margin("block42", "left") == pytest.approx(WP.top_margin("block42", "right"))
    assert np.allclose(WP.landing_offset("left"), WP.landing_offset("right")*[1, -1])


def test_plan_risks_flag_the_s88_failure_class(monkeypatch):
    """wide88_9 (cube onto a cube top) is above the threshold (its 1 ms tip is the 1/34 tail); a tower whose middle is a cube2 is flagged,
    and PLACE_AIM clears it. Bins are never flagged."""
    from engine import task_wide as _TW; monkeypatch.setattr(_TW, "COLUMN_AIM", False)      # the old target: column aim is the default since 2026-11-21
    monkeypatch.setenv("WIDE_PLAN", "2"); monkeypatch.delenv("PLACE_AIM", raising=False)
    spec = dict(name="t", shape="tower3", world="wide", scene=dict(objects=[dict(id="p0", kind="cube2", xy=[0.0, -0.2]), dict(id="p1", kind="cube", xy=[0.0, -0.05]),
                dict(id="base", kind="cube4", xy=[0.0, 0.15])]), goal=[["on", "p1", "p0"], ["on", "p0", "base"]])
    r = TW.run_wide(spec, plan_only=True, verbose=False)
    rk = WP.plan_risks(r, spec)
    assert [k for _, k, _ in rk] == ["cube2"]
    on_p0 = [p for p in r["plan"] if p.get("onto") == "p0" and "station" in p]
    assert on_p0 and on_p0[-1]["top_margin"] == pytest.approx(0.002)
    monkeypatch.setenv("PLACE_AIM", "1")
    assert WP.plan_risks(TW.run_wide(spec, plan_only=True, verbose=False), spec) == []


def test_bias_matches_the_bench_records():
    """AIM_BIAS is the mean (obj - destination) of the successful set-downs recorded with world poses (release_v1 benches)."""
    import glob
    seen, res = set(), []
    for f in sorted(glob.glob(os.path.join(HERE, "..", "results", "release_v1", "**", "*.jsonl"), recursive=True)):
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            if not isinstance(r.get("runs"), list): continue
            for run in r["runs"]:
                for s in run.get("steps", []):
                    p = s.get("place") or {}; w = (s.get("world") or {}).get("obj")
                    if not (w and "target_xy" in p and s["ok"]) or (r["task"], s["step"], run["dt"]) in seen: continue
                    seen.add((r["task"], s["step"], run["dt"])); res.append(np.asarray(w["pos"][:2]) - p["target_xy"])
    if len(res) < 300: pytest.skip("bench records not present")
    mu = np.mean(res, axis=0)
    assert abs(mu[0] - OP.AIM_BIAS[0]) < 0.001 and abs(mu[1] - OP.AIM_BIAS[1]) < 0.001


def _load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "..", path)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_stack_probe_scene_is_a_resting_stack():
    """The probe's 2-stack: base on the table, top resting on the base (z of centres from the half heights), both at (0, +D); mirrored for
    the left hand; the PLACE carry is the same D."""
    SP = _load("results/v101/grasp/stack_probe.py", "stack_probe_t")
    for o, t in SP.COMBOS:
        cls, ent, place = SP.entry(o, t)
        b, tp = ent["extras"]; hb, ht = TW.half_z(SP.BASE), TW.half_z(t)
        assert b["z"] == pytest.approx(hb) and tp["z"] == pytest.approx(2*hb + ht)
        assert b["dxy"] == tp["dxy"] == (0.0, SP.D) and place == f"0.0,{SP.D:.4f}"
        assert tuple(tp["size"]) == TW.geom(t)[1] and cls == TW.PINCH_CLASS.get(o, o)
        _, entL, placeL = SP.entry(o, t, mir=-1.0)
        assert entL["extras"][1]["dxy"] == (0.0, -SP.D) and placeL == f"0.0,{-SP.D:.4f}"
    assert len(SP.runs()) == len(SP.COMBOS)*2*2*len(SP.PERTS)


def test_stack_probe_dry_run():
    import subprocess, sys
    out = subprocess.run([sys.executable, os.path.join(HERE, "..", "results/v101/grasp/stack_probe.py")], cwd=os.path.join(HERE, "..", "src"),
                         env=dict(os.environ, STACK_PROBE_DRY="1", PINCH_SIDE="right"), capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert sum(l.startswith("RUN") for l in out.stdout.splitlines()) == 80


def test_ab_aim_selects_top_risk_tasks_with_identical_arms(monkeypatch):
    """ab_aim.select: same plan in both arms (asserted inside), selected iff plannable with a top risk. wide3 seed 96, k=0 is a two_towers
    task with a cube25-top set-down (plan level, 2026-11-20)."""
    from engine import task_wide as _TW; monkeypatch.setattr(_TW, "COLUMN_AIM", False)      # the old target: column aim is the default since 2026-11-21
    monkeypatch.setenv("WIDE_PLAN", "2")
    import sys; sys.path.insert(0, os.path.join(HERE, "..", "results", "v101", "wide"))
    AA = _load("results/v101/wide/ab_aim.py", "ab_aim_t")
    sel, risks, key = AA.select(TW.GENERATORS["wide3"](0, 96))
    assert sel and [k for _, k, _ in risks] == ["cube25"] and key
    assert "PLACE_AIM" not in os.environ


def test_stack_risks_accumulate_offsets(monkeypatch):
    """Four cube25 stacked bottom-up with the bias uncorrected: offsets accumulate (+8, +16, +24 mm), so the upper three's centre of mass
    (+16 mm) leaves the bottom cube's 12.5 mm half face; with PLACE_AIM=1 nothing accumulates."""
    from engine import task_wide as _TW; monkeypatch.setattr(_TW, "COLUMN_AIM", False)      # the old target: column aim is the default since 2026-11-21
    from engine import wide_plan as WP
    spec = dict(scene=dict(objects=[dict(id=f"c{i}", kind="cube25", xy=[0.0, 0.1*i]) for i in range(4)]), goal=[])
    res = dict(plan=[dict(step=i, station=[0, 0], obj=f"c{i}", onto=f"c{i - 1}", hand="right") for i in (1, 2, 3)])
    monkeypatch.delenv("PLACE_AIM", raising=False); monkeypatch.delenv("PLACE_AIM_BIAS", raising=False)
    r = WP.stack_risks(res, spec)
    assert (3, "c0", "cube25") in [x[:3] for x in r] and (3, "c1", "cube25") in [x[:3] for x in r]
    m0 = dict(((x[0], x[1]), x[3]) for x in r)[(3, "c0")]; assert m0 == pytest.approx(0.0125 - 0.016, abs=2e-4)
    assert not [x for x in r if x[0] == 1]                       # a 2-stack has no support below the immediate one
    monkeypatch.setenv("PLACE_AIM", "1"); assert WP.stack_risks(res, spec) == []
    monkeypatch.delenv("PLACE_AIM"); res_l = dict(plan=[dict(p, hand="left") for p in res["plan"]]); assert len(WP.stack_risks(res_l, spec)) == len(r)


def test_column_aim_replay(monkeypatch):
    """Column aim on a 4-high cube25 tower: every object lands base + bias, so levels 3-4 sit centred on their supports (top margin =
    the full half width) and only the base sees the offset."""
    from engine import task_wide as _TW; monkeypatch.setattr(_TW, "COLUMN_AIM", False)      # the old target: column aim is the default since 2026-11-21
    from engine import wide_plan as WP
    for k in ("PLACE_AIM", "PLACE_AIM_BIAS", "WIDE_COLUMN_AIM"): monkeypatch.delenv(k, raising=False)
    spec = dict(scene=dict(objects=[dict(id=f"c{i}", kind="cube25", xy=[0.0, 0.1*i]) for i in range(4)]), goal=[])
    res = dict(plan=[dict(step=i, station=[0, 0], obj=f"c{i}", onto=f"c{i - 1}", hand="right") for i in (1, 2, 3)])
    land = list(WP.replay_landings(res, spec, col_aim=True)); pos = land[-1][2]
    assert [pos[f"c{i}"][1] for i in range(4)] == pytest.approx([0.0, 0.008, 0.008, 0.008])
    assert WP.top_risks(res, spec, col_aim=True) == [(1, "cube25", pytest.approx(0.0045))]        # only the first level keeps the offset
    assert [x[:3] for x in WP.stack_risks(res, spec, col_aim=True)] == [(2, "c0", "cube25"), (3, "c0", "cube25")]   # base margin 4.5 mm
    assert len(WP.top_risks(res, spec, col_aim=False)) == 3 and len(WP.stack_risks(res, spec, col_aim=False)) > 2
    assert WP.top_risks(res, spec, col_aim=False) == WP.plan_risks(res, dict(spec))


def test_column_aim_targets_the_base(monkeypatch):
    """run_wide under COLUMN_AIM: a set-down onto a stacked object targets the column base's xy, not the (offset) support's."""
    from engine import task_wide as TW
    monkeypatch.setenv("WIDE_PLAN", "2")
    spec = dict(name="colaim", world="wide", scene=dict(objects=[dict(id="base", kind="cube4", xy=[0.0, 0.10]), dict(id="p0", kind="cube", xy=[0.0, 0.108], on="base"),
                                                              dict(id="x", kind="cube25", xy=[0.0, -0.02])]), goal=[["on", "x", "p0"]])
    tgt = lambda r: [p["setdown"] for p in r["plan"] if p.get("onto") == "p0"][0]
    monkeypatch.setattr(TW, "COLUMN_AIM", False); r0 = TW.run_wide(spec, plan_only=True, verbose=False)
    monkeypatch.setattr(TW, "COLUMN_AIM", True); r1 = TW.run_wide(spec, plan_only=True, verbose=False)
    nom = TW.nominal("right")
    assert tgt(r0)[1] - nom[1] == pytest.approx(0.108, abs=1e-4) and tgt(r1)[1] - nom[1] == pytest.approx(0.10, abs=1e-4)


def test_stack_probe2_dry_run_and_geometry():
    import subprocess, sys
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    out = subprocess.run([sys.executable, "../results/v101/grasp/stack_probe2.py", "cube2:cube2"], cwd=os.path.join(root, "src"),
                         env=dict(os.environ, STACK_PROBE_DRY="1"), capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    L = out.stdout.splitlines(); assert sum(l.startswith("RUN") for l in L) == 30
    ent = json.loads(L[0].split(" ", 4)[4]); ex = ent[0]["extras"]
    assert ex[0]["dxy"] == [0.0, 0.1] and ex[1]["dxy"] == [0.0, 0.108] and ent[1] == dict(plain="0.0,0.1080", column="0.0,0.1000", aim="0.0,0.1080")


def test_stack_probe2_stack_state():
    import importlib.util, engine.precision_pinch as PP
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); cwd = os.getcwd(); os.chdir(os.path.join(root, "src"))
    try:
        sp = importlib.util.spec_from_file_location("sp2_t", os.path.join(root, "results/v101/grasp/stack_probe2.py")); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
    finally: os.chdir(cwd)
    pt = dict(dx=0.0, dy=-0.03); at = lambda y, up=1.0: dict(pos=[PP.OBJ_XY[0], PP.OBJ_XY[1] - 0.03 + y, 0.7], up=up)
    disp, moved = M.stack_state({"extra_0": at(0.10), "extra_1": at(0.108 + 0.003)}, 0.10, 1.0, pt)
    assert not moved and disp["top"] == pytest.approx(0.003, abs=1e-4)
    assert M.stack_state({"extra_0": at(0.10), "extra_1": at(0.15, up=0.1)}, 0.10, 1.0, pt)[1] and M.stack_state(None, 0.1, 1.0, pt) == (None, None)
