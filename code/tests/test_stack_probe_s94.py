"""results/v101/grasp/stack_probe_s94.py (pure parts: scene geometry, run list, stack-state classification) and
judge.judge_stack_probe_s94 on synthetic records. No physics."""
import importlib.util, os
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(HERE, "..")


@pytest.fixture(scope="module")
def SP():
    cwd = os.getcwd(); os.chdir(os.path.join(V, "src"))
    try:
        s = importlib.util.spec_from_file_location("sp94_t", os.path.join(V, "results/v101/grasp/stack_probe_s94.py"))
        m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
    finally: os.chdir(cwd)


@pytest.fixture(scope="module")
def J():
    s = importlib.util.spec_from_file_location("judge_s94_t", os.path.join(V, "results/v101/wide/judge.py"))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def test_scene_rebuilds_the_s94_stack(SP):
    cls, ent, place = SP.entry("v2", "v2"); base, p0 = ent["extras"]
    assert cls == "block42" and place == "-0.0156,0.1527"
    assert np.allclose(p0["dxy"], SP.HOPS["v2"]) and np.allclose(np.asarray(p0["dxy"]) - np.asarray(base["dxy"]), SP.P0_OFF["v2"], atol=1e-4)
    assert base["z"] == pytest.approx(0.015) and p0["z"] == pytest.approx(0.04)                  # p0 rests on the 3 cm base
    assert base["yaw"] == pytest.approx(np.radians(22.7), abs=1e-4) and p0["yaw"] == pytest.approx(np.radians(-1.6), abs=1e-4)
    assert SP.entry("v1", "v2")[2] == "-0.0214,0.0577"


def test_run_list_is_the_prereg_design(SP):
    R = SP.runs(); assert len(R) == 80 and len(set((a, h, o, d, p["dx"], p["dy"]) for a, h, o, d, p in R)) == 80
    assert {(a, h, o) for a, h, o, _, _ in R} == {(a, h, o) for a in (0, 1) for h in ("v1", "v2") for o in ("v1", "v2")}


def test_stack_state(SP):
    import engine.precision_pinch as PP
    pt = dict(dx=0.0, dy=-0.03); b0 = np.asarray(SP.HOPS["v2"]) - np.asarray(SP.P0_OFF["v2"]); p0 = np.asarray(SP.HOPS["v2"])
    at = lambda s, d=(0, 0): [PP.OBJ_XY[0] + s[0] + d[0], PP.OBJ_XY[1] - 0.03 + s[1] + d[1], 0.7]
    disp, moved = SP.stack_state({"extra_0": dict(pos=at(b0), up=1.0), "extra_1": dict(pos=at(p0, (0, 0.004)), up=1.0)}, "v2", "v2", pt)
    assert not moved and disp["p0"] == pytest.approx(0.004, abs=1e-4)
    assert SP.stack_state({"extra_0": dict(pos=at(b0), up=1.0), "extra_1": dict(pos=at(p0, (0, 0.03)), up=0.2)}, "v2", "v2", pt)[1]
    assert SP.stack_state(None, "v2", "v2", pt) == (None, None)


def _r(aim, hop, off, dt, i, ok, ry):
    return dict(aim=aim, hop=hop, off=off, dt=dt, pert=dict(dx=0.0, dy=-0.01*i), ok=ok, res_xy=[0.0, ry], stack_moved=not ok)


def test_judge_aim_fixes_and_offset_explains(J):
    recs = []
    for hop in ("v1", "v2"):
        for off in ("v1", "v2"):
            for dt in (1e-3, 5e-4):
                for i in range(5):
                    recs.append(_r(0, hop, off, dt, i, ok=not (off == "v2" and i < 4) and not (off == "v1" and i == 0 and dt == 1e-3), ry=0.008))
                    recs.append(_r(1, hop, off, dt, i, ok=True, ry=0.0005))
    v = J.judge_stack_probe_s94(recs)
    assert v["H1"] and v["H2"] and v["failures"] == dict(off=18, on=0) and v["H3"]["verdict"] == "offset" and v["H3"]["offset_diff"] == 14
    assert not v["kill4_mechanism_wrong"] and not v["losses"] and v["stageB_allowed"]


def test_judge_kills(J):
    recs = [_r(a, "v1", "v1", 1e-3, i, ok=(a == 0), ry=0.008) for a in (0, 1) for i in range(5)]
    v = J.judge_stack_probe_s94(recs)
    assert v["kill4_mechanism_wrong"] and v["kill5_losses"] and not v["stageB_allowed"] and v["H3"]["verdict"].startswith("neither")
