"""Fast unit tests for engine/cloth_acquire3.py (S2 v3). Run: PYTHONPATH=src .venv/bin/python tests/test_cloth_acquire3.py
Pure tests (grader, sustained-stretch rule, grasp-zone exemption, path stop, sealed draw / guard, declaration) plus one plant-level
test (planner trunk-table clearance, rigid-friction randomization)."""
import os, sys, json, time, tempfile, inspect
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from engine import cloth_acquire3 as C3, cloth_attach as AT

G = C3.GATE


def mon_series(T=8.0, hold=(3.0, 6.0), zmin=0.08, foot=0.005, strain_out=0.05, strain_in=0.05, sat=None):
    t = np.round(np.arange(0, T, G["sample"]), 4); n = len(t)
    M = {c: [0.0]*n for c in C3.Monitor.COLS}; M["t"] = list(t); M["zmin"] = [zmin]*n; M["foot"] = [foot]*n
    M["strain_out"] = [strain_out]*n; M["strain_in"] = [strain_in]*n; M["sat"] = [[] for _ in range(n)]; M["overspeed"] = [0.2]*n; M["upright"] = [1.0]*n
    if sat is not None:
        for i in range(n):
            if hold[0] <= t[i] <= hold[1] and i % sat == 0: M["sat"][i] = [3]
    return M


def flat_ok(**kw):
    f = dict(fail_code=0, hold_end_n_hand=20, lift_end_n_hand=20, grasp_rise_lift_mm=250.0, grasp_rise_min_hold_mm=240.0, n_pinched=10, slip_mean_mm=1.0,
             nonfoot=0, tilt_dev_rad=0.01, pelvis_drift_mm=20.0)
    f.update(kw); return f


EV = dict(t_lift_end=1.0, t_carry_end=3.0, t_end=6.0)


def test_grade_pass():
    ok, f, num = C3.grade(flat_ok(), EV, mon_series())
    assert ok and f == [], f
    assert abs(num["hold_zmin_mm"] - 80) < 1e-6


def test_grade_each_gate():
    cases = [(dict(), dict(zmin=0.029), "clearance"), (dict(), dict(foot=0.031), "foot_travel"), (dict(pelvis_drift_mm=101.0), dict(), "pelvis_drift"),
             (dict(slip_mean_mm=5.0), dict(), "slip"), (dict(grasp_rise_min_hold_mm=149.0), dict(), "lift_short"), (dict(hold_end_n_hand=0), dict(), "not_held"),
             (dict(tilt_dev_rad=0.36), dict(), "fall"), (dict(nonfoot=1), dict(), "fall"), (dict(), dict(sat=10), "actuator_saturation")]
    for fk, mk, want in cases:
        ok, f, _ = C3.grade(flat_ok(**fk), EV, mon_series(**mk))
        assert not ok and want in f, (want, f)
    ok, f, _ = C3.grade(flat_ok(fail_code=2), {}, mon_series())
    assert not ok and f[0] == "no_reachable_gather", f


def test_no_damage_amended():
    # sustained stretch outside the grasp zone fails; inside the zone is exempt (reported); a spike < 0.1 s does not fail
    ok, f, num = C3.grade(flat_ok(), EV, mon_series(strain_out=0.11))
    assert "no_damage" in f and num["strain_out_sustained_s"] > 1.0
    ok, f, num = C3.grade(flat_ok(), EV, mon_series(strain_in=0.40))
    assert ok and num["strain_in_sustained_s"] > 1.0
    M = mon_series(); M["strain_out"][100:109] = [0.2]*9          # 9 samples = 0.09 s
    ok, f, num = C3.grade(flat_ok(), EV, M); assert ok and abs(num["strain_out_sustained_s"] - 0.09) < 1e-9
    M["strain_out"][100:110] = [0.2]*10                           # 0.10 s: fails
    ok, f, _ = C3.grade(flat_ok(), EV, M); assert "no_damage" in f


def test_grasp_zone_and_split():
    """Edges within 2 cm of a gripping fingertip are exempt, by the edge SEGMENT's distance (an edge whose two vertices are
    both > 2 cm away but which passes within 2 cm is exempt); nothing is exempt when not gripping."""
    X = np.array([[0.0, 0, 0], [0.015, 0, 0], [0.03, 0, 0], [0.2, 0, 0], [-0.025, 0.015, 0], [0.025, 0.015, 0], [0.03, 0.03, 0], [0.06, 0.03, 0]])
    E = np.array([[0, 1], [1, 2], [2, 3], [4, 5], [6, 7]]); W = np.array([[0, 0, 0.0]]); c = np.zeros(3)
    ex = C3.grasp_zone(X, E, [(W, c)])
    assert ex.tolist() == [True, True, False, True, False], ex.tolist()      # edge 3: vertices 29 mm away, segment 15 mm
    assert not C3.grasp_zone(X, E, []).any()
    ev = np.array([0.3, 0.2, 0.05, 0.25, 0.04])
    out, inn = C3.strain_split(ev, ex); assert abs(out - 0.05) < 1e-12 and abs(inn - 0.3) < 1e-12


def test_reference_stop():
    """The stop decelerates the path parameter to rest without a velocity step and shifts the later segments."""
    from engine import cloth_acquire2 as C2
    from scipy.interpolate import PchipInterpolator
    base = object.__new__(C2.Reference); base.segs = []; base.q0 = np.zeros(8); base.info0 = np.zeros(8); base._info = lambda q: np.zeros(8)
    P = np.zeros((3, 8)); P[:, 3] = 1.0; P[:, 7] = [0.0, 0.5, 1.0]; s = np.array([0.0, 0.5, 1.0])
    seg = dict(name="lift", kind="path", t0=1.0, T=2.0, P=P, s=s, point=np.zeros(3), fingers=None, q_end=P[-1], fq=PchipInterpolator(s, P, axis=0), fi=PchipInterpolator(s, np.zeros((3, 8)), axis=0))
    base.segs.append(seg); base.segs.append(dict(name="hold", kind="hold", t0=3.0, T=3.0, q_end=P[-1], hand_fn=None, fingers=None, point=None, I0=np.zeros(8)))
    R = C3.Reference3(base); x = lambda t: float(R.at(t)[0][7])
    q_before = [x(t) for t in (1.5, 1.6)]; st = R.stop(seg, 1.6)
    assert abs(x(1.5) - q_before[0]) < 1e-12 and abs(x(1.6) - q_before[1]) < 1e-12       # unchanged before the stop
    h = 1e-4; v_before = (x(1.6) - x(1.6 - h))/h; v_after = (x(1.6 + h) - x(1.6))/h
    assert abs(v_before - v_after) < 0.02*max(1.0, abs(v_before)), (v_before, v_after)    # no velocity step
    t1 = 1.6 + C3.V3["decel_T"]; assert abs(x(t1) - x(t1 + 0.5)) < 1e-9                     # at rest after the stop
    assert x(t1) < 1.0 and abs(base.segs[1]["t0"] - t1) < 1e-9                                 # stopped short; hold shifted
    assert all(x(a) <= x(b) + 1e-12 for a, b in zip(np.linspace(1.0, t1, 50), np.linspace(1.0, t1, 50)[1:]))   # monotone


def test_sealed_draw_and_guard():
    D = C3.sealed_draws(); assert [d["seed"] for d in D] == list(range(400, 420)) and D == C3.sealed_draws()
    for d in D:
        v = d["variant"]
        assert 0.7 <= v["size"] <= 1.3 and 0.15 <= v["areal_density"] <= 0.40 and 0.5 <= v["bend"] <= 2.0 and 0.6 <= v["friction"] <= 1.0
        assert 0.8 <= v["solref"] <= 1.25 and 0.75 <= v["radius"] <= 1.25 and 0.85 <= v["rigid_friction"] <= 1.15
    from engine import cloth_attach as AT_
    assert [d["variant"] for d in D] != [d["variant"] for d in AT_.sealed_draws()]       # a NEW draw
    with tempfile.TemporaryDirectory() as td:
        man = os.path.join(td, "manifest.json"); C3.sealed_guard(man); open(man, "w").write("{}")
        try: C3.sealed_guard(man); raise AssertionError("second sealed run not refused")
        except SystemExit: pass


def test_declaration_and_attachment_unchanged():
    src = inspect.getsource(C3.run_one)
    assert "declaration=AT.DECLARATION" in src and "AT.Attachment(m, 0, enabled=True)" in src
    assert "MuJoCo 3.2.7's flex cloth does not hold" in AT.DECLARATION and AT.ATT["version"] == 2


def test_plant_planner_and_friction():
    """Plant-level: the v3 planner's trunk-table clearance is finite and positive at the standing posture; the rigid-friction
    factor scales every rigid geom (not the cloth twins); the attachment's slot pool is in the trial model."""
    from engine import cloth_acquire2 as C2
    import mujoco
    C3.setup_process()
    T1 = C2.build_trial(50, 0.001, "default", None); T2 = C2.build_trial(50, 0.001, "default", dict(rigid_friction=1.1))
    m1, m2 = T1["m"], T2["m"]; tw = {mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("table_cloth", C2.FLOOR_TWIN)}
    for g in range(m1.ngeom):
        r = m2.geom_friction[g, 0]/m1.geom_friction[g, 0]
        assert abs(r - (1.0 if g in tw else 1.1)) < 1e-9, (g, r)
    assert mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_EQUALITY, AT.PREFIX + "0") >= 0
    PL = C3.planner_v3()(T1); d_, body = C3.trunk_table(PL, T1["mp"], T1["q_st"][:T1["nq_r"]], PL.qf_rest)
    assert 0.0 < d_ < 1e3 and body, (d_, body)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]; t0 = time.time(); bad = 0
    for f in tests:
        t1 = time.time()
        try: f(); print("PASS", f.__name__, f"{time.time() - t1:.1f}s", flush=True)
        except Exception as e:
            bad += 1; import traceback; traceback.print_exc(); print("FAIL", f.__name__, repr(e), flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed in {time.time() - t0:.1f}s"); sys.exit(1 if bad else 0)
