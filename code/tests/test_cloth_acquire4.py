"""Fast unit tests for engine/cloth_acquire4.py (S2 v4). Run: PYTHONPATH=src .venv/bin/python tests/test_cloth_acquire4.py"""
import os, sys, json, time, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from engine import cloth_acquire4 as C4, cloth_acquire3 as C3


def test_weld_zone_matches_brute_force():
    rng = np.random.default_rng(0); X = rng.uniform(-0.1, 0.1, (200, 3)); E = np.array([(i, j) for i in range(200) for j in (i + 1, i + 7) if j < 200])
    W = X[[3, 4, 5]]; ex = C4.weld_zone(X, E, W)
    for k, (a, b) in enumerate(E):
        ts = np.linspace(0, 1, 2001)[:, None]; P = X[a] + ts*(X[b] - X[a]); dmin = np.min(np.linalg.norm(P[:, None, :] - W[None], axis=2))
        assert ex[k] == (dmin <= 0.02 + 1e-6) or abs(dmin - 0.02) < 1e-4, (k, dmin, ex[k])
    assert not C4.weld_zone(X, E, np.zeros((0, 3))).any()
    wv = {3, 4, 5}; assert all(ex[k] for k, (a, b) in enumerate(E) if a in wv or b in wv)     # edges with a welded end: inside the patch


def test_weld_zone_is_conservative():
    """The vertex-set distance bounds the distance to the patch from above: an edge 15 mm from the patch boundary segment but 25 mm
    from both welded vertices is NOT exempted (never exempts more than the rule)."""
    W = np.array([[-0.03, 0.0, 0.0], [0.03, 0.0, 0.0]]); X = np.array([[-0.01, 0.015, 0.0], [0.01, 0.015, 0.0]])
    d_v = np.min(np.linalg.norm(X[:, None] - W[None], axis=2)); assert d_v > 0.02
    assert not C4.weld_zone(X, np.array([[0, 1]]), W)[0]


class _FakeBase:
    def __init__(self): self.segs = []
    def _info(self, q): return np.zeros(7)
    def t_end(self): return self.segs[-1]["t0"] + self.segs[-1]["T"]


def _ref_with_lift(L=0.30, T_prov=20.0):
    from engine import cloth_acquire2 as C2
    from scipy.interpolate import PchipInterpolator
    base = object.__new__(C2.Reference); base.segs = []; base._info = lambda q: np.zeros(7); base.q0 = np.zeros(10); base.info0 = np.zeros(7)
    P = np.zeros((5, 10)); P[:, 3] = 1.0; P[:, 7] = np.linspace(0, L, 5); s = np.linspace(0, 1, 5)
    seg = dict(name="lift", kind="path", t0=1.0, T=T_prov, P=P, s=s, point=np.zeros(3), fingers=None, q_end=P[-1], fq=PchipInterpolator(s, P, axis=0), fi=PchipInterpolator(s, np.zeros((5, 7)), axis=0))
    base.segs.append(seg); base.segs.append(dict(name="carry", kind="path", t0=1.0 + T_prov, T=2.0, P=np.array([P[-1]]), s=np.array([0.0]), q_end=P[-1], I0=np.zeros(7)))
    base.segs.append(dict(name="hold", kind="hold", t0=3.0 + T_prov, T=3.0, q_end=P[-1], hand_fn=None, fingers=None, I0=np.zeros(7)))
    ref = C4.Reference4(base); dLds = (s, np.linspace(0, L, 5)); return ref, seg, dLds


def test_online_profile_caps_speed_and_acceleration():
    v, a, L = 0.09, 0.18, 0.30; ref, seg, dLds = _ref_with_lift(L); ref.online(seg, dLds, v, a); h = 0.002; t = 1.0; xs = []
    while not seg["online"]["done"] and t < 30:
        t += h; ref.advance(seg, t); xs.append((t, seg["online"]["l"]))
    xs = np.array(xs); vel = np.diff(xs[:, 1])/h; acc = np.diff(vel)/h
    assert seg["online"]["done"] and abs(seg["online"]["s"] - 1.0) < 1e-3
    assert vel.max() <= v + 1e-6 and np.abs(acc).max() <= a + 1e-3, (vel.max(), np.abs(acc).max())
    T_exp = L/v + v/a; assert abs(seg["T"] - T_exp) < 0.05, (seg["T"], T_exp)
    assert abs(ref.b.segs[1]["t0"] - (seg["t0"] + seg["T"])) < 1e-9 and abs(ref.b.segs[2]["t0"] - (seg["t0"] + seg["T"] + 2.0)) < 1e-9   # later segments shifted
    q, I, s, sg, tl = ref.at(seg["t0"] + seg["T"] + 0.5); assert sg["name"] == "carry" and abs(q[7] - L) < 1e-4


def test_online_profile_stop_decelerates_at_a():
    v, a, L = 0.09, 0.18, 0.30; ref, seg, dLds = _ref_with_lift(L); ref.online(seg, dLds, v, a); h = 0.002; t = 1.0
    while t < 2.5: t += h; ref.advance(seg, t)
    s_stop = seg["online"]["s"]; sd = seg["online"]["ld"]; seg["online"]["stopping"] = True
    while not seg["online"]["done"]: t += h; ref.advance(seg, t)
    travel = (seg["online"]["s"] - s_stop)*L; v0 = sd
    assert abs(travel - v0*v0/(2*a)) < 2e-3, (travel, v0*v0/(2*a)); assert seg["online"]["s"] < 1.0
    q, I, s, sg, tl = ref.at(t - 0.5); assert 0 < s < 1 and sg["name"] == "lift"


def test_speed_series_and_onsets():
    t = np.arange(0, 3, 0.01); z = 0.5 + 0.1*t; v, a = C4.speed_series(t, z); assert np.allclose(v[10:-10], 0.1, atol=1e-6) and np.allclose(a[20:-20], 0, atol=1e-6)
    x = np.zeros_like(t); x[50:65] = 0.2; x[100:105] = 0.2
    on = C4.onsets(t, x, 0.1, 0.1, 0.0, 3.0); assert on == [(50, 0.15), (100, 0.05)] or [(k, round(dd, 3)) for k, dd in on] == [(50, 0.15), (100, 0.05)]


def test_ac_period():
    t = np.arange(0, 6, 0.01); x = 0.03 + 0.02*np.sin(2*np.pi*t/0.5); p = C4.ac_period(x); assert p is not None and abs(p*0.01 - 0.5) < 0.03, p


def test_sealed_draws_new_and_frozen():
    D = C4.sealed_draws(); assert [x["seed"] for x in D] == list(range(500, 520)) and D == C4.sealed_draws()
    for x in D:
        v = x["variant"]; assert 0.7 <= v["size"] <= 1.3 and 0.15 <= v["areal_density"] <= 0.40 and 0.5 <= v["bend"] <= 2.0 and 0.6 <= v["friction"] <= 1.0
        assert 0.8 <= v["solref"] <= 1.25 and 0.75 <= v["radius"] <= 1.25 and 0.85 <= v["rigid_friction"] <= 1.15
    assert not set(C4.SEALED_SEEDS) & set(C3.SEALED_SEEDS) and C4.SEALED_DRAW_SEED != C3.SEALED_DRAW_SEED


def test_sealed_guard_refuses_second_run():
    with tempfile.TemporaryDirectory() as td:
        man = os.path.join(td, "manifest.json"); C3.sealed_guard(man); open(man, "w").write("{}")
        try: C3.sealed_guard(man); assert False
        except SystemExit as e: assert "REFUSED" in str(e)


def test_table_hash_ignores_part2():
    txt = open(os.path.join(C4.ROOT, "src/engine/cloth_acquire4.py")).read(); assert txt.count(C4.PART2_MARK) == 1
    h = C4.code_hashes(); assert "src/engine/cloth_acquire4.py#table" in h
    import hashlib
    assert hashlib.sha256(txt.split(C4.PART2_MARK)[0].encode()).hexdigest()[:16] == h["src/engine/cloth_acquire4.py#table"]


def test_grade_both_uses_each_zone():
    n = 400; t = np.round(np.arange(n)*0.01, 4)
    mon = {c: [0.0]*n for c in C4.Monitor4.COLS}; mon["t"] = list(t); mon["sat"] = [[] for _ in range(n)]; mon["zmin"] = [0.1]*n
    so3 = np.zeros(n); so3[100:130] = 0.2; mon["strain_out_v3"] = list(so3)       # sustained 0.3 s under v3's zone only
    flat = dict(fail_code=0, hold_end_n_hand=3, lift_end_n_hand=3, grasp_rise_lift_mm=200.0, grasp_rise_min_hold_mm=190.0, n_pinched=4, slip_mean_mm=1.0,
                nonfoot=False, tilt_dev_rad=0.0, pelvis_drift_mm=0.0)
    ev = dict(t_carry_end=1.0, t_end=4.0); (ok4, f4, _), (ok3, f3, _) = C4.grade_both(flat, ev, mon)
    assert ok4 and not ok3 and "no_damage" in f3


def test_declaration_is_attachments():
    from engine import cloth_attach as AT
    assert "DECLARED CLOTH GRASP ATTACHMENT" in AT.DECLARATION


def test_floor_step_hook_updates_attachment_and_monitor():
    """The floor executor's mj_step stand-in runs the attachment update every `every` steps, its strain record and the monitor sample
    around the real mj_step (cloth_attach's pattern)."""
    import mujoco
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size="0.1"/></body></worldbody></mujoco>'); d = mujoco.MjData(m)
    calls = dict(u=0, r=0, s=0)
    class A:
        def update(self, m, d): calls["u"] += 1
        def record_strain(self, m, d): calls["r"] += 1
    class Mo:
        def sample(self, m, d): calls["s"] += 1
    h = C4._StepHook(A(), Mo(), 2)
    for _ in range(6): h.mj_step(m, d)
    assert calls == dict(u=3, r=6, s=6) and abs(d.time - 6*m.opt.timestep) < 1e-12 and h.mj_forward is mujoco.mj_forward


def test_floor_constants_and_pad():
    from engine import wholebody as WB
    assert C4.FLOOR["tip_z"] >= WB.CLEAR_FLOOR_HAND        # the grasp respects S1's hand-floor clearance
    q = C4._pad(np.array([1.0, 2.0]), np.zeros(5)); assert q.tolist() == [1.0, 2.0, 0.0, 0.0, 0.0]


if __name__ == "__main__":
    t0 = time.time(); fails = 0; names = [n for n in dir() if n.startswith("test_")]
    for n in names:
        try: globals()[n](); print("PASS", n)
        except Exception as e:
            import traceback; fails += 1; print("FAIL", n); traceback.print_exc()
    print(f"{len(names) - fails}/{len(names)} passed in {time.time() - t0:.1f} s"); sys.exit(1 if fails else 0)
