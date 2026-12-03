"""Fast unit tests for S2 v2 (src/engine/cloth_acquire2.py): Step A's per-material softness mechanism (realised contact
parameters, masking, the standing plant unchanged bit for bit), Step B's pure pieces (gather fit on synthetic heaps, site
ranking, hanging length, finger schedule, path parameter, reference timing), the sealed-draw plumbing. No acquisition
rollouts. Run: PYTHONPATH=src .venv/bin/python tests/test_cloth_acquire2.py   (about a minute: one robot plant pair)"""
import os, sys, math, traceback
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, mujoco
from engine import cloth_acquire2 as C2, cloth_acquire as CA

TOP = 0.64; R = 0.003


def heap_cloud(h=0.04, sigma=0.015, c=(0.0, 0.0), sp=0.004, L=0.30):
    """Flat sheet (vertex centres at TOP + R) with one round Gaussian heap of height h at c (single-valued surface)."""
    xs = np.arange(-L/2, L/2 + 1e-9, sp) + c[0]; X, Y = np.meshgrid(xs, xs - c[0] + c[1], indexing="ij")
    Z = TOP + R + h*np.exp(-((X - c[0])**2 + (Y - c[1])**2)/(2*sigma*sigma))
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)


def footprint(a=0.08):
    """Two tip boxes (flagged tips) at +-a/2 and a palm block 60 mm above the pad centre (not tips)."""
    tips = CA.analytic_footprint(w_open=a); su = np.arange(-0.04, 0.0401, 0.004); st = np.arange(-0.03, 0.0301, 0.004)
    palm = np.array([[u, t, -0.06] for u in su for t in st])
    return np.vstack([np.c_[tips, np.ones(len(tips))], np.c_[palm, np.zeros(len(palm))]])


def hf(X):
    return CA.heightfield(X, TOP, R)


# ---------------------------------------------------------------- Step A
def test_softness_table():
    assert C2.cloth_contact("mixed")["solimp"] == C2.SOLIMP_STIFF and C2.cloth_contact("default")["solimp"] == C2.SOLIMP_DEFAULT
    assert C2.SOFTNESS["mixed"]["surface"] == C2.SOLIMP_DEFAULT and C2.SOFTNESS["stiff"]["surface"] == C2.SOLIMP_STIFF
    c = C2.cloth_contact("mixed"); x = C2.floor_twin_xml(c, "mixed")
    assert 'priority="3"' in x and 'contype="2"' in x and 'conaffinity="2"' in x and 'solimp="0.9 0.95' in x and 'solref="0.004 1"' in x
    assert c["priority"] == 2 and c["condim"] == 3


def test_realised_parameters_and_masks():
    """A short drop onto the table under `mixed`: cloth-twin contacts carry the surface solimp, cloth-limb the cloth's own
    stiff solimp; no contact with the masked table / floor."""
    r = C2.drop_trial("mixed", "table", 0, 0.001, T=0.45); a = r["audit"]
    assert r["stable"]
    assert "cloth-table_twin" in a and all(p["solimp"] == [0.9, 0.95] and p["dim"] == 3 and p["mu"] == 0.8 and p["solref"] == [0.004, 1.0] for p in a["cloth-table_twin"]["params"]), a
    assert "cloth-table" not in a and "cloth-floor" not in a, a
    r = C2.drop_trial("mixed", "limb", 0, 0.001, T=0.25); a = r["audit"]
    assert "cloth-robot" in a and all(p["solimp"] == [0.99, 0.999] for p in a["cloth-robot"]["params"]), a


def test_masked_floor_leaves_the_standing_plant_unchanged():
    """The floor's contype 0 (cloth masking) must not change a single robot contact: 0.3 s of the standing plant, bit for bit."""
    from engine import laundry_world as L
    out = []
    for mask in (False, True):
        S = L.robot_plant(0.001, with_table=False); m = S["m"]
        if mask: C2.mask_surfaces(m, ["floor"])
        d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; d.ctrl[:] = S["ctrl_settled"] if "ctrl_settled" in S else d.ctrl
        for _ in range(300): mujoco.mj_step(m, d)
        out.append((d.qpos.copy(), d.ncon))
    assert out[0][1] == out[1][1] and np.array_equal(out[0][0], out[1][0]), np.abs(out[0][0] - out[1][0]).max()


# ---------------------------------------------------------------- Step B (pure)
def test_gather_fit_heap_vs_flat():
    a = 0.08; fp = footprint(a); C = np.array([[0.0, 0.0]]); th = np.array([0.0, math.pi/4])
    H, lo = hf(heap_cloud(h=0.04, sigma=0.012)); ok, h, arc, cr = C2.gather_fit(H, lo, CA.RIDGE["cell"], TOP, R, C, th, fp, a)
    assert ok.all(), ok
    assert np.all(h > 0.03) and np.all(h < 0.08), h          # two flanks of a 40 mm heap: arc ~ 2 x 45 mm, h ~ arc / 2
    assert np.all(np.abs(cr - (TOP + R + 0.04 + R)) < 0.004), cr
    H, lo = hf(heap_cloud(h=0.0)); ok, h, arc, cr = C2.gather_fit(H, lo, CA.RIDGE["cell"], TOP, R, C, th, fp, a)
    assert ok.all() and np.all(h == 0.0), h                    # flat cloth: nothing raised, nothing to gather (the H1 failure)


def test_gather_fit_refuses_tip_on_heap_and_palm_in_heap():
    a = 0.08; fp = footprint(a); th = np.array([0.0])
    H, lo = hf(heap_cloud(h=0.04, sigma=0.015))
    ok, *_ = C2.gather_fit(H, lo, CA.RIDGE["cell"], TOP, R, np.array([[0.045, 0.0]]), th, fp, a)
    assert not ok.any()                                         # the -x tip would land on the heap's flank
    H, lo = hf(heap_cloud(h=0.09, sigma=0.015))
    ok, *_ = C2.gather_fit(H, lo, CA.RIDGE["cell"], TOP, R, np.array([[0.0, 0.0]]), th, fp, a)
    assert not ok.any()                                         # a 90 mm heap would hit the palm block at 60 mm


def test_gather_candidates_site_on_heap():
    X = heap_cloud(h=0.04, sigma=0.015, c=(0.02, -0.03)); fams = {a: dict(fps=[footprint(a)], fkeys=[(1, 0.0)]) for a in C2.B["apertures"]}
    sites, _ = C2.gather_candidates(X, None, R, TOP, fams)
    assert sites, "no site"
    s = sites[0]; assert math.hypot(s["x"] - 0.02, s["y"] + 0.03) < 0.015, s
    assert s["h_pred"] >= C2.B["h_min"] and len(s["poses"]) >= 1
    for a_, b_ in zip(sites, sites[1:]):                        # sites are NMS-separated
        assert math.hypot(a_["x"] - b_["x"], a_["y"] - b_["y"]) >= C2.B["nms"] - 1e-9


def test_hang_length_on_a_grid():
    xml = ('<mujoco><worldbody><flexcomp name="c" type="grid" count="5 4 1" spacing="0.02 0.02 0.02" dim="2" radius="0.003" mass="0.01">'
           '<edge equality="true"/></flexcomp></worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d); X = d.flexvert_xpos.copy()
    corner = int(np.argmin(X[:, 0] + X[:, 1])); Lh = C2.hang_length(m, 0, X, [corner])
    diag = float(np.linalg.norm(X.max(0) - X.min(0))); assert diag - 1e-9 <= Lh <= 0.08 + 0.06 + 1e-9, (Lh, diag)
    centre = int(np.argmin(np.linalg.norm(X - X.mean(0), axis=1))); assert C2.hang_length(m, 0, X, [centre]) < Lh


def test_finger_schedule_and_path_parameter():
    f = C2.finger_schedule(np.zeros(7), np.ones(7)); a, b = C2.B["open_s"]
    assert np.all(f(0.0) == 0) and np.all(f(a) == 0) and np.allclose(f(b), 1) and np.allclose(f(1.0), 1) and 0 < f(0.5*(a + b))[0] < 1
    q = np.zeros(10); q[3] = 1.0; P = [q, q.copy(), q + 0.1, q + 0.3]
    for p in P[2:]: p[3:7] = [1, 0, 0, 0]
    Pc, s = C2._clean_path(P); assert len(Pc) == 3 and s[0] == 0 and s[-1] == 1 and np.all(np.diff(s) > 0)


def test_sealed_draws_frozen_and_in_range():
    a = C2.sealed_draws(); b = C2.sealed_draws(); assert a == b and [d["seed"] for d in a] == list(range(200, 220))
    for d in a:
        v = d["variant"]
        assert 0.7 <= v["size"] <= 1.3 and 0.15 <= v["areal_density"] <= 0.40 and 0.5 <= v["bend"] <= 2.0
        assert 0.6 <= v["friction"] <= 1.0 and 0.8 <= v["solref"] <= 1.25 and 0.75 <= v["radius"] <= 1.25
    assert any(d["variant"]["doubled"] for d in a)
    assert set(C2.SEALED_SEEDS).isdisjoint(set(C2.DEV_SEEDS) | set(C2.SMOKE_SEEDS) | set(range(100, 120)))


def test_drop_variant_frozen():
    assert C2.drop_variant(0) == {} and C2.drop_variant(4) == C2.drop_variant(4) and 0.7 <= C2.drop_variant(5)["size"] <= 1.3


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try: fn(); print("ok  ", name, flush=True)
        except Exception: fails += 1; print("FAIL", name); traceback.print_exc()
    print(f"{fails} failed"); sys.exit(1 if fails else 0)
