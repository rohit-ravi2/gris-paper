"""Fast unit tests for S2 cloth acquisition (src/engine/cloth_acquire.py): ridge detection on synthetic heightfields, the
pre-formed fold from laundry_world, determinism, flat numeric outputs, the variant and sealed-draw plumbing. No rollouts.
Run: PYTHONPATH=src .venv/bin/python tests/test_cloth_acquire.py"""
import os, sys, math, traceback
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from engine import cloth_acquire as CA

TOP = 0.64; R = 0.003


def grid(L=0.30, W=0.30, sp=0.004, c=(0.0, 0.0)):
    xs = np.arange(-L/2, L/2 + 1e-9, sp) + c[0]; ys = np.arange(-W/2, W/2 + 1e-9, sp) + c[1]
    X, Y = np.meshgrid(xs, ys, indexing="ij"); return X.ravel(), Y.ravel()


def ridge_cloud(axis_deg=30.0, h=0.04, sigma=0.008, c=(0.0, 0.0)):
    """Flat cloth (vertex centres at TOP + R) with one Gaussian ridge of height h through c along axis_deg."""
    x, y = grid(c=c); a = math.radians(axis_deg); n = np.array([-math.sin(a), math.cos(a)])      # cross direction
    s = (x - c[0])*n[0] + (y - c[1])*n[1]; z = TOP + R + h*np.exp(-s*s/(2*sigma*sigma))
    return np.stack([x, y, z], 1)


def ang_diff(a, b):
    d = (a - b) % math.pi; return min(d, math.pi - d)


def test_single_ridge_axis_and_height():
    for axis in (0.0, 30.0, 90.0, 135.0):
        X = ridge_cloud(axis_deg=axis); rs = CA.detect_ridges(X, TOP, R)
        assert rs, axis
        best = rs[0]
        assert ang_diff(best["axis"], math.radians(axis)) <= math.radians(10.0) + 1e-9, (axis, math.degrees(best["axis"]))
        assert abs(best["height"] - (0.04 + 2*R)) < 0.004, best["height"]
        a = math.radians(axis); dist = abs(-math.sin(a)*best["x"] + math.cos(a)*best["y"])      # distance from the crest line
        assert dist < 0.006, dist
        assert best["e"] >= CA.RIDGE["e_min"] and best["width"] < CA.W_OPEN, best
        # every detected ridge lies on the one crest line (NMS splits a long ridge into pieces, never invents another)
        for r_ in rs: assert abs(-math.sin(a)*r_["x"] + math.cos(a)*r_["y"]) < 0.01


def test_flat_cloth_no_ridge():
    x, y = grid(); X = np.stack([x, y, np.full_like(x, TOP + R)], 1)
    assert CA.detect_ridges(X, TOP, R) == []
    X2 = X.copy(); X2[:, 2] += 0.002*np.sin(40*x)       # 2 mm ripple: still no pinchable ridge
    assert CA.detect_ridges(X2, TOP, R) == []


def test_wide_dome_is_not_a_ridge():
    """A broad bump (wider than the open aperture) cannot be straddled by the tips: no ridge, whatever its height."""
    x, y = grid(); z = TOP + R + 0.05*np.exp(-(x*x + y*y)/(2*0.05**2))
    assert CA.detect_ridges(np.stack([x, y, z], 1), TOP, R) == []


def test_fold_from_laundry_world_vertices():
    """laundry_world.fin_positions (2 cm vertex grid, the H2 fold): found at the crest row, axis along y."""
    from engine import laundry_world as L
    xs = np.arange(21)*0.02; ys = np.arange(16)*0.02; X0 = np.array([[x, y, TOP + R] for x in xs for y in ys])
    Xf, Hf = L.fin_positions(X0, x_c=0.20, h=0.04, spacing=0.02, r=R)
    rs = CA.detect_ridges(Xf, TOP, R); assert rs
    b = rs[0]; assert abs(b["x"] - 0.20) < 0.008, b["x"]
    assert ang_diff(b["axis"], math.pi/2) <= math.radians(10.0) + 1e-9, math.degrees(b["axis"])
    assert abs(b["height"] - (Hf + 2*R)) < 0.006, (b["height"], Hf)


def test_two_ridges_ranked_by_fit():
    """A 12 mm ridge (below e_min after clearance) and a 40 mm ridge: only the tall one is pinchable."""
    X1 = ridge_cloud(axis_deg=90.0, h=0.04, c=(-0.06, 0.0)); X2 = ridge_cloud(axis_deg=90.0, h=0.012, c=(0.06, 0.0))
    X = X1.copy(); X[:, 2] = np.maximum(X1[:, 2], X2[:, 2] + 0.0)
    m2 = np.abs(X[:, 0] - 0.06) < 0.03; X[m2, 2] = X2[m2, 2]
    rs = CA.detect_ridges(X, TOP, R); assert rs and all(abs(r_["x"] + 0.06) < 0.01 for r_ in rs), [(r_["x"], r_["e"]) for r_ in rs]


def _grid_faces(nx, ny):
    F = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i*ny + j; F += [[a, a + ny, a + 1], [a + 1, a + ny, a + ny + 1]]
    return np.array(F)


def test_walls_fold_vs_hollow_tent():
    """A tight fold (laundry_world.fin_positions, legs 12 mm apart) has two walls between the pads right down at the table;
    a hollow tent whose legs stand 80 mm apart has none at the table, only near its top."""
    from engine import laundry_world as L
    xs = np.arange(21)*0.02; ys = np.arange(16)*0.02; X0 = np.array([[x, y, TOP + R] for x in xs for y in ys]); F = _grid_faces(21, 16)
    Xf, Hf = L.fin_positions(X0, x_c=0.20, h=0.04, spacing=0.02, r=R)
    zw = CA.wall_height(Xf, F, (0.20, 0.15), 0.0, TOP + 0.003, TOP + 0.03, CA.W_OPEN/2 - R, 0.008)
    assert zw is not None and zw < TOP + 0.008, zw
    Xt, Ht = L.fin_positions(X0, x_c=0.20, h=0.06, spacing=0.02, r=R, base=0.08)        # legs 80 mm apart: a hollow tent
    zt = CA.wall_height(Xt, F, (0.20, 0.15), 0.0, TOP + 0.003, TOP + 0.045, CA.W_OPEN/2 - R, 0.008)
    assert zt is not None and zt > TOP + 0.02, zt                                        # walls only high up, where they converge
    cr = CA.wall_crossings(Xt, F, [[0.20, 0.15, TOP + 0.005]], (1.0, 0.0), CA.W_OPEN/2 - R)[0]
    assert cr == [], cr                                                                  # under the canopy: air between the pads
    flat = X0.copy(); assert CA.wall_height(flat, F, (0.20, 0.15), 0.0, TOP + 0.003, TOP + 0.03, CA.W_OPEN/2 - R, 0.008) is None


def test_deterministic():
    X = ridge_cloud(axis_deg=47.0) + np.random.default_rng(0).normal(0, 0.0005, size=(1, 3))*np.array([0, 0, 1])
    a = CA.detect_ridges(X, TOP, R); b = CA.detect_ridges(X.copy(), TOP, R)
    assert a == b and len(a) > 0


def test_pure_function_does_not_mutate():
    X = ridge_cloud(); X0 = X.copy(); CA.detect_ridges(X, TOP, R); assert np.array_equal(X, X0)


def test_outputs_flat_numeric():
    rs = CA.detect_ridges(ridge_cloud(), TOP, R)
    for r_ in rs: assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r_.values()), r_
    nested = dict(seed=3, dt=0.001, passed=True, ridge=dict(x=0.3, height_mm=None), carry=dict(x=0.1, y=-0.5), lst=[1.0, 2.0], note="x")
    f = CA.flatten(nested)
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in f.values()), f
    assert f["passed"] == 1 and f["ridge.x"] == 0.3 and math.isnan(f["ridge.height_mm"]) and f["lst.1"] == 2.0 and "note" not in f


def test_variant_resolution():
    g, c, dbl = CA.resolve_variant(None)
    assert c["condim"] == 3 and tuple(c["solimp"][:2]) == (0.9, 0.95) and g["L"] == 0.40 and g["W"] == 0.30 and not dbl
    g, c, dbl = CA.resolve_variant(dict(size=1.3, areal_density=0.35, bend=2.0, doubled=True, friction=0.6, solref=0.8, radius=1.25))
    assert abs(g["L"] - 0.52) < 1e-9 and abs(g["W"] - 0.39) < 0.0101 and g["areal_density"] == 0.35 and dbl
    assert abs(c["friction"][0] - 0.6) < 1e-12 and abs(c["solref"][0] - 0.0032) < 1e-12 and abs(g["radius"] - 0.00375) < 1e-12


def test_sealed_draws_frozen_and_in_range():
    a = CA.sealed_draws(); b = CA.sealed_draws(); assert a == b and [d["seed"] for d in a] == list(range(100, 120))
    for d in a:
        v = d["variant"]
        assert 0.7 <= v["size"] <= 1.3 and 0.15 <= v["areal_density"] <= 0.40 and 0.5 <= v["bend"] <= 2.0
        assert 0.6 <= v["friction"] <= 1.0 and 0.8 <= v["solref"] <= 1.25 and 0.75 <= v["radius"] <= 1.25


def test_wilson():
    lo, hi = CA.wilson(10, 10); assert lo > 0.69 and hi == 1.0
    lo, hi = CA.wilson(0, 10); assert lo == 0.0 and hi < 0.31


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try: fn(); print("ok  ", name)
        except Exception: fails += 1; print("FAIL", name); traceback.print_exc()
    print(f"{fails} failed"); sys.exit(1 if fails else 0)
