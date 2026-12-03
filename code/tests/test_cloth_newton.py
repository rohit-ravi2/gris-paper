"""Fast tests for engine/cloth_newton.py (Newton VBD cloth probe). CPU only, no simulation.
Run: PYTHONPATH=src .venv-newton/bin/python tests/test_cloth_newton.py"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from engine import cloth_newton as CN, cloth_substrate as CS, laundry_world as L

GOOD = dict(grasp="trap", blowup_t=None, held_contact=True, clear=True, slip_hold_mm=1.0, extrusion_mm=4.0, pen_p95_mm=1.0, pen_max_mm=2.0,
            strain_max=0.30, strain_sustained_n=3)


def _towel(rho):
    """The MuJoCo towel as laundry_world / cloth_substrate build it (GARMENT with the towel's size and density)."""
    return dict(L.GARMENT, L=0.40, W=0.30, spacing=0.02, areal_density=rho)


def test_cloth_matches_mujoco_towel():
    for rho in CN.DENSITIES:
        g = _towel(rho); nx, ny = L.garment_counts(g); s = CN.cloth_spec(rho)
        assert s["n"] == nx*ny == 336
        assert abs(s["total_mass"] - L.garment_mass(g)) < 1e-12 and abs(s["particle_mass"]*s["n"] - L.garment_mass(g)) < 1e-12
        assert {round(s["size_x"], 9), round(s["size_y"], 9)} == {g["L"], g["W"]}
    assert abs(CN.cloth_spec(0.20)["total_mass"] - 0.024) < 1e-12 and abs(CN.cloth_spec(0.40)["total_mass"] - 0.048) < 1e-12
    assert CN.CLOTH["radius"] == L.GARMENT["radius"] and CN.CLOTH["B"] == L.GARMENT["bend_B"]


def test_newton_builder_cloth_mass_size_and_bending():
    """Build the cell on the CPU with Newton's own builder: total particle mass, extent, and the bending map."""
    import pytest
    newton = pytest.importorskip("newton", reason="needs run2/.venv-newton")
    G = CN.cell_geometry("trap", 0, 0.40)
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81)); CN.build_cell(b, G, CN.CONFIGS["P"])
    X = np.array(b.particle_q, float); m = np.array(b.particle_mass, float)
    assert len(X) == 336 and abs(m.sum() - 0.048) < 1e-9
    ext = np.ptp(X, 0); assert abs(ext[0] - 0.30) < 1e-6 and abs(ext[1] - 0.40) < 1e-6 and ext[2] < 1e-9
    assert abs(X[:, 2].min() - (CS.P["top"] + CN.CLOTH["radius"] + 0.0005)) < 1e-6
    ke = CN.bending_ke(X, np.array(b.edge_indices))
    inner = ke[ke > 0]; L_e = np.array([np.linalg.norm(X[v1] - X[v0]) for o0, o1, v0, v1 in np.array(b.edge_indices) if o0 >= 0 and o1 >= 0])
    axis = np.isclose(L_e, 0.02); diag = np.isclose(L_e, 0.02*np.sqrt(2))
    assert axis.any() and diag.any() and (axis | diag).all()
    # discrete-shell rigidity: ke = 3 B |e| / (A1 + A2), two right triangles of area 2e-4
    assert np.allclose(inner[axis], 3*5e-6*0.02/4e-4) and np.allclose(inner[diag], 3*5e-6*0.02*np.sqrt(2)/4e-4)
    mu, lam = CN.lame(); assert abs(mu - 2000/2.6) < 1e-9 and abs(lam - 2000*0.3/0.91) < 1e-9


def test_geometry_is_the_substrate_probes():
    """Pads start gap0 from the crest, on either side, along the closing axis; the hook sits on the crest."""
    for s in CN.SEEDS:
        G = CN.cell_geometry("trap", s, 0.20); D = CS.draw(s)
        assert G["draw"] == D
        for f in G["fingers"]:
            pad_local = np.zeros(3); pad_local[CS.TIPS[f["tip"]]["long"]] = CS.TIP_PAD_LONG; pad_local[CS.TIPS[f["tip"]]["palm"]] = CS.TIP_PAD_PALM
            pad = f["origin"] + f["R"] @ pad_local
            assert abs(np.dot(pad - G["p"], -f["axis"]) - CS.P["gap0"]) < 1e-12 and abs(f["F"] - 18.6) < 1e-12
        H = CN.cell_geometry("hook", s, 0.20); assert abs(H["p"][0] - G["x_c"]) < 1e-12 and not H["fingers"][0]["servo"]
        E = CN.cell_geometry("enclosure", s, 0.20); assert [f["F"] for f in E["fingers"]] == [18.6, 22.7, 17.3]
    W = CN.cell_geometry("wrap", 0, 0.2)["sched"]; T = CN.cell_geometry("trap", 0, 0.2)["sched"]
    assert abs(W["T4"] - T["T4"] - (CS.P["T_pre"] + CS.P["T_roll"])) < 1e-12 and abs(T["T4"] - 6.1) < 1e-12


def test_battery_cells():
    c = CN.battery_cells("S06"); assert len(c) == 32 and len({(x["grasp"], x["seed"], x["density"]) for x in c}) == 32
    p = CN.battery_cells("P"); assert len(p) == 40 and sum("override" in x for x in p) == 8


def test_sustained_runs():
    over = np.zeros((30, 4), bool)
    over[2:11, 0] = True                     # 9 consecutive samples on edge 0
    over[12:22, 1] = True; over[5:9, 2] = True
    assert CN.sustained_runs(over) == 10
    over[:, 1] = False; over[12:21:2, 1] = True        # alternating: never consecutive
    assert CN.sustained_runs(over) == 9
    # a different edge each sample is not "the same edge sustained"
    zig = np.zeros((20, 20), bool); zig[np.arange(20), np.arange(20)] = True
    assert CN.sustained_runs(zig) == 1


def test_pass_rule_amended():
    assert CN.verdict(GOOD) == (True, [])                      # a 0.30 strain SPIKE alone does not fail (amendment)
    cases = {"blowup": dict(blowup_t=0.3), "contact_lost": dict(held_contact=False), "not_clear": dict(clear=False),
             "slip_hold_mm": dict(slip_hold_mm=5.0), "extrusion_mm": dict(extrusion_mm=15.0), "pen_p95": dict(pen_p95_mm=3.01),
             "pen_max": dict(pen_max_mm=6.5), "strain_sustained": dict(strain_sustained_n=10)}
    for name, ch in cases.items():
        ok, f = CN.verdict(dict(GOOD, **ch)); assert not ok and f == [name], (name, f)
    assert CN.verdict(dict(GOOD, strain_sustained_n=9, pen_p95_mm=3.0, pen_max_mm=6.0, slip_hold_mm=4.99))[0]
    # hook: slip and extrusion are reported, not ruled on; dropping (contact lost / not clear) and penetration still fail
    hook = dict(GOOD, grasp="hook", slip_hold_mm=40.0, extrusion_mm=60.0)
    assert CN.verdict(hook) == (True, [])
    assert CN.verdict(dict(hook, slip_hold_mm=None, extrusion_mm=None))[0]
    assert CN.verdict(dict(hook, clear=False)) == (False, ["not_clear"])
    assert CN.verdict(dict(hook, held_contact=False)) == (False, ["contact_lost"])
    assert CN.verdict(dict(hook, pen_max_mm=7.0)) == (False, ["pen_max"])
    assert CN.verdict(dict(hook, strain_sustained_n=12)) == (False, ["strain_sustained"])
    # trap with the hook's slip fails
    assert CN.verdict(dict(GOOD, slip_hold_mm=40.0)) == (False, ["slip_hold_mm"])


def test_hull_signed_distance():
    import pytest
    pytest.importorskip("trimesh", reason="needs run2/.venv-newton")
    H = CN.hull("index")
    assert H["v"].shape[1] == 3 and np.allclose(np.ptp(H["v"], 0)[np.argsort(np.ptp(H["v"], 0))], np.sort([0.0177, 0.0260, 0.0590]), atol=1e-3)
    assert (CN.hull_sd(H["v"], H) <= 1e-9).all()               # hull vertices lie on the surface
    assert CN.hull_sd(H["center"][None], H)[0] < -0.005         # the centroid is inside, deeper than 5 mm
    far = H["center"] + np.array([0.0, 0.0, 1.0]); assert CN.hull_sd(far[None], H)[0] > 0.9


if __name__ == "__main__":
    t0 = time.time()
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
    print(f"all passed in {time.time() - t0:.1f} s")
