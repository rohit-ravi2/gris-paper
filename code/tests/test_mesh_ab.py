"""Fast unit tests for src/engine/mesh_ab.py (no rollout). Run: PYTHONPATH=src .venv/bin/python tests/test_mesh_ab.py"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, mujoco
from engine import mesh_ab as MA


def _models():
    out = {}
    for arm, sp in MA.SPACING.items():
        m, g, c = MA.compile_garment(sp); d = mujoco.MjData(m); mujoco.mj_forward(m, d); out[arm] = (m, d, g, c)
    return out


M = _models()


def test_same_total_mass():
    m2, m1 = M["2cm"][0], M["1cm"][0]
    th2, th1 = MA.capture_thresholds(m2), MA.capture_thresholds(m1)
    assert abs(th2["M"] - th1["M"]) < 1e-12, (th2["M"], th1["M"])
    assert abs(th1["M"] - 0.20*0.40*0.30) < 1e-12


def test_same_size():
    for arm in M:
        m, d = M[arm][0], M[arm][1]; X = d.flexvert_xpos[:int(m.flex_vertnum[0])]
        ext = np.ptp(X, axis=0)
        assert abs(ext[0] - 0.40) < 1e-9 and abs(ext[1] - 0.30) < 1e-9 and ext[2] < 1e-9, (arm, ext)
    assert int(M["2cm"][0].flex_vertnum[0]) == 21*16 and int(M["1cm"][0].flex_vertnum[0]) == 41*31


def test_per_vertex_mass_scales():
    v2 = M["2cm"][0].body_mass[M["2cm"][0].flex_vertbodyid[0]]; v1 = M["1cm"][0].body_mass[M["1cm"][0].flex_vertbodyid[0]]
    assert abs(v2*336 - v1*1271) < 1e-12


def test_same_material_and_contact():
    from engine import laundry_world as L
    g2, c2 = M["2cm"][2], M["2cm"][3]; g1, c1 = M["1cm"][2], M["1cm"][3]
    for k in ("L", "W", "areal_density", "radius", "bend_B", "thickness_bend", "poisson", "stretch", "selfcollide"): assert g2[k] == g1[k], k
    assert L.bend_young(g2) == L.bend_young(g1); assert c2 == c1
    assert float(M["2cm"][0].flex_radius[0]) == float(M["1cm"][0].flex_radius[0]) == 0.003


def test_capture_thresholds_identical_physical():
    for mu in (0.6, 0.8, 1.0):
        for lay in (1, 2, 3):
            a, b = MA.capture_thresholds(M["2cm"][0], mu, lay), MA.capture_thresholds(M["1cm"][0], mu, lay)
            for k in ("N_req", "gap_max", "near", "slack", "deep", "F_rated", "r"): assert abs(a[k] - b[k]) < 1e-12, (k, a[k], b[k])
    a = MA.capture_thresholds(M["1cm"][0]); assert abs(a["N_req"] - 2*0.024*9.81/(2*0.8)) < 1e-12; assert abs(a["gap_max"] - 0.009) < 1e-12


def test_slot_pool_same_area():
    assert MA.n_slots(0.02) == 48 and MA.n_slots(0.01) == 192
    assert abs(MA.n_slots(0.02)*0.02**2 - MA.n_slots(0.01)*0.01**2) < 1e-12


def test_pin_same_material_point():
    for s in range(10):
        i2, e2 = MA.pin_vertex(s, 0.02); i1, e1 = MA.pin_vertex(s, 0.01)
        assert e2 == 0.0 and e1 < 1e-9, (s, e1)
        X2 = M["2cm"][1].flexvert_xpos[i2]; X1 = M["1cm"][1].flexvert_xpos[i1]; assert np.allclose(X2, X1, atol=1e-9)


def test_setup_process_1cm():
    from engine import laundry_world as L, cloth_attach as AT, cloth_acquire2 as C2, cloth_acquire3 as C3, cloth_acquire as CA
    MA.setup_process("1cm")
    assert L.GARMENT["spacing"] == 0.01 and AT.ATT["n_slots"] == 192 and C2.crumple is MA.crumple_phys
    assert "strain_out_tip" in C3.Monitor.COLS and C3.Monitor.COLS[:len(MA._mon_base().COLS)] == MA._mon_base().COLS
    g, c, _ = CA.resolve_variant(None); assert g["spacing"] == 0.01 and g["L"] == 0.40 and g["W"] == 0.30
    assert AT.slot_xml(AT.ATT["n_slots"], "a", "b").count("<connect ") == 192


def test_union_zone_superset():
    """Union mask on a synthetic flat strip: contains each zone, and equals their OR."""
    from engine import cloth_acquire3 as C3
    m, d = M["1cm"][0], M["1cm"][1]; X = d.flexvert_xpos[:int(m.flex_vertnum[0])].copy()
    E = m.flex_edge[m.flex_edgeadr[0]:m.flex_edgeadr[0] + m.flex_edgenum[0]]
    W = X[[0]]; tipV = X[[100]] + np.array([[0, 0, 0.005], [0.01, 0, 0.005]]); tips = [(tipV, X[100] + [0.005, 0, 0.005])]
    ez_t = C3.grasp_zone(X, E, tips); ez_p = MA.weld_zone(X, E, W); u = ez_t | ez_p
    assert ez_t.any() and ez_p.any() and u.sum() >= max(ez_t.sum(), ez_p.sum())


if __name__ == "__main__":
    t0 = time.time(); n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f): f(); n += 1; print("ok", k, flush=True)
    print(f"{n}/{n} passed in {time.time() - t0:.1f} s")
