"""Fast unit tests for the laundry substrate (src/engine/laundry_world.py). No long simulations: model compiles, kinematics,
a 0.6 s door/latch sim without cloth, and the pure-Python symbolic wash/dry state machine.
Run: PYTHONPATH=src .venv/bin/python tests/test_laundry_world.py"""
import os, sys, traceback
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, mujoco
from engine import laundry_world as L


def test_world_deterministic_for_seed():
    m1, i1 = L.build_world(seed=7); m2, i2 = L.build_world(seed=7); m3, i3 = L.build_world(seed=8)
    assert i1["spec"] == i2["spec"]
    for a in ("qpos0", "body_pos", "body_quat", "body_mass", "geom_size", "geom_pos"):
        assert np.array_equal(getattr(m1, a), getattr(m2, a)), a
    d1, d2 = mujoco.MjData(m1), mujoco.MjData(m2)
    L.init_garment_velocities(m1, d1, i1["spec"]); L.init_garment_velocities(m2, d2, i2["spec"])
    assert np.array_equal(d1.qvel, d2.qvel) and np.array_equal(d1.flexvert_xpos, d2.flexvert_xpos)
    assert i1["spec"] != i3["spec"]
    assert 3 <= len(i1["spec"]["garments"]) <= 5 and m1.nflex == len(i1["spec"]["garments"])


def test_world_appends_after_robot():
    """The world must come after every robot element so the settled plant's parameters transplant index for index."""
    W_ = L.world_spec(seed=1); wx, top = L.world_xml(W_)
    mr = L.compile_xml(L.base_xml()); mc = L.compile_xml(L._insert(L.base_xml(), wx, top))
    rep = L.verify_transplant(mr, mc); assert rep["ok"], rep
    assert mc.nflex == len(W_["garments"]) and mc.nu == mr.nu and np.array_equal(mc.key_qpos[:, :mr.nq], mr.key_qpos)


def test_garments_dropped_from_height_inside_room():
    for seed in range(5):
        m, info = L.build_world(seed=seed); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        for gd in info["spec"]["garments"]:
            X = L.garment_vertices(m, d, gd["name"])
            assert X[:, 2].min() > 0.0, (seed, gd["name"])          # starts above the floor (dropped, not placed)
            assert L.ROOM["x"][0] < X[:, 0].min() and X[:, 0].max() < L.ROOM["x"][1]
            assert L.ROOM["y"][0] < X[:, 1].min() and X[:, 1].max() < L.ROOM["y"][1]


def test_hinge_axis_and_range_as_declared():
    m, _ = L.build_world(seed=0); D = L.MACHINE["door"]
    for n in L.MACHINES:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_door_hinge"); assert j >= 0
        assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        assert np.allclose(m.jnt_axis[j], D["axis"]) and np.allclose(m.jnt_range[j], D["range"]) and m.jnt_limited[j]
        assert np.isclose(m.dof_damping[m.jnt_dofadr[j]], D["damping"])
        b = int(m.jnt_bodyid[j]); assert np.allclose(m.body_quat[b], [1, 0, 0, 0])     # door frame unrotated: local axis = world axis
        e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"{n}_latch"); assert e >= 0 and m.eq_active0[e] == 1
        # positive angle swings the door OUT of the cabinet, toward the robot (-x)
        d = mujoco.MjData(m); g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_door_panel"); mujoco.mj_kinematics(m, d); x0 = d.geom_xpos[g][0]
        d.qpos[m.jnt_qposadr[j]] = 1.0; mujoco.mj_kinematics(m, d); assert d.geom_xpos[g][0] < x0 - 0.1


def test_garment_mass_is_areal_density_times_area():
    m, info = L.build_world(seed=3)
    for gd in info["spec"]["garments"]:
        g = gd["garment"]; expect = g["areal_density"]*g["L"]*g["W"]
        assert abs(L.garment_model_mass(m, gd["name"]) - expect) < 1e-9, gd["name"]
        f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, gd["name"]); nx, ny = L.garment_counts(g)
        assert m.flex_vertnum[f] == nx*ny and m.flex_dim[f] == 2


def test_bending_modulus_reproduces_fabric_rigidity():
    g = L.GARMENT; E = L.bend_young(g)
    assert np.isclose(E*g["thickness_bend"]**3/(12*(1 - g["poisson"]**2)), g["bend_B"])


def test_latch_holds_below_and_releases_above_declared_torque():
    for tau, expect_open in ((0.5*L.MACHINE["latch_release_torque"], False), (2.0*L.MACHINE["latch_release_torque"], True)):
        x_, eq = L.machine_xml("washer", (1.65, 0.45))
        m = L.compile_xml(f'<mujoco><compiler angle="radian"/><option timestep="0.001"/><worldbody>{x_}</worldbody><equality>{eq}</equality></mujoco>', pad_keys=False)
        d = mujoco.MjData(m); LC = L.LatchController(m, {"washer": {}}); j = LC.j["washer"]
        for _ in range(600):
            d.qfrc_applied[m.jnt_dofadr[j]] = tau*1.0      # torque along the hinge's declared (opening) direction
            mujoco.mj_step(m, d); st = LC.step(m, d)
        assert (st["washer"]["angle"] > 0.05) == expect_open and st["washer"]["latched"] == (not expect_open), (tau, st)


AABB = ([0, 0, 0], [1, 1, 1]); IN = np.full((10, 3), 0.5); OUT = np.full((10, 3), 2.0)
CLOSED = dict(angle=0.0, latched=True); OPEN = dict(angle=1.0, latched=False)


def test_state_machine_wash_then_dry():
    S = L.LaundryState(["a", "b"], {"washer": dict(cycle_s=1.0), "dryer": dict(cycle_s=1.0)})
    assert not S.start("washer", OPEN)                                    # refused: door open
    assert not S.start("washer", dict(angle=0.0, latched=False))          # refused: closed but not latched
    assert S.start("washer", CLOSED)
    for _ in range(10): S.update(0.1, {"a": IN, "b": OUT}, {"washer": CLOSED, "dryer": CLOSED}, {"washer": AABB, "dryer": AABB})
    assert S.g["a"] == dict(clean=True, wet=True) and S.g["b"] == dict(clean=False, wet=False)
    assert not S.machines["washer"]["running"] and S.machines["washer"]["done"] == 1
    assert S.start("dryer", CLOSED)
    for _ in range(10): S.update(0.1, {"a": IN, "b": IN}, {"washer": CLOSED, "dryer": CLOSED}, {"washer": AABB, "dryer": AABB})
    assert S.summary()["a"] == dict(clean=True, wet=False, dry=True)
    assert S.summary()["b"] == dict(clean=False, wet=False, dry=True)     # drying a dirty dry garment: still dirty


def test_state_machine_abort_and_partial_membership():
    S = L.LaundryState(["a", "b"], {"washer": dict(cycle_s=1.0)})
    assert S.start("washer", CLOSED)
    for _ in range(5): S.update(0.1, {"a": IN, "b": IN}, {"washer": CLOSED}, {"washer": AABB})
    S.update(0.1, {"a": IN, "b": IN}, {"washer": OPEN}, {"washer": AABB})      # door opened mid-cycle: abort, no effect
    assert not S.machines["washer"]["running"] and S.machines["washer"]["aborted"] == 1 and not S.g["a"]["clean"]
    assert S.start("washer", CLOSED)
    for k in range(10): S.update(0.1, {"a": IN, "b": IN if k < 5 else OUT}, {"washer": CLOSED}, {"washer": AABB})   # b leaves mid-cycle
    assert S.g["a"]["clean"] and not S.g["b"]["clean"]
    half = np.vstack([IN[:5], OUT[:5]])                                   # 50% of vertices inside < 0.9 threshold
    assert S.inside(half, AABB) == 0.5
    S2 = L.LaundryState(["c"], {"washer": dict(cycle_s=0.3)}); S2.start("washer", CLOSED)
    for _ in range(3): S2.update(0.1, {"c": half}, {"washer": CLOSED}, {"washer": AABB})
    assert not S2.g["c"]["clean"]


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]; fails = 0
    for k, f in tests:
        try: f(); print("PASS", k)
        except Exception: fails += 1; print("FAIL", k); traceback.print_exc()
    print(f"{len(tests) - fails}/{len(tests)} passed"); sys.exit(1 if fails else 0)
