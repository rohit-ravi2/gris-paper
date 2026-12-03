import os, numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
V = f"{REPO}/models/menagerie/shadow_dexee/scene.xml"; D = f"{REPO}/models/_derived/bodies/shadow_dexee/scene.xml"


def _build():
    import sys; sys.path.insert(0, f"{REPO}/models/tools"); import reroot
    reroot.reroot(f"{REPO}/models/menagerie/shadow_dexee/shadow_dexee.xml", "hand_base", ["F0/", "F1/", "F2/"],
                  f"{REPO}/models/_derived/bodies/shadow_dexee", V)


def _poses(p):
    m = mujoco.MjModel.from_xml_path(p); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
    return m, {n: (d.xpos[b].copy(), d.xquat[b].copy(), float(m.body_mass[b])) for b, n in enumerate(names)}


def test_dexee_reroot_preserves_world_poses_and_model():
    _build(); m0, P0 = _poses(V); m1, P1 = _poses(D)
    assert set(P0) == set(P1) and m0.nu == m1.nu and m0.njnt == m1.njnt and m0.ngeom == m1.ngeom
    for n in P0:
        assert np.allclose(P0[n][0], P1[n][0], atol=1e-12) and np.allclose(np.abs(P0[n][1]), np.abs(P1[n][1]), atol=1e-12) and P0[n][2] == P1[n][2], n
    roots1 = [mujoco.mj_id2name(m1, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m1.nbody) if m1.body_parentid[b] == 0]
    assert roots1 == ["hand_base"]
    for k in ("jnt_range", "actuator_ctrlrange", "actuator_forcerange", "dof_damping", "geom_size"):
        assert np.array_equal(getattr(m0, k), getattr(m1, k)), k
