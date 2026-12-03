"""Same-state branches on a sphere. Needs the project venv for MuJoCo."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.contact_branch import decompression_axes, fidelity, separation, warm_start
from engine.state_snapshot import capture


def _plant():
    import mujoco
    xml = """
    <mujoco>
      <option timestep="0.001" gravity="0 0 0" cone="pyramidal"/>
      <worldbody>
        <body name="floor">
          <geom name="floor" type="plane" size="1 1 0.1" solref="0.004 1" solimp="0.99 0.999 0.001 0.5 2"/>
        </body>
        <body name="ball" pos="0 0 0.05">
          <freejoint name="ball_free"/>
          <geom name="ball" type="sphere" size="0.05" mass="0.2" condim="4"
                friction="0.8 0.003 0.0001" solref="0.004 1" solimp="0.99 0.999 0.001 0.5 2"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    d.qpos[2] = 0.049
    d.qpos[3] = 1
    mujoco.mj_forward(m, d)
    return mujoco, m, d


def test_a_prescribed_separation_unloads_the_sphere():
    try:
        mujoco, m, d = _plant()
    except ImportError:
        return
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    qadr = int(m.jnt_qposadr[j])
    floor = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "floor"))
    ball = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball"))
    snap = capture(m, d)
    axes = decompression_axes(m, d, snap, qadr, {floor}, ball)
    assert axes["axes"][0] is not None
    assert axes["mean_decompression_norm"] > 0.9
    got = separation(m, d, snap, qadr, {floor}, ball, (5e-5, -5e-5))
    plus = got["trials"][0]["per_contact"][0]["dfn"]
    minus = got["trials"][1]["per_contact"][0]["dfn"]
    assert plus < 0.0
    assert minus > 0.0
    # The snapshot still replays. This plant has no actuator, so ctrl is empty.
    d.qvel[2] = -0.01
    mujoco.mj_step(m, d)
    snap2 = capture(m, d)
    trace = []
    for _i in range(5):
        mujoco.mj_step(m, d)
        from engine.contact_branch import sum_hand_normal
        fn, _rows = sum_hand_normal(m, d, {floor}, ball)
        trace.append(dict(ctrl=[], qpos=[float(v) for v in d.qpos], fn=fn))
    report = fidelity(m, d, snap2, trace, {floor}, ball, qpos_tol=1e-8, fn_tol=1e-6)
    assert report["fidelity_ok"] is True
    warm = warm_start(m, d, snap2, [], {floor}, ball)
    assert abs(warm["warm_n"]) < 1.0


def test_replay_without_the_applied_force_is_a_different_plant():
    """A force written before mj_step is part of the plant. The replay must call it."""
    try:
        import mujoco
    except ImportError:
        return
    xml = """
    <mujoco>
      <option timestep="0.001" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide" axis="1 0 0"/>
          <geom type="sphere" size="0.05" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" gear="1"/>
      </actuator>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)

    def brake(_model, data):
        data.qfrc_applied[0] = 1.0

    d.ctrl[0] = 0.0
    brake(m, d)
    mujoco.mj_step(m, d)
    snap = capture(m, d)
    trace = []
    for _i in range(4):
        d.ctrl[0] = 0.0
        brake(m, d)
        mujoco.mj_step(m, d)
        trace.append(dict(ctrl=[0.0], qpos=[float(v) for v in d.qpos], fn=0.0))
    def zero(_model, data):
        data.qfrc_applied[:] = 0.0

    # A fresh data object can still hold the previous step's applied force.
    # The replay has to write the force the plant wrote. Zero is a different plant.
    bare = fidelity(m, d, snap, trace, set(), -1, qpos_tol=1e-8, fn_tol=1.0, pre_step=zero)
    held = fidelity(m, d, snap, trace, set(), -1, qpos_tol=1e-8, fn_tol=1.0, pre_step=brake)
    assert bare["fidelity_ok"] is False
    assert held["fidelity_ok"] is True


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception as exc:
            failed += 1
            print("FAIL", fn.__name__, type(exc).__name__, exc)
    print(f"{len(tests) - failed} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run()
