"""Snapshot fidelity on a tiny plant. Needs the project venv for MuJoCo."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.state_snapshot import capture, continue_matches, restore


def _model():
    import mujoco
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
        <motor joint="slide" gear="1" ctrlrange="-1 1"/>
      </actuator>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    return mujoco, m, d


def test_restore_replays_the_same_commands():
    try:
        mujoco, m, d = _model()
    except ImportError:
        return
    commands = [0.2, -0.1, 0.4, 0.0, 0.3]
    for u in commands:
        d.ctrl[0] = u
        mujoco.mj_step(m, d)
    snap = capture(m, d)
    d.qacc_warmstart[:] = 1.0
    assert abs(float(d.qacc_warmstart[0]) - 1.0) < 1e-15
    restore(m, d, snap, warmstart=True)
    assert abs(float(d.qacc_warmstart[0]) - snap["qacc_warmstart"][0]) < 1e-12
    later = [0.5, -0.4, 0.1, 0.2]

    def ctrl_fn(i, data, seq=later):
        data.ctrl[0] = seq[i]

    held = list(snap["qpos"])
    original = continue_matches(m, d, snap, len(later), ctrl_fn)
    d2 = mujoco.MjData(m)
    again = continue_matches(m, d2, snap, len(later), ctrl_fn)
    assert snap["qpos"] == held
    assert len(original) == len(again)
    for a, b in zip(original, again):
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-9
    assert max(abs(a - b) for a, b in zip(original[-1], snap["qpos"])) > 1e-6
    restore(m, d2, snap, warmstart=False)
    assert max(abs(float(v)) for v in d2.qacc_warmstart) == 0.0


def test_a_size_mismatch_is_refused():
    try:
        mujoco, m, d = _model()
    except ImportError:
        return
    snap = capture(m, d)
    snap["qpos"] = snap["qpos"][:-1]
    try:
        restore(m, d, snap)
        raise AssertionError("a short qpos must fail")
    except ValueError:
        pass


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
