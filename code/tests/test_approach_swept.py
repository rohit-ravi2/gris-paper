"""Swept-approach interpreter, plus one MuJoCo palm-versus-tip check."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from engine.approach_swept import inspect_qpos_path, interpret_swept


def _row(obj, dt, status, ok=None, rolled=False):
    return dict(obj=obj, dt=dt, status=status, ok=ok, rolled=rolled)


def test_scene_digests_match_the_closed_approach_card():
    from engine.approach_side import KNOWN as closed
    from engine.approach_swept_run import KNOWN as swept
    assert swept == closed


def test_interpreter_does_not_call_a_blocked_grid_a_cleared_path():
    rows = []
    for dt in (0.001, 0.0005):
        rows.append(_row("sphere15", dt, "VALID_APPROACH", ok=True, rolled=True))
        rows.append(_row("cube4", dt, "VALID_APPROACH", ok=True, rolled=True))
        rows.append(_row("block", dt, "VALID_APPROACH", ok=True, rolled=True))
        rows.append(_row("cyl2x8", dt, "NO_PATH_FOUND_WITHIN_BUDGET"))
        rows.append(_row("plate_slot", dt, "INFEASIBLE"))
        rows.append(_row("mug", dt, "UNSUPPORTED_CONTACT_CLASS"))
    got = interpret_swept(rows)
    assert "sphere_regression" in got["survived"]
    assert "no_path_within_budget" in got["survived"]
    assert "destination_infeasible" in got["survived"]
    assert "unsupported_contact_class" in got["survived"]
    assert "swept_path_clears" not in got["survived"]
    assert "timestep_disagreement" not in got["survived"]


def test_a_one_timestep_recovery_is_a_disagreement():
    rows = []
    for name in ("sphere15", "cube4", "block", "cyl2x8", "mug"):
        for dt in (0.001, 0.0005):
            rows.append(_row(name, dt, "VALID_APPROACH", ok=True, rolled=True))
    rows.append(_row("plate_slot", 0.001, "VALID_APPROACH", ok=False, rolled=True))
    rows.append(_row("plate_slot", 0.0005, "VALID_APPROACH", ok=True, rolled=True))
    got = interpret_swept(rows)
    assert "timestep_disagreement" in got["survived"]
    assert "swept_path_clears" not in got["survived"]


def test_full_hand_hits_where_the_fingertip_would_clear():
    try:
        import mujoco
        import numpy as np
    except ImportError:
        return
    xml = """
    <mujoco>
      <worldbody>
        <body name="hand">
          <joint name="slide" type="slide" axis="1 0 0"/>
          <geom name="tip" type="sphere" size="0.004" pos="0 0 0"/>
          <geom name="palm" type="sphere" size="0.025" pos="0 0 0"/>
        </body>
        <body name="obj">
          <geom name="wall" type="box" size="0.01 0.01 0.02" pos="0 0.03 0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tip")
    palm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "palm")
    wall = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall")
    q0 = np.zeros(m.nq)
    q1 = np.zeros(m.nq)
    q1[0] = 0.0
    # The slide stays at x=0, where the palm reaches the wall and the tip does not.
    dest = {tip: np.zeros(3), palm: np.zeros(3)}
    tip_only = inspect_qpos_path(m, [q0], [tip], [wall], set(), dest, "travel")
    both = inspect_qpos_path(m, [q0], [tip, palm], [wall], {tip}, dest, "travel")
    assert tip_only["clear"] is True
    assert both["clear"] is False
    assert both["violation"]["geom"] == "palm"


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
