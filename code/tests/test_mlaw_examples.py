"""The shipped examples run."""
import os, sys, runpy, subprocess
from pathlib import Path

EX = Path(__file__).resolve().parents[1] / "examples" / "framework"


def test_example_skill_registers_and_runs():
    sys.path.insert(0, str(EX))
    try:
        import my_skill  # noqa: F401
        from movement_law.runner import run_episode
        r = run_episode("toy_arm", "trace_square")
        assert r["ok"], (r["metrics"], r["reasons"])
    finally:
        sys.path.remove(str(EX))


def test_example_external_trajectory(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(EX.parents[1] / "src"), MUJOCO_GL="disable")
    r = subprocess.run([sys.executable, str(EX / "certify_external_trajectory.py"), str(tmp_path / "ext")], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr
    assert "certified: True" in r.stdout
