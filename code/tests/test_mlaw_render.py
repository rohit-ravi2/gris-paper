"""mlaw render: offscreen replay of one episode (engineering media). Skipped where no offscreen GL backend is available."""
import os, subprocess, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_render_writes_a_video(tmp_path):
    pytest.importorskip("imageio"); pytest.importorskip("imageio_ffmpeg")
    out = tmp_path / "toy_quad_crouch.mp4"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src")); env.pop("MUJOCO_GL", None)
    r = subprocess.run([sys.executable, "-m", "movement_law.mlaw", "render", "toy_quad", "crouch", "--out", str(out), "--width", "160", "--height", "120", "--fps", "10"],
                       capture_output=True, text=True, timeout=300, env=env)
    if r.returncode != 0 and ("GLContext" in r.stderr or "EGL" in r.stderr or "OpenGL" in r.stderr or "glGetError" in r.stderr):
        pytest.skip("no offscreen GL backend here")
    assert r.returncode == 0, r.stderr[-2000:]
    assert out.exists() and out.stat().st_size > 1000 and "engineering render" in r.stdout


def test_other_commands_stay_gl_free():
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src")); env.pop("MUJOCO_GL", None)
    r = subprocess.run([sys.executable, "-c", "import os, movement_law.mlaw as M; M.cpu_defaults(); print(os.environ['MUJOCO_GL'])"], capture_output=True, text=True, env=env)
    assert r.stdout.strip() == "disable"
