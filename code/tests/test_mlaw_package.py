"""movement_law library layer: import hygiene, bounded processes, body-general code, vendored TG-1 files."""
import os, re, sys, glob, hashlib, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; SRC = ROOT / "src"; PKG = SRC / "movement_law"
ENV = dict(os.environ, PYTHONPATH=str(SRC), MUJOCO_GL="disable")


def _py(code, timeout=120, env=ENV):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout, env=env)


def test_import_has_no_side_effects():
    """importing the library must not import mujoco / a GL backend / torch, start threads or touch files."""
    r = _py("import sys, threading, movement_law, movement_law.spec, movement_law.skills, movement_law.goals, movement_law.construct, "
            "movement_law.certify, movement_law.runner, movement_law.sim, movement_law.scene, movement_law.mlaw\n"
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('mujoco','glfw','OpenGL','torch','jax','engine','matplotlib'))\n"
            "print(bad, threading.active_count())")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[] 1", r.stdout


def test_mujoco_import_with_gl_disabled_does_not_pull_glfw():
    """a mujoco -> glfw import once fork-bombed a workstation; the CLI sets MUJOCO_GL=disable before importing mujoco."""
    r = _py("import sys, mujoco; print('glfw' in sys.modules, 'OpenGL' in sys.modules)")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False False"


import pytest


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS is enforced on Linux only")
def test_cli_process_is_bounded():
    """`mlaw --mem-max` caps the address space, spawns no children and exits promptly."""
    code = ("import os, sys, resource\nfrom movement_law import mlaw\n"
            "rc = mlaw.main(['--mem-max', '3', 'list-skills'])\n"
            "soft, hard = resource.getrlimit(resource.RLIMIT_AS)\n"
            "import multiprocessing as mp\nprint('RC', rc, soft == 3 << 30, len(mp.active_children()), os.environ['MUJOCO_GL'])")
    r = _py(code, timeout=60, env={k: v for k, v in ENV.items() if k != "MUJOCO_GL"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == "RC 0 True 0 disable"


def test_cli_defaults_do_not_override_user_env():
    from movement_law import mlaw
    env = {"MUJOCO_GL": "egl"}; mlaw.cpu_defaults(env)
    assert env["MUJOCO_GL"] == "egl" and env["OMP_NUM_THREADS"] == "1"


BODY_GENERAL = ["construct/*.py", "goals/*.py", "skills/base.py", "skills/library.py", "skills/manip.py", "scene.py", "runner.py", "sim.py",
                "spec/schema.py", "spec/registry.py", "spec/draft.py", "certify/certifier.py", "certify/report.py", "certify/schema.py", "certify/tg1.py", "mlaw.py"]
TOKENS = re.compile(r"humanoid|unitree|waist|pelvis|torso|shoulder|elbow|wrist|\bhip|knee|ankle|\bG1H?\b|\bH1\b|apollo|booster", re.I)


def test_body_general_modules_name_no_body():
    hits = []
    for pat in BODY_GENERAL:
        for f in glob.glob(str(PKG / pat)):
            for i, line in enumerate(Path(f).read_text().splitlines(), 1):
                code = line.split("#", 1)[0]
                for m in TOKENS.finditer(code):
                    if m.group(0) in ("g1", "G1") and m.group(0) == "g1": continue            # geom id variables
                    hits.append(f"{Path(f).relative_to(PKG)}:{i}: {m.group(0)}")
    assert not hits, "body names in body-general code:\n" + "\n".join(hits)


def _sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_vendored_tg1_files_are_byte_identical():
    # In the public export the research originals are not present; the vendored copies still ship in the package.
    orig_probe = ROOT / "results/v101/torque/tg_probe.py"
    orig_judge = ROOT / "results/v101/torque/tg_judge.py"
    if not orig_probe.exists() or not orig_judge.exists():
        pytest.skip("research TG-1 originals not in this checkout")
    assert _sha(PKG / "certify/tg1_probe.py") == _sha(orig_probe)
    assert _sha(PKG / "certify/tg1_judge.py") == _sha(orig_judge)


def test_bundled_bodies_carry_a_license():
    for d in sorted((PKG / "bodies").iterdir()):
        if d.is_dir() and not d.name.startswith(("_", ".")):
            assert (d / "LICENSE").exists() and (d / "body.yaml").exists() and (d / "model.xml").exists(), d
