"""Unified repo layout (J0): no hard-coded worktree paths, one path module, one CLI."""
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
ABS = re.compile(r"/home/rohit/projects/movement-law/(run2|balance-law|hand-law|generalize-auto|models|baseline)")


def test_no_hardcoded_worktree_paths_in_code():
    bad = []
    for d in ("src", "tests", "scripts"):
        for f in (REPO / d).rglob("*.py"):
            if ABS.search(f.read_text(errors="ignore")):
                bad.append(str(f.relative_to(REPO)))
    assert not bad, bad


def test_paths_module_anchors_this_repo():
    from movement_law import paths
    assert paths.REPO == REPO
    assert (paths.SRC / "balance_law" / "law.py").exists()
    assert (paths.SRC / "handlaw").is_dir() and (paths.SRC / "task_law").is_dir()


def test_cli_lists_tasks():
    out = subprocess.run([sys.executable, "-m", "movement_law", "-h"], cwd=REPO, capture_output=True, text=True,
                         env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr
    for t in ("push", "battery", "hand-regress", "hand-r3", "test"):
        assert t in out.stdout
