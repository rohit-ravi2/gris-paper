"""No MjSpec.body(...) call without a 3.2.7 fallback (2026-11-23): mujoco 3.2.7 (rohit-pc and the Mac) has MjSpec.find_body only. Two
harness stops came from one unguarded call (REL s97 and COMBO s97, the first uncached left-hand scene); a source scan keeps a new one
out whatever mujoco version a test machine has. A spec-like name (spec, sp, ms, mjspec) followed by .body( must carry hasattr(... "body")
on the same line. No plant."""
import os, re

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
CALL = re.compile(r"\b(spec|sp|ms|mjspec|s_spec)\s*\)?\s*\.body\(")


def test_no_unguarded_mjspec_body_call():
    bad = []
    for root, _, files in os.walk(SRC):
        for f in files:
            if not f.endswith(".py"): continue
            p = os.path.join(root, f)
            for i, line in enumerate(open(p, errors="replace"), 1):
                if CALL.search(line) and 'hasattr(' not in line: bad.append(f"{os.path.relpath(p, SRC)}:{i}: {line.strip()[:120]}")
    assert not bad, bad


def test_the_installed_mujoco_is_the_one_the_fallback_is_for():
    import mujoco
    assert hasattr(mujoco.MjSpec, "find_body")          # the fallback every guarded call uses
