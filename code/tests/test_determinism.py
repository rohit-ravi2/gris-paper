"""Determinism regression (2026-10-21): the walking scaffold and the plant start state are bit-reproducible across fresh processes,
independent of what the process built before (the old start offset 1e-9*(1 + len(_PL) + 7 uid) made them history-dependent, and the
scaffold cache key did not see the settled stance: same key, ID feedforward differing by up to 0.93 N m)."""
import os, sys, subprocess, tempfile
import numpy as np
SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
CHILD = r'''
import sys; sys.path.insert(0, ".")
import numpy as np
from engine import walk as W, sprint as SP, core
hist, out = int(sys.argv[1]), sys.argv[2]
if hist:   # a different process history: other plants (other dt, uid, scale) built first
    SP.plant("G1", core.DT_CHECK, uid=3); SP.plant("G1", core.DT_OPT, scale=0.9); SP.plant("G1", 0.002, uid=1)
B = W.walk_body("G1"); st = W.reach_margin(B, W.preferred(B, 0.35) or W.least_utilised(B, 0.35))
S = SP.plant("G1", core.DT_OPT); W.nominal_pose(S); S2 = SP.plant("G1", core.DT_OPT, uid=1)
R = W.scaffold(S, B, st)
np.savez(out, ID=R["ID"], Q=R["Q"], QD=R["QD"], PEL=R["PEL"], qs=S["q_settled"], qs2=S2["q_settled"], off=S["start_offset"])
'''


def _build(hist, out):
    subprocess.run([sys.executable, "-c", CHILD, str(hist), out], cwd=SRC, check=True, env={**os.environ, "MOVEMENT_START_SEED": "0"})
    return np.load(out)


def test_scaffold_bit_reproducible_across_fresh_processes():
    with tempfile.TemporaryDirectory() as d:
        a, b, c = _build(0, f"{d}/a.npz"), _build(0, f"{d}/b.npz"), _build(1, f"{d}/c.npz")
        for k in ("ID", "Q", "QD", "PEL", "qs", "qs2", "off"):
            assert np.array_equal(a[k], b[k]), f"{k}: same history, different arrays"
            assert np.array_equal(a[k], c[k]), f"{k}: depends on process history"
        assert np.array_equal(a["qs"], a["qs2"]), "a fresh copy (uid 1, same dt) must start from the same settled stance"


def test_hands_start_offset_seeded():
    sys.path.insert(0, SRC)
    os.environ.pop("H2_SEED", None)
    from engine import precision_pinch as PP
    assert PP._cache_buster() == PP._cache_buster() == float(np.random.default_rng(0).random())
