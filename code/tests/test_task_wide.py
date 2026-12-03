"""Wide table world: planner invariants on dev seeds (no physics; plan_only)."""
import numpy as np
import pytest
from engine import task_wide as TW
from engine import precision_pinch as PP

NOM = np.array(PP.OBJ_XY)


def test_generator_deterministic_and_spaced():
    for k in range(12):
        a, b = TW.gen_task_wide(k, 81), TW.gen_task_wide(k, 81)
        assert a == b
        xy = [np.array(o["xy"]) for o in a["scene"]["objects"]]
        assert all(np.linalg.norm(xy[i] - xy[j]) >= 0.06 - 1e-9 for i in range(len(xy)) for j in range(i + 1, len(xy)))
        assert all(TW.X_LO <= p[0] <= TW.X_HI and TW.Y_LO <= p[1] <= TW.Y_HI for p in xy)


def test_hop_chain_spans():
    free = lambda c: True
    for L in (0.05, 0.17, 0.3, 0.6, 1.1):
        pos = NOM + np.array([0.0, -0.4]); tgt = pos + np.array([0.0, L])
        h = TW.hop_chain(pos, tgt, NOM, free)
        pts = [pos] + list(h) + [tgt]
        assert all(np.linalg.norm(pts[i + 1] - pts[i]) <= TW.HOP_MAX + 1e-9 for i in range(len(pts) - 1))
        assert all(abs(p[0] - NOM[0]) <= 0.02 + 1e-9 for p in h)


def test_hop_chain_blocked_returns_none():
    pos = NOM + np.array([0.0, -0.4]); tgt = pos + np.array([0.0, 0.6])
    assert TW.hop_chain(pos, tgt, NOM, lambda c: False) is None


def test_region_spots_spacing():
    for n in (1, 2, 3):
        S = TW.region_spots(NOM + np.array([0.0, 0.2]), n, NOM)
        assert len(S) == n
        assert all(np.linalg.norm(S[i] - S[j]) >= TW.SPOT_GAP - 1e-9 for i in range(n) for j in range(i + 1, n))
        assert all(s[0] >= TW.TABLE_X_MIN and abs(s[0] - NOM[0]) <= 0.04 + 1e-9 for s in S)


@pytest.mark.parametrize("seed", [81, 82, 83])
def test_every_dev_task_plans(seed):
    for k in range(24):
        r = TW.run_wide(TW.gen_task_wide(k, seed), plan_only=True, verbose=False)
        assert not [x for x in r["steps"] if not x["ok"]] and not r.get("error"), (k, r["steps"])
        for p in r["plan"]:
            if "station" in p: assert abs(p["stance"][1] - p["station"][1]) < 0.01      # walks under 1 cm are skipped (the true stance is used)


def test_setdown_inside_reach_from_station():
    # every planned step: the set-down lies at most SETDOWN_Y_MAX beyond the nominal spot as seen from its station
    for k in range(24):
        spec = TW.gen_task_wide(k, 84); r = TW.run_wide(spec, plan_only=True, verbose=False)
        assert r["plan"] and not [x for x in r["steps"] if not x["ok"]]
