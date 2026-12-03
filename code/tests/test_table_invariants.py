"""Plan-level invariant (the 'off-table base' class, wide pilot 2 / s88 wide88_10): in every generated wide-world task, every object
starts with its whole footprint on the table top, and every set-down the planner makes (relay, park, region spot, onto a support)
puts the moved object's whole footprint on the table top. Generators wide, wide2, wide3, wide4; planner v2; seed 88 (12 tasks each)."""
import os
import numpy as np
import pytest
from engine import task_wide as TW, task_rearrange as TR  # noqa: F401  (registers wide4)
from engine.task_ir import CATALOG

X_TABLE = (0.25, 0.65)        # precision_pinch table: x 0.45 +- 0.20 (world = the robot's home frame)


def half_xy(kind):
    k = CATALOG[kind]
    if k.get("region"): return np.array(TW.REGION_HALF)
    h = k.get("half") or [k["size"]/2]*3
    return np.array([h[0], h[1]])


def inside(c, kind):
    nom = TW.nominal("right"); h = half_xy(kind); y_lo, y_hi = nom[1] + TW.TABLE_Y_REL[0], nom[1] + TW.TABLE_Y_REL[1]
    return X_TABLE[0] - 1e-9 <= c[0] - h[0] and c[0] + h[0] <= X_TABLE[1] + 1e-9 and y_lo - 1e-9 <= c[1] - h[1] and c[1] + h[1] <= y_hi + 1e-9


@pytest.mark.parametrize("gen", ["wide", "wide2", "wide3", "wide4"])
def test_footprints_stay_on_the_table(gen, monkeypatch):
    monkeypatch.setenv("WIDE_PLAN", "2"); nom = TW.nominal("right"); n_sd = 0
    for seed in (88,):
        for k in range(12):
            spec = TW.GENERATORS[gen](k, seed); objs = {o["id"]: o for o in spec["scene"]["objects"]}
            for o in objs.values():
                if "size" in CATALOG[o["kind"]]:            # regions are marked areas, not bodies: their SPOTS are checked as set-downs
                    assert inside(nom + np.asarray(o["xy"]), o["kind"]), (spec["name"], o)
            r = TW.run_wide(spec, plan_only=True, verbose=False)
            for p in r["plan"]:
                if "setdown" not in p: continue
                assert inside(p["setdown"], objs[p["obj"]]["kind"]), (spec["name"], p); n_sd += 1
    assert n_sd > 25
