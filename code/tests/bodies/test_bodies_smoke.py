"""Compile-and-settle smoke on representative bodies (one per form factor), both dt. ~1 s simulated per dt each.
Full-set results live in tests/bodies/smoke_results/ (run_smoke_all.py, capped)."""
import os, sys, json
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
pytest.importorskip("mujoco")
from bodyspec.adapters import smoke as SM

REPRESENTATIVE = ["unitree_go2", "franka_emika_panda", "skydio_x2", "shadow_hand_right", "pal_tiago", "unitree_g1", "stanford_tidybot",
                  "bitcraze_crazyflie_2", "robotiq_2f85"]


@pytest.mark.slow
@pytest.mark.parametrize("bid", REPRESENTATIVE)
def test_smoke_representative(bid):
    r = SM.run(bid)
    assert r["pass"], {k: r.get(k) for k in ("compile_ok", "names_missing", "base_matches_spec", "numerics_ok")}
    assert r["expect_met"] and r["two_dt_agree"], [(e["dt"], e["up"], e["root_disp"], e["nonfoot_floor_contact"]) for e in r["episodes"]]


def test_recorded_full_run_has_no_numerics_failures():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_results", "SUMMARY.json")
    s = json.load(open(p))
    assert len(s) >= 40
    assert all(v.get("compile_ok") and v.get("numerics_ok") and v.get("pass_") for v in s.values()), [k for k, v in s.items() if not v.get("pass_")]
