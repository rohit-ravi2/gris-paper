"""v1 release: entry point, generators and IR validation (fast, no simulation)."""
import json, subprocess, sys
from pathlib import Path
from engine import v1, task_ir as TI

SRC = Path(__file__).resolve().parents[1] / "src"


def test_every_capability_generates_valid_tasks():
    for name, cap in v1.CAPS.items():
        if cap["kind"] != "ir": continue
        for k in range(8):
            spec = cap["gen"](k, 3)
            assert TI.validate(spec) == [], (name, k, TI.validate(spec))
            assert TI.compile_goal(spec), (name, k)


def test_generators_are_deterministic_and_seeded():
    for name, cap in v1.CAPS.items():
        assert cap["gen"](2, 5) == cap["gen"](2, 5), name
        assert cap["gen"](2, 5) != cap["gen"](2, 6), name


def test_place_generator_matches_the_held_out_benches():
    # gen2_* and gen1_* were the 2026-11-15 held-out seeds; the generator must still draw the same tasks
    s = TI.gen_task(0, 2)
    assert s["name"] == "gen2_0" and s["shape"] == "stack2" and [o["kind"] for o in s["scene"]["objects"]][0] in ("cube", "cube25", "cube2")


def test_mixed_generator_matches_the_seed7_bench():
    s = TI.gen_task(2, 7, mixed=True)
    assert s["scene"]["objects"][0]["toss"] == {"p0": [2.963, 0.664, -0.029], "T": 0.815}   # bench_mix7_2 (2026-11-16)


def test_wilson():
    lo, hi = v1.wilson(17, 24)
    assert 0.50 < lo < 0.52 and 0.84 < hi < 0.86


def test_cli_list_and_gen():
    out = subprocess.run([sys.executable, "-m", "engine.v1", "list"], cwd=SRC, capture_output=True, text=True, check=True).stdout
    for c in v1.CAPS: assert c in out
    spec = json.loads(subprocess.run([sys.executable, "-m", "engine.v1", "gen", "throw", "--seed", "3", "--k", "1"], cwd=SRC, capture_output=True, text=True, check=True).stdout)
    assert spec["goal"][0][0] == "hit"


def test_release_seed_refused_without_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(v1, "OUT", tmp_path)
    import pytest
    with pytest.raises(SystemExit):
        v1.main(["bench", "catch", "--seed", "100", "--n", "1", "--out", str(tmp_path)])


def test_body_generators_draw_new_rows():
    from engine import v1_body as VB
    p = VB.gen_push(0, 3); f = VB.gen_fall(0, 3)
    assert p["row"]["id"].startswith("V3P") and 30 <= p["row"]["push"][0] <= 200 and p["row"]["kind"] in VB.KINDS_PUSH
    assert f["row"]["kind"] == "flat" and 150 <= f["row"]["push"][0] <= 320


def test_fall_band_entry_selection():
    from engine.v1_body import band_entry, FALL_MODE
    m = "band:D011:D015:0:100"
    assert FALL_MODE == m                                   # release default (fresh seeds 39-40: 46/48 vs 42/48)
    assert band_entry(m, 64.0, 1.4) == "D011"               # forward-side hard fall
    assert band_entry(m, -99.0, 1.2) == "D011"
    assert band_entry(m, -132.0, 1.3) == "D015"             # backward-oblique: D015's region
    assert band_entry(m, 172.0, 0.9) == "D015"              # straight back stays on the base entry
    assert band_entry(m, 10.0, 0.01) == "D015"              # no COM motion: base
    assert band_entry("band:D011:D015", 172.0, 0.9) == "D011"   # without amax only the 100-160 band is base
    assert band_entry("band:D011:D015", 130.0, 0.9) == "D015"
    assert band_entry("band:D011:D015:1.0", 10.0, 0.9) == "D015"  # vmin


def test_bin_region_judging_is_the_release_default():
    from engine import task_ir as TI
    assert TI.BIN_REGION is True                            # fresh seeds 42-43: 40/48 vs 36/48, no losses


def test_catch_gate_and_close_time_are_the_release_default():
    import inspect
    from engine import catch as CT, task_compiler as TC
    assert CT.GATE_DT == 0.002                              # fresh seeds 44-45: 45/48 vs 35/48, no losses
    assert 'os.environ.get("CATCH_TCLOSE", "0.08")' in inspect.getsource(TC)


def test_fall_commit_gate_is_on_a_sim_time_grid():
    from ufall import harness as H
    assert H.FALL_GATE_DT == 0.02                           # fresh fall seeds 51-52: 42/48 vs 41/48, no losses; identical at 1 ms


def test_carry_hold_gains_use_the_1ms_reference():
    from engine import headcarry as HC
    import branch_i as BI
    assert HC.CARRY_HOLD_DT_REF == 0.001                    # fresh seeds 55-56: carry 47/48 vs 39/48, other caps identical, no losses
    assert BI.HOLD_DT_REF == 0.0                            # the global scope stays off (lost 11 grip/fall tasks on seeds 53-54)


def test_release_run_refuses_every_recorded_option():
    """Every env option a bench record carries must be refused as an override by scripts/v1_release_run.sh."""
    import re, pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    src = (root / "src/engine/v1.py").read_text()
    keys = set(re.findall(r'"([A-Z][A-Z0-9_]+)"', re.search(r'for k in \(([^)]*)\) if k in os\.environ', src).group(1)))
    guard = re.search(r"grep -E '(\^\([^']*\))'", (root / "scripts/v1_release_run.sh").read_text()).group(1)
    missed = sorted(k for k in keys if not re.match(guard, k + "=1"))
    assert keys and not missed, missed
