"""scripts/job_sizing.py on a synthetic slot log + memcap log + A/B rows."""
import importlib.util, json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def test_sizing_record(tmp_path):
    sp = importlib.util.spec_from_file_location("job_sizing_t", os.path.join(HERE, "..", "scripts/job_sizing.py"))
    JS = importlib.util.module_from_spec(sp); sp.loader.exec_module(JS)
    log = tmp_path/"slot.log"; log.write_text("\n".join([
        "GATE open 2026-11-20 13:05:46 free 54% swap 3454MB (5-min change 0MB)",
        "LAUNCH ab_plan2_s94 2026-11-20 13:05:46 swap 3454MB free 55%: WIDE_ISOLATE=1 /Users/x/bin/memcap 1200 /venv/bin/python results/v101/wide/ab_plan2.py wide 94 0 12 out",
        "SWAP ab_plan2_s94 2026-11-20 13:10:46 3414MB (+-40MB) free 51%", "SWAP ab_plan2_s94 2026-11-20 13:20:46 3712MB (+258MB) free 47%",
        "DONE ab_plan2_s94 rc=0 2026-11-20 17:05:46 swap growth 230MB > 200 MB: next launch waits for swap to stop growing"]) + "\n")
    mc = tmp_path/"memcap.log"; mc.write_text(
        "memcap: cmd='/usr/bin/time -l /venv/bin/python results/v101/wide/ab_plan2.py wide 94 0 12 out' peak_rss=1500MiB cap=1200MiB rc=0 fired=0 2026-11-20 10:00:00 EST\n"
        "memcap: cmd='/usr/bin/time -l /venv/bin/python results/v101/wide/ab_plan2.py wide 94 0 12 out' peak_rss=930MiB cap=1200MiB rc=0 fired=0 2026-11-20 17:05:45 EST\n")
    rows = tmp_path/"rows.jsonl"; rows.write_text(json.dumps(dict(task="t", runs={"v1_0.001": dict(child_peaks=[700, 880]), "v2_0.001": dict(child_peaks=[None, 860])})) + "\n")
    R = JS.record(str(log), "ab_plan2_s94", str(rows), str(mc))
    assert (R["swap_launch_mb"], R["swap_done_mb"], R["swap_delta_mb"], R["swap_max_mb"], R["swap_peak_excursion_mb"]) == (3454, 3684, 230, 3712, 258)
    assert R["over_200mb"] and R["wall_h"] == 4.0 and R["free_pct_min"] == 47 and R["rc"] == 0
    assert R["memcap"]["peak_rss_mib"] == 930 and R["child_peak_max_mib"] == 880 and R["tasks"] == 1          # the entry before launch is not this job's


def test_child_peaks_of_probe_records_and_column_rows(tmp_path):
    import json, importlib.util, os
    spec = importlib.util.spec_from_file_location("js_t", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "job_sizing.py"))
    JS = importlib.util.module_from_spec(spec); spec.loader.exec_module(JS)
    p = tmp_path / "probe.jsonl"; p.write_text("\n".join(json.dumps(dict(kind="cube", child_peak_mib=v)) for v in (612.5, 640.1, None)) + "\n")
    assert JS.child_peaks(str(p)) == (640.1, 3)
    q = tmp_path / "ab.jsonl"; q.write_text(json.dumps(dict(task="wide98_1", runs={"col0_0.001": dict(ok=True, child_peak_mib=845.0), "col1_0.001": dict(child_peaks=[700.0])})) + "\n")
    assert JS.child_peaks(str(q)) == (845.0, 1)
