"""results/v101/wide/report_ab.py on a synthetic run directory (plan_only runs standing in for physics runs)."""
import importlib.util, json, os
import pytest
from engine import task_wide as TW

HERE = os.path.dirname(os.path.abspath(__file__))


def test_report_on_synthetic_run(tmp_path, monkeypatch):
    sp = importlib.util.spec_from_file_location("report_ab_t", os.path.join(HERE, "..", "results/v101/wide/report_ab.py"))
    RA = importlib.util.module_from_spec(sp); sp.loader.exec_module(RA)
    monkeypatch.setenv("WIDE_PLAN", "1"); monkeypatch.delenv("PLACE_AIM", raising=False)
    spec = next(s for s in (TW.gen_task_wide(k, 88) for k in range(24)) if s["shape"] == "tower4")
    run = TW.run_wide(spec, plan_only=True, verbose=False)
    last = max(p["step"] for p in run["plan"] if "station" in p)
    run["steps"] = [dict(step=p["step"], pred=["on", p["obj"], p["onto"]], ok=p["step"] != last, reasons=[] if p["step"] != last else ["place_err>=2cm", "tipped"])
                    for p in run["plan"] if "station" in p]
    for lab in ("v1", "v2"):
        for dt in ("0.001", "0.0005"):
            r = dict(run, steps=[dict(s, ok=True, reasons=[]) for s in run["steps"]]) if (lab, dt) != ("v1", "0.001") else run
            (tmp_path/f"{spec['name']}_{lab}_{dt}.json").write_text(json.dumps(dict(spec=spec, run=r), default=float))
    row = dict(task=spec["name"], shape="tower4", same_plan=False, runs={"v1_0.001": dict(ok=False, child_peaks=[700, 810]), "v1_0.0005": dict(ok=True, child_peaks=[790]),
                                                                       "v2_0.001": dict(ok=True, child_peaks=[750]), "v2_0.0005": dict(ok=True)}, parent_peak_mib=210)
    (tmp_path/"ab_wide_s88.jsonl").write_text(json.dumps(row) + "\n")
    R = RA.report(str(tmp_path))
    assert R["verdict"]["gains"] == [(spec["name"], "0.001")] and not R["verdict"]["losses"]
    assert len(R["failures"]) == 1 and R["failures"][0]["arm"] == "v1" and R["failures"][0]["step"] == last
    assert R["memory"] == dict(child_peak_mib={"v1_0.001": 810, "v1_0.0005": 790, "v2_0.001": 750}, parent_peak_mib=210)
    md = RA.markdown(R); assert "adopt v2 default" in md and "tipped" in md
