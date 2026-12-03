"""Run the compile-and-settle smoke for every extended body spec, one subprocess per body (memory isolated, sequential).
Writes tests/bodies/smoke_results/<id>.json and tests/bodies/smoke_results/SUMMARY.json. Launch ONLY via run_capped.sh:
  tests/bodies/run_capped.sh 3G "smoke, 1 body at a time" <log> -- .venv/bin/python tests/bodies/run_smoke_all.py [ids...]
"""
import os, sys, json, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from bodyspec.adapters import spec as S
OUT = os.path.join(HERE, "smoke_results"); os.makedirs(OUT, exist_ok=True)
ids = sys.argv[1:] or S.ids()
env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
summ = {}
if os.path.exists(os.path.join(OUT, "SUMMARY.json")): summ = json.load(open(os.path.join(OUT, "SUMMARY.json")))
for i in ids:
    t0 = time.time(); p = os.path.join(OUT, f"{i}.json")
    r = subprocess.run([sys.executable, "-m", "bodyspec.adapters.smoke", i, "--json", p], cwd=REPO, env=env, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        summ[i] = dict(pass_=False, error=(r.stderr or r.stdout)[-600:]); print("ERR", i, (r.stderr or "")[-300:]); continue
    j = json.load(open(p))
    summ[i] = dict(category=j["category"], compile_ok=j["compile_ok"], names_missing=j.get("names_missing"), base_matches=j.get("base_matches_spec"),
                   numerics_ok=j.get("numerics_ok"), expect=j["expect"], expect_met=j.get("expect_met"), two_dt_agree=j.get("two_dt_agree"),
                   pass_=j.get("pass"), wall_s=round(time.time() - t0, 1),
                   per_dt=[dict(dt=e["dt"], met=e["expect_met"], up=round(e["up"], 3), z=[round(e["z_start"], 3), None if e["z_end"] is None else round(e["z_end"], 3)],
                                disp=None if e["root_disp"] is None else round(e["root_disp"], 4), qvel=round(e["qvel_inf"], 4),
                                effort=None if e["effort_max"] is None else round(e["effort_max"], 3), bad=e["nonfoot_floor_contact"][:5],
                                warn=e["warnings"]) for e in j.get("episodes", [])])
    print(i, "pass" if j.get("pass") else "FAIL", "expect", j["expect"], "met" if j.get("expect_met") else "MISS", summ[i]["per_dt"], flush=True)
json.dump(summ, open(os.path.join(OUT, "SUMMARY.json"), "w"), indent=1, sort_keys=True)
