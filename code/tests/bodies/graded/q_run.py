"""P-B4 Q runner (PORT-1 cell Q, Go2).  usage: q_run.py <pilot|graded> <outdir>"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from bodyspec.adapters import graded as G
stage, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
jobs = [(0.001, 90, 0.5)] if stage == "pilot" else [(dt, a, bw) for bw in (0.5, 0.25) for a in G.Q_DIRS for dt in (0.001, 0.0005)]
f = open(f"{out}/runs.jsonl", "a")
for dt, a, bw in jobs:
    r = G.q_episode("unitree_go2", dt, a, bw, seed=0); f.write(json.dumps(r, default=float) + "\n"); f.flush(); print(json.dumps({k: r[k] for k in ("dt", "dir_deg", "bw", "ok", "reason", "t_end")}), flush=True)
print("DONE")
