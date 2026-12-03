"""P-B1 runner (frozen protocol: tests/bodies/prereg/PB_AMENDMENT_20261123.md).  usage: pb1_run.py <pilot|graded> <outdir> [shard i/n]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from bodyspec.adapters import spec as S, smoke as SM
SEEDS = (0, 1, 2, 3, 4); DTS = (0.001, 0.0005); T = 5.0
def conds(b):
    c = dict(nominal={}, P1_mass_up={"mass": 1.10}, P1_mass_dn={"mass": 0.90}, P3_mu06={"mu": 0.6})
    if b.support_mode in ("legged", "wheeled"): c["P2_push"] = {"push": (0.5, 1.0, 0.1, (0.0, 1.0, 0.0))}
    return c
stage, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
ids = S.ids()
if stage == "pilot": jobs = [("unitree_go2", "P2_push", 0, 0.0005), ("kinova_gen3", "nominal", 0, 0.001), ("unitree_h1", "nominal", 0, 0.001)]
else:
    i, n = (map(int, sys.argv[3].split("/")) if len(sys.argv) > 3 else (0, 1))
    jobs = [(bid, ck, sd, dt) for bid in ids for ck in conds(S.get(bid)) for sd in SEEDS for dt in DTS]; jobs = jobs[i::n]
import multiprocessing as mp
def _block(args):
    bid, ck, items = args; b = S.get(bid); rows = []
    for sd, dt in items:
        try: r = SM.episode(b, dt, T=T, seed=sd, pert=conds(b)[ck])
        except Exception as e: r = dict(error=repr(e)[:300], expect_met=False, numerics_ok=False)
        r.update(body=bid, category=b.category, support=b.support_mode, expect=b.smoke["expect"], cond=ck, seed=sd); rows.append(r)
    return rows
blocks = {}
for bid, ck, sd, dt in jobs: blocks.setdefault((bid, ck), []).append((sd, dt))
f = open(f"{out}/episodes{'_' + sys.argv[3].replace('/', 'of') if len(sys.argv) > 3 else ''}.jsonl", "a"); t0 = time.time()
# Amendment 2 (2026-11-23 15:50 EST): each (body, condition) block runs in a FRESH child process (OOM at the 2 GB cap in stage
# graded/: apollo model RSS ~0.5 GB, grows per in-process episode, gc does not release). Each episode already builds a fresh model.
ctx = mp.get_context("fork"); k = 0
for key, items in blocks.items():
    with ctx.Pool(1, maxtasksperchild=1) as pool: rows = pool.map(_block, [(key[0], key[1], items)])[0]
    for r in rows: f.write(json.dumps(r, default=float) + "\n")
    f.flush(); k += len(rows); print(f"{k}/{len(jobs)} {key} {time.time()-t0:.0f}s", flush=True)
print("DONE", len(jobs), f"{time.time()-t0:.0f}s", flush=True)
