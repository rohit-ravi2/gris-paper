"""HoldV2 engineering smoke (NOT graded, NOT a prereg stage): one episode per dt per body, T = 1 s (smoke) and 5 s, v1 vs v2.
usage: run_holdv2_smoke.py <out.json> ids..."""
import json, sys, os, time, multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
from bodyspec.adapters import spec as S, smoke as SM
def one(a):
    bid, hold, T, dt = a; b = S.get(bid)
    try: r = SM.episode(b, dt, T=T, hold=hold)
    except Exception as e: return dict(body=bid, hold=hold, T=T, dt=dt, error=repr(e)[:300])
    return dict(body=bid, hold=hold, T=T, dt=dt, met=r["expect_met"], up=round(r["up"], 3), z=[round(r["z_start"], 3), round(r["z_end"] or -1, 3)],
                disp=round(r["root_disp"] or -1, 4), qvel=round(r["qvel_inf"], 4), bad=r["nonfoot_floor_contact"][:4], wall=r["wall_s"], effort=r["effort_max"])
out, ids = sys.argv[1], sys.argv[2:]; R = []
ctx = mp.get_context("fork")
for bid in ids:
    for hold in (os.environ.get("HOLDS", "v1,v2").split(",")):
        for T in (1.0, 5.0):
            for dt in (0.001, 0.0005):
                with ctx.Pool(1, maxtasksperchild=1) as p: r = p.map(one, [(bid, hold, T, dt)])[0]
                R.append(r); print(json.dumps(r), flush=True)
json.dump(R, open(out, "w"), indent=1, default=float)
