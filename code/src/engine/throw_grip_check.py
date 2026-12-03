"""B1 grip check (2026-11-15): replay stored/atlas throws with THROW_GRIP=1 (force-limited hold, finite finger opening) at both dt.
usage: THROW_GRIP=1 python -m engine.throw_grip_check [name ...]   (default: every passing store entry)"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import throw_target as TT, throw_release as TR, throw_atlas as TA

def construction(name, dist, az):
    L, C0 = TT.load_ledger(f"{TT.OUT}/{name}.json"); C = TR.StateConstruction.__new__(TR.StateConstruction)
    tgt = dict(dist=float(dist), az=float(np.radians(az))); S_b = TT.plant(TT.DTS[0])
    C.ref = C0.ref; C.nT = C0.nT; C.tgt = tgt; C.xy, C.c = TT.target_xy(S_b, tgt); C.xy = np.asarray(C.xy); C.c = np.asarray(C.c)
    return C, np.array(L["z"])

if __name__ == "__main__":
    assert TT.GRIP, "set THROW_GRIP=1"
    st = dict(TA.TA_weld_store()); names = sys.argv[1:] or sorted(st); rows = []
    for n in names:
        if n not in st:
            L_ = json.load(open(f"{TT.OUT}/{n}.json")); st[n] = (L_["dist"], L_["az_deg"])
    for n in names:
        C, z = construction(n, *st[n]); row = dict(name=n, dist=st[n][0], az=st[n][1], runs=[])
        for dt in TT.DTS:
            r = C.run(TT.plant(dt), z); g = r.get("grip", {})
            row["runs"].append(dict(dt=dt, valid=r["valid"], reasons=r["reasons"], err=round(r["err"], 3), hit=bool(r["valid"] and r["err"] <= TT.HIT_R),
                                    speed=round(r["speed"], 2), peak_hold=round(g.get("peak_hold", 0), 1), early=g.get("early"), delay_ms=g.get("delay_ms")))
        rows.append(row); print("GRIP", n, [(o["dt"], o["hit"], o["err"], o["speed"], o["peak_hold"], o["early"], o["delay_ms"], o["reasons"]) for o in row["runs"]], flush=True)
    out = os.environ.get("REMOTE_OUT", "."); json.dump(rows, open(f"{out}/grip_check_H{TT.GRIP_HOLD:g}_O{TT.GRIP_OPEN:g}.json", "w"), indent=1, default=float)
    print("GRIP_SUMMARY hit_both", sum(all(o["hit"] for o in r["runs"]) for r in rows), "of", len(rows))
