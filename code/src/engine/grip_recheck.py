"""Re-judge a stored atlas throw under the current grip settings (env), the atlas pass rule (both dt, 4 draws).
usage: THROW_GRIP=1 GRIP_EARLY_OK=0 GRIP_HOLD=40 python -m engine.grip_recheck <atlas/name>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import throw_target as TT, throw_grip_check as GC
n = sys.argv[1]; L = json.load(open(f"{TT.OUT}/{n}.json")); C, z = GC.construction(n, L["dist"], L["az_deg"])
chk = TT.check_r1(C, z, perts=TT.PERTS_R1[:4]); ok = bool(chk["nominal_hit_both"] and chk["n_pass_v2"] >= 3)
print("RECHECK", n, "hold", TT.GRIP_HOLD, "pass", ok, "nominal", [(o["err"], (o.get("grip") or {}).get("peak_hold")) for o in chk["nominal"]], "draws", chk["n_pass_v2"],
      [[(o["hit"], o["reasons"][:2]) for o in pp] for pp in chk["perturbations"]], flush=True)
