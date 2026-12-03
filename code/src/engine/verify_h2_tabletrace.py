"""Fingertip-table force trace for the H2 pen (verifier, 2026-10-21): max normal force of each hand body on table_top before the
object rises 2 cm (the close), from mj_contactForce on the live rollout. Usage: python engine/verify_h2_tabletrace.py <dt> <seed> [pert]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["H2_SEED"] = sys.argv[2]
import numpy as np, mujoco
from engine import precision_pinch as PP, verify_h2_physics as V
from engine import verify_h2_repair as VR
_s = mujoco.mj_step; T = {}
def step(m, d):
    _s(m, d)
    if T.get("d") is not d:
        T.clear(); T["d"] = d; T["tbl"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top"); T["ob"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
        T["z0"] = float(d.xpos[T["ob"]][2]); T["f"] = {}; T["nsteps"] = {}
    if float(d.xpos[T["ob"]][2]) - T["z0"] > 0.02: return
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if T["tbl"] not in (c.geom1, c.geom2): continue
        o = c.geom2 if c.geom1 == T["tbl"] else c.geom1; b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[o])) or ""
        if not b.startswith("right_hand"): continue
        mujoco.mj_contactForce(m, d, i, f6); T["f"][b] = max(T["f"].get(b, 0.0), float(f6[0])); T["nsteps"][b] = T["nsteps"].get(b, 0) + 1
mujoco.mj_step = step
dt = float(sys.argv[1]); key = sys.argv[3] if len(sys.argv) > 3 else None
pert = {**V.VPERTS, **VR.W}.get(key) if key else None
r = PP.run_one("pen", V.CFG["pen"][1], dt, pert)
out = dict(dt=dt, seed=int(sys.argv[2]), pert=key, ok=r.get("ok"), reasons=r.get("reasons"), max_tip_table_N={k: round(v, 2) for k, v in T["f"].items()},
           contact_time_s={k: round(v*dt, 3) for k, v in T["nsteps"].items()})
os.makedirs(f"{VR.BASE}/tabletrace", exist_ok=True)
json.dump(out, open(f"{VR.BASE}/tabletrace/pen_{key or 'nominal'}_dt{dt}_s{sys.argv[2]}.json", "w"), indent=1); print(json.dumps(out))
