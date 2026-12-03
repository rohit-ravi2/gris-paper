"""Diagnosis probe (engineering, ungraded): pad contact forces / penetration / object height over time for a frozen z at 1 ms vs 0.5 ms.
usage: hand_dt_diag.py <hand_id> <obj> <validation.json with z> <plans.json dir (results root)> <out.json>"""
import json, os, sys, shutil
os.environ.setdefault("H2_SEED", "0"); os.environ.setdefault("H5_CLOSE", "h2")
sys.path.insert(0, "src")
import numpy as np, mujoco
from engine import second_hand as SH
from bodyspec.adapters import hands as A
hid, obj, vpath, res_src, out = sys.argv[1:6]
A.register(hid); z = json.load(open(vpath))["z"]; tmp = f"{os.environ.get('SCRATCH', '/tmp')}/diag_{hid}_{obj}"
os.makedirs(f"{tmp}/{hid}", exist_ok=True); shutil.copy(f"{res_src}/{hid}/plans.json", f"{tmp}/{hid}/plans.json")
REP = {}
_step = mujoco.mj_step
for dt in (0.001, 0.0005):
    log = []; st = dict(k=0)
    def step(m, d, *a):
        _step(m, d, *a); st["k"] += 1
        if st["k"] % int(round(0.01/m.opt.timestep)): return
        ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj"); og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
        pads = []; fv = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if og in (c.geom1, c.geom2):
                oth = c.geom2 if c.geom1 == og else c.geom1; mujoco.mj_contactForce(m, d, i, fv)
                pads.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])), round(float(fv[0]), 3), round(float(np.linalg.norm(fv[1:3])), 3), round(1000*float(c.dist), 3)))
        log.append(dict(t=round(st["k"]*m.opt.timestep, 3), z=round(float(d.xpos[ob][2]), 4), vz=round(float(d.cvel[ob][5]), 3), pads=pads))
    mujoco.mj_step = step
    with A.results_dir(tmp): r = SH.run_one(hid, obj, z, dt)
    mujoco.mj_step = _step
    REP[str(dt)] = dict(result={k: v for k, v in r.items() if k != "trace"}, log=log)
    # summary: lift phase 4.2-5.7 s
    L = [e for e in log if 3.7 <= e["t"] <= 6.0]
    print(dt, r["ok"], r["reasons"], "rise", r["rise_max"])
    for e in L[::5]: print("  ", e["t"], e["z"], e["pads"])
json.dump(REP, open(out, "w"), indent=1, default=float)
