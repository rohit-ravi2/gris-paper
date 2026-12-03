"""LEAP pad-point diagnosis (engineering, ungraded): where the A9 pad point sits relative to the distal collision geometry,
and where the real cube contacts land in the graded best-z rollout (0.5 ms, seed 0)."""
import json, os, sys, shutil
os.environ.setdefault("H2_SEED", "0"); os.environ.setdefault("H5_CLOSE", "h2")
sys.path.insert(0, "src")
import numpy as np, mujoco
from engine import second_hand as SH
from bodyspec.adapters import hands as A
hid = "leap_hand_right"; A.register(hid)
m = SH.hand_model(hid); reg = SH.Reg(m, hid); P, pad = SH.pad_profile(m, reg); out = dict(fingers={})
for fn in ("thumb", "index", "middle"):
    b = reg.distal[fn]; Pf = P[fn]; ta, pa = Pf["tip_ax"], Pf["pad_ax"]; lat = 3 - ta - pa
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    info = []
    for g in gs:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); v = v @ Rg.reshape(3, 3).T + m.geom_pos[g]
        else:
            s = m.geom_size[g]; v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])*s[:3]
            Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); v = v @ Rg.reshape(3, 3).T + m.geom_pos[g]
        info.append(dict(geom=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), type=int(m.geom_type[g]), tip_range=[round(float((Pf["tsg"]*v[:, ta]).min()), 4), round(float((Pf["tsg"]*v[:, ta]).max()), 4)],
                         lat_range=[round(float(v[:, lat].min()), 4), round(float(v[:, lat].max()), 4)], pad_range=[round(float(v[:, pa].min()), 4), round(float(v[:, pa].max()), 4)]))
    pts = {e: [round(float(x), 4) for x in pad(fn, e)[0]] for e in (0.003, 0.005, 0.01)}
    out["fingers"][fn] = dict(body=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b), tip_ax="xyz"[ta], pad_ax="xyz"[pa], lat_ax="xyz"[lat], L=round(Pf["L"], 4), pad_points=pts, geoms=info)
# real contact points in the graded rollout
res = "tests/bodies/graded/PB4H/leap_cube2"; tmp = os.environ.get("SCRATCH", "/tmp") + "/diag_leap_pad"; os.makedirs(f"{tmp}/{hid}", exist_ok=True)
shutil.copy(f"{res}/{hid}/plans.json", f"{tmp}/{hid}/plans.json"); z = json.load(open(f"{res}/{hid}/cube2/validation.json"))["z"]
_step = mujoco.mj_step; C = []; k = [0]
def step(mm, d, *a):
    _step(mm, d, *a); k[0] += 1
    if k[0] % 40: return
    og = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
    for i in range(d.ncon):
        c = d.contact[i]
        if og in (c.geom1, c.geom2):
            oth = c.geom2 if c.geom1 == og else c.geom1; bb = int(mm.geom_bodyid[oth]); nm = mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, bb)
            if nm in ("if_ds", "th_ds", "mf_ds"):
                pl = d.xmat[bb].reshape(3, 3).T @ (np.array(c.pos) - d.xpos[bb])
                C.append(dict(t=round(k[0]*mm.opt.timestep, 3), body=nm, geom=mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_GEOM, oth), p_local=[round(float(x), 4) for x in pl], dist_mm=round(1000*float(c.dist), 3)))
mujoco.mj_step = step
with A.results_dir(tmp): r = SH.run_one(hid, "cube2", z, 0.0005)
mujoco.mj_step = _step
out["rollout"] = dict(ok=r["ok"], reasons=r["reasons"], contacts_close=r["contacts_close"], contacts_lift=r["contacts_lift"])
out["contacts_sampled"] = [c for c in C if 3.8 <= c["t"] <= 6.5]
json.dump(out, open("tests/bodies/diag/leap_pad_diag.json", "w"), indent=1)
for fn, f in out["fingers"].items(): print(fn, {k: f[k] for k in ("body", "tip_ax", "pad_ax", "lat_ax", "L", "pad_points")}); [print("   ", g) for g in f["geoms"]]
print(out["rollout"])
for c in out["contacts_sampled"][::6][:30]: print(c)
