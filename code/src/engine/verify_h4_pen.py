"""H4 pen drawing physics verifier (2026-10-21). Re-runs the final construction (z=0) on a FRESH plant and instruments
every mj_step of the rollout independently of the builder's own metrics: equality/weld count, applied forces on the pen,
every pen contact partner, net hand-contact force on the pen vs its weight in free carry, pen pose in the hand frame (slip),
pen-tip/paper contact points (cross-track error recomputed from the shapes), runtime actuator force ranges and saturation,
non-foot robot contacts with the floor, hand/arm contacts with desk/paper/holder.
usage: python engine/verify_h4_pen.py <dt> <seed> <key: nominal|V1|V2|V3|W1|W2|W3>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["H2_SEED"] = sys.argv[2]
import numpy as np, mujoco
from engine import pen_drawing as H, precision_pinch as PP

# fresh perturbations (new for this verification, not P1-P4 nor the search's training set): perceived holder offset,
# pen mass, fingertip mu, paper mu, unknown paper height
VPERTS = {"V1": dict(hx=0.006, hy=0.005, mass=1.1, mu=0.9, mu_p=0.85, paper_dz=0.001),
          "V2": dict(hx=-0.005, hy=-0.007, mass=0.9, mu=0.85, mu_p=1.15, paper_dz=0.0),
          "V3": dict(hx=0.008, hy=-0.002, mass=1.15, mu=0.95, mu_p=0.8, paper_dz=-0.0002),
          # second verification round (after 1bd77c3): three more fresh perturbations, milder than P1-P4 / V1-V3
          "W1": dict(hx=-0.003, hy=0.004, mass=1.05, mu=0.95, mu_p=1.1, paper_dz=0.0005),
          "W2": dict(hx=0.002, hy=-0.004, mass=0.95, mu=0.9, mu_p=0.9, paper_dz=-0.0005),
          "W3": dict(hx=-0.006, hy=-0.002, mass=1.08, mu=1.0, mu_p=0.85, paper_dz=0.0015)}
_s = mujoco.mj_step; R = {}
def name_b(m, g): return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "world"
def step(m, d):
    _s(m, d)
    k = id(d)
    if k not in R:
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj"); hb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        R[k] = dict(n=0, neq=int(m.neq), nmocap=int(m.nmocap), ob=ob, hb=hb, pen={gid("obj_geom"), gid("pen_tip")}, paper=gid("paper"),
                    tbl=gid("table_top"), floor=0, partners={}, xfrc=0.0, qfrc=0.0, tipc=[], inhand=[], carry=[], sat={}, robot_env={}, z0=None,
                    dofadr=int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")]))
    r = R[k]; r["n"] += 1; ob = r["ob"]; t = float(d.time)
    if r["z0"] is None: r["z0"] = float(d.xpos[ob][2])
    r["xfrc"] = max(r["xfrc"], float(np.abs(d.xfrc_applied[ob]).max())); a = r["dofadr"]
    r["qfrc"] = max(r["qfrc"], float(np.abs(d.qfrc_applied[a:a + 6]).max()))
    f6 = np.zeros(6); Fpaper = 0.0; Ppaper = np.zeros(3); touch_env = False; Fhand = np.zeros(3)
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = c.geom1, c.geom2
        if g1 in r["pen"] or g2 in r["pen"]:
            o = g2 if g1 in r["pen"] else g1; bn = name_b(m, o); mujoco.mj_contactForce(m, d, i, f6)
            p = r["partners"].setdefault(bn, dict(first=t, last=t, steps=0, maxN=0.0)); p["last"] = t; p["steps"] += 1; p["maxN"] = max(p["maxN"], float(f6[0]))
            if o == r["paper"]: Fpaper += f6[0]; Ppaper += f6[0]*c.pos
            if bn.startswith("right_hand") or bn == "right_wrist_yaw_link":
                fr = c.frame.reshape(3, 3); fw = fr.T @ f6[:3]; Fhand += fw*(1.0 if g2 in r["pen"] else -1.0)   # force on pen
            else: touch_env = True
        else:
            b1, b2 = name_b(m, g1), name_b(m, g2)
            env = {"world", "table", "paper", "holder"}
            if (b1 in env) != (b2 in env):
                rb = b2 if b1 in env else b1; eb = b1 if b1 in env else b2
                if not (eb == "world" and "ankle_roll" in rb):
                    e = r["robot_env"].setdefault(f"{rb}|{eb}", dict(first=t, steps=0)); e["steps"] += 1
    if r["n"] % 5 == 0:
        Rh = d.xmat[r["hb"]].reshape(3, 3); pt = d.xpos[ob] - d.xmat[ob].reshape(3, 3)[:, 2]*H.TIP_C
        r["inhand"].append([t] + (Rh.T @ (pt - d.xpos[r["hb"]])).tolist() + [float(d.xpos[ob][2])])
        if not touch_env and float(d.xpos[ob][2]) > r["z0"] + 0.03:      # free carry: hand contacts alone hold the pen
            need = float(m.body_subtreemass[ob])*(float(d.qacc[a + 2]) - float(m.opt.gravity[2]))   # m (a_z - g_z): vertical force the pen needs
            r["carry"].append([t, float(Fhand[2]), need, float(d.qfrc_constraint[a + 2])])
        for ai in range(m.nu):
            if m.actuator_forcelimited[ai]:
                fr_ = float(m.actuator_forcerange[ai][1]); s_ = r["sat"].setdefault(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, ai), [fr_, 0.0, 0])
                s_[0] = fr_; s_[1] = max(s_[1], abs(float(d.actuator_force[ai]))); s_[2] += int(abs(float(d.actuator_force[ai])) >= 0.999*fr_)
    if Fpaper > 1e-6: r["tipc"].append([t, float(Fpaper)] + (Ppaper/Fpaper).tolist())
mujoco.mj_step = step

dt = float(sys.argv[1]); seed = int(sys.argv[2]); key = sys.argv[3]
pert = VPERTS.get(key)
res = H.run_one(np.zeros(H.NZ), dt, pert)
r = max(R.values(), key=lambda x: x["n"])
S_rep = None
# ---- recomputed path accuracy from per-step pen-tip/paper contact points (all contact steps, no segment trimming)
(la, lb), (cc, cr) = H.shapes()
tc = np.array(r["tipc"]) if r["tipc"] else np.zeros((0, 5)); out_acc = {}
xsplit = H.PAPER_C[0] - 0.015
for nm, sel in (("line", tc[:, 2] < xsplit if len(tc) else []), ("circle", tc[:, 2] >= xsplit if len(tc) else [])):
    x = tc[sel] if len(tc) else tc
    if not len(x): out_acc[nm] = None; continue
    P = x[:, 2:4]
    if nm == "line":
        dv = (lb - la)/np.linalg.norm(lb - la); nv = np.array([-dv[1], dv[0]]); err = np.abs((P - la) @ nv)
    else: err = np.abs(np.linalg.norm(P - cc, axis=1) - cr)
    F = x[:, 1]; strong = F > 0.5
    out_acc[nm] = dict(steps=int(len(x)), t=[round(float(x[0, 0]), 2), round(float(x[-1, 0]), 2)], rms_mm=round(1000*float(np.sqrt(np.mean(err**2))), 3),
                       rms_mm_F_gt_0p5N=round(1000*float(np.sqrt(np.mean(err[strong]**2))), 3) if strong.any() else None,
                       max_mm=round(1000*float(err.max()), 2), F_mean=round(float(F.mean()), 2), F_max=round(float(F.max()), 2),
                       frac_1_3N=round(float(np.mean((F >= 1) & (F <= 3))), 3))
ih = np.array(r["inhand"]); lift = ih[ih[:, 4] > r["z0"] + 0.05] if len(ih) else ih
slip = None
if len(lift) > 2:
    rel = lift[:, 1:4]; slip = dict(range_mm=np.round(1000*(rel.max(0) - rel.min(0)), 2).tolist(), max_dev_from_first_mm=round(1000*float(np.linalg.norm(rel - rel[0], axis=1).max()), 2))
cy = np.array(r["carry"]); carry = None
if len(cy):
    q1 = cy[:, 1]/cy[:, 2]; q2 = cy[:, 3]/cy[:, 2]
    carry = dict(samples=int(len(cy)), hand_contactforce_Fz_over_need_med=round(float(np.median(q1)), 3), constraint_Fz_over_need_med=round(float(np.median(q2)), 3),
                 constraint_over_need_p05_p95=[round(float(np.percentile(q2, 5)), 3), round(float(np.percentile(q2, 95)), 3)])
arm_fing = {n: v for n, v in r["sat"].items() if n.startswith("right_") and any(s in n for s in ("shoulder", "elbow", "wrist", "hand"))}
out = dict(dt=dt, seed=seed, key=key, pert=pert, builder_ok=res["ok"], builder_reasons=res["reasons"], builder_line_rms=res["line"].get("rms_mm"),
           builder_circle_rms=res["circle"].get("rms_mm"), builder_circle_band=res["circle"].get("force_band"), builder_line_band=res["line"].get("force_band"), builder_slip_mm=res["slip_mm"],
           neq=r["neq"], nmocap=r["nmocap"], max_xfrc_on_pen=r["xfrc"], max_qfrc_applied_pen=r["qfrc"], steps=r["n"],
           pen_partners={k: dict(first=round(v["first"], 3), last=round(v["last"], 3), steps=v["steps"], maxN=round(v["maxN"], 2)) for k, v in r["partners"].items()},
           robot_env_contacts={k: dict(first=round(v["first"], 3), steps=v["steps"]) for k, v in r["robot_env"].items()},
           carry=carry, slip_in_hand=slip, accuracy=out_acc,
           actuators={n: dict(range=round(v[0], 3), max_abs=round(v[1], 3), sat_samples=v[2]) for n, v in sorted(arm_fing.items())},
           opt=dict(timestep=dt, noslip=PP.NOSLIP, lag=H.LAG, finger_kp=H.FINGER_KP))
od = os.environ.get("VERIFY_OD", f"{H.OUT}/verify_physics"); os.makedirs(od, exist_ok=True)
json.dump(out, open(f"{od}/{key}_dt{dt}_s{seed}.json", "w"), indent=1, default=float)
np.save(f"{od}/{key}_dt{dt}_s{seed}_tipc.npy", tc)
print(json.dumps({k: out[k] for k in ("key", "dt", "seed", "builder_ok", "builder_reasons", "neq", "accuracy", "slip_in_hand", "carry")}, default=float))
