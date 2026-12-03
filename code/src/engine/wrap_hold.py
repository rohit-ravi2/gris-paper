"""WRAP HOLD (2026-11-12). The whole hand around a tool handle: broom, vacuum wand, spoon. First principles, as with the pinch:
the contact set is what forms when every finger closes on the handle at its declared rating; the certificate is the object's
balance LP over that contact set (gravity on the tool's COM at a tilt, cones, torsion, every finger AND wrist joint torque inside
its rating); the test is the hold on a fresh plant at 1 ms and 0.5 ms: the tool stands vertically on its support, the hand slides
onto the handle from the side with the fingers open, closes, lifts the tool clear, holds, then tilts it toward horizontal at
15 deg/s. Slip = the tool's displacement and rotation in the hand frame since the lift; the capability is the tilt at which slip
passes 1 cm or 10 deg, or the full tilt if it never does.
usage: wrap_hold.py run <tool> <dt> [tilt_max_deg] [record.npz] | certify <tool>"""
import sys, os, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import precision_pinch as PP, world as W, object_path as OP

OUT = f"{PP.core.RES}/unified/cycle3/wrap"; os.makedirs(OUT, exist_ok=True)
G = 9.80665
# tools: a handle along the tool's +z axis, the TOOL FRAME ORIGIN at the grasp point, parts below it (grasp `g` from the top end)
TOOLS = {
    "spoon": dict(r=0.005, L=0.16, g=0.04, parts=[dict(kind="capsule", size=(0.005, 0.07), pos=(0, 0, -0.04), mass=0.020),
                                                  dict(kind="box", size=(0.012, 0.02, 0.004), pos=(0, 0, -0.115), mass=0.010)], support="slot", total=0.030),
    "wooden_spoon": dict(r=0.011, L=0.30, g=0.08, parts=[dict(kind="capsule", size=(0.011, 0.105), pos=(0, 0, -0.075), mass=0.045),
                                                         dict(kind="box", size=(0.03, 0.02, 0.006), pos=(0, 0, -0.20), mass=0.020)], support="slot", total=0.065),
    "broom": dict(r=0.012, L=1.20, g=0.15, parts=[dict(kind="cylinder", size=(0.012, 0.60), pos=(0, 0, -0.45), mass=0.350),
                                                  dict(kind="box", size=(0.15, 0.03, 0.04), pos=(0, 0, -1.09), mass=0.300)], support="floor", total=0.650),
    "vacuum": dict(r=0.016, L=0.90, g=0.10, parts=[dict(kind="cylinder", size=(0.016, 0.45), pos=(0, 0, -0.35), mass=1.200)], support="floor", total=1.200),
}
KIND = dict(box=mujoco.mjtGeom.mjGEOM_BOX, cylinder=mujoco.mjtGeom.mjGEOM_CYLINDER, capsule=mujoco.mjtGeom.mjGEOM_CAPSULE)
TOP = PP.TOP
TOOL_XY = (0.30, -0.25)     # where the tool stands in the robot frame (walk-to sets the measured value; stored runs use the default)
WRIST = ["right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]


def tool_com(t):
    ms = sum(p["mass"] for p in t["parts"]); return sum(p["mass"]*np.asarray(p["pos"], float) for p in t["parts"])/ms


def scene(name, xy, z_grasp):
    """Stock G1H + the tool standing vertically with its grasp point at (xy, z_grasp) + its support (floor or a table slot)."""
    from engine import shared_world as SW
    t = TOOLS[name]; desc = json.dumps(dict(v=2, name=name, t=t, xy=list(xy), z=z_grasp, c=PP.CONTACT), sort_keys=True, default=float)
    path = f"{W.SCENE_DIRS['G1H']}/scene_wrap_{hashlib.sha256(desc.encode()).hexdigest()[:10]}{SW.tag()}.xml"
    if os.path.exists(path): return path
    spec = mujoco.MjSpec.from_file(W.BASE["G1H"]); pos = [xy[0], xy[1], z_grasp]
    ob = spec.worldbody.add_body(name="obj", pos=pos); ob.add_freejoint(name="obj_free")
    for i, pt in enumerate(t["parts"]):
        g = ob.add_geom(name="obj_geom" if i == 0 else f"obj_geom_{i}", type=KIND[pt["kind"]], size=list(pt["size"]) + ([0] if len(pt["size"]) == 2 else []), mass=pt["mass"], pos=list(pt["pos"]), rgba=[0.9, 0.3, 0.2, 1])
        g.condim = PP.CONTACT["condim"]; g.friction = list(PP.CONTACT["friction"]); g.solref = list(PP.CONTACT["solref"]); g.solimp = list(PP.CONTACT["solimp"]); g.priority = PP.CONTACT["priority"]
    if t["support"] == "floor" and z_grasp > (t["L"] - t["g"]) + 1e-6:      # a short tool stands on a stool so its grasp point is where the arm reaches
        hs = z_grasp - (t["L"] - t["g"]); st = spec.worldbody.add_body(name="stool", pos=[xy[0], xy[1], hs/2])
        gs = st.add_geom(name="stool_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.08, hs/2], mass=0.0, rgba=[0.5, 0.5, 0.55, 1]); gs.solref = list(PP.TABLE_CONTACT["solref"]); gs.solimp = list(PP.TABLE_CONTACT["solimp"])
    if t["support"] == "slot":          # a table with a slot that holds the handle vertical until it is lifted clear (walls 1 mm off the handle)
        b = spec.worldbody.add_body(name="table", pos=[xy[0] + 0.15, xy[1], TOP - 0.02]); g = b.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.30, 0.02], mass=0.0, rgba=[0.6, 0.45, 0.3, 1])
        z_bot = z_grasp - (t["L"] - t["g"]); fx = spec.worldbody.add_body(name="fixture", pos=[xy[0], xy[1], TOP])
        for i, (dx, dy) in enumerate([(1, 0), (-1, 0), (0, 1), (0, -1)]):
            gf = fx.add_geom(name=f"fixture_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004 if dx else 0.012, 0.004 if dy else 0.012, 0.015], pos=[dx*(t["r"] + 0.003 + 0.004), dy*(t["r"] + 0.003 + 0.004), 0.015], rgba=[0.45, 0.45, 0.5, 1])   # 3 mm of play per side, 3 cm tall
        assert z_bot >= TOP - 1e-6, f"the spoon's bottom {z_bot:.3f} is below the table {TOP}"
    SW.add(spec, TOP); tq, tv = SW.key_tail()
    for k in spec.keys:
        k.qpos = list(k.qpos) + pos + [1, 0, 0, 0] + tq
        if len(k.qvel): k.qvel = list(k.qvel) + [0.0]*6 + tv
    assert len(spec.equalities) == 0, "no welds"
    spec.compile(); open(path, "w").write(spec.to_xml()); return path


def plant(name, xy, z_grasp, dt):
    import branch_i as BI, throw as T
    path = scene(name, xy, z_grasp); S0 = T.setup("G1H", mjcf=path, ball=False)
    S = T.setup("G1H", mjcf=path, ball=False, start=np.array(S0["q0"]) + 1e-9*PP._cache_buster(), tag=("wrap", dt))
    S["m"].opt.noslip_iterations = PP.NOSLIP; S["m"].opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    BI.apply_dt(S, dt); BI.settle(S); return S


def hand_pose(side=-1.0):
    """World rotation of the hand frame for a vertical handle across the fingers: hand x (fingers) -> world +x, hand z (finger
    flexion axis) -> world +z, hand y (palm normal) -> world side*y. The handle sits at hand (x 0.115, y 0.024 + r)."""
    R = np.stack([[1.0, 0, 0], [0, side, 0], [0, 0, side]], 1)           # columns: hand x, y, z in the world (right-handed for side = +-1)
    return R


def run(name, dt=1e-3, tilt_max=90.0, record=None, seed=0, verbose=True):
    from engine import precision_pinch_edge as PE
    import branch_i as BI, balance as B_
    t = TOOLS[name]; r = t["r"]; t_ = t
    # the grasp point: in front of the right shoulder at a height the arm reaches with the handle vertical; scanned by reach below
    z_grasp = 0.95 if t["support"] == "floor" else TOP + (t["L"] - t["g"])
    if t["support"] == "floor": z_grasp = max(z_grasp, (t["L"] - t["g"]) + 0.001)
    S = plant(name, TOOL_XY, z_grasp, dt); m = S["m"]; d = mujoco.MjData(m); BI.settle(S); BI._set_capacity_limits(m, S, None)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; d.qpos[0] += 1e-9*(1 + seed); mujoco.mj_forward(m, d)
    jid, bid = PP._ids(m); hb = bid("right_wrist_yaw_link"); ob = bid("obj"); J = S["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    arm_a = [aid_of[jid(n)] for n in PP.ARM]; arm_q = [int(m.jnt_qposadr[jid(n)]) for n in PP.ARM]; arm_d = [int(m.jnt_dofadr[jid(n)]) for n in PP.ARM]
    fa = [aid_of[jid(n)] for n in PP.FJ]; fq = [int(m.jnt_qposadr[jid(n)]) for n in PP.FJ]
    ctl = PP.core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy(); ctl._kc = None
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    fp = B_.foot_points(S); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(B_.foot_xy(d_st, fp[0]) + B_.foot_xy(d_st, fp[1]))
    ieff = np.array([1.0/float(S["Minv_key"][dof, dof]) for dof in J["dof"]]); arm_set = set(arm_a)
    for i, a in enumerate(J["aid"]):
        om = PP.OMEGA_ARM if int(a) in arm_set else ctl.p["stiff"]; kp = om*om*ieff[i]; BI._as_servo(m, int(a), kp, 2.0*np.sqrt(kp*ieff[i]), float(J["tau"][i]))
    hand = PP.Hand(m); Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(PP.FJ, fa):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); BI._as_servo(m, a, PP.FINGER_KP, 2*np.sqrt(PP.FINGER_KP*I), float(m.jnt_actfrcrange[j][1]))
    for (a_, dof, qad, tau, kp, kd) in S["held"]:
        if a_ not in fa: d.ctrl[a_] = S["q_settled"][qad]
    lo = np.array([m.jnt_range[jid(n)][0] + 0.01 for n in PP.ARM]); hi = np.array([m.jnt_range[jid(n)][1] - 0.01 for n in PP.ARM])
    # open and closed finger targets: open = straight fingers, thumb swung out; closed = full flexion (the servo saturates at the rating)
    rng_ = {n: m.jnt_range[jid(n)] for n in PP.FJ}
    # flexion toward the palm: + for the index and middle curl joints, - for the thumb's two curl joints (precision_pinch.synth's
    # pinches sit at thumb_1 -0.4, thumb_2 -1.0); thumb_0 (abduction about the palm normal) stays at 0
    q_open = {n: (rng_[n][0] if ("index" in n or "middle" in n) else (0.0 if n.endswith("thumb_2_joint") else (0.3 if n.endswith("thumb_1_joint") else 0.0))) for n in PP.FJ}
    q_closed = {n: (rng_[n][1] if ("index" in n or "middle" in n) else (rng_[n][0] if (n.endswith("thumb_2_joint") or n.endswith("thumb_1_joint")) else 0.0)) for n in PP.FJ}
    if os.environ.get("WRAP_THUMB0"):          # thumb abduction held at a fixed angle (from the thumb sweep): the thumb arrives from another direction
        q_open["right_hand_thumb_0_joint"] = q_closed["right_hand_thumb_0_joint"] = float(os.environ["WRAP_THUMB0"])
    vo = np.array([q_open[n] for n in PP.FJ]); vc = np.array([q_closed[n] for n in PP.FJ])
    # the grasp pose: the handle at hand (0.115, 0.024 + r + 0.002, 0): hand reference point c_h = that point; world target = the tool's grasp point
    # placement along the fingers (hand x) and closing schedule: from the closing sweep over the hand's geometry (close_sweep.py);
    # the default is the broom's (0.115, thumb first); WRAP_XH / WRAP_CLOSE override for the sweep's selection
    x_h = float(os.environ.get("WRAP_XH", 0.115)); sched_name = os.environ.get("WRAP_CLOSE", "thumb_first")
    SCHED = {"thumb_first": dict(thumb=(0, 0.35), distal=(0.35, 0.7), proximal=(0.7, 1.0)), "fingers_first": dict(proximal=(0, 0.6), distal=(0, 0.6), thumb=(0.6, 1.0)),
             "all": dict(thumb=(0, 1.0), distal=(0, 1.0), proximal=(0, 1.0)), "prox_first": dict(proximal=(0, 0.35), distal=(0.35, 0.7), thumb=(0.7, 1.0))}[sched_name]
    grp = {n: ("thumb" if "thumb" in n else ("distal" if n.endswith("_1_joint") else "proximal")) for n in PP.FJ}
    c_h = np.array([x_h, 0.024 + r, 0.0]); p_tool = d.xpos[ob].copy()          # the handle's near side at the palm face
    best = None
    for side in (-1.0, 1.0):
        for yaw in np.linspace(-0.5, 0.5, 5):
            Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]]); R = Rz @ hand_pose(side)
            e_p, e_r, qa, _ = PE.ik_multi(S, R, c_h, q_open, p_tool, n=12, seed=seed)
            sc = e_p + 0.05*e_r + 0.01*abs(yaw)
            if best is None or sc < best[0]: best = (sc, side, yaw, R, qa, e_p, e_r)
    _, side, yaw, R, q_grasp, e_p, e_r = best
    if verbose: print(f"grasp pose: side {side:+.0f} yaw {np.degrees(yaw):.0f} deg, reach {1000*e_p:.1f} mm / {e_r:.3f}", flush=True)
    if e_p > 0.005: return dict(ok=False, reasons=["grasp pose out of reach"], reach_mm=1000*e_p)
    n_in = R @ np.array([0, 1.0, 0])                                   # the palm normal in the world: the hand slides in along it
    p_pre = p_tool - 0.10*n_in; p_in = p_tool + 0.03*n_in                      # the slide aims 3 cm past the handle at 2.6 cm/s and stops when the palm meets it
    # ---- events
    up = np.array([0, 0, 1.0]); smooth = lambda x: (lambda y: y*y*(3 - 2*y))(float(np.clip(x, 0, 1)))
    T_tilt = tilt_max/15.0
    ev = [("via", None, None, vo, 0.0, None), ("slide", (p_pre, R), (p_in, R), vo, 5.0, None), ("close", (p_tool, R), (p_tool, R), vc, 1.5, None),
          ("lift", (p_tool, R), (p_tool + 0.10*up, R), vc, 1.5, None), ("hold", (p_tool + 0.10*up, R), (p_tool + 0.10*up, R), vc, 2.0, None),
          ("tilt", (p_tool + 0.10*up, R), (p_tool + 0.10*up, R), vc, T_tilt, None), ("end", (p_tool + 0.10*up, R), (p_tool + 0.10*up, R), vc, 1.0, None)]
    # first move: RRT route from rest to the pre pose solution, hand kept out of the tool and its support
    def solve(pose, seed_q, iters=600):
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = seed_q
        for n_, qa_ in zip(PP.FJ, fq): dk.qpos[qa_] = vo[PP.FJ.index(n_)]
        e = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, pose[0], pose[1], iters=iters); return dk.qpos[arm_q].copy(), e
    q_pre, e_pre = solve((p_pre, R), q_grasp); q_arm0 = d.qpos[arm_q].copy()
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand") or b == hb}
    og_set = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == ob}
    obst = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == ob or (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(("fixture", "table"))]
    hg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hand_bodies and m.geom_contype[g]]
    dkv = mujoco.MjData(m); dkv.qpos[:] = d.qpos
    for n_, qa_ in zip(PP.FJ, fq): dkv.qpos[qa_] = vo[PP.FJ.index(n_)]
    ft = np.zeros(6)
    def valid(qv):
        dkv.qpos[arm_q] = qv; mujoco.mj_kinematics(m, dkv)
        return all(mujoco.mj_geomDistance(m, dkv, g1, g2, 0.02, ft) > 0.01 for g1 in hg for g2 in obst)
    from engine.hook_grasp import rrt_route
    route = rrt_route(valid, q_arm0, q_pre, lo, hi, seed=seed, step=0.25, res=0.05, max_iter=3000, n_short=60) or [q_arm0, q_pre]
    seg = np.array([np.abs(route[i + 1] - route[i]).max() for i in range(len(route) - 1)]); cum = np.concatenate([[0.0], np.cumsum(seg)]); T_via = max(1.5, float(cum[-1])/0.8)
    def route_q(a_):
        x_ = a_*cum[-1]; i_ = min(int(np.searchsorted(cum, x_, side="right")) - 1, len(route) - 2); w_ = 0.0 if seg[i_] < 1e-9 else (x_ - cum[i_])/seg[i_]
        return route[i_] + w_*(route[i_ + 1] - route[i_])
    ev[0] = ("via", (p_pre, R), (p_pre, R), vo, T_via, None)
    if verbose: print(f"via: {len(route)} waypoints, {T_via:.1f} s; pre pose {1000*e_pre[0]:.1f} mm", flush=True)
    fl = S["floor"]; feet = S["foot_geoms"]; tb = bid("torso_link"); wp = PP.ARM.index("right_wrist_pitch_joint")
    def contacts(points=False):
        hl = {}; sup = False; pts = []
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.geom1 in og_set or c.geom2 in og_set:
                oth = c.geom2 if c.geom1 in og_set else c.geom1
                if int(m.geom_bodyid[oth]) in hand_bodies:
                    lk = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])).replace("right_hand_", ""); fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); hl[lk] = round(hl.get(lk, 0.0) + float(fv[0]), 1)
                    if points:      # the contact frame's normal points from geom1 to geom2: make it point INTO the object
                        nrm = np.array(c.frame[:3]); nrm = nrm if c.geom2 in og_set else -nrm
                        pts.append(dict(link=lk, body=int(m.geom_bodyid[oth]), p=[round(float(v), 4) for v in c.pos], n=[round(float(v), 4) for v in nrm], fN=round(float(fv[0]), 2)))
                elif oth not in og_set: sup = True
        return (hl, sup, pts) if points else (hl, sup)
    alpha = dt/(PP.LAG + dt); tgt_f = None; tg = np.array(d.ctrl); fz_prev = 1e3; q_arm_t = q_pre.copy(); qf0 = d.qpos[fq].copy()
    k = 0; tv = 0.0; t = 0.0; last_ik = -1.0; s = 0; rec = []; events = []; stats = dict(nonfoot=False, upright_min=1.0)
    from engine import shared_world as SW
    aud = SW.Audit(m); wr = None
    rel0 = None; Rrel0 = None; slip = 0.0; rot = 0.0; cap = None; fail = None; trace = []; z0 = float(d.xpos[ob][2]); z_lift = None; contact_set = None
    while k < len(ev):
        nm, (pa, Ra), (pb, Rb), vf, T, gate = ev[k]
        if nm == "slide" and tv > 0.3 and "right_wrist_yaw_link" in contacts()[0]:                  # the palm has met the handle: stop sliding, close here
            p_here = d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ c_h
            for i_ in range(k + 1, len(ev)):
                n2, (pa2, Ra2), (pb2, Rb2), vf2, T2, g2 = ev[i_]; ev[i_] = (n2, (pa2 + (p_here - p_tool), Ra2), (pb2 + (p_here - p_tool), Rb2), vf2, T2, g2)
            tv = T
        if nm == "close" and tv == 0.0 and t_["support"] == "slot":        # the slot lets go as the fingers close (a hand offering the spoon): the handle may settle against the palm
            for g_ in range(m.ngeom):
                if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g_) or "").startswith("fixture_"): m.geom_contype[g_] = 0; m.geom_conaffinity[g_] = 0
        # no "jam" rule: a thin handle squeezed near a joint axis sees hundreds of newtons at 1.4 N m; the lift decides
        if tv >= T:
            hl, sup = contacts(); events.append(dict(event=nm, t=round(t, 3), contacts=hl, on_support=sup, z_obj_mm=round(1000*(d.xpos[ob][2] - z0), 1)))
            if nm == "hold": contact_set = dict(t=round(t, 3), points=contacts(True)[2], hand_pos=d.xpos[hb].tolist(), hand_R=d.xmat[hb].reshape(3, 3).tolist(), q=d.qpos.tolist(), obj_pos=d.xpos[ob].tolist(), obj_R=d.xmat[ob].reshape(3, 3).tolist())
            if verbose:
                c_now = d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ c_h
                print(f"  {t:6.2f}s {nm:6s} done  contacts {hl} support {sup} z {1000*(d.xpos[ob][2] - z0):.1f} mm  obj {np.round(d.xpos[ob], 3).tolist()} hand_ref {np.round(c_now, 3).tolist()} target {np.round(p_t, 3).tolist()}", flush=True)
            if nm == "lift":
                Rh = d.xmat[hb].reshape(3, 3); rel0 = Rh.T @ (d.xpos[ob] - d.xpos[hb]); Rrel0 = Rh.T @ d.xmat[ob].reshape(3, 3); z_lift = float(d.xpos[ob][2])
            k += 1; tv = 0.0; continue
        a = (tv/T if nm == "slide" else smooth(tv/T)) if nm in ("slide", "lift") else 1.0
        p_t = pa + a*(pb - pa); R_t = Rb
        if nm == "tilt":        # rotate the hand about the world y axis through the grasp point: the handle leans forward
            th = np.radians(tilt_max)*tv/T; Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1.0, 0], [-np.sin(th), 0, np.cos(th)]]); R_t = Ry @ Rb
        if nm == "close":       # the thumb first (it comes across the handle and traps it against the palm), then the fingertips hook
            # (distal joints), then the proximal joints squeeze: a thin handle is swept out of the hand if the proximal links close first
            qf_goal = vo.copy()
            for i_, n_ in enumerate(PP.FJ):
                a0, b0 = SCHED[grp[n_]]; qf_goal[i_] = vo[i_] + smooth((tv/T - a0)/(b0 - a0))*(vc[i_] - vo[i_])
        else: qf_goal = vf
        if nm == "via": qa_cmd = route_q(smooth(tv/T))
        else:
            if t - last_ik >= 0.02:
                dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = q_arm_t
                for n_, qa_ in zip(PP.FJ, fq): dk.qpos[qa_] = qf_goal[PP.FJ.index(n_)]
                PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_t, R_t, iters=200); q_arm_t = dk.qpos[arm_q].copy(); last_ik = t
            qa_cmd = q_arm_t.copy()
        k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc: ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0)
        tg[arm_a] = qa_cmd; tg[fa] = qf0 + smooth(t/1.0)*(qf_goal - qf0) if t < 1.0 else qf_goal
        for (a_, dof, qad, tau, kp, kd) in S["held"]:
            if a_ not in fa: tg[a_] = S["q_settled"][qad]
        tgt_f = tg.copy() if tgt_f is None else tgt_f; tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        BI.backemf_brake(m, d, S); mujoco.mj_step(m, d); t += dt; tv += dt; s += 1
        if s % 5 == 0:
            if nm != "tilt": aud.step(m, d)
            elif wr is None: wr = aud.report(m, d)       # the task part ends where the capability tilt starts
            fz = 0.0
            for ci in range(d.ncon):
                c = d.contact[ci]
                if fl in (c.geom1, c.geom2):
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fz += fv[0]
            fz_prev = fz; stats["upright_min"] = min(stats["upright_min"], float(d.xmat[tb][8]))
            if rel0 is not None:
                Rh = d.xmat[hb].reshape(3, 3); rel = Rh.T @ (d.xpos[ob] - d.xpos[hb]); Rrel = Rh.T @ d.xmat[ob].reshape(3, 3)
                sl = float(np.linalg.norm(rel - rel0)); ang = float(np.degrees(np.arccos(np.clip(float(Rrel0[:, 2] @ Rrel[:, 2]), -1, 1))))     # tilt of the handle axis in the hand (spin about the axis is not a loss)
                slip = max(slip, sl); rot = max(rot, ang)
                if nm == "tilt" and cap is None and (sl > 0.01 or ang > 10.0): cap = dict(tilt_deg=round(tilt_max*tv/T, 1), slip_mm=round(1000*sl, 1), rot_deg=round(ang, 1))
                if s % int(round(0.5/dt)) == 0 and nm in ("hold", "tilt"):
                    hl, _ = contacts(); trace.append(dict(t=round(t, 2), tilt=round(tilt_max*tv/T, 1) if nm == "tilt" else 0.0, slip_mm=round(1000*sl, 1), rot_deg=round(ang, 1), contacts=hl, wrist_tau=[round(float(d.actuator_force[aid_of[jid(n_)]]), 2) for n_ in WRIST]))
        if record is not None and s % 10 == 0: rec.append(d.qpos.copy())
        if d.xpos[ob][2] < z0 - 0.3: fail = "dropped"; break
    hl, sup = contacts(); lift = (z_lift - z0) if z_lift is not None else 0.0
    held = bool(hl) and fail is None and (d.xpos[ob][2] > z0 - 0.05)
    if wr is None: wr = aud.report(m, d)
    res = dict(world=wr, tool=name, dt=dt, ok=held and lift >= 0.09 and cap is None, held_end=held, lift=round(lift, 4), slip=round(slip, 4), rot_deg=round(rot, 1), capability=cap if cap else dict(tilt_deg=tilt_max, note="no slip over the full tilt"),
               contacts_end=hl, events=events, trace=trace, contact_set=contact_set, z_grasp=z_grasp, upright_min=round(stats["upright_min"], 3), fail=fail, grasp=dict(side=side, yaw_deg=round(float(np.degrees(yaw)), 1), x_h=x_h, close=sched_name))
    if record is not None: np.savez_compressed(record, qpos=np.array(rec), dt=dt*10, name=name, xy=[0.30, -0.25], z=z_grasp); mujoco.mj_saveModel(m, record[:-4] + ".mjb", None); res["record"] = record
    return res


def certify(name, res, verbose=True):
    """The object-balance LP on the contact set recorded at the hold: the tool's weight at its COM, gravity rotated through the
    tilt about the world y axis, pyramidal cones (mu 0.8), soft-finger torsion, every finger and wrist joint torque inside its
    rating (palm contacts load the wrist joints only). Returns the predicted maximum tilt (s <= 1) and s at each tilt."""
    t = TOOLS[name]; cs = res["contact_set"]
    if not cs or not cs["points"]: return dict(predicted_tilt_deg=0.0, note="no contacts at the hold")
    z_grasp = float(res["z_grasp"]) if "z_grasp" in res else (max(0.95, t["L"] - t["g"] + 0.001) if t["support"] == "floor" else TOP + (t["L"] - t["g"]))
    m = mujoco.MjModel.from_xml_path(scene(name, (0.30, -0.25), z_grasp)); d = mujoco.MjData(m); d.qpos[:] = cs["q"]; mujoco.mj_forward(m, d)
    jid, bid = PP._ids(m); dofs = [int(m.jnt_dofadr[jid(n)]) for n in PP.FJ + WRIST]; ratings = [float(m.jnt_actfrcrange[jid(n)][1]) for n in PP.FJ + WRIST]
    com_w = np.asarray(cs["obj_pos"]) + np.asarray(cs["obj_R"]) @ tool_com(t); mass = t["total"]
    contacts = []
    for pt in cs["points"]:
        jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, np.asarray(pt["p"]), int(pt["body"])); contacts.append((np.asarray(pt["p"]), np.asarray(pt["n"]), jp))
    out = []; pred = 0.0
    for th in np.arange(0, 91, 5):
        c, s_ = np.cos(np.radians(th)), np.sin(np.radians(th)); gvec = np.array([-s_, 0, -c])*G         # gravity rotated by -th about y (the tool leans forward)
        cert = OP.balance_lp(contacts, com_w, mass, [gvec], ratings, dofs); out.append((int(th), round(float(cert["s"]), 3), (PP.FJ + WRIST)[cert["binding"]].replace("right_", "").replace("_joint", "") if cert.get("binding", -1) >= 0 else None))
        if cert["ok"]: pred = float(th)
    if verbose: print("certificate (tilt, s, binding joint):", out, "-> predicted max tilt", pred, flush=True)
    return dict(predicted_tilt_deg=pred, table=out, n_contacts=len(contacts), links=sorted({pt["link"] for pt in cs["points"]}))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        name, dt = sys.argv[2], float(sys.argv[3]); tilt = float(sys.argv[4]) if len(sys.argv) > 4 else 90.0; rec = sys.argv[5] if len(sys.argv) > 5 else None
        r = run(name, dt, tilt, rec); print("WRAP_HOLD", json.dumps(r, default=float), flush=True)
        json.dump(r, open(f"{OUT}/{name}_{dt:g}.json", "w"), default=float)
        if r.get("contact_set"): print("CERT", json.dumps(certify(name, r), default=float), flush=True)
    elif cmd == "certify":        # certify <tool> <log or json>: the LP on the contact set a run recorded
        name, f = sys.argv[2], sys.argv[3]
        r = json.load(open(f)) if f.endswith(".json") else json.loads([l for l in open(f) if l.startswith("WRAP_HOLD")][-1][len("WRAP_HOLD "):])
        print("CERT", json.dumps(certify(name, r), default=float), flush=True)
