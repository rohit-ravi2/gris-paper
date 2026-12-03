"""H4 PEN DRAWING (2026-10-21): stock G1 + Dex3 hands (G1H, standing on the balance controller) takes a pen out of a desk
holder with the H2 TRIPOD (thumb vs index + middle, held by contact friction only, no weld anywhere), and draws a 10 cm
straight line and a 6 cm (diameter) circle on a paper sheet on the table at 1-3 N of pen-tip force. The drawn path is the
trace of the pen-tip/paper CONTACT points.

Construction (spec -> scaffold -> search -> gates):
  hand spec  ->  H2 synth: tripod finger joints that oppose the pads across the 10 mm pen (pen axis along the index/middle
  axis, as a human writer holds a pen)  ->  grip force from the fingertip Jacobians and declared ratings vs the drawing load
  (axial 3 N + drag moment)  ->  grasp height L_g from the hand's collision extent (paper + holder clearance)  ->  pen tilt /
  hand roll / grasp yaw from an arm-IK reach scan over every path point  ->  arm Cartesian stiffness from the servo law ->
  force-loop gain.  Controller: proprioceptive tip-force estimate (arm actuator torques minus the model bias, J^T least
  squares, zeroed in the air), integral force loop on the tip height, encoder-FK integral correction of the tip xy,
  velocity lead = servo + lag delay.  The pen pose in the hand is perceived once after the pick (camera calibration).
CONTACT CONTRACT: the H2 fingertip contract unchanged (pen geoms: condim 4, mu 0.8 / 0.003 / 1e-4, solref (0.004, 1),
solimp (0.99, 0.999, 0.001, 0.5, 2), priority 2; noslip 10; native+multi CCD). Paper (priority 3, so it sets the pen-tip
pair): condim 3, mu 0.3 (ballpoint on paper), same solref/solimp.
usage: pen_drawing.py predict | smoke [dt] | validate [z json] | rep"""
import sys, os, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import branch_i as BI, throw as T, balance as B_
from engine import core, world as W
from engine import precision_pinch as PP
from engine import reach_posture as RP

OUT = f"{core.RES}/hands/H4_pen_drawing"
TOP = PP.TOP
CONTACT = PP.CONTACT                                   # fingertip contract, identical to H2
# paper: a sheet on a desk is compliant (ballpoint indents the sheet ~0.05-0.1 mm at 2 N); solref 10 ms / solimp 0.9-0.95
# (time constant 10 dt at 1 ms, 20 dt at 0.5 ms: the same law at both dt). With the fingertip-grade stiff law (0.004, 0.99)
# the 1.5 mm ball tip micro-bounced (2 um, 5-7 ms period, 0/5 N alternating) at the paper.
PAPER_CONTACT = dict(condim=3, friction=(0.3, 0.005, 0.0001), solref=(0.010, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0), priority=3)
LAG = PP.LAG; OMEGA_ARM = PP.OMEGA_ARM; FINGER_KP = PP.FINGER_KP; G = PP.G
ARM, FJ = PP.ARM, PP.FJ
# pen: capsule shaft r 5 mm, half-length 60 mm (13 cm overall) + a 1.5 mm ball tip; 15 g
PEN_R, PEN_HL, TIP_R = 0.005, 0.060, 0.0015
TIP_C = PEN_HL + PEN_R + 0.0005                        # tip-ball centre along -axis from the pen centre
PEN_MASS = 0.015
PEN_LEN_TIP = TIP_C + TIP_R                            # pen centre -> tip contact point
# holder: open-top square sleeve on the table, inner half-width 7 mm (2 mm radial play, so the tripod close can centre the pen), 20 mm deep
HOLD_IN, HOLD_WALL, HOLD_H = 0.0070, 0.0015, 0.020
DIMPLE = 0.002          # the holder floor centres the tip ball in a 4 mm square well (3 mm high blocks)
HOLDER_XY = (0.29, -0.40)
PAPER_C = (0.33, -0.22); PAPER_HS = (0.07, 0.07); PAPER_T = 0.0005
# desk layout chosen by reach_scan in predict() (desk top, paper centre, holder), frozen in layout.json
_LAY = f"{core.RES}/hands/H4_pen_drawing/layout.json"
if os.path.exists(_LAY):
    _l = json.load(open(_LAY)); TOP = _l["top"]; PAPER_C = tuple(_l["paper"]); HOLDER_XY = tuple(_l["holder"])
LINE_LEN = 0.10; CIRC_R = 0.03
F_REF, F_LO, F_HI = 2.0, 1.0, 3.0
F_DET, F_DB, V_APP = 1.0, 0.3, 0.005
TRIM = os.environ.get("H4_TRIM", "1") == "1"           # force trim from the friction-aware proprioceptive estimate outside its deadband                   # touchdown threshold, force-trim deadband (N), approach speed (m/s)
V_DRAW = 0.025                                         # tip speed along the path (m/s)
SLIP_MAX = 0.005
DBG = [float(x) for x in os.environ.get("H4_DBG", "").split(",") if x]
FRIC_FF = os.environ.get("H4_FRICFF", "1") == "1"
GRAV_FF = os.environ.get("H4_GRAVFF", "1") == "1"
REPERCEIVE = os.environ.get("H4_REPERCEIVE", "1") == "1"
DRAW_POSTURE = os.environ.get("H4_DRAWPOST", "0") == "1"    # tried 2026-10-21: damped bias and null-space bias both cut the force band to 0.3-0.6 (off)
# joint-limit margin required of every PLANNED arm configuration (reach scan, pick and drawing references). Added
# 2026-10-21 after validation: the first plan sat at the shoulder-yaw limit (2.61 of 2.62 rad) for the whole drawing and the
# pick, so a perturbed pen-in-hand pose forced a joint snap at the circle's far side that knocked the pen out.
JM = float(os.environ.get("H4_JM", "0.01"))    # 0.15 tried: desk moves to 0.70 or 0.88 m and the pick scaffold fails there (margin_layouts/); OPEN
JM_CIRC = float(os.environ.get("H4_JMCIRC", "0"))    # 0.15 tried: P2/P4 still drop (the elbow extends to the reach edge in the far quadrant; snap moves to the new bound) - off
DQ_MAX_DRAW = float(os.environ.get("H4_DQMAX", "0.02"))      # per-tick joint step cap of the drawing tracker (rad / 2 ms)
DBGF = [float(x) for x in os.environ.get("H4_DBGF", "").split(",") if x]
REC_EVERY = int(os.environ.get("H4_REC_EVERY", "20"))
# F3 reach-aware drawing (2026-10-21): H4_POSTURE=1 loads the whole-body drawing posture chosen by engine/reach_posture.py
# (waist yaw/pitch + pen axis, max-min of joint margin / manipulability / force margin over the whole path) and uses its
# null-space joint-limit law in the drawing tracker. Off (0) = the H4 construction bit for bit.
POSTURE = os.environ.get("H4_POSTURE", "0") == "1"
POSTURE_FILE = os.environ.get("H4_POSTURE_FILE", "")
F3_NULL = os.environ.get("H4_F3NULL", "1") == "1"
# F3 estimator zero (2026-10-21, found in the F3 smoke): the H4 force estimate is zeroed by a 0.4 s in-air baseline with the arm
# STATIC, where every joint is stuck and its 0.3 N m friction is unknown (+-4 N of z-force for this arm, sum |(J^T)^+_z| f);
# a posture change turned that into a +1 N bias for the whole stroke. With F0_SLIDE the zero is taken during the first
# 0.25-0.5 s of the guarded descent instead (in air, the joints sliding at the approach speed, friction known: the regime in
# which H4 measured the estimate good to 0.1-0.7 N). Default: on with H4_POSTURE, off otherwise (A = H4 bit for bit).
F0_SLIDE = os.environ.get("H4_F0SLIDE", "1" if POSTURE else "0") == "1"


def shapes(c=None):
    """Line (10 cm along world y) left of the sheet centre-line in x, circle (6 cm diameter) beside it."""
    c = PAPER_C if c is None else c; lx = c[0] - 0.035; cx = c[0] + 0.035
    line = (np.array([lx, c[1] - LINE_LEN/2]), np.array([lx, c[1] + LINE_LEN/2]))
    circ = (np.array([cx, c[1]]), CIRC_R)
    return line, circ


SHAPE = os.environ.get("H4_SHAPE", "circle")     # second stroke: the 6 cm circle (H4) or the held-out 6 cm square (F3; no other change)
SQ_HS = 0.03                                     # square half-side (6 cm side), same centre as the circle


def square_xy(cc, s):
    """6 cm square, counter-clockwise from the left-side midpoint (where the circle starts), constant speed along the edges."""
    L = 8*SQ_HS; a = (s % 1.0)*L
    corners = [cc + SQ_HS*np.array(v, float) for v in ((-1, 0), (-1, -1), (1, -1), (1, 1), (-1, 1), (-1, 0))]
    seglen = [SQ_HS, 2*SQ_HS, 2*SQ_HS, 2*SQ_HS, SQ_HS]
    for (p0, p1), Ls in zip(zip(corners[:-1], corners[1:]), seglen):
        if a <= Ls + 1e-12: return p0 + (p1 - p0)*(a/Ls)
        a -= Ls
    return corners[-1]


def square_err(cc, p):
    """Distance of a point to the square boundary, and its arc-length parameter in [0, 1)."""
    q = np.asarray(p[:2]) - cc; hs = SQ_HS
    cands = []
    for k, (a, b) in enumerate((((-hs, 0), (-hs, -hs)), ((-hs, -hs), (hs, -hs)), ((hs, -hs), (hs, hs)), ((hs, hs), (-hs, hs)), ((-hs, hs), (-hs, 0)))):
        a, b = np.array(a, float), np.array(b, float); t = float(np.clip((q - a) @ (b - a)/((b - a) @ (b - a)), 0, 1))
        cands.append((float(np.linalg.norm(q - a - t*(b - a))), k, t))
    e, k, t = min(cands); off = [0, hs, 3*hs, 5*hs, 7*hs][k]; Ls = [hs, 2*hs, 2*hs, 2*hs, hs][k]
    return e, ((off + t*Ls)/(8*hs)) % 1.0


def strokes(shape=None, c=None):
    """The drawing as strokes (xy(s), length), in drawing order: the line, then the second shape."""
    shape = shape or SHAPE; (a, b), (cc, r) = shapes(c)
    out = [(lambda s, a=a, b=b: a + (b - a)*s, float(np.linalg.norm(b - a)))]
    if shape == "circle": out.append((lambda s: cc + r*np.array([np.cos(np.pi + 2*np.pi*s), np.sin(np.pi + 2*np.pi*s)]), 2*np.pi*r))
    elif shape == "square": out.append((lambda s: square_xy(cc, s), 8*SQ_HS))
    else: raise ValueError(shape)
    return out


def path_points(n_circ=8, c=None):
    (a, b), (cc, r) = shapes(c)
    pts = [a, 0.5*(a + b), b] + [cc + r*np.array([np.cos(t), np.sin(t)]) for t in np.linspace(0, 2*np.pi, n_circ, endpoint=False)]
    return pts


# ------------------------------------------------------------------------------------------------ scene
def scene(pert=None):
    pert = pert or {}
    dx, dy = pert.get("hx", 0.0), pert.get("hy", 0.0); dz_paper = pert.get("paper_dz", 0.0)
    desc = json.dumps(dict(v=1, c=CONTACT, pc=PAPER_CONTACT, top=TOP, h=HOLDER_XY, p=PAPER_C, dx=dx, dy=dy, dzp=dz_paper,
                           pen=(PEN_R, PEN_HL, TIP_R, PEN_MASS), hold=(HOLD_IN, HOLD_WALL, HOLD_H, DIMPLE)), sort_keys=True)
    path = f"{W.SCENE_DIRS['G1H']}/scene_h4pen_{hashlib.sha256(desc.encode()).hexdigest()[:10]}.xml"
    if os.path.exists(path): return path
    spec = mujoco.MjSpec.from_file(W.BASE["G1H"])
    b = spec.worldbody.add_body(name="table", pos=[0.42, -0.15, TOP - 0.02])       # desk x 0.18-0.66 (paper + holder on it)
    g = b.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.24, 0.30, 0.02], mass=0.0, rgba=[0.6, 0.45, 0.3, 1])
    g.solref = list(PP.TABLE_CONTACT["solref"]); g.solimp = list(PP.TABLE_CONTACT["solimp"])
    # paper: a thin static sheet (its top at TOP + 0.5 mm + paper_dz: a raised/lowered sheet the controller does not know)
    pb = spec.worldbody.add_body(name="paper", pos=[PAPER_C[0], PAPER_C[1], TOP + PAPER_T/2 + dz_paper - (0 if dz_paper >= 0 else 0)])
    g = pb.add_geom(name="paper", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PAPER_HS[0], PAPER_HS[1], PAPER_T/2 + max(dz_paper, 0)/2], mass=0.0, rgba=[0.97, 0.97, 0.95, 1])
    if dz_paper > 0: pb.pos = [PAPER_C[0], PAPER_C[1], TOP + (PAPER_T + dz_paper)/2]
    g.condim = PAPER_CONTACT["condim"]; g.friction = list(PAPER_CONTACT["friction"]); g.solref = list(PAPER_CONTACT["solref"]); g.solimp = list(PAPER_CONTACT["solimp"]); g.priority = PAPER_CONTACT["priority"]
    hx, hy = HOLDER_XY[0] + dx, HOLDER_XY[1] + dy
    hb = spec.worldbody.add_body(name="holder", pos=[hx, hy, TOP + HOLD_H/2])
    o = HOLD_IN + HOLD_WALL
    for i, (px, py, sx, sy) in enumerate(((o, 0, HOLD_WALL, o + HOLD_WALL), (-o, 0, HOLD_WALL, o + HOLD_WALL), (0, o, HOLD_IN, HOLD_WALL), (0, -o, HOLD_IN, HOLD_WALL))):
        g = hb.add_geom(name=f"holder_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[px, py, 0], size=[sx, sy, HOLD_H/2], mass=0.01, rgba=[0.2, 0.3, 0.6, 1])
        g.solref = list(PP.TABLE_CONTACT["solref"]); g.solimp = list(PP.TABLE_CONTACT["solimp"])
    hd = (HOLD_IN - DIMPLE)/2
    for i, (px, py, sx, sy) in enumerate(((DIMPLE + hd, 0, hd, HOLD_IN), (-DIMPLE - hd, 0, hd, HOLD_IN), (0, DIMPLE + hd, DIMPLE, hd), (0, -DIMPLE - hd, DIMPLE, hd))):
        g = hb.add_geom(name=f"holder_{4 + i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[px, py, -HOLD_H/2 + 0.0015], size=[sx, sy, 0.0015], mass=0.01, rgba=[0.2, 0.3, 0.6, 1])
        g.solref = list(PP.TABLE_CONTACT["solref"]); g.solimp = list(PP.TABLE_CONTACT["solimp"])
    # pen standing tip-down in the holder (axis = body z, tip at -z)
    pos = [hx, hy, TOP + PEN_LEN_TIP + 1e-4]
    ob = spec.worldbody.add_body(name="obj", pos=pos); ob.add_freejoint(name="obj_free")
    gs = ob.add_geom(name="obj_geom", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[PEN_R, PEN_HL, 0], mass=PEN_MASS - 0.0005, rgba=[0.15, 0.25, 0.8, 1])
    gt = ob.add_geom(name="pen_tip", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, -TIP_C], size=[TIP_R, 0, 0], mass=0.0005, rgba=[0.05, 0.05, 0.05, 1])
    for g in (gs, gt):
        g.condim = CONTACT["condim"]; g.friction = list(CONTACT["friction"]); g.solref = list(CONTACT["solref"]); g.solimp = list(CONTACT["solimp"]); g.priority = CONTACT["priority"]
    for k in spec.keys:
        k.qpos = list(k.qpos) + pos + [1.0, 0, 0, 0]
        if len(k.qvel): k.qvel = list(k.qvel) + [0.0]*6
    assert len(spec.equalities) == 0, "no welds"
    spec.compile(); open(path, "w").write(spec.to_xml()); return path


def plant(dt, pert=None):
    path = scene(pert); S0 = T.setup("G1H", mjcf=path, ball=False)
    S = T.setup("G1H", mjcf=path, ball=False, start=np.array(S0["q0"]) + 1e-9*PP._cache_buster())
    if BI.ROBOTS["G1H"].get("settle_feedforward"):
        Sb = T.setup("G1H", ball=False)
        if Sb.get("settle_cert_tau") is not None: S["settle_tau_ff"] = np.asarray(Sb["settle_cert_tau"])
    S["m"].opt.noslip_iterations = PP.NOSLIP
    S["m"].opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    BI.apply_dt(S, dt); BI.settle(S); return S


# ------------------------------------------------------------------------------------------------ grasp + kinematics plan
def rot(axis, ang):
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), ang); R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)


def tripod(hand, e=0.0015):
    """H2 synth, vertical-pen form: opposition across the 10 mm pen; the pen axis is the index/middle axis (hand z)."""
    q, fr = PP.synth(hand, "tripod", 2*PEN_R, e, h_c=1.0, H=2.0)
    u = np.asarray(fr["u"]); dn = np.asarray(fr["down"]); th = np.cross(dn, u)
    return q, dict(fr, u=u, down=dn, third=th, c=np.asarray(fr["c"]), e=e)


def R_hand(fr, uw, aw, sgn):
    """Hand rotation mapping u_h -> uw, third_h -> sgn*aw (aw = pen axis, tip -> top), down_h -> uw x (sgn aw)."""
    aw = np.asarray(aw, float)/np.linalg.norm(aw); uw = np.asarray(uw, float); uw = uw - (uw @ aw)*aw; uw /= np.linalg.norm(uw)
    tw = sgn*aw; dw = np.cross(uw, tw)        # third = down x u  ->  down = u x third (right-handed map)
    return np.stack([uw, dw, tw], 1) @ np.stack([fr["u"], fr["down"], fr["third"]], 1).T


def hand_extent(hand, q, fr, sgn):
    """Max extent of the hand's collision geometry below the grasp centre along the pen axis toward the tip, split into the
    grasping fingers (they sit on the pen, radially inside the holder) and the rest (palm, thumb)."""
    hand.set(q); V = hand.verts_hand(); toward_tip = -sgn*fr["third"]; c = fr["c"]
    fing = max(float(((V[k] - c) @ toward_tip).max()) for k in V if ("index" in k or "middle" in k))
    rest = max(float(((V[k] - c) @ toward_tip).max()) for k in V if not ("index" in k or "middle" in k))
    return fing, rest


def arm_pose_ik(m, d, plan, p_c, R, warm=None):
    jid, bid = PP._ids(m); hb = bid("right_wrist_yaw_link")
    qa = [int(m.jnt_qposadr[jid(n)]) for n in ARM]; da = [int(m.jnt_dofadr[jid(n)]) for n in ARM]
    lo = np.array([m.jnt_range[jid(n)][0] + JM for n in ARM]); hi = np.array([m.jnt_range[jid(n)][1] - JM for n in ARM])
    if warm is not None: d.qpos[qa] = warm
    e = PP.arm_ik(m, d, qa, da, lo, hi, hb, plan["c_h"], p_c, R)
    return d.qpos[qa].copy(), e


def tip_local(plan):
    """Planned tip-ball centre in the hand frame: from the grasp centre down the pen axis by L_g - TIP_R."""
    return plan["c_h"] + (-plan["sgn"]*plan["third"])*(plan["L_g"] - TIP_R)


def draw_R(plan, tilt, psi, roll):
    """Drawing orientation: pen axis tilted 'tilt' from vertical toward azimuth psi (top leans that way), hand rolled about
    the pen axis by 'roll' (u_w = horizontal reference turned about the axis)."""
    aw = np.array([np.sin(tilt)*np.cos(psi), np.sin(tilt)*np.sin(psi), np.cos(tilt)])
    ref = np.array([np.cos(roll), np.sin(roll), 0.0])
    if abs(ref @ aw) > 0.95: ref = np.array([-np.sin(roll), np.cos(roll), 0.0])
    return R_hand(plan, ref, aw, plan["sgn"]), aw


def pose_for_tip(m, d, plan, R, p_tip, warm=None):
    """Arm IK placing the tip-ball centre at p_tip with hand orientation R (via the grasp centre)."""
    c_w = p_tip + R @ (plan["c_h"] - tip_local(plan))
    return arm_pose_ik(m, d, plan, c_w, R, warm)


def lowest_hand_z(m, d, q_arm, q_f):
    """Lowest point of the right hand's collision geometry (world z) at the given arm/finger joints (kinematic)."""
    jid, bid = PP._ids(m); dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
    for n, v in zip(ARM, q_arm): dk.qpos[int(m.jnt_qposadr[jid(n)])] = v
    for n, v in q_f.items(): dk.qpos[int(m.jnt_qposadr[jid(n)])] = v
    mujoco.mj_kinematics(m, dk); zmin = 1e9
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        if not m.geom_contype[g] or not (nm.startswith("right_hand") or nm == "right_wrist_yaw_link"): continue
        R = dk.geom_xmat[g].reshape(3, 3)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]][::5]
        else: s = m.geom_size[g]; v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])*s
        zmin = min(zmin, float((v @ R.T + dk.geom_xpos[g])[:, 2].min()))
    return zmin


def predict(write=True, verbose=True):
    """Everything from the spec, before any simulation of the task."""
    os.makedirs(OUT, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(scene()); hand = PP.Hand(m); jid, _ = PP._ids(m)
    rating = {n: float(m.jnt_actfrcrange[jid(n)][1]) for n in FJ}
    q_g, fr = tripod(hand)
    hand.set(q_g); u = fr["u"]
    def nmax(fn, sign):
        Jh = hand.jac(fn, fr["e"]); lim = []
        for n in [n for n in FJ if n.split("_")[2] == fn]:
            k = abs(float(Jh[:, hand.dof[n]] @ (sign*u)))
            if k > 1e-6: lim.append((rating[n]/k, n))
        return min(lim)
    NT, NI, NM = nmax("thumb", 1.0), nmax("index", -1.0), nmax("middle", -1.0)
    N_grip = min(NT[0], NI[0] + NM[0]); mu = CONTACT["friction"][0]; mu_p = PAPER_CONTACT["friction"][0]
    # load: axial F_HI + weight (tripod: friction on the thumb side + on the finger side = 2 mu N_T), and the drag moment
    # mu_p F_HI at the tip about the grasp centre, carried by the index/middle couple (+-2.85 cm)
    sgn_best = None; rows = []
    for sgn in (1.0, -1.0):
        fing, rest = hand_extent(hand, q_g, fr, sgn)
        L_g = max(fing + HOLD_H + 0.005, rest + 0.015)       # fingers clear the holder rim by 5 mm; palm/thumb clear the paper by 15 mm (pen vertical)
        rows.append(dict(sgn=sgn, fing_below_mm=round(1000*fing, 1), rest_below_mm=round(1000*rest, 1), L_g_mm=round(1000*L_g, 1)))
    rows.sort(key=lambda r: r["L_g_mm"]); sgn = rows[0]["sgn"]; L_g = rows[0]["L_g_mm"]/1000
    plan = dict(q=q_g, u=u, down=fr["down"], third=fr["third"], c_h=fr["c"], e=fr["e"], sgn=sgn, L_g=L_g, frac=None, x=fr["x"])
    # stiffness of the arm at the tip (servo law kp = omega^2 I_eff on the diagonal of M^-1 at the stand key)
    S = None
    # reach scan (desk layout + pen axis): see reach_scan; the chosen layout is frozen in the module constants
    S_ = plant(0.001); d = mujoco.MjData(m); d.qpos[:] = S_["q_settled"]; mujoco.mj_forward(m, d)     # the settled stance the rollouts start from
    jfq = {n: int(m.jnt_qposadr[jid(n)]) for n in FJ}
    for n, v in q_g.items(): d.qpos[jfq[n]] = v
    lay = reach_scan(m, d, plan, verbose=verbose)
    plan.update(lay["plan"])
    global TOP, PAPER_C, HOLDER_XY
    # drawing load at the chosen pen tilt th (worst case F_HI): axial F cos th + mu_p F sin th + m g, carried by friction on
    # both sides of the tripod (2 mu N_T); moment about the grasp centre L_g F (sin th + mu_p), carried by the index/middle
    # couple at +-2.85 cm (dN = M / 2 z_fm, added to the pad normal); grip frac = 4x that load (the H2 shake margin), <= rating
    th = plan["tilt"]; N_ax = (F_HI*np.cos(th) + mu_p*F_HI*np.sin(th) + PEN_MASS*G)/(2*mu)
    M_drag = L_g*F_HI*(np.sin(th) + mu_p); z_fm = 0.0285; dN_couple = M_drag/(2*z_fm); N_req = N_ax + dN_couple
    frac = float(np.clip(4*N_req/N_grip, 0.3, 1.0)); plan["frac"] = frac
    TOP = lay["chosen"]["top"]; PAPER_C = tuple(lay["chosen"]["paper"]); HOLDER_XY = tuple(lay["chosen"]["holder"])
    if write: json.dump(lay["chosen"], open(_LAY, "w"), indent=1)
    R = np.asarray(plan["R_draw"])
    # Cartesian stiffness at the tip at the drawing pose (path centre), servo law of the rollout
    qd, _ = pose_for_tip(m, d, plan, R, np.array([PAPER_C[0], PAPER_C[1], TOP + PAPER_T + TIP_R]), np.asarray(plan["q_draw_c"]))
    da = [int(m.jnt_dofadr[jid(n)]) for n in ARM]; qa = [int(m.jnt_qposadr[jid(n)]) for n in ARM]
    d.qpos[qa] = qd; mujoco.mj_forward(m, d); Minv = np.linalg.inv(_fullM(m, d)); _, bid = PP._ids(m); hb = bid("right_wrist_yaw_link")
    kp = np.array([OMEGA_ARM**2/Minv[i, i] for i in da])
    ptip = d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ tip_local(plan); jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, ptip, hb)
    C = jp[:, da] @ np.diag(1/kp) @ jp[:, da].T; Kz = 1.0/C[2, 2]; Kxy = 1.0/np.sqrt(C[0, 0]*C[1, 1])
    plan.update(Kz=float(Kz), Kxy=float(Kxy), kp_arm=kp.tolist())
    tau_s = 2.0/OMEGA_ARM + LAG
    # accuracy budget (cross-track, mm): along-track delay is led out (lead = tau_s v); residuals:
    budget = dict(
        lead_residual=1000*V_DRAW*tau_s*0.25,                    # 25 % error in the delay model
        drag_compliance=1000*mu_p*F_REF/Kxy,                      # drag on the tip through the arm (seen by encoders, corrected at ~1/s ... bound)
        circle_curvature=1000*(V_DRAW*tau_s)**2/(2*CIRC_R),       # chord error of a delayed circle
        force_transient_tilt=1000*np.tan(plan["tilt"])*(0.5/Kz),  # 0.5 N force swing -> height change -> xy along the tilted axis
    )
    acc = float(np.sqrt(sum(v*v for v in budget.values())))
    out = dict(rating_Nm=rating, tripod=dict(q={k: round(float(v), 3) for k, v in q_g.items()}, pad_e_mm=1.5, synth_cost=float(fr["cost"])),
               N_thumb_max=round(NT[0], 1), thumb_limiting=NT[1], N_index_max=round(NI[0], 1), N_middle_max=round(NM[0], 1), N_grip_max=round(N_grip, 1),
               N_req_axial=round(N_ax, 2), M_drag_Nm=round(M_drag, 4), dN_couple=round(dN_couple, 2), N_req=round(N_req, 2), slip_margin_at_frac=round(frac*N_grip/N_req, 1),
               grip_frac=round(frac, 3), extent=rows, sgn=sgn, L_g_mm=round(1000*L_g, 1),
               layout=lay["chosen"], layout_scan=lay["scan"],
               Kz_N_per_m=round(Kz), Kxy_N_per_m=round(Kxy), servo_delay_ms=round(1000*tau_s, 1),
               accuracy_budget_mm={k: round(v, 3) for k, v in budget.items()}, predicted_rms_mm=round(acc, 2))
    ser = {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in plan.items()}
    if write:
        json.dump(out, open(f"{OUT}/prediction.json", "w"), indent=1, default=float); json.dump(ser, open(f"{OUT}/plan.json", "w"), indent=1, default=float)
    if verbose: print(json.dumps({k: v for k, v in out.items() if k != "layout_scan"}, default=float))
    return out, plan


def ik_axis(m, d, plan, p_tip, a_star, starts=8, seed=0, warm=None, iters=500):
    """Multi-start arm IK: tip-ball centre -> p_tip and pen axis -> a_star; the roll about the pen axis is free (7-dof arm, 5-dof
    task). Branches whose arm/hand collide with the torso/legs are rejected. Returns (pos_err, axis_err_rad, q_arm, R_hand)."""
    jid, bid = PP._ids(m); hb = bid("right_wrist_yaw_link"); rng = np.random.default_rng(seed)
    qa = [int(m.jnt_qposadr[jid(n)]) for n in ARM]; da = [int(m.jnt_dofadr[jid(n)]) for n in ARM]
    lo = np.array([m.jnt_range[jid(n)][0] + JM for n in ARM]); hi = np.array([m.jnt_range[jid(n)][1] - JM for n in ARM])
    tl = tip_local(plan); a_h = plan["sgn"]*np.asarray(plan["third"]); best = (9.0, 9.0, None, None, 99.0)
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); dk = mujoco.MjData(m)
    for i in range(starts):
        dk.qpos[:] = d.qpos
        if i == 0 and warm is not None: dk.qpos[qa] = warm
        elif i: dk.qpos[qa] = lo + rng.random(7)*(hi - lo)
        for _ in range(iters):
            mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk); R = dk.xmat[hb].reshape(3, 3); p = dk.xpos[hb] + R @ tl; a = R @ a_h
            e_p = p_tip - p; e_r = np.cross(a, a_star)
            mujoco.mj_jac(m, dk, jp, jr, p, hb); Jm = np.vstack([jp[:, da], 0.3*jr[:, da]]); e = np.concatenate([e_p, 0.3*e_r])
            dq = np.linalg.solve(Jm.T @ Jm + 1e-4*np.eye(7), Jm.T @ e)*0.6; dk.qpos[qa] = np.clip(dk.qpos[qa] + dq, lo, hi)
            if np.linalg.norm(e_p) < 3e-4 and np.linalg.norm(e_r) < 3e-3: break
        mujoco.mj_kinematics(m, dk); R = dk.xmat[hb].reshape(3, 3); ep = float(np.linalg.norm(p_tip - dk.xpos[hb] - R @ tl)); er = float(np.linalg.norm(np.cross(R @ a_h, a_star)))
        mujoco.mj_collision(m, dk); ncol = 0
        for c in dk.contact[:dk.ncon]:
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1])) or ""; b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2])) or ""
            arm1 = any(k in b1 for k in ("right_shoulder", "right_elbow", "right_wrist", "right_hand")); arm2 = any(k in b2 for k in ("right_shoulder", "right_elbow", "right_wrist", "right_hand"))
            if (arm1 or arm2) and not (arm1 and arm2) and "obj" not in (b1, b2) and b1 != "world" and b2 != "world" and c.dist < 0.0: ncol += 1
        sc = ep + 0.05*er + 0.05*ncol
        if sc < best[4]: best = (ep, er, dk.qpos[qa].copy(), R.copy(), sc)
        if ep < 5e-4 and er < 5e-3 and ncol == 0: break
    return best


def slerp(R0, R1, x):
    Q = np.zeros(4); mujoco.mju_mat2Quat(Q, (R0.T @ R1).flatten()); Q /= np.linalg.norm(Q)
    if Q[0] < 0: Q = -Q
    ang = 2*np.arccos(np.clip(Q[0], -1, 1)); ax = Q[1:]/max(np.linalg.norm(Q[1:]), 1e-12)
    return R0 @ rot(ax, x*ang) if ang > 1e-9 else R0


def align_axis(R, plan, aw):
    """Smallest rotation of hand orientation R that puts its pen axis onto aw."""
    a = R @ (plan["sgn"]*np.asarray(plan["third"])); ax = np.cross(a, aw); sn = np.linalg.norm(ax)
    if sn < 1e-9: return R
    return rot(ax/sn, float(np.arctan2(sn, a @ aw))) @ R


def ik_fixed_multi(m, d, plan, R, p_tip, starts=8, seed=0):
    """Multi-start arm IK for a FIXED hand orientation R with the tip-ball centre at p_tip; collision branches rejected."""
    jid, bid = PP._ids(m); rng = np.random.default_rng(seed); qa = [int(m.jnt_qposadr[jid(n)]) for n in ARM]
    lo = np.array([m.jnt_range[jid(n)][0] + JM for n in ARM]); hi = np.array([m.jnt_range[jid(n)][1] - JM for n in ARM]); best = (9.0, 9.0, None, 99.0)
    for i in range(starts):
        warm = None if i == 0 else lo + rng.random(7)*(hi - lo)
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
        q, e = pose_for_tip(m, dk, plan, R, p_tip, warm); mujoco.mj_kinematics(m, dk); mujoco.mj_collision(m, dk); ncol = 0
        for c in dk.contact[:dk.ncon]:
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1])) or ""; b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2])) or ""
            arm1 = any(k in b1 for k in ("right_shoulder", "right_elbow", "right_wrist", "right_hand")); arm2 = any(k in b2 for k in ("right_shoulder", "right_elbow", "right_wrist", "right_hand"))
            if (arm1 or arm2) and not (arm1 and arm2) and "obj" not in (b1, b2) and b1 != "world" and b2 != "world" and c.dist < 0.0: ncol += 1
        sc = e[0] + 0.05*e[1] + 0.05*ncol
        if sc < best[3]: best = (e[0], e[1], q, sc)
        if e[0] < 5e-4 and e[1] < 5e-3 and ncol == 0: break
    return best[0], best[1], best[2]


def fixed_R_ik(m, d, plan, R, p_tip, warm):
    q, e = pose_for_tip(m, d, plan, R, p_tip, warm); return q, e


TOPS = tuple(float(x) for x in os.environ.get("H4_TOPS", "0.64,0.70,0.76,0.82").split(","))
PAPERS = ((0.25, -0.20), (0.28, -0.24), (0.22, -0.26))
HOLDERS = ((0.22, -0.35), (0.26, -0.35), (0.30, -0.35), (0.22, -0.40), (0.26, -0.40), (0.30, -0.40), (0.35, -0.35), (0.35, -0.40), (0.30, -0.05), (0.35, -0.05), (0.35, 0.0))


def reach_scan(m, d, plan, verbose=True):
    """Desk layout from the arm's reach (the robot stands; the desk is chosen like a human chooses one): the lowest desk top in
    TOPS at which (a) a pen axis (tilt 0-45 deg, 8 azimuths) puts the tip on every path point with ONE fixed hand orientation
    (residual <= 1 mm, palm >= 8 mm above the paper), and (b) the vertical pen in a holder can be gripped from a horizontal
    approach (pre-grasp 5 cm back along the finger direction, grasp, lift 7 cm, all <= 1 mm). Tie-break: smallest tilt."""
    scan = []; chosen = None
    for top in TOPS:
        for pc in PAPERS:
            (la_, lb_), (cc_, r_c) = shapes(pc)
            pts = [la_ + (lb_ - la_)*x_ for x_ in np.linspace(0, 1, 11)] + [cc_ + r_c*np.array([np.cos(t_), np.sin(t_)]) for t_ in np.linspace(np.pi, 3*np.pi, 25)]
            zt = top + PAPER_T + TIP_R; cbest = None
            for tilt in np.radians([0, 15, 30, 45]):
                for psi in (np.linspace(-np.pi, np.pi, 8, endpoint=False) if tilt > 0 else [0.0]):
                    aw = np.array([np.sin(tilt)*np.cos(psi), np.sin(tilt)*np.sin(psi), np.cos(tilt)])
                    # ROLL RULE (2026-10-21, after the first smoke run): the hand's opposition axis u lies in the vertical
                    # plane of the pen, so the paper's normal force (its pen-perpendicular part) is resisted by the
                    # index/middle couple (pad NORMAL forces, as the load model assumes), not by pad friction. Vertical pen:
                    # any roll (8 tried).
                    if tilt > 0:
                        zp = np.array([0, 0, 1.0]) - np.cos(tilt)*aw; zp /= np.linalg.norm(zp); Rs = [R_hand(plan, sg*zp, aw, plan["sgn"]) for sg in (1.0, -1.0)]
                    else: Rs = [R_hand(plan, [np.cos(r_), np.sin(r_), 0], aw, plan["sgn"]) for r_ in np.linspace(-np.pi, np.pi, 8, endpoint=False)]
                    for R in Rs:
                        ep, er, q0 = ik_fixed_multi(m, d, plan, R, np.array([pc[0], pc[1], zt]))
                        if ep > 0.001: continue
                        emax = 0.0; w = q0
                        for pxy in pts:
                            w, ee = fixed_R_ik(m, d, plan, R, np.array([pxy[0], pxy[1], zt]), w); emax = max(emax, ee[0])
                            if emax > 0.001: break
                        if emax > 0.001: continue
                        clear = lowest_hand_z(m, d, q0, plan["q"]) - (top + PAPER_T)
                        if clear < 0.008: continue
                        cbest = (float(tilt), float(psi), R, q0, emax, clear); break
                    if cbest: break
                if cbest: break
            row = dict(top=top, paper=pc, draw=None if cbest is None else dict(tilt_deg=round(np.degrees(cbest[0])), psi_deg=round(np.degrees(cbest[1])), emax_mm=round(1000*cbest[4], 2), palm_clear_mm=round(1000*cbest[5], 1)))
            if cbest is not None:
                for hxy in HOLDERS:
                    if abs(hxy[1] - pc[1]) < PAPER_HS[1] + 0.04: continue
                    ep, er, qg, Rg, sc = ik_axis(m, d, plan, np.array([hxy[0], hxy[1], top + TIP_R]), np.array([0, 0, 1.0]), starts=8)
                    if ep > 0.001 or er > 0.01: continue
                    dw = Rg @ plan["down"]; c_g = np.array([hxy[0], hxy[1], top + plan["L_g"]]); e2 = 0.0; w = qg
                    # pick = a vertical line: the open hand threads down the pen axis from 16 cm above (pen between the
                    # thumb and the index/middle pads), closes, and lifts back up the same line
                    for dz_ in np.arange(0.01, 0.161, 0.01):          # continuation in 1 cm steps (what the Cartesian tracker does)
                        w, ee = arm_pose_ik(m, d, plan, c_g + [0, 0, dz_], Rg, w); e2 = max(e2, ee[0])
                    if e2 > 0.001: continue
                    row["holder"] = dict(xy=hxy, emax_mm=round(1000*max(ep, e2), 2), finger_dir=np.round(dw, 2).tolist()); 
                    chosen = dict(top=top, paper=pc, holder=hxy, tilt_deg=round(np.degrees(cbest[0]), 1), psi_deg=round(np.degrees(cbest[1]), 1),
                                  plan=dict(R_draw=cbest[2].tolist(), q_draw_c=cbest[3].tolist(), R_grasp=Rg.tolist(), q_grasp=qg.tolist(), tilt=cbest[0], psi=cbest[1]))
                    break
            scan.append(row)
            if verbose: print(row, flush=True)
            if chosen: break
        if chosen: break
    return dict(chosen=None if chosen is None else {k: v for k, v in chosen.items() if k != "plan"}, scan=scan, plan=(chosen or {}).get("plan", {}))


def grip_frac(tilt):
    """The H4 spec grip rule (predict()) at pen tilt 'tilt': 4x the worst drawing load over the tripod capacity."""
    mu = CONTACT["friction"][0]; mu_p = PAPER_CONTACT["friction"][0]; Lg = load_plan()["L_g"]
    N_grip = json.load(open(f"{OUT}/prediction.json"))["N_grip_max"]
    N_ax = (F_HI*np.cos(tilt) + mu_p*F_HI*np.sin(tilt) + PEN_MASS*G)/(2*mu); M_drag = Lg*F_HI*(np.sin(tilt) + mu_p)
    return float(np.clip(4*(N_ax + M_drag/(2*0.0285))/N_grip, 0.3, 1.0))


def _fullM(m, d):
    M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, M, d.qM); return M


def load_plan():
    P = json.load(open(f"{OUT}/plan.json"))
    for k in ("u", "down", "third", "c_h", "x"): P[k] = np.asarray(P[k], float)
    return P


# ------------------------------------------------------------------------------------------------ rollout
NZ = 7   # search: grasp height offset (cm), tilt offset (0.1 rad), force-loop rate scale, xy-correction rate scale, grip frac offset, lead scale, force reference scale
PERTS = {   # fresh perturbations, declared in PREDICTION.md before any run: holder pose (perceived), pen mass, fingertip mu,
            # paper mu, and an UNKNOWN paper height (the controller plans for the nominal sheet)
    "P1": dict(hx=0.010, hy=-0.006, mass=1.2, mu=0.85, mu_p=1.3, paper_dz=0.002),
    "P2": dict(hx=-0.008, hy=0.008, mass=0.85, mu=0.9, mu_p=0.7, paper_dz=-0.0003),
    "P3": dict(hx=0.004, hy=0.010, mass=1.25, mu=0.8, mu_p=1.0, paper_dz=0.004),
    "P4": dict(hx=-0.010, hy=-0.010, mass=1.1, mu=0.9, mu_p=1.2, paper_dz=0.001),
}


def rollout(S, plan, z=None, record=False, verbose=False):
    m = S["m"]; d = mujoco.MjData(m); dt = m.opt.timestep; BI.settle(S); BI._set_capacity_limits(m, S, None)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; mujoco.mj_forward(m, d)
    z = np.zeros(NZ) if z is None else np.concatenate([np.asarray(z, float), np.zeros(max(0, NZ - len(z)))])
    F_ref = F_REF*float(np.exp(0.15*z[6]))
    plan = dict(plan); plan["L_g"] = plan["L_g"] + 0.01*z[0]; tilt = plan["tilt"]
    PO = None
    if POSTURE:
        PO = json.load(open(POSTURE_FILE or f"{core.RES}/hands/F3_reach_aware_drawing/posture_{SHAPE}.json"))["best"]
        plan["R_draw"] = PO["R_draw"]; plan["tilt"] = tilt = float(PO["x"][2]); plan["frac"] = grip_frac(tilt)
    rate_f = 8.0*np.exp(0.5*z[2]); rate_xy = 4.0*np.exp(0.5*z[3]); frac = float(np.clip(plan["frac"] + 0.1*z[4], 0.2, 1.0)); lead_s = 1.0 + 0.3*z[5]
    jid, bid = PP._ids(m); hb = bid("right_wrist_yaw_link"); ob = bid("obj"); oa = int(m.jnt_qposadr[jid("obj_free")])
    J = S["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    arm_a = [aid_of[jid(n)] for n in ARM]; arm_q = [int(m.jnt_qposadr[jid(n)]) for n in ARM]; arm_d = [int(m.jnt_dofadr[jid(n)]) for n in ARM]
    fa = [aid_of[jid(n)] for n in FJ]; fq = [int(m.jnt_qposadr[jid(n)]) for n in FJ]
    lo = np.array([m.jnt_range[jid(n)][0] + 0.01 for n in ARM]); hi = np.array([m.jnt_range[jid(n)][1] - 0.01 for n in ARM])
    ctl = core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy(); ctl._kc = None
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    if PO is not None:      # waist ramp targets and the torso-tilt reference of the planned posture (hips hold the pelvis)
        wqa = [int(m.jnt_qposadr[jid(n)]) for n in RP.WAIST]; w0_ = q_st[wqa].copy(); w1_ = np.asarray(PO["x"][:2], float)
        dkt = mujoco.MjData(m); dkt.qpos[:] = q_st; mujoco.mj_kinematics(m, dkt); tb_ = bid("torso_link"); tilt0_ = ctl._tilt(dkt, tb_)
        dkt.qpos[wqa] = w1_; mujoco.mj_kinematics(m, dkt); dtilt_ = ctl._tilt(dkt, tb_) - tilt0_
    fp = B_.foot_points(S); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(B_.foot_xy(d_st, fp[0]) + B_.foot_xy(d_st, fp[1]))
    ieff = np.array([1.0/float(S["Minv_key"][dof, dof]) for dof in J["dof"]]); arm_set = set(arm_a)
    for i, a in enumerate(J["aid"]):
        om = OMEGA_ARM if int(a) in arm_set else ctl.p["stiff"]; kp = om*om*ieff[i]; BI._as_servo(m, int(a), kp, 2.0*np.sqrt(kp*ieff[i]), float(J["tau"][i]))
    hand = PP.Hand(m); Mf = _fullM(m, d)
    for n, a in zip(FJ, fa):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); tau = float(m.jnt_actfrcrange[j][1])
        BI._as_servo(m, a, FINGER_KP, 2*np.sqrt(FINGER_KP*I), tau*(frac if n != "right_hand_thumb_0_joint" else 1.0))
    from engine import grip_reflex as GR; RX = GR.GripReflex(m, [ob], PEN_MASS, frac, fa, FJ)     # grip-load reflex (GRIP_REFLEX=1 active, else monitor only)
    for (a_, dof, qad, tau, kp, kd) in S["held"]:
        if a_ not in fa: d.ctrl[a_] = S["q_settled"][qad]
    # ---- grasp in the holder: perceived pen pose
    Ro = d.xmat[ob].reshape(3, 3); aw = Ro[:, 2]; p_tip0 = d.xpos[ob] - aw*(TIP_C + TIP_R)
    Rg = align_axis(np.asarray(plan["R_grasp"]), plan, aw)          # planned grasp orientation, turned onto the perceived pen axis
    c_g = p_tip0 + aw*plan["L_g"]; dw = Rg @ plan["down"]
    q_open, _ = PP.synth(hand, "tripod", 2*PEN_R + 0.024, plan["e"], 1.0, 2.0, x0=plan["x"])
    q_close, _ = PP.synth(hand, "tripod", 0.002, plan["e"], 1.0, 2.0, x0=plan["x"])     # H2: closing target 2 mm aperture (torque-limited squeeze)
    qo = np.array([q_open[n] for n in FJ]); vc = np.array([q_close[n] for n in FJ])
    dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
    for n, qa_ in zip(FJ, fq): dk.qpos[qa_] = q_open[n]
    ik_e = {}
    dk.qpos[arm_q] = np.asarray(plan["q_grasp"])
    def ik_to(name, p, R, warm=None):
        """Arm IK from the given warm start, then the planned grasp / draw branches; best residual."""
        best_ = None
        for w_ in [warm, np.asarray(plan["q_grasp"]), np.asarray(plan["q_draw_c"])]:
            if w_ is None: continue
            dk.qpos[arm_q] = w_; e_ = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, plan["c_h"], p, R)
            if best_ is None or e_[0] + 0.05*e_[1] < best_[0][0] + 0.05*best_[0][1]: best_ = (e_, dk.qpos[arm_q].copy())
            if e_[0] < 5e-4: break
        ik_e[name] = best_[0]; dk.qpos[arm_q] = best_[1]; return best_[1].copy()
    p_via = c_g + aw*0.16; p_pre = c_g + aw*0.10; p_lift = c_g + [0, 0, 0.07]     # vertical threading pick along the pen axis
    q_via = ik_to("via", p_via, Rg)
    p_up = p_via.copy(); q_up = q_via
    q_pre = ik_to("pre", c_g - 0.05*dw, Rg, q_via)
    q_grasp = ik_to("grasp", c_g, Rg, q_pre)
    q_lift = ik_to("lift", c_g + [0, 0, 0.07], Rg, q_grasp)
    Rd = np.asarray(plan["R_draw"]); a_d = Rd @ (plan["sgn"]*plan["third"])
    if z[1] != 0.0: ax_ = np.cross([0, 0, 1.0], a_d); Rd = rot(ax_/np.linalg.norm(ax_), 0.1*z[1]) @ Rd    # searched tilt offset
    (la, lb), (cc, cr) = shapes()
    z_paper = TOP + PAPER_T                                  # nominal sheet top (the controller's belief)
    p_start = np.array([la[0], la[1], z_paper + TIP_R + 0.06])
    c_high = p_start + Rd @ (plan["c_h"] - tip_local(plan))
    if PO is not None:      # the arm reference at the line start is the planned branch, at the planned waist posture
        wq_ = [int(m.jnt_qposadr[jid(n)]) for n in RP.WAIST]; w_keep = dk.qpos[wq_].copy(); dk.qpos[wq_] = PO["x"][:2]
        q_high = ik_to("high", c_high, Rd, np.asarray(PO["q_start"])); dk.qpos[wq_] = w_keep
    else: q_high = ik_to("high", c_high, Rd, np.asarray(plan["q_draw_c"]))
    q_arm0 = d.qpos[arm_q].copy(); qf0 = d.qpos[fq].copy()
    if DBG:
        dk.qpos[:] = d.qpos; dk.qpos[arm_q] = q_grasp; mujoco.mj_kinematics(m, dk); Rk = dk.xmat[hb].reshape(3, 3)
        print("DBG plan c_g", np.round(c_g, 4), "FK(q_grasp) c", np.round(dk.xpos[hb] + Rk @ plan["c_h"], 4), "q_grasp", np.round(q_grasp, 2), "ik", ik_e, flush=True)
    t_up, t_via, t_pre, t_grasp, t_dwell, t_close, t_lift0, t_lift1, t_high = 2.0, 2.8, 3.5, 4.2, 4.7, 5.2, 5.5, 6.5, 8.0
    def smooth(x): x = float(np.clip(x, 0, 1)); return x*x*(3 - 2*x)
    # ---- drawing state machine (Cartesian, from t_high + 0.2)
    tau_s = (2.0/OMEGA_ARM + LAG)*lead_s; g_f = rate_f/plan["Kz"]
    segs = []   # (kind, duration or None, payload)
    shape2, L2 = strokes()[1]
    L_line = np.linalg.norm(lb - la); T_line = L_line/V_DRAW; T_circ = L2/V_DRAW
    circ_start = shape2(0.0)
    def line_xy(s): return la + (lb - la)*s
    def circ_xy(s): return shape2(s)
    plan_segs = [("move", 1.0, (la, 0.012)), ("baseline", 0.4, None), ("descend", 4.0, None), ("settle", 0.4, None), ("draw", T_line, line_xy),
                 ("raise", 0.6, 0.012), ("move", 1.2, (circ_start, 0.012)), ("baseline", 0.4, None), ("descend", 4.0, None), ("settle", 0.4, None), ("draw", T_circ, circ_xy),
                 ("raise", 0.6, 0.03), ("hold", 0.5, None)]
    st = dict(i=-1, t0=0.0, xy=None, zt=None, corr=np.zeros(3), F0=None, Fb=[], Ff=0.0, qc=None, tip_loc=None, touched=0.0, seg_start_xy=None)
    stats = dict(nonfoot=False, upright_min=1.0, pen_other=False, hand_paper=False, pen_table=False)
    t_end = t_high + 0.2 + sum((s[1] if s[0] != "descend" else 1.5) for s in plan_segs) + 3.0
    fl = S["floor"]; feet = S["foot_geoms"]; robot_geoms = {g for g in range(m.ngeom) if int(m.body_rootid[int(m.geom_bodyid[g])]) == int(m.body_rootid[bid("pelvis")])}
    tb = bid("torso_link"); hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand") or b == hb}
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    pen_g = {gid("obj_geom"), gid("pen_tip")}; paper = gid("paper"); tbl = gid("table_top"); holder = {gid(f"holder_{i}") for i in range(8)}
    rel0 = None; slip = 0.0; draw_log = {0: [], 1: []}; trace = []; fz_prev = 1e3; tg = np.array(d.ctrl); tgt_f = None
    alpha = dt/(LAG + dt); nsteps = int(t_end/dt); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); lifted = False; done = False
    est_log = []
    def tip_meas():
        R = d.xmat[hb].reshape(3, 3); return d.xpos[hb] + R @ st["tip_loc"]
    f_loss = np.array([float(m.dof_frictionloss[i]) for i in arm_d]); kp_arm = np.array([float(m.actuator_gainprm[a][0]) for a in arm_a])
    def F_est():
        """Tip force from arm proprioception: J_p^T F = bias - actuator - passive - applied - friction, a point force at the tip
        (the pen-tip contact carries no moment). The stock arm joints have 0.3 N m dry friction: a SLIDING joint's friction is
        -f sign(qdot) (known), a STUCK joint's is unknown in [-f, f], so its equation gets weight 1/f^2 (sliding 1/(0.1 f)^2)."""
        p = tip_meas(); mujoco.mj_jac(m, d, jp, jr, p, hb); A = jp[:, arm_d].T
        qd = d.qvel[arm_d]; mov = np.abs(qd) > 0.003
        r = d.qfrc_bias[arm_d] - d.qfrc_actuator[arm_d] - d.qfrc_passive[arm_d] - d.qfrc_applied[arm_d] + np.where(mov, f_loss*np.sign(qd), 0.0)
        w = np.where(mov, 1.0/(0.1*f_loss + 1e-3), 1.0/(f_loss + 1e-3))
        F_ = np.linalg.lstsq(A*w[:, None], r*w, rcond=None)[0]; return float(F_[2])
    def Kz_now():
        p = tip_meas(); mujoco.mj_jac(m, d, jp, jr, p, hb); Jp = jp[:, arm_d]; C = Jp @ np.diag(1.0/kp_arm) @ Jp.T; return 1.0/C[2, 2]
    # drawing: the 7-dof arm has one redundant dof for the 6-dof pen pose; without a posture bias the null space drifts along
    # the path (P2 run: shoulder yaw ran to within 0.2 rad of its limit and the elbow snapped, dislodging the pen), so the
    # tracker is biased toward the planned branch (the reach-scan solution at the sheet centre)
    q_post = np.asarray(plan["q_draw_c"]) if DRAW_POSTURE else None
    # circle on a joint-margin branch: the line needs the shoulder-yaw limit (no solution with a 0.08 rad margin), the circle
    # has one with 0.15 rad (planner residual 0.43 mm); from the move to the circle start on, the tracker's joint bounds are
    # pulled in by JM_CIRC, so the arm changes branch in the air and cannot snap at the limit in the far quadrant
    def cart_cmd(p_tip_star):
        if PO is not None and F3_NULL:      # F3: the planner's law (DLS + null-space joint-limit push), 3 steps per tick
            dk.qpos[:] = d.qpos; dk.qpos[arm_q] = st["qc"]
            for _ in range(3): RP.ik_step(m, dk, arm_q, arm_d, lo, hi, hb, st["tip_loc"], p_tip_star, Rd, True, DQ_MAX_DRAW)
            st["qc"] = dk.qpos[arm_q].copy(); return st["qc"]
        return cart_track(st["tip_loc"], p_tip_star, Rd, q_post, null=True, dqmax=DQ_MAX_DRAW, jm=(JM_CIRC if (JM_CIRC > 0 and st["i"] >= 6) else None))
    def cart_track(loc, p_star, R_star, q_ref=None, null=False, dqmax=0.02, jm=None):
        lo_, hi_ = (lo, hi) if jm is None else (lo - 0.01 + jm, hi + 0.01 - jm)
        """3 DLS steps on the commanded arm joints: hand point loc -> p_star, hand -> R_star (base and the other joints measured)."""
        Rd_ = R_star; dk.qpos[:] = d.qpos; dk.qpos[arm_q] = st["qc"]
        for _ in range(3):
            mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
            R = dk.xmat[hb].reshape(3, 3); p = dk.xpos[hb] + R @ loc
            e_p = p_star - p; Re = Rd_ @ R.T; e_r = 0.5*np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            mujoco.mj_jac(m, dk, jp, jr, p, hb); Jm = np.vstack([jp[:, arm_d], 0.3*jr[:, arm_d]]); e = np.concatenate([e_p, 0.3*e_r])
            if q_ref is None: dq = np.linalg.solve(Jm.T @ Jm + 1e-5*np.eye(7), Jm.T @ e)
            elif null:      # posture in the task null space only (does not disturb the pen pose)
                Jp_ = np.linalg.pinv(Jm, rcond=1e-3); dq = Jp_ @ e + (np.eye(7) - Jp_ @ Jm) @ (0.02*(q_ref - dk.qpos[arm_q]))
            else: dq = np.linalg.solve(Jm.T @ Jm + 3e-3*np.eye(7), Jm.T @ e + 3e-3*(q_ref - dk.qpos[arm_q]))     # posture bias: stay on the planned IK branch
            dk.qpos[arm_q] = np.clip(dk.qpos[arm_q] + np.clip(dq, -dqmax, dqmax), lo_, hi_)    # <= 10 rad/s per 2 ms tick (pick); the drawing cap is DQ_MAX_DRAW
        st["qc"] = dk.qpos[arm_q].copy(); return st["qc"]
    for s in range(nsteps):
        t = s*dt
        k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc:
            if PO is not None:
                xw_ = float(np.clip((k_c*0.002 - 6.5)/1.5, 0, 1)); xw_ = xw_*xw_*(3 - 2*xw_)      # lift -> high (6.5-8.0 s)
                ctl.q_stand[wqa] = w0_ + xw_*(w1_ - w0_); ctl.tilt_ref = xw_*dtilt_
            ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0); tc = 0.002
            if t < t_up:
                # from the rest pose: rise straight up to 20 cm above the desk keeping the hand orientation (0.3-0.9 s),
                # then turn to the grasp orientation while moving over the holder (0.9-t_up); world-frame Cartesian
                if st.get("qc") is None: st["qc"] = q_arm0.copy(); Rm_ = d.xmat[hb].reshape(3, 3); st["R0"] = Rm_.copy(); st["c0"] = d.xpos[hb] + Rm_ @ plan["c_h"]
                qf_t = qf0 + smooth((t - 0.3)/1.0)*(qo - qf0); c_hi = np.array([st["c0"][0], st["c0"][1], TOP + 0.20])
                if t < 0.9: pc_, Rc_ = st["c0"] + smooth((t - 0.3)/0.6)*(c_hi - st["c0"]), st["R0"]
                else: x_ = smooth((t - 0.9)/(t_up - 0.9)); pc_, Rc_ = c_hi + x_*(p_up - c_hi), slerp(st["R0"], Rg, x_)
                qa_t = cart_track(plan["c_h"], pc_, Rc_, q_arm0 + smooth((t - 0.3)/(t_up - 0.3))*(q_up - q_arm0)) if t >= 0.3 else q_arm0
            elif t < t_via: qa_t = cart_track(plan["c_h"], p_up + smooth((t - t_up)/(t_via - t_up))*(p_via - p_up), Rg); qf_t = qo
            elif t < t_high + 0.2:
                # world-frame Cartesian targets for the grasp centre (the measured base enters every IK: a yawing stance is compensated)
                if t < t_pre: pc_, Rc_ = p_via + smooth((t - t_via)/(t_pre - t_via))*(p_pre - p_via), Rg; qf_t = qo
                elif t < t_grasp: pc_, Rc_ = p_pre + smooth((t - t_pre)/(t_grasp - t_pre))*(c_g - p_pre), Rg; qf_t = qo
                elif t < t_dwell:
                    # dwell: the sag correction converges before the close; the pen pose is perceived again on arrival
                    # (the threading hand can tip the pen against the holder wall) and the grasp re-targeted onto it
                    if REPERCEIVE and "c_g2" not in st:
                        Ro_ = d.xmat[ob].reshape(3, 3); aw2 = Ro_[:, 2]; tip2 = d.xpos[ob] - aw2*(TIP_C + TIP_R)
                        st["c_g2"] = tip2 + aw2*plan["L_g"]; st["Rg2"] = align_axis(np.asarray(plan["R_grasp"]), plan, aw2)
                    x_ = smooth((t - t_grasp)/0.25); c2_, R2_ = st.get("c_g2", c_g), st.get("Rg2", Rg)
                    pc_, Rc_ = c_g + x_*(c2_ - c_g), slerp(Rg, R2_, x_); qf_t = qo
                elif t < t_close: pc_, Rc_ = st.get("c_g2", c_g), st.get("Rg2", Rg); qf_t = qo + smooth((t - t_dwell)/(t_close - t_dwell))*(vc - qo)
                elif t < t_lift0: pc_, Rc_ = st.get("c_g2", c_g), st.get("Rg2", Rg); qf_t = vc
                elif t < t_lift1:
                    c2_ = st.get("c_g2", c_g); pc_, Rc_ = c2_ + smooth((t - t_lift0)/(t_lift1 - t_lift0))*(p_lift - c_g), slerp(st.get("Rg2", Rg), Rg, smooth((t - t_lift0)/(t_lift1 - t_lift0))); qf_t = vc
                else:
                    x_ = smooth((t - t_lift1)/(t_high - t_lift1)); pc_ = p_lift + x_*(c_high - p_lift) + np.array([0, 0, 0.04*np.sin(np.pi*x_)]); Rc_ = slerp(Rg, Rd, x_); qf_t = vc
                # encoder-FK integral correction of the grasp centre (arm sag) while in free air, frozen from the close on
                if t < t_dwell:
                    Rm_ = d.xmat[hb].reshape(3, 3); st["corr_g"] = st.get("corr_g", np.zeros(3)) + 8.0*0.002*(pc_ - (d.xpos[hb] + Rm_ @ plan["c_h"]))
                if t < t_pre: qr_ = q_via + smooth((t - t_via)/(t_pre - t_via))*(q_pre - q_via)
                elif t < t_grasp: qr_ = q_pre + smooth((t - t_pre)/(t_grasp - t_pre))*(q_grasp - q_pre)
                elif t < t_lift0: qr_ = q_grasp
                elif t < t_lift1: qr_ = q_grasp + smooth((t - t_lift0)/(t_lift1 - t_lift0))*(q_lift - q_grasp)
                else: qr_ = q_lift + smooth((t - t_lift1)/(t_high - t_lift1))*(q_high - q_lift)
                qa_t = cart_track(plan["c_h"], pc_ + st.get("corr_g", np.zeros(3)), Rc_, qr_)
            else:
                qf_t = vc
                if st["tip_loc"] is None:     # perceive the pen in the hand once (camera): the tip-ball centre in the hand frame
                    R = d.xmat[hb].reshape(3, 3); pt = d.xpos[ob] - d.xmat[ob].reshape(3, 3)[:, 2]*TIP_C
                    st["tip_loc"] = R.T @ (pt - d.xpos[hb]); st["p"] = tip_meas().copy(); st["i"] = -1; st["t_next"] = t
                    rel0 = st["tip_loc"].copy()
                if not done and t >= st["t_next"] - 1e-9 and st["i"] + 1 < len(plan_segs) and plan_segs[st["i"]][0] not in ("descend",) or (st["i"] == -1):
                    st["i"] += 1; st["t0"] = t; kind, dur, pay = plan_segs[st["i"]]; st["t_next"] = t + (dur if kind != "descend" else 1e9)
                    st["p_from"] = st["p"].copy()
                    if kind == "baseline": st["Fb"] = []
                kind, dur, pay = plan_segs[st["i"]]; tau_ = t - st["t0"]; Fe = F_est()
                st["Ff"] += (tc/0.02)*((Fe - (st["F0"] or 0.0)) - st["Ff"])
                if kind == "move":
                    xy, h = pay; tgt = np.array([xy[0], xy[1], z_paper + TIP_R + h]); st["p"] = st["p_from"] + smooth(tau_/dur)*(tgt - st["p_from"])
                    st["corr"] += rate_xy*tc*(st["p"] - tip_meas()) if tau_ > 0.5*dur else 0.0
                elif kind == "baseline":
                    st["Fb"].append(Fe); st["F0"] = float(np.mean(st["Fb"])); st["Ff"] = 0.0
                    st["corr"] += rate_xy*tc*(st["p"] - tip_meas())
                elif kind == "descend":
                    # guarded descent; touchdown = the friction-aware tip-force estimate above F_DET for 20 ms. The surface
                    # height is then the encoder-FK tip height, and the command goes F_REF / K_z(q) below it (impedance:
                    # the arm servo is the spring), trimmed slowly by the estimate outside its friction deadband
                    st["p"][2] -= V_APP*tc
                    if F0_SLIDE and 0.25 <= tau_ < 0.5:      # in-air zero while sliding (see F0_SLIDE)
                        st.setdefault("Fs", []).append(Fe)
                        if tau_ + tc >= 0.5 - 1e-9: st["F0"] = float(np.mean(st["Fs"])); st["Fs"] = []; st["Ff"] = 0.0
                    zt_ = float(tip_meas()[2]); vz_ = (zt_ - st.get("z_prev", zt_))/tc; st["z_prev"] = zt_
                    st["vz"] = st.get("vz", -V_APP) + (tc/0.01)*(vz_ - st.get("vz", -V_APP))
                    # touchdown = the encoder-FK tip stalls (filtered speed < 20 % of the commanded approach) for 20 ms
                    # touchdown: the encoder-FK tip stalls OR the friction-aware force estimate (good while the joints slide)
                    # exceeds F_DET, for 20 ms
                    st["touched"] = st["touched"] + tc if (tau_ > (0.5 if F0_SLIDE else 0.3) and (st["vz"] > -0.2*V_APP or st["Ff"] > F_DET)) else 0.0
                    if st["touched"] >= 0.02 or tau_ > dur:
                        st["z_s"] = float(tip_meas()[2]); st["trim"] = 0.0; st["t_next"] = t; plan_segs[st["i"]] = ("descend_done", 0, None); st["touched"] = 0.0
                elif kind in ("settle", "draw", "descend_done"):
                    err = F_ref - st["Ff"]; e_db = np.sign(err)*max(abs(err) - F_DB, 0.0); Kz = Kz_now()
                    if TRIM: st["trim"] -= rate_f*e_db/Kz*tc
                    st["p"][2] = st["z_s"] - F_ref/Kz + st["trim"]
                    if kind == "draw":
                        sx = min(tau_/dur, 1.0); xy = pay(sx); vxy = (pay(min(sx + 1e-3, 1.0)) - pay(sx))/(1e-3*dur) if sx < 1 else np.zeros(2)
                        st["p"][:2] = xy; e_xy = (xy - tip_meas()[:2]); st["corr"][:2] += rate_xy*tc*e_xy
                        st["lead"] = vxy*tau_s
                        st["cur"] = (0 if pay is line_xy else 1, sx)
                    else:
                        st["lead"] = np.zeros(2); st["cur"] = None
                elif kind == "raise":
                    st["cur"] = None; st["lead"] = np.zeros(2); st["p"][2] = st["p_from"][2] + smooth(tau_/dur)*pay
                elif kind == "hold": st["cur"] = None
                if kind != "draw": st["lead"] = np.zeros(2)
                tgt_tip = st["p"] + st["corr"] + np.array([st.get("lead", np.zeros(2))[0], st.get("lead", np.zeros(2))[1], 0.0])
                qa_t = cart_cmd(tgt_tip)
                # dry-friction feedforward (the stock 0.3 N m frictionloss on every arm joint): shift each servo target by
                # f / kp along its commanded motion, so a sliding joint's friction is cancelled instead of loading the tip
                qd_c = (qa_t - st.get("qa_prev", qa_t))/tc; st["qa_prev"] = qa_t.copy()
                if FRIC_FF: qa_t = qa_t + f_loss/kp_arm*np.tanh(qd_c/0.01)
                # gravity feedforward as a setpoint shift (the servo sags tau_g / kp; the sag changes along the path while
                # the tip is on the paper and the encoder correction of z is frozen there)
                if GRAV_FF: qa_t = qa_t + d.qfrc_bias[arm_d]/kp_arm
                if kind == "hold" and tau_ > dur: done = True
                if verbose and s % 500 == 0: print(f"t {t:.2f} {kind} trim {1000*st.get('trim', 0):.3f} Kz {Kz_now():.0f} z_s {1000*st.get('z_s', 0):.2f} F_est {st['Ff']:.2f} tip {np.round(tip_meas(), 4)} p {np.round(st['p'], 4)}", flush=True)
            tg[arm_a] = qa_t; tg[fa] = qf_t
            for (a_, dof, qad, tau, kp, kd) in S["held"]:
                if a_ not in fa: tg[a_] = S["q_settled"][qad]
            tgt_f = tg.copy() if tgt_f is None else tgt_f
            RX.tick(m, d, t, t >= t_close)
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        RX.step(m); BI.backemf_brake(m, d, S); mujoco.mj_step(m, d)
        if DBGF and DBGF[0] <= t < DBGF[1]:
            Fq = 0.0
            for ci in range(d.ncon):
                c = d.contact[ci]
                if paper in (c.geom1, c.geom2) and (c.geom1 in pen_g or c.geom2 in pen_g): fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); Fq += fv[0]
            R_ = d.xmat[hb].reshape(3, 3); print(f"DBGF {t:.4f} F {Fq:.2f} tipz {1000*(d.xpos[ob] - d.xmat[ob].reshape(3, 3)[:, 2]*TIP_C)[2]:.3f} handz {1000*d.xpos[hb][2]:.3f} pen-in-hand {np.round(1000*(R_.T @ (d.xpos[ob] - d.xpos[hb])), 2)}", flush=True)
        if st.get("cur") is not None:        # pen-tip/paper force + contact point, every step (averaged over each 5 ms sample)
            for ci in range(d.ncon):
                c = d.contact[ci]
                if paper in (c.geom1, c.geom2) and (c.geom1 in pen_g or c.geom2 in pen_g):
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); st["wF"] = st.get("wF", 0.0) + fv[0]; st["wP"] = st.get("wP", np.zeros(3)) + fv[0]*c.pos
            st["wN"] = st.get("wN", 0) + 1
        if s % 5 == 0:
            fz = 0.0; Fn = 0.0; cps = []
            for ci in range(d.ncon):
                c = d.contact[ci]; g1, g2 = c.geom1, c.geom2
                if fl in (g1, g2):
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fz += fv[0]; oth = g2 if g1 == fl else g1
                    if oth not in feet and oth in robot_geoms: stats["nonfoot"] = True
                pg = g1 if g1 in pen_g else (g2 if g2 in pen_g else None)
                if pg is not None:
                    oth = g2 if pg == g1 else g1
                    if oth == paper:
                        fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); Fn += fv[0]; cps.append((fv[0], c.pos.copy()))
                    elif int(m.geom_bodyid[oth]) in hand_bodies: pass
                    elif lifted: stats["pen_other"] = True; stats.setdefault("pen_other_what", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, oth))
                if lifted and (paper in (g1, g2) or tbl in (g1, g2)):
                    oth = g2 if g1 in (paper, tbl) else g1
                    if int(m.geom_bodyid[oth]) in hand_bodies: stats["hand_paper"] = True
            fz_prev = fz; stats["upright_min"] = min(stats["upright_min"], float(d.xmat[tb][8]))
            if not lifted and t > t_lift1: lifted = True
            if rel0 is not None:
                R = d.xmat[hb].reshape(3, 3); pt = d.xpos[ob] - d.xmat[ob].reshape(3, 3)[:, 2]*TIP_C
                slip = max(slip, float(np.linalg.norm(R.T @ (pt - d.xpos[hb]) - rel0)))
            if st.get("cur") is not None:
                k_, sx = st["cur"]; Fw = st.get("wF", 0.0)/max(st.get("wN", 1), 1); cp = (st["wP"]/st["wF"]) if st.get("wF", 0.0) > 1e-6 else None
                draw_log[k_].append((t, sx, Fw, None if cp is None else cp.tolist(), st["Ff"]))
            st["wF"] = 0.0; st["wP"] = np.zeros(3); st["wN"] = 0
            if record and s % REC_EVERY == 0: trace.append(d.qpos.copy())
            if st.get("cur") is not None and s % 100 == 0:     # lowest hand point above the sheet while drawing (every 0.1 s)
                st["clear_min"] = min(st.get("clear_min", 1.0), lowest_hand_z(m, d, d.qpos[arm_q], {n: d.qpos[q_] for n, q_ in zip(FJ, fq)}) - (TOP + PAPER_T))
            if DBG and any(abs(t - x) < 2.5*dt for x in DBG):
                hc = []
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    if c.geom1 in pen_g or c.geom2 in pen_g:
                        o_ = c.geom2 if c.geom1 in pen_g else c.geom1; fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv)
                        hc.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[o_])).replace("right_hand_", ""), round(float(fv[0]), 2)))
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    if tbl in (c.geom1, c.geom2) or paper in (c.geom1, c.geom2) or c.geom1 in holder or c.geom2 in holder:
                        o_ = c.geom2 if c.geom1 in ({tbl, paper} | holder) else c.geom1; hc.append(("T:" + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[o_])) or "")))
                R = d.xmat[hb].reshape(3, 3); cw = d.xpos[hb] + R @ plan["c_h"]
                if st.get("tip_loc") is not None:
                    Ma = np.zeros(m.nv); mujoco.mj_mulM(m, d, Ma, d.qacc); r_ = d.qfrc_bias[arm_d] - d.qfrc_actuator[arm_d] - d.qfrc_passive[arm_d]
                    allc = []
                    for ci in range(d.ncon):
                        c = d.contact[ci]; n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1])) or "w"; n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2])) or "w"
                        if "right" in n1 + n2 and "ankle" not in n1 + n2: fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); allc.append((n1, n2, round(float(fv[0]), 2)))
                    print("DBG allc", allc, "efc types", sorted(set(int(x) for x in d.efc_type[:d.nefc])), flush=True)
                    print("DBG F r", np.round(r_, 2), "constr", np.round(d.qfrc_constraint[arm_d], 2), "Mqacc", np.round(Ma[arm_d], 2), "applied", np.round(d.qfrc_applied[arm_d], 2), "Fest_raw", round(F_est(), 2), flush=True)
                print(f"DBG qdarm {np.round(d.qvel[arm_d], 4)} Fest {st['Ff']:.2f}", flush=True)
                print(f"DBG qarm {np.round(d.qpos[arm_q], 2)} cmd {np.round(d.ctrl[arm_a], 2)} base {np.round(d.qpos[:7], 3)} dq_nonarm {np.round((d.qpos - S['q_settled'])[7:], 2)}", flush=True)
                Rh_ = d.xmat[hb].reshape(3, 3); print(f"DBG pen-in-hand axis {np.round(Rh_.T @ d.xmat[ob].reshape(3, 3)[:, 2], 3)} pos {np.round(1000*Rh_.T @ (d.xpos[ob] - d.xpos[hb]), 1)} u_w {np.round(Rh_ @ plan['u'], 2)} down_w {np.round(Rh_ @ plan['down'], 2)}", flush=True)
                print(f"DBG t {t:.2f} pen {np.round(d.xpos[ob], 4)} axis {np.round(d.xmat[ob].reshape(3, 3)[:, 2], 3)} c {np.round(cw, 4)} fq {np.round(d.qpos[fq], 2)} contacts {hc}", flush=True)
    # ---- metrics
    def score(k_):
        rows = [r for r in draw_log[k_] if r is not None]
        if not rows: return dict(n=0, rms_mm=None, ok=False)
        F = np.array([r[2] for r in rows]); cps = [np.array(r[3]) for r in rows if r[3] is not None]
        band = float(np.mean((F >= F_LO) & (F <= F_HI))); contact = float(np.mean(F > 1e-6))
        if k_ == 0:
            dv = (lb - la)/np.linalg.norm(lb - la); nv = np.array([-dv[1], dv[0]])
            err = np.array([abs((p[:2] - la) @ nv) for p in cps]); sp = np.array([(p[:2] - la) @ dv for p in cps])
            cover = float((min(sp.max(), np.linalg.norm(lb - la)) - max(sp.min(), 0.0))/np.linalg.norm(lb - la)) if len(sp) else 0.0
            # ends: the beyond-segment part counts as error too
            err = np.array([np.hypot(e_, max(0.0, -s_, s_ - np.linalg.norm(lb - la))) for e_, s_ in zip(err, sp)])
        elif SHAPE == "square":
            es = [square_err(cc, p) for p in cps]; err = np.array([e_ for e_, _ in es])
            bins = np.unique(np.floor(np.array([u_ for _, u_ in es])*72)); cover = float(len(bins)/72)
        else:
            err = np.array([abs(np.linalg.norm(p[:2] - cc) - cr) for p in cps])
            ang = np.array([np.arctan2(p[1] - cc[1], p[0] - cc[0]) for p in cps]); bins = np.unique(np.floor((ang + np.pi)/np.radians(5)))
            cover = float(len(bins)/72)
        Fest = np.array([r[4] for r in rows])
        return dict(n=len(rows), rms_mm=round(1000*float(np.sqrt(np.mean(err**2))), 3) if len(err) else None, max_mm=round(1000*float(err.max()), 2) if len(err) else None,
                    coverage=round(cover, 3), force_band=round(band, 3), contact_frac=round(contact, 3), F_mean=round(float(F.mean()), 2), F_min=round(float(F.min()), 2),
                    F_max=round(float(F.max()), 2), F_p05=round(float(np.percentile(F, 5)), 2), F_p95=round(float(np.percentile(F, 95)), 2),
                    Fest_err_rms=round(float(np.sqrt(np.mean((Fest - F)**2))), 3),
                    ok=bool(len(err) and np.sqrt(np.mean(err**2)) <= 0.002 and err.max() <= 0.005 and cover >= 0.95 and band >= 0.90 and contact >= 0.98))
    line = score(0); circ = score(1)
    z_pen = float(d.xpos[ob][2]); held = bool(z_pen > TOP + 0.05 and slip < SLIP_MAX)
    balanced = (not stats["nonfoot"]) and stats["upright_min"] > 0.85
    ok = bool(line["ok"] and circ["ok"] and held and balanced and not stats["pen_other"] and not stats["hand_paper"])
    reasons = [r for r, bad in (("line", not line["ok"]), ("circle", not circ["ok"]), ("pen_not_held", not held), ("balance", not balanced),
                                ("pen_touched_other", stats["pen_other"]), ("hand_touched_paper", stats["hand_paper"])) if bad]
    def c_(sc): return 1.0 if sc["rms_mm"] is None else (min(sc["rms_mm"], 10)/2 + max(0, 0.9 - sc["force_band"])*5 + max(0, 0.95 - sc["coverage"])*5 + max(0, 0.98 - sc["contact_frac"])*5)
    cost = c_(line) + c_(circ) + (0 if held else 5) + (0 if balanced else 3) + (1 if stats["pen_other"] else 0) + (1 if stats["hand_paper"] else 0)
    res = dict(ok=ok, reasons=reasons, cost=round(float(cost), 4), line=line, circle=circ, slip_mm=round(1000*slip, 2), held=held, balanced=balanced,
               upright_min=round(stats["upright_min"], 3), pen_other=stats.get("pen_other_what"), hand_paper=stats["hand_paper"], grip_frac=round(frac, 3),
               hand_clear_min_mm=round(1000*st.get("clear_min", 1.0), 1), ik_err_mm={k: round(1000*v[0], 1) for k, v in ik_e.items()}, tip_loc_mm=None if st["tip_loc"] is None else np.round(1000*st["tip_loc"], 1).tolist(), dt=dt)
    res["reflex"] = RX.summary()
    if record: res["trace"] = np.array(trace); res["draw_log"] = draw_log
    if record: res["reflex_trace"] = RX.trace
    if verbose: print({k: v for k, v in res.items() if k not in ("trace", "draw_log")}, flush=True)
    return res


def run_one(z, dt, pert=None, record=False, verbose=False):
    pert = pert or {}; S = plant(dt, {k: pert[k] for k in ("hx", "hy", "paper_dz") if k in pert}); m = S["m"]
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj"); gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    m.body_mass[ob] *= pert.get("mass", 1.0); m.body_inertia[ob] *= pert.get("mass", 1.0)
    for g in ("obj_geom", "pen_tip"): m.geom_friction[gid(g)][0] = CONTACT["friction"][0]*pert.get("mu", 1.0)
    m.geom_friction[gid("paper")][0] = PAPER_CONTACT["friction"][0]*pert.get("mu_p", 1.0)
    return rollout(S, load_plan(), z, record=record, verbose=verbose)


def _eval(args):
    z, dt, pert, seed = args
    if seed is not None: os.environ["H2_SEED"] = str(seed)
    try: return run_one(z, dt, pert)
    except Exception as ex:
        import traceback; return dict(ok=False, reasons=[f"error {ex}", traceback.format_exc()[-400:]], cost=20.0)


def validate(z, workers=5, seeds=(None,), tag="validation"):
    from multiprocessing import Pool
    keys = ["nominal"] + list(PERTS); jobs = [(z, dt, (PERTS[k] if k != "nominal" else None), sd) for sd in seeds for dt in (0.001, 0.0005) for k in keys]
    with Pool(workers, maxtasksperchild=1) as pool: R = pool.map(_eval, jobs, chunksize=1)
    rows = {}; i = 0
    for sd in seeds:
        for dt in (0.001, 0.0005):
            for k in keys: rows[f"{k}@{dt*1000:g}ms" + ("" if sd is None else f"#s{sd}")] = R[i]; i += 1
    summ = {}
    for sd in seeds:
        sfx = "" if sd is None else f"#s{sd}"
        nom = rows[f"nominal@1ms{sfx}"]["ok"] and rows[f"nominal@0.5ms{sfx}"]["ok"]
        rob = sum(rows[f"{k}@1ms{sfx}"]["ok"] and rows[f"{k}@0.5ms{sfx}"]["ok"] for k in PERTS)
        summ[str(sd)] = dict(valid_both_dt=bool(nom), robust_pass=int(rob), robust=bool(nom and rob >= 3))
    out = dict(z=list(map(float, z)), summary=summ, rows=rows)
    json.dump(out, open(f"{OUT}/{tag}.json", "w"), indent=1, default=float); return out


def search(iters=10, seed=1, workers=5, pop=8, sigma=0.4, x0=None):
    import cma
    from multiprocessing import Pool
    log = open(f"{OUT}/search_s{seed}.log", "a")
    es = cma.CMAEvolutionStrategy(np.zeros(NZ) if x0 is None else np.asarray(x0, float), sigma, dict(seed=seed, popsize=pop, bounds=[-2.0, 2.0], verbose=-9))
    TR = [None, dict(hx=0.006, hy=0.006, mass=1.15, mu=0.85, mu_p=1.2, paper_dz=0.0015), dict(hx=-0.006, hy=-0.006, mass=0.9, mu=0.85, mu_p=1.25, paper_dz=0.0005)]
    best = (1e9, None, None); t0 = time.time()
    with Pool(workers, maxtasksperchild=1) as pool:
        for it in range(iters):
            X = es.ask(); jobs = [(x, 0.001, c, 0) for x in X for c in TR]; RR = pool.map(_eval, jobs, chunksize=1); nc = len(TR); F = []
            for i_ in range(len(X)):
                rs = RR[i_*nc:(i_ + 1)*nc]; F.append(float(np.mean([r["cost"] for r in rs]) + 0.5*max(r["cost"] for r in rs)))
                if F[-1] < best[0]: best = (F[-1], X[i_].tolist(), [{k: r.get(k) for k in ("ok", "reasons", "line", "circle", "slip_mm")} for r in rs])
            es.tell(X, F)
            msg = f"it {it} best {best[0]:.4f} gen-best {min(F):.4f} ({time.time() - t0:.0f} s) {json.dumps(best[2], default=float)[:600]}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            json.dump(dict(seed=seed, it=it, best_cost=best[0], z=best[1], res=best[2]), open(f"{OUT}/search_s{seed}_best.json", "w"), indent=1, default=float)
    return best


def crosstrack_budget(write=True):
    """POST-HOC (written after the measured accuracy refuted the pre-registered 0.4 mm budget; not a prediction).
    The committed budget added along-track terms (drag, delay-model error) as if they were cross-track. Here each term is
    projected onto the path normal n at every path point through the full 3x3 tip compliance C (servo law), same plan,
    same constants, nothing fitted:
      drag      n . C (mu_p F_REF t)          drag acts along the tangent t; only the C coupling reaches n
      tilt      n . C e_z (0.5 N)             force swing along z, coupled sideways by C
      lead      line 0; circle (0.25 V tau)^2 / 2R   along-track delay error becomes cross-track only through curvature
      curvature line 0; circle (V tau)^2 / 2R
    Drag is a steady deflection seen by the encoders; the xy loop corrects it, so the drag row is an uncorrected bound."""
    m = mujoco.MjModel.from_xml_path(scene()); jid, bid = PP._ids(m); plan = load_plan()
    S_ = plant(0.001); d = mujoco.MjData(m); d.qpos[:] = S_["q_settled"]
    jfq = {n: int(m.jnt_qposadr[jid(n)]) for n in FJ}
    for n, v in plan["q"].items(): d.qpos[jfq[n]] = v
    mujoco.mj_forward(m, d)
    R = np.asarray(plan["R_draw"]); da = [int(m.jnt_dofadr[jid(n)]) for n in ARM]; qa = [int(m.jnt_qposadr[jid(n)]) for n in ARM]
    hb = bid("right_wrist_yaw_link"); mu_p = PAPER_CONTACT["friction"][0]; tau_s = 2.0/OMEGA_ARM + LAG
    (a, b), (cc, r) = shapes(); warm = np.asarray(plan["q_draw_c"]); rows = {"line": [], "circle": []}
    pts = [("line", a + (b - a)*x, np.array([0.0, 1.0])) for x in np.linspace(0, 1, 5)]
    pts += [("circle", cc + r*np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])) for t in np.linspace(0, 2*np.pi, 12, endpoint=False)]
    for shape, p2, t2 in pts:
        qd, e = pose_for_tip(m, d, plan, R, np.array([p2[0], p2[1], TOP + PAPER_T + TIP_R]), warm); warm = qd
        d.qpos[qa] = qd; mujoco.mj_forward(m, d); Minv = np.linalg.inv(_fullM(m, d))
        kp = np.array([OMEGA_ARM**2/Minv[i, i] for i in da])
        ptip = d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ tip_local(plan); jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, ptip, hb)
        C = jp[:, da] @ np.diag(1/kp) @ jp[:, da].T
        t = np.array([t2[0], t2[1], 0.0]); n = np.array([t2[1], -t2[0], 0.0])
        circ = shape == "circle"
        terms = dict(drag=1000*abs(n @ C @ (mu_p*F_REF*t)), tilt=1000*abs(n @ C @ np.array([0, 0, 0.5])),
                     lead=1000*(0.25*V_DRAW*tau_s)**2/(2*CIRC_R) if circ else 0.0,
                     curvature=1000*(V_DRAW*tau_s)**2/(2*CIRC_R) if circ else 0.0,
                     drag_along_bound=1000*abs(t @ C @ (mu_p*F_REF*t)), ik_res_mm=1000*float(np.ravel(e)[0]))
        rows[shape].append(terms)
    out = {}
    for k, L in rows.items():
        tot = [np.sqrt(sum(r[x]**2 for x in ("drag", "tilt", "lead", "curvature"))) for r in L]
        out[k] = dict(rms_mm=round(float(np.sqrt(np.mean(np.square(tot)))), 3),
                      terms_rms_mm={x: round(float(np.sqrt(np.mean([r[x]**2 for r in L]))), 4) for x in L[0]})
    out["note"] = "post-hoc cross-track projection of the committed budget terms; NOT the pre-registered prediction (0.4 mm, 0.3-1)"
    if write: json.dump(out, open(f"{OUT}/crosstrack_budget_posthoc.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "predict"
    if cmd == "predict": predict()
    elif cmd == "xtrack": print(json.dumps(crosstrack_budget(), indent=1))
    elif cmd == "smoke":
        dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.001; t = time.time()
        S = plant(dt); rep = PP.ratings_report(S); print("ratings", {k: v for k, v in rep.items()}, flush=True)
        z_ = json.loads(os.environ["H4_Z"]) if os.environ.get("H4_Z") else None
        r = rollout(S, load_plan(), z_, verbose=True); print(f"{time.time() - t:.0f} s")
    elif cmd == "validate":
        z = json.load(open(sys.argv[2]))["z"] if len(sys.argv) > 2 else np.zeros(NZ).tolist()
        seeds = tuple(int(s) for s in os.environ.get("H4_SEEDS", "").split(",") if s) or (None,)
        v = validate(z, workers=int(os.environ.get("H4_WORKERS", "5")), seeds=seeds, tag=os.environ.get("H4_TAG", "validation"))
        print(json.dumps(v["summary"])); print({k: (r["ok"], r["reasons"][:3], (r.get("line") or {}).get("rms_mm"), (r.get("circle") or {}).get("rms_mm")) for k, r in v["rows"].items()})
    elif cmd == "search":
        it = int(sys.argv[2]) if len(sys.argv) > 2 else 10; sd = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        x0 = json.load(open(os.environ["H4_X0"]))["z"] if os.environ.get("H4_X0") else None
        b = search(it, sd, workers=int(os.environ.get("H4_WORKERS", "5")), x0=x0); print("BEST", b[0], b[1])
