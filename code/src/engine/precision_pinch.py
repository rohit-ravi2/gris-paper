"""H2 PRECISION PINCH (2026-10-20): stock G1 + Dex3 hand (G1H, standing, balance controller on the legs) picks small objects
off a table with FINGERTIP grasps held by contact friction only (no weld anywhere in the scene), lifts 10 cm, holds 3 s,
shakes the wrist (0.2 rad pitch at 2 Hz) and must keep the object with < 5 mm slip in the palm frame.

Construction (one for every object; nothing tuned per object):
  hand spec + object  ->  grasp type + pad points + finger joint aperture family (synth)  ->  force prediction through the
  fingertip Jacobians and the declared joint ratings (predict)  ->  arm IK pre-shape / descend / close / lift (scaffold)
  ->  CMA search over 7 shared parameters on the true contact dynamics at 1 ms  ->  hard gates at 1 ms AND 0.5 ms on fresh
  plants, nominal + 4 perturbations.
CONTACT CONTRACT (identical across objects, set on the OBJECT geoms with priority 2 so it governs every contact the object
makes, hand and table alike): condim 4 (soft-finger: sliding + torsional friction), friction 0.8 / torsional 0.003 m
(elastomer pad on plastic/metal; 3 mm patch), solref (0.004, 1) (timeconst >= 4 dt at 1 ms, >= 8 dt at 0.5 ms: the same
contact law at both timesteps, never clamped), solimp (0.95, 0.99, 0.001).
usage: precision_pinch.py predict | search <obj> [iters] [seed] | validate <obj> <z json> | smoke <obj>"""
import sys, os, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import branch_i as BI, throw as T, balance as B_
from engine import core, world as W

OUT = f"{core.RES}/hands/H2_precision_pinch"
import bodyspec as _BS                           # noqa: E402  (2026-11-23: G1H names/workspace from spec/bodies/g1h.yaml)
from bodyspec import scene_cache as _SC          # noqa: E402
_G1H = _BS.get("G1H"); _DEX = _G1H.effector("right_hand")
TOP = float(_G1H.effect_targets["table_top_z"])  # table top (m), the counter height used by the earlier G1H pick/wipe scenes
TABLE_DX = 0.0                                  # table shift along x in the robot frame (walk-to stance error; 0 = every stored scene)
TABLE_DY = 0.0                                  # table shift along y in the robot frame: the robot standing at another place along the table (task_ir RESTAND)
TABLE_HY = 0.30                                 # table half length along y (wide world, engine.task_wide: 0.60); scene hash unchanged at 0.30
TABLE_CY = 0.0                                  # table centre offset along y in the table frame (wide world); scene hash unchanged at 0
EXTRA_TABLES = []                                # corner world (engine.task_corner): further static table tops in the ROBOT frame, each
                                                 # dict(pos=[x, y], half=[hx, hy], yaw=rad); empty = every existing scene and hash unchanged
# HAND SIDE (2026-11-20, v1.0.1 dev): PINCH_SIDE=left runs every pinch path with the LEFT arm and Dex3 hand, mirrored across the robot's
# sagittal plane (object spot and table centre at +y). Fixed at import: a process serves one side (engine.wide_iso runs each step in its own
# child, so one task can use both). Unset/right: every name, spot, scene hash and plan file is exactly as before.
SIDE = os.environ.get("PINCH_SIDE", "right")
assert SIDE in ("right", "left"), SIDE
MIRROR = -1.0 if SIDE == "left" else 1.0        # y sign of every right-hand geometry constant
# STACKED STARTS (2026-11-23, opt-in PINCH_STACK_DECOR=1): equal boxes stacked exactly aligned are a MuJoCo box-box degeneracy; at dt
# 1e-3 such a column can collapse within 0.02 s from floating-point-scale differences (raised probe cube25 level 3: 5 of 5 on rohit-pc, 0
# of 5 on the Mac, same code). Each box that carries another box and has no measured yaw is yawed +-STACK_DECOR_DEG, alternating up the
# column; the object is untouched. Off: every scene file and hash unchanged.
STACK_DECOR = os.environ.get("PINCH_STACK_DECOR") == "1"
STACK_DECOR_DEG = 0.5


def side(n):
    """A right-hand body/joint name on the active side."""
    return n.replace("right_", SIDE + "_", 1) if SIDE != "right" else n


HAND = side(_DEX["body_prefix"])
OBJ_XY = (float(_G1H.effect_targets["nominal_object_xy"][0]), float(_G1H.effect_targets["nominal_object_xy"][1])*MIRROR)                   # object centre on the table (pelvis frame at the origin, robot faces +x); left: mirrored
CONTACT = dict(condim=4, friction=(0.8, 0.003, 0.0001), solref=(0.004, 1.0), solimp=(0.99, 0.999, 0.001, 0.5, 2.0), priority=2)
TABLE_CONTACT = dict(solref=(0.004, 1.0), solimp=(0.99, 0.999, 0.001, 0.5, 2.0))
# noslip post-solve (Coulomb friction cone enforced exactly, no soft-contact creep): the pyramidal soft cone lets a pinched
# pen creep down the pads at ~2 mm/s until the wedge angle runs away (dropped after 1.3 s of hold at 6 N grip, 40x the
# weight); elliptic impratio 10 halves it, noslip 10 removes it. One global setting for every object and both dt.
NOSLIP = int(os.environ.get("H2_NOSLIP", "10"))
# collision: MuJoCo's native GJK/EPA convex collider with multi-contact (mjENBL_NATIVECCD | mjENBL_MULTICCD). The default
# libccd MPR contact between a cylinder and the table box takes its normal along the centre-to-centre line, so a disc resting
# 8 mm from the table edge is thrown off the table within 0.5 s with nothing touching it; native+multi rests it flat (5
# contacts, 0.1 mm sink, 0.0 mm drift). One global setting for every object and both dt (cubes and pen re-validated under it).
CCD = os.environ.get("H2_CCD", "native+multi")
# frame of the searched grasp-centre offset: "object" (rotated with the perceived object yaw; the construction since
# 2026-10-20 22:00) or "world" (the original; a yawed pen then saw its offset swing across the opposition axis)
OFFSET_FRAME = os.environ.get("H2_OFFSET_FRAME", "object")
# proprioceptive sag correction before closing (joint encoders -> FK of the planned contact point; the arm servo sags 1-6 mm
# depending on the reach, against ~1 mm of fingertip-table clearance for the pen): 2 corrections of <= 4 mm, then close
# grip torque: "rated" = every finger joint at its declared MJCF rating (the spec's capacity; force is never the limit, so the
# grasp keeps the full slip margin for the shake), not a searched fraction that the cost drove down (pen 0.36 -> dropped in
# the V3 shake); "search" = the original frac = 0.6 + 0.4 z (kept for reproducing the pre-repair results)
GRIP = os.environ.get("H2_GRIP", "search")
def grip_frac(zk): return 1.0 if GRIP == "rated" else float(np.clip(0.6 + 0.4*zk, 0.15, 1.0))
PRECLEAR = os.environ.get("H2_PRECLEAR", "0") == "1"
REACHSCAN = os.environ.get("H2_REACHSCAN", "0") == "1"
SAGCORR = os.environ.get("H2_SAGCORR", "0") == "1"   # OFF: tried on the pen (P1/P3), the "sag" is the open tips resting on the table, so the correction just presses them in
# hand_track discriminator. Empty keeps the frozen rollout. "guard" stops the descent at the first
# hand-object or hand-table contact and holds that arm pose through the lift. "pad" does not use
# that descent latch: phase 1 nested the two, and the cube and the cylinder never took a pad step.
# Once the open-loop descent has finished, pad steps the live pad midpoint down 4 mm at a time,
# holds each command, and stops if that seek itself makes contact. z stays 0. No per-object offset.
# The hold is required: the schedule rewrites the arm target every 2 ms, and a single tick never
# gets through the 10 ms actuator lag. Steps start at t_desc so the 12-step cap is the residual,
# not the 12 cm approach.
TRACK = os.environ.get("H2_TRACK", "")
ARM_FF = os.environ.get("H2_ARM_FF", "0") == "1"
BODY_IK = os.environ.get("H2_BODY_IK", "0") == "1"
PRESHAPE = os.environ.get("H2_PRESHAPE", "fixed")   # "clear": open only as wide as the full-hand geometry clears, at the grasp pose; "clear10": the same but never wider than the default 10 mm   # re-solve the arm IK on the body as it stands, every 0.2 s of the descent   # arm gravity/bias feedforward (off reproduces every earlier card)
# Named constructions. pinch_v1 is the pre-loop construction every card before 2026-10-25 used (and stays the default, so
# they replay exactly). pinch_v2 is the one the research loop froze on dev and tested on sealed draws (results/lab/REPORT.md):
# fingers at their declared rating, arm IK re-solved on the body as it stands during the descent, and the pre-shape opening
# chosen from the full-hand clearance at the grasp pose. No per-object setting in either.
CONSTRUCTIONS = {
    "pinch_v1": dict(GRIP="search", TRACK="", BODY_IK=False, PRESHAPE="fixed", ARM_FF=False),
    "pinch_v2": dict(GRIP="rated", TRACK="", BODY_IK=True, PRESHAPE="clear", ARM_FF=False),
    # pinch_v2_1: as pinch_v2, but when no opening clears the hand at the grasp pose, the default opening is kept
    # (sealed_v3: the least-bad 1 mm opening landed on the block top on 2 of 10 draws).
    "pinch_v2_1": dict(GRIP="rated", TRACK="", BODY_IK=True, PRESHAPE="clear_fb", ARM_FF=False),
}


def use_construction(name):
    """Set the module switches to a named construction (call before run_one / rollout)."""
    for k, v in CONSTRUCTIONS[name].items():
        globals()[k] = v
    return name


if os.environ.get("H2_CONSTRUCTION"):
    use_construction(os.environ["H2_CONSTRUCTION"])
REC_EVERY = int(os.environ.get("H2_REC_EVERY", "20"))   # record stride in steps (render captures use a denser one)
PLANT_LAG = None   # W4 sim-uncertainty hook: the plant's target lag only (None = LAG)
LAG = 0.010                                     # first-order actuator lag on every commanded target (s)
OMEGA_ARM = 120.0                               # arm servo natural frequency (rad/s), the J27 grasp-lab value
FINGER_KP = 500.0                               # Dex3 finger position servo as the stock model declares it (kp 500, dampratio 1)
SHAKE = dict(amp=0.2, f=2.0, T=2.0)             # wrist pitch 0.2 rad at 2 Hz for 2 s (4 cycles)
LIFT = 0.10; HOLD = 3.0; SLIP_MAX = 0.005
ARM = [side(n) for n in _DEX["arm_chain"]]
FJ = [side(n) for n in _DEX["closing_joints"]]
# objects: kind, half sizes, mass; 'h' = height on the table; opposition across world x
OBJECTS = {
    "cube2": dict(kind="box", size=(0.01, 0.01, 0.01), mass=0.020, h=0.02, width=0.02),
    "cube3": dict(kind="box", size=(0.015, 0.015, 0.015), mass=0.060, h=0.03, width=0.03),
    "disc": dict(kind="cylinder", size=(0.0125, 0.0015, 0), mass=0.008, h=0.003, width=0.025),
    # pen as a CAPSULE (1 cm x 14 cm overall): MuJoCo's cylinder-on-box contact does not rest a cylinder lying on its side
    # (it rolled off the table during the plant settle; isolated test: a cylinder falls through/off, a capsule rests at 1 and 0.5 ms)
    "pen": dict(kind="capsule", size=(0.005, 0.065, 0), mass=0.015, h=0.010, width=0.010, axis="y"),
    # stacking (2026-11-12): the 3 cm cube with a free 4 cm base cube 12 cm toward the body's centreline, to be set down on top of it
    "cube3_stack": dict(kind="box", size=(0.015, 0.015, 0.015), mass=0.060, h=0.03, width=0.03, extras=[dict(kind="box", size=(0.02, 0.02, 0.02), mass=0.120, dxy=(0.0, 0.12))]),
}
G = 9.80665


# ------------------------------------------------------------------------------------------------ scene
def stack_decor(o):
    """Extra yaw (rad) per extra of object entry o (PINCH_STACK_DECOR): +-STACK_DECOR_DEG on each box extra with no measured yaw that
    carries another box (its top within 2 mm of that box's bottom, centres within its half width), the sign alternating with its level
    in the column (the boxes under it); 0 elsewhere."""
    a = np.deg2rad(STACK_DECOR_DEG); ex = o.get("extras", [])
    box = [dict(xy=np.asarray(e["dxy"], float), half=float(e["size"][0]), lo=e.get("z", e["size"][2]) - e["size"][2], hi=e.get("z", e["size"][2]) + e["size"][2], kind=e["kind"]) for e in ex]
    top = dict(xy=np.zeros(2), half=float(o["size"][0]), lo=o.get("z0", 0.0), hi=o.get("z0", 0.0) + o["h"], kind=o["kind"])
    on = lambda u, l: u["kind"] == l["kind"] == "box" and abs(u["lo"] - l["hi"]) < 0.002 and float(np.linalg.norm(u["xy"] - l["xy"])) < min(u["half"], l["half"])
    out = []
    for i, b in enumerate(box):
        if "yaw" in ex[i] or b["kind"] != "box" or not any(on(u, b) for u in box[:i] + box[i + 1:] + [top]): out.append(0.0); continue
        lvl = sum(1 for c in box if c is not b and c["hi"] <= b["lo"] + 0.002 and float(np.linalg.norm(c["xy"] - b["xy"])) < max(c["half"], b["half"]))
        out.append(a if lvl % 2 == 0 else -a)
    return out


def scene(name, pert=None):
    """MJCF next to the G1H assets: stock scene + massless table + the object (free joint, NO equality constraints)."""
    o = OBJECTS[name]; pert = pert or {}
    dx, dy, yaw = pert.get("dx", 0.0), pert.get("dy", 0.0), pert.get("yaw", 0.0)
    dd = dict(v=1, o=o, name=name, c=CONTACT, t=TABLE_CONTACT, top=TOP, xy=OBJ_XY, dx=dx, dy=dy, yaw=yaw)
    if TABLE_DY: dd["tdy"] = round(float(TABLE_DY), 4)          # only when shifted, so every existing scene keeps its hash
    if TABLE_DX: dd["tdx"] = round(float(TABLE_DX), 4)          # walk-to: measured stance error along x
    if TABLE_HY != 0.30: dd["thy"] = round(float(TABLE_HY), 4)   # wide world only
    if TABLE_CY: dd["tcy"] = round(float(TABLE_CY), 4)
    if SIDE != "right": dd["side"] = SIDE                         # left-hand scenes only; right-hand hashes unchanged
    decor = stack_decor(o) if STACK_DECOR else [0.0]*len(o.get("extras", []))
    if any(decor): dd["sd"] = STACK_DECOR_DEG                   # only when something is yawed, so every other scene keeps its hash
    if EXTRA_TABLES: dd["xt"] = [[round(float(v), 4) for v in (t["pos"][0], t["pos"][1], t["half"][0], t["half"][1], t.get("yaw", 0.0))] for t in EXTRA_TABLES]
    desc = json.dumps(dd, sort_keys=True)
    path = f"{_SC.scene_dir_for(W.SCENE_DIRS['G1H'], _G1H)}/scene_h2pinch_{hashlib.sha256(desc.encode()).hexdigest()[:10]}.xml"
    if os.path.exists(path): return path
    spec = mujoco.MjSpec.from_file(W.BASE["G1H"])
    if os.path.dirname(path) != W.SCENE_DIRS["G1H"]: _SC.absolutize(spec, W.BASE["G1H"])   # cache dir (opt-in): absolute asset paths
    if SIDE == "left":          # the stock model has a right_palm site only; the left one mirrors it (same local pose on the mirrored wrist)
        (spec.body if hasattr(spec, "body") else spec.find_body)("left_wrist_yaw_link").add_site(name="left_palm", pos=[0.08, 0.0, 0.0], size=[0.01, 0.01, 0.01])      # mujoco 3.2.7: find_body only
    b = spec.worldbody.add_body(name="table", pos=[0.45 + TABLE_DX, -0.15*MIRROR + TABLE_DY + TABLE_CY, TOP - 0.02])
    g = b.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.20, TABLE_HY, 0.02], mass=0.0, rgba=[0.6, 0.45, 0.3, 1])
    g.solref = list(TABLE_CONTACT["solref"]); g.solimp = list(TABLE_CONTACT["solimp"])
    for i_t, t_ in enumerate(EXTRA_TABLES):          # corner world: the other table(s), same height and contact as the main one
        qt = np.zeros(4); mujoco.mju_axisAngle2Quat(qt, [0, 0, 1], float(t_.get("yaw", 0.0)))
        bt = spec.worldbody.add_body(name=f"table_x{i_t}", pos=[float(t_["pos"][0]), float(t_["pos"][1]), TOP - 0.02], quat=qt.tolist())
        gt = bt.add_geom(name=f"table_top_x{i_t}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[float(t_["half"][0]), float(t_["half"][1]), 0.02], mass=0.0, rgba=[0.6, 0.45, 0.3, 1])
        gt.solref = list(TABLE_CONTACT["solref"]); gt.solimp = list(TABLE_CONTACT["solimp"])
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, [0, 0, 1], yaw); q0_yaw = q.copy()
    if o.get("axis") == "y":                         # pen lying on its side, axis along world y (cylinder z -> world y), then yaw
        q2 = np.zeros(4); mujoco.mju_axisAngle2Quat(q2, [1, 0, 0], np.pi/2); qq = np.zeros(4); mujoco.mju_mulQuat(qq, q, q2); q = qq
    pos = [OBJ_XY[0] + dx, OBJ_XY[1] + dy, TOP + o.get("z0", 0.0) + o["h"]/2 + 1e-4]      # z0 (2026-11-20, rearrangement): the object starts on a support this high (an extra under it); absent = on the table
    ob = spec.worldbody.add_body(name="obj", pos=pos, quat=q.tolist()); ob.add_freejoint(name="obj_free")
    KIND = dict(box=mujoco.mjtGeom.mjGEOM_BOX, cylinder=mujoco.mjtGeom.mjGEOM_CYLINDER, capsule=mujoco.mjtGeom.mjGEOM_CAPSULE, sphere=mujoco.mjtGeom.mjGEOM_SPHERE)
    # H5a plumbing (geometry description only): optional extra rigid parts of the object ("parts": kind, size, pos in the object
    # frame, mass share) and static fixtures on the table placed in the object's frame ("fixture": boxes, e.g. a slot). Every
    # object geom carries the one contact contract. Objects without these keys build exactly as before.
    parts = [dict(kind=o["kind"], size=o["size"], pos=(0, 0, 0), mass=o["mass"])] if "parts" not in o else o["parts"]
    for i, pt in enumerate(parts):
        g = ob.add_geom(name="obj_geom" if i == 0 else f"obj_geom_{i}", type=KIND[pt["kind"]], size=list(pt["size"]), mass=pt["mass"], rgba=[0.9, 0.3, 0.2, 1])
        if i or "parts" in o: g.pos = list(pt["pos"])
        g.condim = CONTACT["condim"]; g.friction = list(CONTACT["friction"]); g.solref = list(CONTACT["solref"]); g.solimp = list(CONTACT["solimp"]); g.priority = CONTACT["priority"]
    if o.get("fixture"):
        fx = spec.worldbody.add_body(name="fixture", pos=[OBJ_XY[0] + dx, OBJ_XY[1] + dy, TOP], quat=q0_yaw.tolist())
        for i, f in enumerate(o["fixture"]):
            gf = fx.add_geom(name=f"fixture_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(f["size"]), pos=list(f["pos"]), rgba=[0.45, 0.45, 0.5, 1])
            gf.solref = list(TABLE_CONTACT["solref"]); gf.solimp = list(TABLE_CONTACT["solimp"])
    extra_q = []
    for i, ex in enumerate(o.get("extras", [])):      # 2026-11-12: further FREE bodies on the table (a base cube to stack on), placed relative to the object
        pe = [OBJ_XY[0] + dx + ex["dxy"][0], OBJ_XY[1] + dy + ex["dxy"][1], TOP + ex.get("z", ex["size"][2]) + 1e-4]
        qe = [1.0, 0.0, 0.0, 0.0]; ye = float(ex.get("yaw") or 0.0) + decor[i]
        if ye: qq_ = np.zeros(4); mujoco.mju_axisAngle2Quat(qq_, [0, 0, 1], ye); qe = qq_.tolist()     # wide world: extras keep their measured yaw (+ the stack decorrelation)
        eb = spec.worldbody.add_body(name=f"extra_{i}", pos=pe, quat=qe); eb.add_freejoint(name=f"extra_{i}_free")
        ge = eb.add_geom(name=f"extra_{i}_geom", type=KIND[ex["kind"]], size=list(ex["size"]), mass=ex["mass"], rgba=[0.3, 0.5, 0.9, 1])
        ge.condim = CONTACT["condim"]; ge.friction = list(CONTACT["friction"]); ge.solref = list(CONTACT["solref"]); ge.solimp = list(CONTACT["solimp"]); ge.priority = CONTACT["priority"]
        extra_q += pe + list(qe)
    for k in spec.keys:
        k.qpos = list(k.qpos) + pos + q.tolist() + extra_q
        if len(k.qvel): k.qvel = list(k.qvel) + [0.0]*6*(1 + len(o.get("extras", [])))
    assert len(spec.equalities) == 0, "no welds"
    spec.compile(); open(path, "w").write(spec.to_xml()); return path


# ------------------------------------------------------------------------------------------------ hand kinematics
def jsign(m, n):
    """Sign that maps a right-hand joint angle to the same motion of the active hand's joint n: +1 on the right; on the left -1 where
    the joint's range is the right one mirrored (every z-axis finger joint), +1 where the ranges are equal (thumb_0, y axis)."""
    if SIDE == "right": return 1.0
    r = m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n.replace(SIDE + "_", "right_", 1))]
    l = m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    if np.allclose(l, r, atol=1e-3): return 1.0
    assert np.allclose(l, -r[::-1], atol=1e-3), (n, r, l)
    return -1.0


def _ids(m):
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    return jid, bid


def pad_profile(m):
    """Distal-link pad surface from the stock collision mesh (index_1 and thumb_2 share the mesh, rotated): for distance e
    from the tip, the pad-side extent f(e) and slope f'(e) in the link frame. Returns a function e -> (point, normal) in the
    LINK frame for each finger."""
    jid, bid = _ids(m); out = {}
    for fn, tip_ax, pad_ax in (("index", 0, 1), ("middle", 0, 1), ("thumb", 1, 0)):
        b = bid(f"{HAND}_{fn}_{'2' if fn == 'thumb' else '1'}_link")
        gidx = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]][0]
        mid = m.geom_dataid[gidx]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
        Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[gidx]); V = v @ Rg.reshape(3, 3).T + m.geom_pos[gidx]
        st = 1.0 if V[:, tip_ax].max() >= -V[:, tip_ax].min() else -1.0     # tip direction along tip_ax (+1 on every right-hand link; the left thumb points -y)
        L = (st*V[:, tip_ax]).max(); es = np.linspace(0.0005, 0.03, 60)
        sel = [V[(st*V[:, tip_ax] > L - e) & (np.abs(V[:, 2]) < 0.004), pad_ax] for e in es]
        fp = np.array([x.max() for x in sel]); fm = np.array([x.min() for x in sel])
        # the pad side is where the profile widens from a thin tip (1.6 mm at e 2 mm; the nail side starts at 4.3 mm): + on every right-hand
        # link and the left thumb, - on the left index and middle (their link frames are not mirror images of the right ones)
        f = fm if -fm[2] < fp[2] else fp
        sgn = 1.0 if f[-1] > 0 else -1.0
        out[fn] = dict(b=b, L=L, es=es, f=f, tip_ax=tip_ax, pad_ax=pad_ax, sgn=sgn, st=st)
    def pad(fn, e):
        P = out[fn]; fe = float(np.interp(e, P["es"], P["f"])); df = float(np.interp(e, P["es"], np.gradient(P["f"], P["es"])))
        p = np.zeros(3); p[P["tip_ax"]] = P["st"]*(P["L"] - e); p[P["pad_ax"]] = fe
        n = np.zeros(3); n[P["pad_ax"]] = P["sgn"]; n[P["tip_ax"]] = df*P["sgn"]*P["st"]; n /= np.linalg.norm(n)
        return p, n
    return out, pad


class Hand:
    """Kinematics of the right Dex3 in the hand (right_wrist_yaw_link) frame, on a private MjData."""
    def __init__(self, m):
        self.m = m; self.d = mujoco.MjData(m); jid, bid = _ids(m)
        self.qa = {n: int(m.jnt_qposadr[jid(n)]) for n in FJ}; self.dof = {n: int(m.jnt_dofadr[jid(n)]) for n in FJ}
        self.rng = {n: m.jnt_range[jid(n)].copy() for n in FJ}; self.hb = bid(side("right_wrist_yaw_link"))
        self.prof, self.padf = pad_profile(m)
        self.d.qpos[3] = 1.0
    def set(self, q):
        for n, v in q.items(): self.d.qpos[self.qa[n]] = v
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
    def pad_world(self, fn, e):
        p, n = self.padf(fn, e); b = self.prof[fn]["b"]; R = self.d.xmat[b].reshape(3, 3)
        return self.d.xpos[b] + R @ p, R @ n
    def to_hand(self, p, n=None):
        R = self.d.xmat[self.hb].reshape(3, 3); ph = R.T @ (p - self.d.xpos[self.hb])
        return ph if n is None else (ph, R.T @ n)
    def jac(self, fn, e):
        """3 x (finger dofs) translational Jacobian of the pad point, hand frame."""
        pw, _ = self.pad_world(fn, e); b = self.prof[fn]["b"]; jp = np.zeros((3, self.m.nv)); mujoco.mj_jac(self.m, self.d, jp, None, pw, b)
        R = self.d.xmat[self.hb].reshape(3, 3); return R.T @ jp
    def verts_hand(self, stride=5):
        """Collision vertices (subsampled) of every right-hand body in the hand frame."""
        out = {}; R = self.d.xmat[self.hb].reshape(3, 3); p0 = self.d.xpos[self.hb]
        for g in range(self.m.ngeom):
            b = int(self.m.geom_bodyid[g]); nm = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if not self.m.geom_contype[g] or not (nm.startswith(HAND) or nm == side("right_wrist_yaw_link")): continue
            Rg = self.d.geom_xmat[g].reshape(3, 3)
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.m.geom_dataid[g]; v = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]][::stride]
            else:
                s = self.m.geom_size[g]; v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])*s
            Vh = (v @ Rg.T + self.d.geom_xpos[g] - p0) @ R
            out[nm] = Vh if nm not in out else np.vstack([out[nm], Vh])
        return out
    def lowest(self, down, exclude=()):
        """Per hand body: max extent along 'down' (hand frame) of its collision geometry (mesh vertices)."""
        out = {}
        for g in range(self.m.ngeom):
            b = int(self.m.geom_bodyid[g]); nm = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if not self.m.geom_contype[g] or not (nm.startswith(HAND) or nm == side("right_wrist_yaw_link")): continue
            R = self.d.geom_xmat[g].reshape(3, 3)
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.m.geom_dataid[g]; v = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]][::7]
            else:
                s = self.m.geom_size[g]; v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])*s
            Vw = v @ R.T + self.d.geom_xpos[g]; Vh = np.array([self.to_hand(x) for x in Vw])
            out[nm] = max(out.get(nm, -1e9), float((Vh @ down).max()))
        return out


def grasp_type(name):
    """Spec rule: the index and middle pads sit at hand z = +-0.0285 m (31 mm gap between their inner faces), the thumb at
    z = 0. An object narrower than that gap along its long axis cannot touch both finger pads from one side: two-finger
    PINCH (thumb abducted onto the index). An object longer than the finger span (5.7 cm) lying across both: TRIPOD
    (thumb between, index + middle on the other side), which resists rotation about the pinch axis by lateral friction at
    +-2.85 cm instead of relying on torsional friction."""
    o = OBJECTS[name]
    if "feature" in o: return "tripod" if 2*max(o["feature"]["half"][:2]) > 0.057 + 0.02 else "pinch"     # H5a: the declared grasp feature (a box part)
    long_ext = 2*max(o["size"][:2]) if o["kind"] == "box" else (2*o["size"][1] + (2*o["size"][0] if o["kind"] == "capsule" else 0.0) if o.get("axis") else 2*o["size"][0])
    # (H5a, before the freeze: a capsule's overall length includes its caps; the pen 13 -> 14 cm stays a tripod, so no H2 plan changes)
    return "tripod" if long_ext > 0.057 + 0.02 else "pinch"


def synth(hand, gtype, w, e, h_c=0.01, H=0.02, x0=None, phi=0.0, support=0.0, c_keep=None):
    """Finger joint configuration whose thumb and index (and middle, tripod) pads at distance e from the tip face each other
    across an aperture w. Least squares on |pT - pF| = w, n_F . u = 1, n_T . u = -1 (pad normals along the opposition axis,
    so a horizontal opposition axis gives horizontal contact normals: no wedge), tripod: thumb in the index/middle mid-plane;
    middle curled away for a pinch, mirrored onto the index for a tripod. Among the local solutions (multi-start) and the
    approach directions 'down' perpendicular to u, pick the one with the best TABLE CLEARANCE: the contacting fingertips may
    reach at most h_c - 0.5 mm below the contact point (table), every other hand link must stay above the object top + 3 mm.
    x0: continue from a previous solution (aperture family: pre-shape / closing targets). Returns (q dict, frame dict)."""
    from scipy.optimize import least_squares
    fr = [side("right_hand_thumb_0_joint"), side("right_hand_thumb_1_joint"), side("right_hand_thumb_2_joint"), side("right_hand_index_0_joint"), side("right_hand_index_1_joint")]
    lo = np.array([hand.rng[n][0] for n in fr]); hi = np.array([hand.rng[n][1] for n in fr]); js = np.array([jsign(hand.m, n) for n in fr])
    def q_of(x):
        q = dict(zip(fr, x))
        if gtype == "tripod": q[side("right_hand_middle_0_joint")], q[side("right_hand_middle_1_joint")] = x[3], x[4]
        else: q[side("right_hand_middle_0_joint")], q[side("right_hand_middle_1_joint")] = 1.5*jsign(hand.m, side("right_hand_middle_0_joint")), 1.7*jsign(hand.m, side("right_hand_middle_1_joint"))      # curled out of the way
        return q
    def frame(x):
        hand.set(q_of(x)); pT, nT = hand.to_hand(*hand.pad_world("thumb", e)); pI, nI = hand.to_hand(*hand.pad_world("index", e))
        if gtype == "tripod":
            pM, nM = hand.to_hand(*hand.pad_world("middle", e)); pF = 0.5*(pI + pM); nF = nI + nM; nF /= np.linalg.norm(nF)
        else: pF, nF = pI, nI
        return pT, nT, pF, nF
    def res(x):
        pT, nT, pF, nF = frame(x); s = pT - pF; dist = np.linalg.norm(s); u = s/max(dist, 1e-9)
        if phi == 0.0: r = [20*(dist - w), 1 - nF @ u, 1 + nT @ u]
        else:       # normals tilted DOWN by phi (edge / above-equator contact): n_F = cos(phi) u + sin(phi) down, n_T = -cos(phi) u + sin(phi) down
            pf = nF - (nF @ u)*u; pt = nT - (nT @ u)*u; pf /= max(np.linalg.norm(pf), 1e-9); pt /= max(np.linalg.norm(pt), 1e-9)
            r = [20*(dist - w), nF @ u - np.cos(phi), -nT @ u - np.cos(phi), 1 - pf @ pt]
        if gtype == "tripod": r += [5*(pT[2] - pF[2]), 0.1*x[0]]
        if c_keep is not None: r += list(20*(0.5*(pT + pF) - np.asarray(c_keep)))     # aperture family about a fixed grasp centre (object_path: the pads close onto the object, not past it)
        return np.array(r)
    contact_b = {side("right_hand_thumb_2_link"), side("right_hand_index_1_link")} | ({side("right_hand_middle_1_link")} if gtype == "tripod" else set())
    def clearance(x):
        pT, nT, pF, nF = frame(x); u = (pT - pF)/np.linalg.norm(pT - pF); c = 0.5*(pT + pF); V = hand.verts_hand()
        a = np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(u, a); best = (-1e9, None)
        pf = nF - (nF @ u)*u; pf /= max(np.linalg.norm(pf), 1e-9)
        for th in (np.linspace(-np.pi, np.pi, 72, endpoint=False) if phi == 0.0 else [None]):
            dn = (np.cos(th)*a + np.sin(th)*b) if th is not None else pf; cd = c @ dn
            tip = max(float((V[k] @ dn).max()) for k in contact_b) - cd
            oth = max(float((V[k] @ dn).max()) for k in V if k not in contact_b)
            v1 = max(0.0, tip - (h_c - support - 0.0005)); v2 = max(0.0, (H - h_c + 0.003) - (cd - oth))
            sc = -(v1 + v2) + 1e-3*(cd - oth)
            if sc > best[0]: best = (sc, dn, tip, cd - oth)
        return best
    starts = [x0] if x0 is not None else [list(js*np.array([t0, t1, t2, i0, i1])) for t0 in (-0.5, 0.0) for t1 in (-0.6, 0.3) for t2 in (-1.2, -0.4) for (i0, i1) in ((0.3, 0.3), (1.0, 0.8))]
    sols = []
    for x_s in starts:
        sol = least_squares(res, np.clip(x_s, lo + 1e-3, hi - 1e-3), bounds=(lo, hi))
        if x0 is not None or sol.cost < 1e-3: sols.append((clearance(sol.x), sol))
    if not sols:     # no exact opposition anywhere: report the best compromise
        sol = min((least_squares(res, np.clip(x_s, lo + 1e-3, hi - 1e-3), bounds=(lo, hi)) for x_s in starts), key=lambda s: s.cost); sols = [(clearance(sol.x), sol)]
    (sc, dn, tip, oth), best = max(sols, key=lambda s: s[0][0])
    pT, nT, pF, nF = frame(best.x); u = (pT - pF)/np.linalg.norm(pT - pF)
    return q_of(best.x), dict(cost=float(best.cost), pT=pT, pF=pF, nT=nT, nF=nF, u=u, c=0.5*(pT + pF), x=best.x, down=dn, clear_score=float(sc), tip_below_c=float(tip), others_above_c=float(oth))


def grasp_plan(hand, name, verbose=False):
    """Contact geometry from the object + the pad profile, scanned (no per-object tuning: the same scan for every object):
    pad depth e (distance of the pad point from the fingertip) in {1.5, 3, 5, 8} mm and contact-normal tilt phi in
    {0, 10, 20, 30} deg (phi > 0: the pads push DOWN, liftable only if mu > tan phi; a flat vertical face takes phi = 0 only).
    Contact height: box face anywhere in [3 mm, H - 4 mm] (as high as the tips need); disc: the rim top edge (3 mm) for
    phi > 0, the rim mid-height for phi = 0; pen (cylinder r on its side): r (1 + sin phi), aperture 2 r cos phi.
    Feasible = exact opposition + tips at most h_c - 0.5 mm below the contact + other links >= 3 mm above the object top.
    Pick: feasible, smallest phi, then best clearance."""
    o = OBJECTS[name]; gt = grasp_type(name); H = o["h"]; cands = []
    # H5a plumbing: a declared grasp feature (box part: centre xy in the object frame, half sizes, bottom/top above the table) is
    # planned exactly like a box object standing on the table; 'support_h' = highest surface under the fingertips (slot wall,
    # strut), which the contacting tips must clear as they clear the table. Absent keys: identical to before.
    ft = o.get("feature"); box = o["kind"] == "box" or ft is not None; sup = float(o.get("support_h", 0.0))
    if ft is not None: H = ft["top"]
    wb = (2*min(ft["half"][:2]) if ft is not None else o["width"])
    for phi_d in (0, 10, 20, 30):
        phi = np.radians(phi_d)
        if box and phi_d > 0: continue
        for e in (0.0015, 0.003, 0.005, 0.008):
            if box: h_c, w = H - 0.004, wb
            elif name == "disc": h_c, w = (H if phi_d > 0 else H/2), o["width"]
            else: r = o["size"][0]; h_c, w = r*(1 + np.sin(phi)), 2*r*np.cos(phi)
            q, fr = synth(hand, gt, w, e, h_c, H, phi=phi, support=sup)
            if box: h_c = float(np.clip(fr["tip_below_c"] + sup + 0.0015, (ft["bottom"] + H)/2 if ft is not None else H/2, H - 0.004))     # lowest contact the tips allow
            feas = fr["cost"] < 1e-3 and fr["clear_score"] > -1e-4
            cands.append((feas, -phi_d, fr["clear_score"], dict(gtype=gt, e=e, h_c=float(h_c), H=H, w=float(w), phi=float(phi), q=q, frame=fr)))
            if verbose: print(name, phi_d, e, round(fr["cost"], 5), round(1000*fr["tip_below_c"], 1), round(1000*h_c, 1), round(1000*fr["others_above_c"], 1), feas, flush=True)
            if feas: break
        if any(c[0] for c in cands): break
    best = max(cands, key=lambda c: (c[0], c[1], c[2]))
    P = best[3]; P["feasible"] = bool(best[0]); P["support"] = sup; P["scan"] = [dict(phi_deg=-c[1], e_mm=1000*c[3]["e"], feasible=c[0], tip_below_mm=round(1000*c[3]["frame"]["tip_below_c"], 1), h_c_mm=round(1000*c[3]["h_c"], 1), others_above_mm=round(1000*c[3]["frame"]["others_above_c"], 1), opp_cost=round(c[3]["frame"]["cost"], 5)) for c in cands]
    return P


def save_plans(plans):
    ser = {k: dict({kk: vv for kk, vv in P.items() if kk not in ("frame", "q")}, q=P["q"], frame={kk: (np.asarray(vv).tolist() if hasattr(vv, "__len__") else vv) for kk, vv in P["frame"].items()}) for k, P in plans.items()}
    json.dump(ser, open(f"{OUT}/plans.json", "w"), indent=1, default=float)


PLAN_FILE = None   # H5a: plans of other object sets live in their own file (None = the H2 plans.json)


def load_plan(name):
    P = json.load(open(PLAN_FILE or f"{OUT}/plans.json"))[name]; P["frame"] = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in P["frame"].items()}; return P


# ------------------------------------------------------------------------------------------------ prediction (no simulation)
def predict(write=True):
    m = mujoco.MjModel.from_xml_path(W.BASE["G1H"]); hand = Hand(m)
    jid, _ = _ids(m); rating = {n: float(m.jnt_actfrcrange[jid(n)][1]) for n in FJ}
    a_shake = SHAKE["amp"]*(2*np.pi*SHAKE["f"])**2*0.17 + SHAKE["amp"]**2*(2*np.pi*SHAKE["f"])**2*0.17   # tangential + centripetal at r 0.17 m (wrist pitch axis -> pads)
    mu = CONTACT["friction"][0]; rows = {}; plans = {}; os.makedirs(OUT, exist_ok=True)
    for name, o in OBJECTS.items():
        P = grasp_plan(hand, name, verbose=True); plans[name] = P; fr = P["frame"]; hand.set(P["q"]); u = fr["u"]
        # max normal force each side can press along the opposition axis with every joint at its declared rating
        def nmax(fn, sign):
            Jh = hand.jac(fn, P["e"]); chain = [n for n in FJ if n.split("_")[2] == fn]; lim = []
            for n in chain:
                col = Jh[:, hand.dof[n]]; k = abs(float(col @ (sign*u)))
                if k > 1e-6: lim.append((rating[n]/k, n))
            return min(lim) if lim else (0.0, None)
        NT = nmax("thumb", 1.0); NI = nmax("index", -1.0); NM = nmax("middle", -1.0) if P["gtype"] == "tripod" else (np.inf, None)
        N_fingers = NI[0] + (NM[0] if P["gtype"] == "tripod" else 0.0); N_grip = min(NT[0], N_fingers)
        a_tot = G + a_shake; N_req = o["mass"]*a_tot/(2*(mu*np.cos(P["phi"]) - np.sin(P["phi"])))   # tilted normals: friction cos(phi) minus the downward push sin(phi)
        down = fr["down"]      # synthesised approach direction (best table clearance), perpendicular to u
        tilt_T = float(np.degrees(np.arcsin(np.clip(fr["nT"] @ down, -1, 1)))); tilt_F = float(np.degrees(np.arcsin(np.clip(fr["nF"] @ down, -1, 1))))
        # positive tilt = the pad pushes the object DOWN into the table (wedge); liftable by friction iff mu > tan(tilt)
        tip_below_c = fr["tip_below_c"]; clear_other = fr["others_above_c"]
        wedge = max(tilt_T, tilt_F); liftable = (np.tan(np.radians(max(wedge, 0))) < mu) and fr["clear_score"] > -1e-4 and fr["cost"] < 1e-3
        rows[name] = dict(gtype=P["gtype"], pad_e_mm=round(1000*P["e"], 1), synth_cost=round(fr["cost"], 6), q={k: round(float(v), 3) for k, v in P["q"].items()},
                          aperture_mm=round(1000*float(np.linalg.norm(fr["pT"] - fr["pF"])), 1), N_thumb_max=round(NT[0], 1), thumb_limiting=NT[1], N_index_max=round(NI[0], 1), index_limiting=NI[1],
                          N_middle_max=(round(NM[0], 1) if P["gtype"] == "tripod" else None), N_grip_max=round(N_grip, 1), a_design=round(a_tot, 1), N_req=round(N_req, 3),
                          slip_margin=round(N_grip/N_req, 1), normal_tilt_deg=dict(thumb=round(tilt_T, 1), finger=round(tilt_F, 1)),
                          tip_below_contact_mm=round(1000*tip_below_c, 1), contact_height_mm=round(1000*P["h_c"], 1), other_links_above_contact_mm=round(1000*clear_other, 1),
                          phi_deg=round(float(np.degrees(P["phi"])), 1), contact_h_mm=round(1000*P["h_c"], 1), scan=P["scan"], wedge_ok=bool(np.tan(np.radians(max(wedge, 0))) < mu), tips_clear_table=bool(tip_below_c <= P["h_c"] - 0.0005 + 1e-4), others_clear=bool(clear_other >= P["H"] - P["h_c"] + 0.003 - 1e-4), down_h=[round(float(v), 3) for v in down], u_h=[round(float(v), 3) for v in u], pickable_direct=bool(liftable))
    out = dict(rating_Nm=rating, mu=mu, a_shake=round(a_shake, 2), contact=CONTACT, objects=rows); save_plans(plans)
    if write: os.makedirs(OUT, exist_ok=True); json.dump(out, open(f"{OUT}/prediction.json", "w"), indent=1, default=float)
    return out


# ------------------------------------------------------------------------------------------------ plant
# The uncached start adds 1e-9 x U(0,1) to q0 (a 1 nm cache-buster). It was unseeded, and a 1 nm start difference flips
# marginal pen/disc outcomes (repair 2026-10-20: the same config passed in one fresh run and failed in the next), so every
# single-draw pass/fail was a sample. H2_SEED makes it reproducible; replicates over seeds give a pass PROBABILITY.
def _cache_buster():
    sd = int(os.environ.get("H2_SEED", 0))     # determinism fix 2026-10-21: no unseeded draw; default seed 0 (recorded in S["start_seed"])
    return float(np.random.default_rng(sd).random())


def _swap_lr(n):
    return n.replace("right_", "\0").replace("left_", "right_").replace("\0", "left_")


def setup_kw():
    """T.setup keywords for the active side: right = the stock G1H configuration (nothing passed, every cache key unchanged); left = the
    driven joints mirrored (left arm + full wrist driven, right shoulder as the counter arm) and the mirrored palm site."""
    if SIDE == "right": return {}
    return dict(driven=[_swap_lr(n) for n in T.CFG["G1H"]["driven"]], site="left_palm")


# SLIM PLANT (2026-11-21, Rohit: cut the 879 MiB place-child peak before column A/B stage 2). A plant build compiled the mesh-heavy G1H
# model (314k mesh vertices: ~360 MiB transient per compile on the Mac, 113 MiB model buffer) three times and kept all three in
# throw._CACHE: S0 (read only for its keyframe q0), the plant S, and Sb (the bare robot, read only for its settle certificate's torques).
# SLIM (set by wide_iso place children; off everywhere else, so in-process benches are untouched) drops S0 from the cache before S
# compiles, and takes the bare robot's torques from a disk cache keyed by everything they are computed from (the base MJCF, the code
# that computes them, the robot config, the MuJoCo version), compiling Sb only on a miss and dropping it after. The plant S, and so the
# physics, is the same object built the same way.
SLIM = False
TAU_CACHE_FILES = ("branch_i.py", "throw.py", "plant.py", "robot_bound.py")


def _forget(S_):
    """Drop a plant from throw's cache (the run keeps only the plant it simulates)."""
    import gc
    for k in [k for k, v in T._CACHE.items() if v is S_]: del T._CACHE[k]
    gc.collect()


def _tau_key(kw, path):
    root = os.path.dirname(os.path.abspath(T.__file__)); h = hashlib.sha256()
    for f in (W.BASE["G1H"],) + tuple(os.path.join(root, f_) for f_ in TAU_CACHE_FILES):
        h.update(open(f, "rb").read())                     # a missing file is an error, never a silent key
    h.update(json.dumps(dict(kw=kw, path=None if SIDE == "right" else path, robot=BI.ROBOTS["G1H"], cfg=T.CFG["G1H"], mj=mujoco.__version__), sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def bare_settle_tau(kw, path, cache_dir=None):
    """The bare robot's settle-certificate torques (None when the certificate is not feasible), from the disk cache or computed once."""
    f = os.path.join(cache_dir or W.SCENE_DIRS["G1H"], f"settle_tau_{_tau_key(kw, path)}.json")
    if os.path.exists(f):
        v = json.load(open(f))["tau"]; return None if v is None else np.asarray(v, float)
    Sb = T.setup("G1H", ball=False, **({} if SIDE == "right" else dict(kw, mjcf=path))); v = Sb.get("settle_cert_tau"); _forget(Sb)
    tmp = f + f".{os.getpid()}.tmp"; json.dump(dict(tau=None if v is None else [float(x) for x in v]), open(tmp, "w")); os.replace(tmp, f)
    return None if v is None else np.asarray(v, float)


def plant(name, dt, pert=None):
    """Fresh plant on the object scene (T.setup with an uncached start), settled at dt."""
    path = scene(name, pert); kw = setup_kw(); S0 = T.setup("G1H", mjcf=path, ball=False, **kw); q0 = np.array(S0["q0"])
    if SLIM: _forget(S0); S0 = None
    S = T.setup("G1H", mjcf=path, ball=False, start=q0 + 1e-9*_cache_buster(), tag=("h2", dt), **kw); S["start_seed"] = int(os.environ.get("H2_SEED", 0))
    if BI.ROBOTS["G1H"].get("settle_feedforward"):
        if SLIM:
            tau = bare_settle_tau(kw, path)
            if tau is not None: S["settle_tau_ff"] = tau
        else:
            Sb = T.setup("G1H", ball=False, **({} if SIDE == "right" else dict(kw, mjcf=path)))
            if Sb.get("settle_cert_tau") is not None: S["settle_tau_ff"] = np.asarray(Sb["settle_cert_tau"])
    S["m"].opt.noslip_iterations = NOSLIP
    if "native" in CCD: S["m"].opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD)
    if "multi" in CCD: S["m"].opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    BI.apply_dt(S, dt); BI.settle(S); return S


def ratings_report(S):
    """Runtime torque limits of the right arm and finger actuators vs the stock MJCF declaration (no silent fallback)."""
    m = S["m"]; m0 = mujoco.MjModel.from_xml_path(W.BASE["G1H"]); rep = {}
    for n in ARM + FJ:
        j0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, n); a = [a for a in range(m.nu) if int(m.actuator_trnid[a][0]) == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)][0]
        rt = float(m.actuator_forcerange[a][1]) if m.actuator_forcelimited[a] else np.inf
        jt = float(m.jnt_actfrcrange[int(m.actuator_trnid[a][0])][1]) if m.jnt_actfrclimited[int(m.actuator_trnid[a][0])] else np.inf
        rep[n] = dict(declared=float(m0.jnt_actfrcrange[j0][1]), runtime=float(min(rt, jt)))
    return rep


def arm_ik(m, d, qa, dofs, lo, hi, c_body, c_local, p_star, R_star, iters=400):
    """Damped LS on the 7 right-arm joints: hand-body point c_local -> p_star, hand orientation -> R_star (full)."""
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        R = d.xmat[c_body].reshape(3, 3); p = d.xpos[c_body] + R @ c_local
        e_p = p_star - p; Rerr = R_star @ R.T; e_r = 0.5*np.array([Rerr[2, 1] - Rerr[1, 2], Rerr[0, 2] - Rerr[2, 0], Rerr[1, 0] - Rerr[0, 1]])
        mujoco.mj_jac(m, d, jp, jr, p, c_body); Jm = np.vstack([jp[:, dofs], 0.3*jr[:, dofs]]); e = np.concatenate([e_p, 0.3*e_r])
        dq = np.linalg.solve(Jm.T @ Jm + 1e-4*np.eye(len(dofs)), Jm.T @ e)*0.6
        d.qpos[qa] = np.clip(d.qpos[qa] + dq, lo, hi)
        if np.linalg.norm(e_p) < 5e-4 and np.linalg.norm(e_r) < 5e-3: break
    mujoco.mj_kinematics(m, d); R = d.xmat[c_body].reshape(3, 3)
    return float(np.linalg.norm(p_star - d.xpos[c_body] - R @ c_local)), float(np.linalg.norm(e_r))


NZ = 7   # search parameters: grasp centre offset (3, cm), pre-shape margin (cm), grip torque fraction, hand yaw (rad), hand tilt about u (rad)


def _dense_contact_sample(m, d, ob, hb, hand_bodies, arm_q, arm_a, arm_d, fq, fa, fd, c_h,
                          scratch, rel0, prev_lin, dt, t_now, thumb_b, index_b, wp):
    """One observational sample. Reads forces and kinematics. Does not write `m` or `d`.

    Contact point, normal, and tangent axes are in the object frame, so a wrist
    shake does not appear as contact migration. `mj_objectVelocity` is rotational
    then linear. Wrist acceleration is the finite difference of that linear
    velocity and is absent on the first sample. Pad error is the realized pad
    against the forward kinematics of the current command, not the table height.
    """
    Rh = np.asarray(d.xmat[hb], float).reshape(3, 3)
    Ro = np.asarray(d.xmat[ob], float).reshape(3, 3)
    obj_pos = np.asarray(d.xpos[ob], float)
    rel = Rh.T @ (obj_pos - np.asarray(d.xpos[hb], float))
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(Rh.T @ Ro).reshape(9))
    v_obj = np.zeros(6)
    v_w = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, int(mujoco.mjtObj.mjOBJ_BODY), int(ob), v_obj, 0)
    mujoco.mj_objectVelocity(m, d, int(mujoco.mjtObj.mjOBJ_BODY), int(hb), v_w, 0)
    lin_w = np.asarray(v_w[3:], float).copy()
    acc = None if prev_lin is None else (lin_w - prev_lin) / dt
    rows = {}
    fv = np.zeros(6)
    best_n = None
    best_fn = -1.0
    for ci in range(d.ncon):
        c = d.contact[ci]
        b1 = int(m.geom_bodyid[c.geom1])
        b2 = int(m.geom_bodyid[c.geom2])
        if b1 != ob and b2 != ob:
            continue
        other_b = b2 if b1 == ob else b1
        if other_b not in hand_bodies:
            continue
        obj_g = int(c.geom1) if b1 == ob else int(c.geom2)
        hand_g = int(c.geom2) if b1 == ob else int(c.geom1)
        mujoco.mj_contactForce(m, d, ci, fv)
        nrm = float(fv[0])
        tan = float(np.hypot(fv[1], fv[2]))
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other_b) or str(other_b)
        oname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, obj_g) or "obj"
        hname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, hand_g) or str(hand_g)
        ident = bname + "|" + oname
        p_o = Ro.T @ (np.asarray(c.pos, float) - obj_pos)
        n_w = np.asarray(c.frame[0:3], float)
        row = dict(
            id=ident, body=bname, geom=oname, hand_geom=hname,
            fn=round(nrm, 4), ft=round(tan, 4), dist_m=round(float(c.dist), 6),
            mu=round(float(c.friction[0]), 4), dim=int(c.dim),
            point=[round(float(v), 6) for v in p_o],
            normal=[round(float(v), 5) for v in (Ro.T @ n_w)],
            tangent1=[round(float(v), 5) for v in (Ro.T @ np.asarray(c.frame[3:6], float))],
            tangent2=[round(float(v), 5) for v in (Ro.T @ np.asarray(c.frame[6:9], float))],
            frame="object",
        )
        prev = rows.get(ident)
        if prev is None or nrm > prev["fn"]:
            rows[ident] = row
        if nrm > best_fn:
            best_fn = nrm
            best_n = n_w
    scratch.qpos[:] = d.qpos
    for qadr, act in zip(list(arm_q) + list(fq), list(arm_a) + list(fa)):
        scratch.qpos[int(qadr)] = d.ctrl[int(act)]
    mujoco.mj_kinematics(m, scratch)
    Rc = np.asarray(scratch.xmat[hb], float).reshape(3, 3)
    pad_cmd = np.asarray(scratch.xpos[hb], float) + Rc @ np.asarray(c_h, float)
    pad_real = np.asarray(d.xpos[hb], float) + Rh @ np.asarray(c_h, float)
    joint_err = 0.0
    finger_err = 0.0
    vel_max = 0.0
    force_max = 0.0
    saturated = False
    joints = []
    names = list(ARM) + list(FJ)
    qaddrs = list(arm_q) + list(fq)
    dofs = list(arm_d) + list(fd)
    acts = list(arm_a) + list(fa)
    for name, qadr, dof, act in zip(names, qaddrs, dofs, acts):
        q = float(d.qpos[int(qadr)])
        cmd = float(d.ctrl[int(act)])
        vel = float(d.qvel[int(dof)])
        force = float(d.actuator_force[int(act)])
        err = abs(q - cmd)
        joint_err = max(joint_err, err)
        vel_max = max(vel_max, abs(vel))
        force_max = max(force_max, abs(force))
        if name in FJ:
            finger_err = max(finger_err, err)
        lo, hi = m.actuator_forcerange[int(act)]
        cap = max(abs(float(lo)), abs(float(hi)))
        sat = cap > 0.0 and abs(force) >= 0.95 * cap
        saturated = saturated or sat
        joints.append(dict(name=name, q=round(q, 5), cmd=round(cmd, 5), vel=round(vel, 5),
                           force=round(force, 3), sat=bool(sat)))
    tangent = None
    if rel0 is not None and best_n is not None and best_fn > 0.02:
        n_w = best_n / max(float(np.linalg.norm(best_n)), 1e-12)
        n_h = Rh.T @ n_w
        delta = rel - np.asarray(rel0, float)
        separ = float(delta @ n_h)
        tangent = float(np.linalg.norm(delta - separ * n_h))
    slip_v = None
    if best_n is not None and best_fn > 0.02:
        n_w = best_n / max(float(np.linalg.norm(best_n)), 1e-12)
        vrel = np.asarray(v_obj[3:], float) - lin_w
        vt = vrel - n_w * float(np.dot(vrel, n_w))
        slip_v = float(np.linalg.norm(vt))
    niter = getattr(d, "solver_niter", None)
    niter_max = int(np.max(niter)) if niter is not None and np.size(niter) else None
    fwd = getattr(d, "solver_fwdinv", None)
    fwd_max = None
    if fwd is not None and np.size(fwd):
        fwd_max = round(float(np.max(np.abs(np.asarray(fwd, float)))), 6)
    aperture = None
    if thumb_b >= 0 and index_b >= 0:
        aperture = round(float(np.linalg.norm(np.asarray(d.xpos[thumb_b], float) - np.asarray(d.xpos[index_b], float))), 6)
    ang = np.asarray(v_obj[:3], float)
    sample = dict(
        t=round(float(t_now), 6),
        obj_pos=[round(float(v), 6) for v in obj_pos],
        obj_quat=[round(float(v), 6) for v in d.xquat[ob]],
        rel_pos=[round(float(v), 6) for v in rel],
        rel_quat=[round(float(v), 6) for v in quat],
        angvel=[round(float(v), 5) for v in ang],
        angvel_norm=round(float(np.linalg.norm(ang)), 5),
        contacts=list(rows.values()),
        pad_err_m=round(float(np.linalg.norm(pad_real - pad_cmd)), 6),
        joint_err_rad=round(joint_err, 6),
        finger_err_rad=round(finger_err, 6),
        wrist_pitch_err=round(abs(float(d.qpos[int(arm_q[wp])]) - float(d.ctrl[int(arm_a[wp])])), 6),
        joint_vel_max=round(vel_max, 5),
        actuator_force_max=round(force_max, 3),
        saturated=bool(saturated),
        joints=joints,
        tangent_m=None if tangent is None else round(tangent, 6),
        slip_v_mps=None if slip_v is None else round(slip_v, 6),
        niter=niter_max,
        nefc=int(d.nefc),
        solver_fwdinv_max=fwd_max,
        link_origin_distance_m=aperture,
        wrist_pos=[round(float(v), 6) for v in d.xpos[hb]],
        wrist_linvel=[round(float(v), 5) for v in lin_w],
        wrist_angvel=[round(float(v), 5) for v in v_w[:3]],
        wrist_acc=None if acc is None else [round(float(v), 3) for v in acc],
    )
    return sample, lin_w


def _grasp_sample(m, d, ob, hb, hand_bodies):
    """Read hand-object contacts. Does not write the model or the data."""
    R = d.xmat[hb].reshape(3, 3)
    n_ho = 0; fn = 0.0; ft = 0.0; rows = []; best = None; fv = np.zeros(6)
    for ci in range(d.ncon):
        c = d.contact[ci]
        b1 = int(m.geom_bodyid[c.geom1]); b2 = int(m.geom_bodyid[c.geom2])
        if b1 != ob and b2 != ob: continue
        other_b = b2 if b1 == ob else b1
        if other_b not in hand_bodies: continue
        mujoco.mj_contactForce(m, d, ci, fv)
        nrm = float(fv[0]); tan = float(np.hypot(fv[1], fv[2]))
        if nrm <= 0.02: continue
        n_ho += 1; fn += nrm; ft += tan
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other_b) or str(other_b)
        mu = round(float(c.friction[0]), 4); dim = int(c.dim)
        rows.append(dict(body=bname, mu=mu, dim=dim, fn=round(nrm, 3)))
        if best is None or nrm > best[0]: best = (nrm, np.array(c.frame[:3], float), mu)
    n_h = None
    if best is not None:
        n_w = best[1]; n_w = n_w/max(float(np.linalg.norm(n_w)), 1e-12); n_h = R.T @ n_w
    niter = getattr(d, "solver_niter", None)
    niter_max = int(np.max(niter)) if niter is not None and np.size(niter) else None
    return dict(n_ho=n_ho, fn=round(fn, 3), ft=round(ft, 3), contacts=rows, normal_h=None if n_h is None else n_h,
                nefc=int(d.nefc), niter=niter_max)


def _reflex_snap(RX, m, d):
    """Read the reflex command and the actuator state. Does not write the model or the data."""
    joints = []
    nsat = 0
    for dof, J in RX.J.items():
        a = int(J["a"])
        limit = float(J["f"])
        force = float(d.actuator_force[a])
        sat = abs(force) >= 0.95 * max(abs(limit), 1e-9)
        nsat += int(sat)
        jid = int(m.dof_jntid[int(dof)])
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or str(dof)
        joints.append(dict(joint=name, q=round(float(d.qpos[int(m.jnt_qposadr[jid])]), 4),
                           qd=round(float(d.qvel[int(dof)]), 4), cmd=round(float(J["cmd"]), 3),
                           limit=round(limit, 3), force=round(force, 3), rating=round(float(J["r"]), 3), sat=bool(sat)))
    return dict(on=bool(RX.on), t_on=RX.st.get("t_on"), mu_est=round(float(RX.mu_est), 4),
                G_floor=round(float(RX.G_floor), 3), G_cmd=None if RX.Gf is None else round(float(RX.Gf), 3),
                frac=round(float(RX.frac_cmd), 3), slip_events=int(RX.st["slip_events"]), n_sat=nsat, joints=joints)


def _index_thickness(m, dc, axis_w):
    """Thickness of the open index collision mesh along the gap, across its long axis.

    The long axis is the finger's length and is not the thickness that has to fit
    through a gap. Returns None when the link has no measurable collision geom.
    """
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, side("right_hand_index_1_link"))
    if b < 0:
        return None
    geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b and (int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))]
    if not geoms:
        return None
    g = geoms[0]
    if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
        sizes = [float(x) for x in m.geom_size[g] if float(x) > 0.0]
        return None if not sizes else 2.0 * min(sizes)
    mid = int(m.geom_dataid[g])
    if mid < 0:
        return None
    adr = int(m.mesh_vertadr[mid]); nvert = int(m.mesh_vertnum[mid])
    if nvert < 4:
        return None
    verts = np.asarray(m.mesh_vert[adr:adr + nvert], float)
    quat = np.asarray(m.geom_quat[g], float); rm = np.zeros(9); mujoco.mju_quat2Mat(rm, quat)
    body = verts @ rm.reshape(3, 3).T + np.asarray(m.geom_pos[g], float)
    extent = body.max(axis=0) - body.min(axis=0)
    long_i = int(np.argmax(extent)); long = np.zeros(3); long[long_i] = 1.0
    gap_b = dc.xmat[b].reshape(3, 3).T @ np.asarray(axis_w, float)
    gap_b = gap_b - long * float(np.dot(gap_b, long))
    scale = float(np.linalg.norm(gap_b))
    if scale < 0.2:
        minor = [float(extent[i]) for i in range(3) if i != long_i]
        return max(minor) if minor else None
    projected = body @ (gap_b / scale)
    return float(projected.max() - projected.min())


def _feature_hook(m, d, o, plan, ob, arm_q, fq, q_open, q_grasp, margin):
    """Classify an opposable feature from its gap and the measured finger. No object name."""
    if "feature" not in o:
        return None, None
    from engine import approach_geometry as AG
    try:
        half = AG.body_half_extents(o["kind"], o["size"], o.get("axis"))
    except ValueError as exc:
        return None, dict(reason=str(exc))
    feat = o["feature"]
    if "half" not in feat or "xy" not in feat:
        return None, dict(reason="feature geometry is not a measured box")
    center = (float(feat["xy"][0]), float(feat["xy"][1]), 0.0)
    try:
        gap = float(AG.aabb_gap_along_centers((0.0, 0.0, 0.0), half, center, feat["half"]))
    except ValueError as exc:
        return None, dict(reason=str(exc))
    dc = mujoco.MjData(m); dc.qpos[:] = d.qpos; dc.qpos[arm_q] = q_grasp
    for n, adr in zip(FJ, fq):
        dc.qpos[adr] = q_open[n]
    mujoco.mj_forward(m, dc)
    axis = max(range(3), key=lambda i: abs(center[i]))
    axis_w = dc.xmat[ob].reshape(3, 3)[:, axis] * (1.0 if center[axis] >= 0.0 else -1.0)
    thick = _index_thickness(m, dc, axis_w)
    pinch_gap = float(plan["w"]) + 2.0 * float(margin)
    numbers = dict(gap_behind_m=round(gap, 6), feature_m=round(float(plan["w"]), 6),
                   finger_m=None if thick is None else round(float(thick), 6), pinch_gap_m=round(pinch_gap, 6))
    if thick is None or gap < 0.0:
        numbers["reason"] = "thickness unavailable" if thick is None else "feature overlaps the body"
        return None, numbers
    try:
        return AG.pinch_or_hook(float(plan["w"]), gap, float(thick), pinch_gap), numbers
    except ValueError as exc:
        numbers["reason"] = str(exc)
        return None, numbers


def _plan_side_approach(m, d, o, plan, hb, ob, arm_q, arm_d, lo, hi, c_h, p_c, R_star,
                        u_h, down_h, third_h, q_open, q_pre, q_grasp, fq, margin):
    """Shared sideways retreat. Contact height is not an output.

    Retreat 0 is the existing vertical segment and leaves the arm targets unchanged.
    A side path returns the high and level arm targets. Unsupported leaves the
    vertical targets in place and says so.
    """
    from engine import approach_geometry as AG
    t0 = time.time()
    hand_bodies = {b for b in range(m.nbody)
                   if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(HAND) or b == int(hb)}
    hand_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hand_bodies and (int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))]
    obstacles = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == int(ob)]
    obstacles += [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("fixture_")]
    n_samp = 25
    ft = np.zeros(6)

    def gap_between(qa, qb):
        if not hand_geoms or not obstacles:
            return None
        dc = mujoco.MjData(m)
        samples = []
        for i in range(n_samp):
            s = i / (n_samp - 1)
            dc.qpos[:] = d.qpos
            dc.qpos[arm_q] = (1.0 - s) * np.asarray(qa, float) + s * np.asarray(qb, float)
            for n, adr in zip(FJ, fq):
                dc.qpos[adr] = q_open[n]
            mujoco.mj_forward(m, dc)
            gap = min(float(mujoco.mj_geomDistance(m, dc, g, og, 0.05, ft)) for g in hand_geoms for og in obstacles)
            rh = dc.xmat[hb].reshape(3, 3)
            zerr = float((dc.xpos[hb] + rh @ c_h)[2] - (TOP + plan["h_c"]))
            samples.append((zerr, gap))
        return AG.vertical_clearance(samples)

    def ik_to(point, seed):
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
        for n, adr in zip(FJ, fq):
            dk.qpos[adr] = q_open[n]
        dk.qpos[arm_q] = seed
        err, _ = arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, np.asarray(point, float), R_star)
        return dk.qpos[arm_q].copy(), float(err)

    cache = {}

    def clearance_at(direction, retreat):
        if direction is None or float(retreat) == 0.0:
            return gap_between(q_pre, q_grasp)
        key = (tuple(round(float(x), 6) for x in direction), round(float(retreat), 6))
        if key not in cache:
            path = AG.approach_points(tuple(float(x) for x in np.asarray(p_c, float)), direction, float(retreat))
            q_high, e_high = ik_to(path["points"][0], q_pre)
            q_level, e_level = ik_to(path["points"][1], q_high)
            if e_high > 0.005 or e_level > 0.005 or q_high is None:
                cache[key] = dict(gap=None, q_high=None, q_level=None, e_high=e_high, e_level=e_level, points=path["points"])
            else:
                cache[key] = dict(gap=gap_between(q_high, q_level), q_high=q_high, q_level=q_level,
                                  e_high=e_high, e_level=e_level, points=path["points"])
        return cache[key]["gap"]

    directions = AG.horizontal_directions((
        R_star @ np.asarray(u_h, float),
        R_star @ np.asarray(third_h, float),
        R_star @ np.asarray(down_h, float),
    ))
    chosen = AG.choose_retreat(clearance_at, directions)
    q_out = q_pre
    q_level = None
    points = None
    e_high = e_level = None
    if chosen["kind"] == "side":
        key = (tuple(round(float(x), 6) for x in chosen["direction"]), round(float(chosen["retreat_m"]), 6))
        hit = cache[key]
        if hit["q_high"] is not None and hit["q_level"] is not None:
            q_out = hit["q_high"]
            q_level = hit["q_level"]
            points = hit["points"]
            e_high, e_level = hit["e_high"], hit["e_level"]
        else:
            chosen = dict(retreat_m=None, direction=None, supported=False, clearance_m=chosen.get("clearance_m"),
                          kind="unsupported", contact_height_changed=False)
    elif chosen["kind"] == "vertical":
        points = (tuple(float(x) for x in (np.asarray(p_c, float) + np.array([0.0, 0.0, 0.12]))),
                  tuple(float(x) for x in np.asarray(p_c, float)))
    hook, hook_numbers = _feature_hook(m, d, o, plan, ob, arm_q, fq, q_open, q_grasp, margin)
    approach = dict(
        kind=chosen["kind"], retreat_m=chosen["retreat_m"],
        direction=None if chosen.get("direction") is None else [round(float(x), 6) for x in chosen["direction"]],
        supported=bool(chosen["supported"]),
        clearance_m=None if chosen.get("clearance_m") is None else round(float(chosen["clearance_m"]), 6),
        contact_height_changed=False, hook=hook, hook_numbers=hook_numbers, sample_n=n_samp,
        ik_high_mm=None if e_high is None else round(1000.0 * e_high, 2),
        ik_level_mm=None if e_level is None else round(1000.0 * e_level, 2),
        points=None if points is None else [[round(float(x), 4) for x in p] for p in points],
        plan_s=round(time.time() - t0, 2),
    )
    return approach, q_out, q_level


def _plan_swept_approach(m, d, o, plan, hb, ob, arm_q, arm_d, lo, hi, c_h, p_c, R_star,
                         u_h, down_h, third_h, q_open, q_pre, q_grasp, fq, margin):
    """Full-hand sweep at the planned orientation. Contact height is not an output."""
    from engine.approach_swept import plan_hand
    hook, numbers = _feature_hook(m, d, o, plan, ob, arm_q, fq, q_open, q_grasp, margin)
    return plan_hand(
        m, d, plan, hb, ob, arm_q, arm_d, lo, hi, c_h, p_c, R_star,
        u_h, down_h, third_h, q_open, q_pre, q_grasp, fq, FJ, arm_ik, hook, numbers,
    )


def rollout(S, name, z, plan, record=False, verbose=False, dbg=(), seed=None, reflex=True, measure=False):
    m = S["m"]; d = mujoco.MjData(m); dt = m.opt.timestep; BI.settle(S); BI._set_capacity_limits(m, S, None)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]
    if seed is not None: d.qpos[0] += 1e-9 * (1 + int(seed))   # project replicate: 1 nm, plan unchanged
    mujoco.mj_forward(m, d)
    z = np.asarray(z, float); off = np.array(z[0:3])*0.01; margin = 0.010 + 0.01*z[3]; frac = grip_frac(z[4])
    yaw = 0.3*z[5]; tilt = 0.3*z[6]; o = OBJECTS[name]
    jid, bid = _ids(m); hb = bid(side("right_wrist_yaw_link")); ob = bid("obj"); oj = jid("obj_free"); oa = int(m.jnt_qposadr[oj])
    J = S["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    arm_a = [aid_of[jid(n)] for n in ARM]; arm_q = [int(m.jnt_qposadr[jid(n)]) for n in ARM]; arm_d = [int(m.jnt_dofadr[jid(n)]) for n in ARM]
    fa = [aid_of[jid(n)] for n in FJ]; fq = [int(m.jnt_qposadr[jid(n)]) for n in FJ]
    # --- balance controller on the legs/waist (reach-task stand mode, same gains)
    ctl = core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy(); ctl._kc = None
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    fp = B_.foot_points(S); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(B_.foot_xy(d_st, fp[0]) + B_.foot_xy(d_st, fp[1]))
    ieff = np.array([1.0/float(S["Minv_key"][dof, dof]) for dof in J["dof"]]); arm_set = set(arm_a)
    for i, a in enumerate(J["aid"]):
        om = OMEGA_ARM if int(a) in arm_set else ctl.p["stiff"]; kp = om*om*ieff[i]; BI._as_servo(m, int(a), kp, 2.0*np.sqrt(kp*ieff[i]), float(J["tau"][i]))
    # fingers: the stock Dex3 servo (kp 500, dampratio 1 on the joint's own inertia + armature), torque limit = frac x declared rating
    hand = Hand(m); Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(FJ, fa):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); tau = float(m.jnt_actfrcrange[j][1])
        BI._as_servo(m, a, FINGER_KP, 2*np.sqrt(FINGER_KP*I), tau*(frac if n != side("right_hand_thumb_0_joint") else 1.0))
    RX = None
    if reflex:
        from engine import grip_reflex as GR; RX = GR.GripReflex(m, [ob], o['mass'], frac, fa, FJ)     # grip-load reflex (GRIP_REFLEX=1 active, else monitor only)
    finger_lim0 = [m.actuator_forcerange[a].copy() for a in fa] if measure else None
    for (a_, dof, qad, tau, kp, kd) in S["held"]:
        if a_ not in fa: d.ctrl[a_] = S["q_settled"][qad]
    # --- grasp geometry (synthesised from the spec) -> hand target pose
    q_g = plan["q"]; fr = plan["frame"]; u_h = fr["u"]; c_h = fr["c"]
    sup = float(plan.get("support", 0.0))
    q_open, _ = synth(hand, plan["gtype"], plan["w"] + 2*margin, plan["e"], plan["h_c"], plan["H"], x0=fr["x"], phi=plan["phi"], support=sup)
    q_close, _ = synth(hand, plan["gtype"], max(plan["w"] - 0.03, 0.002), plan["e"], plan["h_c"], plan["H"], x0=fr["x"], phi=plan["phi"], support=sup)
    down_h = np.asarray(fr["down"], float)
    def rot(axis, ang):
        q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, axis, ang); Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, q); return Rm.reshape(3, 3)
    down_h = rot(u_h, tilt) @ down_h
    # world frame: u -> world x (rotated by yaw + object yaw is unknown to the controller: perception gives the object pose)
    obj_q = d.qpos[oa + 3:oa + 7].copy(); Ro = np.zeros(9); mujoco.mju_quat2Mat(Ro, obj_q); Ro = Ro.reshape(3, 3)
    # SCAFFOLD: the opposition directions the object allows (box: its 4 face normals; disc: 8 yaws; pen: the 2 normals
    # of its axis), each turned by the searched yaw; the one the arm reaches best (IK residual) is used
    if o["kind"] == "box" or "feature" in o:     # opposition across the planned (narrowest horizontal) extent; both pairs on a square section
        hs = o["feature"]["half"][:2] if "feature" in o else o["size"][:2]
        base = [v for i in (0, 1) if hs[i] <= min(hs) + 1e-12 for v in (Ro[:, i], -Ro[:, i])]
    elif o.get("axis") == "y": ax = Ro[:, 2]; nrm = np.cross(ax, [0, 0, 1.0]); base = [nrm, -nrm]
    else: base = [np.array([np.cos(a_), np.sin(a_), 0.0]) for a_ in np.arange(8)*np.pi/4]
    third_h = np.cross(down_h, u_h)
    def R_of(ux):
        ux = np.array(ux, float); ux[2] = 0; ux /= np.linalg.norm(ux); uw = rot([0, 0, 1], yaw) @ ux; third_w = np.cross([0, 0, -1.0], uw)
        return np.stack([uw, [0, 0, -1.0], third_w], 1) @ np.stack([u_h, down_h, third_h], 1).T
    if OFFSET_FRAME == "object":     # perceived yaw relative to the object's nominal orientation
        q_nom = np.array([1.0, 0, 0, 0])
        if o.get("axis") == "y": mujoco.mju_axisAngle2Quat(q_nom, [1, 0, 0], np.pi/2)
        Rn = np.zeros(9); mujoco.mju_quat2Mat(Rn, q_nom); Rrel = Ro @ Rn.reshape(3, 3).T; oyaw = float(np.arctan2(Rrel[1, 0], Rrel[0, 0]))
        off = rot([0, 0, 1.0], oyaw) @ off
    p_obj = d.xpos[ob].copy()
    if "feature" in o: p_obj = p_obj + Ro @ np.array([o["feature"]["xy"][0], o["feature"]["xy"][1], 0.0])     # H5a: grasp the declared feature
    p_c = np.array([p_obj[0], p_obj[1], TOP + plan["h_c"]]) + off
    lo = np.array([m.jnt_range[jid(n)][0] + 0.01 for n in ARM]); hi = np.array([m.jnt_range[jid(n)][1] - 0.01 for n in ARM])
    def dk_new():
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
        for n, qa_ in zip(FJ, fq): dk.qpos[qa_] = q_open[n]
        return dk
    down_0 = down_h.copy()
    def score_dirs(dt_):
        nonlocal down_h, third_h
        down_h = rot(u_h, dt_) @ down_0; third_h = np.cross(down_h, u_h); out = []
        for ux in base:
            dk = dk_new(); e_ = arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c + np.array([0, 0, 0.12]), R_of(ux)); e2 = arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c, R_of(ux))
            out.append((e_[0] + e2[0] + 0.05*(e_[1] + e2[1]), e2[0], dt_, ux))
        return out
    cands = score_dirs(0.0); best = min(cands, key=lambda c: c[0])
    # REACH SCAN (repair 2026-10-20): rotation about the opposition axis u leaves the pinch normals unchanged, so when the arm
    # cannot place the grasp centre within 1 mm (pen P1: 5-6 mm IK residual -> pads 3-6 mm above the equator), the nearest
    # reachable tilt about u is taken instead of a misplaced grasp. Same rule for every object; inactive when reachable.
    if REACHSCAN and best[1] > 0.001:
        for dt_ in (0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4):
            cands += score_dirs(dt_)
            ok_ = [c for c in cands if c[1] <= 0.001]
            if ok_: best = min(ok_, key=lambda c: abs(c[2])); break
        else: best = min(cands, key=lambda c: c[0])
    down_h = rot(u_h, best[2]) @ down_0; third_h = np.cross(down_h, u_h); tilt_scan = best[2]
    R_star = R_of(best[3]); dk = dk_new()
    ik_e = []
    for dz in (0.12, 0.0, LIFT):
        ik_e.append(arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c + np.array([0, 0, dz]), R_star))
        if dz == 0.12: q_pre = dk.qpos[arm_q].copy()
        elif dz == 0.0: q_grasp = dk.qpos[arm_q].copy()
        else: q_lift = dk.qpos[arm_q].copy()
    dkz = dk_new(); dkz.qpos[arm_q] = q_grasp; mujoco.mj_kinematics(m, dkz)
    Rk = dkz.xmat[hb].reshape(3, 3); kin_z = float((dkz.xpos[hb] + Rk @ c_h)[2] - (TOP + plan["h_c"]))
    dk.qpos[arm_q] = q_pre; via = np.array([0.12, p_c[1], TOP + 0.22]); arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, via, R_star); q_via = dk.qpos[arm_q].copy()   # clear the table edge first
    pre_clear = None
    if PRECLEAR:
        # PRE-SHAPE CLEARANCE CERTIFICATE (repair 2026-10-20): at the planned grasp pose with the open pre-shape, every hand
        # geom must clear the object by >= 3 mm, else the descent strikes it before the close (pen: middle_1 hit the pen
        # at 2.3 N during the descent in the nominal run). The opening is widened in 3 mm steps (<= 5) until it does.
        hg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(HAND)} and (m.geom_contype[g] or m.geom_conaffinity[g])]
        ogid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom"); ft = np.zeros(6)
        for k_ in range(6):
            dc = mujoco.MjData(m); dc.qpos[:] = d.qpos; dc.qpos[arm_q] = q_grasp
            for n, qa_ in zip(FJ, fq): dc.qpos[qa_] = q_open[n]
            mujoco.mj_forward(m, dc); pre_clear = min(float(mujoco.mj_geomDistance(m, dc, g, ogid, 0.05, ft)) for g in hg)
            if pre_clear >= 0.003 or k_ == 5: break
            margin += 0.003; q_open, _ = synth(hand, plan["gtype"], plan["w"] + 2*margin, plan["e"], plan["h_c"], plan["H"], x0=fr["x"], phi=plan["phi"], support=sup)
    preshape_gap = None; preshape_pair = None
    if PRESHAPE in ("clear", "clear10", "clear_fb"):
        # The opening that leaves the most room between ANY hand geom and ANY non-robot obstacle (object parts, fixtures; not
        # the table or floor, which the plan already clears) at the planned grasp pose: symmetric margins 1-16 mm.
        hand_b = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(HAND) or b == hb}
        robot_root = int(m.body_rootid[bid("pelvis")])
        hg_ = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hand_b and (m.geom_contype[g] or m.geom_conaffinity[g])]
        tbl_ = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        obs_ = [g for g in range(m.ngeom) if int(m.body_rootid[int(m.geom_bodyid[g])]) != robot_root and g != tbl_
                and int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE) and (m.geom_contype[g] or m.geom_conaffinity[g])]
        ft_ = np.zeros(6); best_ = None
        for mm in range(1, 11 if PRESHAPE == "clear10" else 17):
            mg = 0.001*mm
            qo_, _ = synth(hand, plan["gtype"], plan["w"] + 2*mg, plan["e"], plan["h_c"], plan["H"], x0=fr["x"], phi=plan["phi"], support=sup)
            dc = mujoco.MjData(m); dc.qpos[:] = d.qpos; dc.qpos[arm_q] = q_grasp
            for n, qa_ in zip(FJ, fq): dc.qpos[qa_] = qo_[n]
            mujoco.mj_forward(m, dc)
            gap, pair = min((float(mujoco.mj_geomDistance(m, dc, g1, g2, 0.05, ft_)), (g1, g2)) for g1 in hg_ for g2 in obs_)
            if best_ is None or gap > best_[0] + 1e-6: best_ = (gap, mg, qo_); preshape_pair = pair
        if PRESHAPE == "clear_fb" and best_[0] < 0.0:
            preshape_gap = best_[0]   # no opening clears: keep the default opening (margin, q_open as planned)
        else:
            preshape_gap, margin, q_open = best_
    # H2_APPROACH is read here, not at import. Absent or any value other than "side"
    # leaves q_level empty, so the descent below is the original vertical segment.
    q_level = None
    approach = None
    if os.environ.get("H2_APPROACH") == "side":
        approach, q_pre, q_level = _plan_side_approach(
            m, d, o, plan, hb, ob, arm_q, arm_d, lo, hi, c_h, p_c, R_star,
            u_h, down_h, third_h, q_open, q_pre, q_grasp, fq, margin)
    elif os.environ.get("H2_APPROACH") == "swept":
        approach, q_pre, q_level = _plan_swept_approach(
            m, d, o, plan, hb, ob, arm_q, arm_d, lo, hi, c_h, p_c, R_star,
            u_h, down_h, third_h, q_open, q_pre, q_grasp, fq, margin)
        if approach.get("status") != "VALID_APPROACH":
            return dict(ok=False, reasons=["approach_" + str(approach.get("status"))], approach=approach,
                        swept_status=approach.get("status"), dt=float(dt), lift=None, slip=None,
                        slip_hold=None, c_err_mm=None, pad_steps=0, stop_reason=None,
                        contact_at_seek=False, first_contact=None, cost=None, balanced=None)
    q_arm0 = d.qpos[arm_q].copy(); qf0 = d.qpos[fq].copy()
    vo = lambda: np.array([q_open[n] for n in FJ]); vc = np.array([q_close[n] for n in FJ])
    qo = vo()
    # schedule
    t_pre, t_desc, t_close, t_lift = (2.0, 3.2, 3.8, 4.2) if not SAGCORR else (2.0, 3.2, 4.2, 4.6); t_c1, t_c2 = 3.4, 3.6; t_lift_end = t_lift + 1.5; t_shake = t_lift_end + HOLD; t_end = t_shake + SHAKE["T"] + 0.5
    wp = ARM.index(side("right_wrist_pitch_joint"))
    def smooth(x): x = float(np.clip(x, 0, 1)); return x*x*(3 - 2*x)
    SC = {}; tgt_f = None; tg = np.array(d.ctrl); stats = dict(nonfoot=False, upright_min=1.0, obj_table_after_lift=False, pen=0.0)
    fl = S["floor"]; feet = S["foot_geoms"]; robot_geoms = {g for g in range(m.ngeom) if int(m.body_rootid[int(m.geom_bodyid[g])]) == int(m.body_rootid[bid("pelvis")])}; tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    rise_max = 0.0; c_err = 0.0; rel0 = None; slip = 0.0; slip_hold = 0.0; z_obj0 = float(d.xpos[ob][2]); z_lift = None; trace = []; fz_prev = 1e3
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(HAND) or b == hb}
    tbl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top"); og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
    og_set = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == ob}                                   # every object part (H5a)
    tbl_set = {tbl} | {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("fixture_")}
    contacts_at = {}; nsteps = int(t_end/dt); alpha = dt/((PLANT_LAG or LAG) + dt); W_pos = 0.0
    latched = None; stop_reason = None; pre_z = None; pre_base_z = None; body_ik_done = []; body_ik_res = None; last_fix = -1.0; pad_steps = 0; pad_q = None; q_up = None; contact_at_seek = False; first_hit = None
    meas = None
    if measure:
        meas = dict(events=[], trace=[], snaps={}, max_tangent=0.0, max_separ=0.0, world_at_loss=None, tangent_at_loss=None, legacy_at_loss=None, world0=None)
    # Default off. One false check per step. The log reads after mj_step and does not write ctrl, qpos, or the model.
    contact_log = os.environ.get("H2_CONTACT_LOG") == "1"
    log_t0 = float(os.environ.get("H2_LOG_T0", "9.20")) if contact_log else 0.0
    log_t1 = float(os.environ.get("H2_LOG_T1", "9.80")) if contact_log else -1.0
    log_scratch = mujoco.MjData(m) if contact_log else None
    log_prev_lin = None
    dense = []
    state_snap = os.environ.get("H2_STATE_SNAP") == "1"
    snap_times = []
    if state_snap:
        snap_times = [float(x) for x in os.environ.get(
            "H2_SNAP_TIMES", "9.200,9.300,9.330,9.360,9.375").split(",") if x.strip()]
    tend = float(os.environ["H2_TEND"]) if os.environ.get("H2_TEND") else None
    state_rows = []
    ctrl_trace = []
    fd = [int(m.jnt_dofadr[jid(n)]) for n in FJ] if contact_log else None
    thumb_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, side("right_hand_thumb_2_link")) if contact_log else -1
    index_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, side("right_hand_index_1_link")) if contact_log else -1
    for s in range(nsteps):
        t = s*dt
        k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc:
            ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0)
            if t < 1.2: qa_t = q_arm0 + smooth((t - 0.3)/0.9)*(q_via - q_arm0); qf_t = qf0 + smooth((t - 0.3)/1.0)*(qo - qf0)
            elif t < t_pre: qa_t = q_via + smooth((t - 1.2)/(t_pre - 1.2))*(q_pre - q_via); qf_t = qo
            elif t < t_desc and q_level is None:
                if BODY_IK and t >= t_pre + 0.2*len(body_ik_done) and len(body_ik_done) < 6:
                    dkb = dk_new(); dkb.qpos[arm_q] = q_grasp
                    body_ik_res = arm_ik(m, dkb, arm_q, arm_d, lo, hi, hb, c_h, p_c, R_star); q_grasp = dkb.qpos[arm_q].copy()
                    arm_ik(m, dkb, arm_q, arm_d, lo, hi, hb, c_h, p_c + np.array([0.0, 0.0, LIFT]), R_star); q_lift = dkb.qpos[arm_q].copy()
                    body_ik_done.append(round(t, 3))
                qa_t = q_pre + smooth((t - t_pre)/(t_desc - t_pre))*(q_grasp - q_pre); qf_t = qo
            elif t < t_desc:
                # Same 1.2 s window. The first half drops beside the contact. The second half
                # moves horizontally into the stored contact. Fingers stay open. Height is unchanged.
                t_mid = 0.5*(t_pre + t_desc)
                if t < t_mid: qa_t = q_pre + smooth((t - t_pre)/(t_mid - t_pre))*(q_level - q_pre)
                else: qa_t = q_level + smooth((t - t_mid)/(t_desc - t_mid))*(q_grasp - q_level)
                qf_t = qo
            elif SAGCORR and t < t_c2:
                k_ = 1 if t < t_c1 else 2
                if k_ not in SC:
                    Rh = d.xmat[hb].reshape(3, 3); err = p_c - (d.xpos[hb] + Rh @ c_h); err = err*min(1.0, 0.004/max(np.linalg.norm(err), 1e-9))
                    SC["corr"] = SC.get("corr", np.zeros(3)) + err; SC.setdefault("err_mm", []).append(np.round(1000*err, 1).tolist())
                    dk2 = dk_new(); dk2.qpos[arm_q] = q_grasp; arm_ik(m, dk2, arm_q, arm_d, lo, hi, hb, c_h, p_c + SC["corr"], R_star); q_prev = SC.get("qg", q_grasp)
                    SC[k_] = (q_prev, dk2.qpos[arm_q].copy()); SC["qg"] = SC[k_][1]
                    arm_ik(m, dk2, arm_q, arm_d, lo, hi, hb, c_h, p_c + SC["corr"] + np.array([0, 0, LIFT]), R_star); SC["ql"] = dk2.qpos[arm_q].copy()
                t0_ = t_desc if k_ == 1 else t_c1; qa_t = SC[k_][0] + smooth((t - t0_)/0.15)*(SC[k_][1] - SC[k_][0]); qf_t = qo
            elif t < t_close: qa_t = SC.get("qg", q_grasp); t0c = t_c2 if SAGCORR else t_desc; qf_t = qo + smooth((t - t0c)/(t_close - t0c))*(vc - qo)
            elif t < t_lift: qa_t = SC.get("qg", q_grasp); qf_t = vc
            else: qa_t = SC.get("qg", q_grasp) + smooth((t - t_lift)/(t_lift_end - t_lift))*(SC.get("ql", q_lift) - SC.get("qg", q_grasp)); qf_t = vc
            qa_t = qa_t.copy()
            if pre_z is None and t >= t_desc - 0.02:   # measurement only: pad height at the end of the descent, every track
                Rh_m = d.xmat[hb].reshape(3, 3); pre_z = float((d.xpos[hb] + Rh_m @ c_h)[2] - (TOP + plan["h_c"]))
                # split: the commanded arm pose on the ACTUAL body (base, legs, waist as they are now) vs the actual arm
                sc_ = mujoco.MjData(m); sc_.qpos[:] = d.qpos; sc_.qpos[arm_q] = qa_t; mujoco.mj_kinematics(m, sc_)
                pre_base_z = float((sc_.xpos[hb] + sc_.xmat[hb].reshape(3, 3) @ c_h)[2] - (TOP + plan["h_c"]))
            if TRACK in ("guard", "pad") and not (t_shake <= t < t_shake + SHAKE["T"]):
                Rh = d.xmat[hb].reshape(3, 3); pad_xyz = d.xpos[hb] + Rh @ c_h
                z_now = float(pad_xyz[2] - (TOP + plan["h_c"]))
                if pre_z is None and t >= t_desc - 0.02: pre_z = z_now
                # Guard watches the descent only. Pad watches the seek only. Nesting them aborted the seek.
                seeking = ((TRACK == "guard" and t_pre <= t < t_desc)
                           or (TRACK == "pad" and latched is None and stop_reason is None and t_desc <= t < t_close))
                hit_obj = hit_tbl = False
                if seeking:
                    for ci in range(d.ncon):
                        c = d.contact[ci]; geoms = {int(c.geom1), int(c.geom2)}
                        bodies = {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])}
                        if bodies & hand_bodies and (geoms & og_set): hit_obj = True
                        if bodies & hand_bodies and (geoms & tbl_set): hit_tbl = True
                if latched is None and seeking and (hit_obj or hit_tbl):
                    if TRACK == "pad" and pad_steps == 0: contact_at_seek = True
                    latched = d.qpos[arm_q].copy(); stop_reason = "object" if hit_obj else "table"
                    dk2 = dk_new(); dk2.qpos[arm_q] = latched
                    arm_ik(m, dk2, arm_q, arm_d, lo, hi, hb, c_h, pad_xyz + np.array([0.0, 0.0, LIFT]), R_star)
                    q_up = dk2.qpos[arm_q].copy()
                elif TRACK == "pad" and latched is None and t_desc <= t < t_close and z_now > 0.001 and (t - last_fix) >= 0.05 and pad_steps < 12:
                    err = np.array([0.0, 0.0, -min(0.004, z_now)])
                    dk2 = dk_new(); dk2.qpos[arm_q] = d.qpos[arm_q]
                    arm_ik(m, dk2, arm_q, arm_d, lo, hi, hb, c_h, pad_xyz + err, R_star)
                    pad_q = dk2.qpos[arm_q].copy(); last_fix = t; pad_steps += 1
                    arm_ik(m, dk2, arm_q, arm_d, lo, hi, hb, c_h, pad_xyz + err + np.array([0.0, 0.0, LIFT]), R_star)
                    q_up = dk2.qpos[arm_q].copy()
                elif TRACK == "pad" and latched is None and t >= t_desc and z_now <= 0.001 and stop_reason is None:
                    stop_reason = "reached"
                    if pad_q is None:
                        pad_q = d.qpos[arm_q].copy(); q_up = q_lift.copy()
                held = latched if latched is not None else pad_q
                if held is not None:
                    qa_t = held if (t < t_lift or q_up is None) else held + smooth((t - t_lift)/(t_lift_end - t_lift))*(q_up - held)
            if t_shake <= t < t_shake + SHAKE["T"]: qa_t[wp] += SHAKE["amp"]*np.sin(2*np.pi*SHAKE["f"]*(t - t_shake))
            tg[arm_a] = qa_t; tg[fa] = qf_t
            for (a_, dof, qad, tau, kp, kd) in S["held"]:
                if a_ not in fa: tg[a_] = S["q_settled"][qad]
            tgt_f = tg.copy() if tgt_f is None else tgt_f
            if RX is not None: RX.tick(m, d, t, t >= t_close)
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        if ARM_FF:   # bias feedforward on the arm servos: target + qfrc_bias/kp, inside the same ctrl and force ranges
            for a_, dof in zip(arm_a, arm_d):
                d.ctrl[a_] = np.clip(tgt_f[a_] + d.qfrc_bias[dof]/m.actuator_gainprm[a_][0], *m.actuator_ctrlrange[a_])
        if RX is not None: RX.step(m)
        BI.backemf_brake(m, d, S); qv0 = d.qvel.copy(); mujoco.mj_step(m, d)
        qm = 0.5*(qv0 + d.qvel); pw = d.actuator_force[J["aid"]]*qm[J["dof"]]; W_pos += float(np.where(pw > 0.0, pw, 0.0).sum())*dt
        if s % 5 == 0:
            fz = 0.0; obj_tbl = False; hl = set()
            for ci in range(d.ncon):
                c = d.contact[ci]
                if fl in (c.geom1, c.geom2):
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fz += fv[0]; oth = c.geom2 if c.geom1 == fl else c.geom1
                    if oth not in feet and oth in robot_geoms: stats["nonfoot"] = True
                if c.geom1 in og_set or c.geom2 in og_set:
                    oth = c.geom2 if c.geom1 in og_set else c.geom1
                    if oth in og_set: continue
                    if oth in tbl_set: obj_tbl = True
                    elif int(m.geom_bodyid[oth]) in hand_bodies: stats["pen_ho"] = min(stats.get("pen_ho", 0.0), float(c.dist)); hl.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])).replace(HAND + "_", ""))
                stats["pen"] = min(stats["pen"], float(c.dist))
            if first_hit is None and t >= t_pre:
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    bodies = {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])}
                    geoms = {int(c.geom1), int(c.geom2)}
                    kind = "object" if (bodies & hand_bodies and geoms & og_set) else ("table" if (bodies & hand_bodies and geoms & tbl_set) else None)
                    if kind is None: continue
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv)
                    Rh = d.xmat[hb].reshape(3, 3)
                    hand_b = int(m.geom_bodyid[c.geom1]) if int(m.geom_bodyid[c.geom1]) in hand_bodies else int(m.geom_bodyid[c.geom2])
                    link = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, hand_b) or ""
                    first_hit = dict(t=round(float(t), 4), kind=kind, link=link, pad_mm=round(1000*float((d.xpos[hb] + Rh @ c_h)[2] - (TOP + plan["h_c"])), 1), fn=round(float(fv[0]), 2), normal=[round(float(c.frame[i]), 4) for i in range(3)])
                    break
            fz_prev = fz; stats["upright_min"] = min(stats["upright_min"], float(d.xmat[tb][8]))
            R = d.xmat[hb].reshape(3, 3); rel = R.T @ (d.xpos[ob] - d.xpos[hb])
            if t >= t_lift_end and rel0 is None: rel0 = rel.copy(); z_lift = float(d.xpos[ob][2]); contacts_at["lift_end"] = sorted(hl)
            if rel0 is not None:
                sl = float(np.linalg.norm(rel - rel0)); slip = max(slip, sl)
                if t < t_shake: slip_hold = max(slip_hold, sl)
                if obj_tbl: stats["obj_table_after_lift"] = True
            if meas is not None:
                sm = _grasp_sample(m, d, ob, hb, hand_bodies)
                if meas["world0"] is None and rel0 is not None: meas["world0"] = d.xpos[ob].copy()
                world = None if meas["world0"] is None else float(np.linalg.norm(d.xpos[ob] - meas["world0"]))
                tangent = separ = None
                if rel0 is not None and sm["normal_h"] is not None:
                    delta = rel - rel0; separ = float(delta @ sm["normal_h"]); tang = delta - separ*sm["normal_h"]; tangent = float(np.linalg.norm(tang))
                    meas["max_tangent"] = max(meas["max_tangent"], tangent); meas["max_separ"] = max(meas["max_separ"], abs(separ))
                z_rel = float(d.xpos[ob][2]) - z_obj0

                def _snap(kind):
                    row = dict(t=round(float(t), 4), kind=kind, n_ho=sm["n_ho"], fn=sm["fn"], ft=sm["ft"], contacts=sm["contacts"],
                               tangent_mm=None if tangent is None else round(1000*tangent, 2), separ_mm=None if separ is None else round(1000*separ, 2),
                               world_mm=None if world is None else round(1000*world, 1), z_mm=round(1000*z_rel, 1), legacy_slip_mm=round(1000*slip, 1),
                               nefc=sm["nefc"], niter=sm["niter"])
                    if RX is not None:
                        row["reflex"] = _reflex_snap(RX, m, d)
                    return row

                if not any(e["kind"] == "first_contact" for e in meas["events"]) and sm["n_ho"] and t >= t_pre:
                    meas["events"].append(_snap("first_contact"))
                if not any(e["kind"] == "initial_lift" for e in meas["events"]) and z_rel >= 0.005:
                    meas["events"].append(_snap("initial_lift"))
                if rel0 is not None and "lift_done" not in meas["snaps"]:
                    meas["snaps"]["lift_done"] = _snap("lift_done"); meas["events"].append(meas["snaps"]["lift_done"])
                if t >= t_lift_end + 0.5 and "compare" not in meas["snaps"]:
                    meas["snaps"]["compare"] = _snap("hold_0.5s"); meas["events"].append(meas["snaps"]["compare"])
                if t >= t_shake and "shake" not in meas["snaps"]:
                    meas["snaps"]["shake"] = _snap("shake_onset"); meas["events"].append(meas["snaps"]["shake"])
                if tangent is not None and not meas.get("saw_slip") and tangent >= 0.0005:
                    meas["saw_slip"] = True; meas["events"].append(_snap("first_slip"))
                if tangent is not None and not meas.get("saw_gate") and tangent >= 0.005:
                    meas["saw_gate"] = True; meas["events"].append(_snap("gate_slip"))
                if rel0 is not None and not meas.get("saw_loss"):
                    if sm["n_ho"] == 0:
                        meas["loss_streak"] = meas.get("loss_streak", 0) + 1
                        if meas["loss_streak"] >= 2:
                            meas["saw_loss"] = True; meas["world_at_loss"] = world; meas["tangent_at_loss"] = meas["max_tangent"]; meas["legacy_at_loss"] = slip
                            meas["events"].append(_snap("contact_loss"))
                    else:
                        meas["loss_streak"] = 0
                if t >= t_lift_end and t <= t_shake + SHAKE["T"] and s % int(round(0.1/dt)) == 0:
                    tr = dict(t=round(float(t), 3), n_ho=sm["n_ho"], fn=sm["fn"], ft=sm["ft"],
                              mus=sorted({c["mu"] for c in sm["contacts"]}), tangent_mm=None if tangent is None else round(1000*tangent, 2),
                              world_mm=None if world is None else round(1000*world, 1), niter=sm["niter"])
                    if RX is not None:
                        tr["reflex"] = _reflex_snap(RX, m, d)
                    meas["trace"].append(tr)
            if abs(t - t_lift) < 2.5*dt:
                contacts_at["close"] = sorted(hl); Rh = d.xmat[hb].reshape(3, 3)
                c_err = float((d.xpos[hb] + Rh @ c_h)[2] - (TOP + plan["h_c"]))      # pad-midpoint height vs the synthesised contact height
            if t >= t_lift: rise_max = max(rise_max, float(d.xpos[ob][2]) - z_obj0)
            if record and s % REC_EVERY == 0: trace.append(d.qpos.copy())
            if any(abs(t - td) < 2.5*dt for td in dbg):
                Rh = d.xmat[hb].reshape(3, 3); cw = d.xpos[hb] + Rh @ c_h
                print(f"t {t:.2f} rel {np.round(1000*rel, 1)} quat {np.round(d.xquat[ob], 3)} c {np.round(cw, 4)} obj {np.round(d.xpos[ob], 4)} c-obj {np.round(cw - d.xpos[ob], 4)} fq {np.round(d.qpos[fq], 2)} tgt {np.round(d.ctrl[fa], 2)} hand-obj {sorted(hl)} pT {np.round(d.xpos[hb] + Rh @ fr['pT'], 4)} pF {np.round(d.xpos[hb] + Rh @ fr['pF'], 4)}", flush=True)
        if contact_log and log_t0 <= t <= log_t1:
            sample, log_prev_lin = _dense_contact_sample(
                m, d, ob, hb, hand_bodies, arm_q, arm_a, arm_d, fq, fa, fd, c_h,
                log_scratch, rel0, log_prev_lin, dt, t, thumb_b, index_b, wp)
            dense.append(sample)
        if state_snap and snap_times and t + 1e-12 >= min(snap_times) and (tend is None or t <= tend + 1e-12):
            # Reads the post-step state. Does not write ctrl, qpos, or the model.
            from engine.contact_branch import sum_hand_normal
            from engine.state_snapshot import capture as _capture_state
            fn_sum, _fn_rows = sum_hand_normal(m, d, hand_bodies, ob)
            ctrl_trace.append(dict(
                t=round(float(t), 6), ctrl=[float(v) for v in d.ctrl],
                qpos=[float(v) for v in d.qpos], fn=float(fn_sum),
            ))
            if any(abs(float(t) - ts) <= 0.51 * dt for ts in snap_times):
                row = _capture_state(m, d)
                row["label_s"] = round(float(t), 6)
                row["sim_time"] = float(d.time)
                row["alpha"] = float(alpha)
                row["scheduler_k"] = int(getattr(ctl, "_kc", -1))
                row["tgt_f"] = None if tgt_f is None else [float(v) for v in tgt_f]
                row["tg"] = [float(v) for v in tg]
                state_rows.append(row)
        if tend is not None and t + 1e-12 >= tend:
            break
    z_end = float(d.xpos[ob][2]); R = d.xmat[hb].reshape(3, 3)
    lift = (z_lift - z_obj0) if z_lift is not None else 0.0
    in_hand_end = bool(z_end > TOP + o["h"]/2 + 0.05)
    balanced = (not stats["nonfoot"]) and stats["upright_min"] > 0.85
    ok = bool(in_hand_end and lift >= LIFT - 0.01 and slip < SLIP_MAX and balanced and not stats["obj_table_after_lift"])
    reasons = [r for r, bad in (("dropped", not in_hand_end), ("lift<9cm", lift < LIFT - 0.01), ("slip>=5mm", slip >= SLIP_MAX), ("balance", not balanced), ("on_table_after_lift", stats["obj_table_after_lift"])) if bad]
    # shaped: a failed pick is ranked by how high the object rose and how far the pads closed from the planned contact height
    cost = (0 if in_hand_end else 1.0) + max(0.0, LIFT - 0.01 - max(lift, min(rise_max, LIFT)))*20 + min(slip, 0.02)*50 + (0 if balanced else 2.0) + (0.05*frac if in_hand_end else 20*abs(c_err))
    res = dict(ok=ok, reasons=reasons, cost=round(float(cost), 4), lift=round(lift, 4), slip=round(slip, 4), slip_hold=round(slip_hold, 4), z_end=round(z_end - TOP, 4),
               contacts_close=contacts_at.get("close"), contacts_lift=contacts_at.get("lift_end"), balanced=balanced, upright_min=round(stats["upright_min"], 3),
               ik_err_mm=[round(1000*e[0], 1) for e in ik_e], kin_z_mm=round(1000*kin_z, 1), grip_frac=round(frac, 3), tilt_scan=round(float(tilt_scan), 2), pre_clear_mm=None if pre_clear is None else round(1000*pre_clear, 1), margin_mm=round(1000*margin, 1), sag_err_mm=SC.get("err_mm"), rise_max=round(rise_max, 4), c_err_mm=round(1000*c_err, 1), pre_mm=None if pre_z is None else round(1000*pre_z, 1), pre_base_mm=None if pre_base_z is None else round(1000*pre_base_z, 1), preshape_gap_mm=None if preshape_gap is None else round(1000*preshape_gap, 2), preshape_worst=None if preshape_pair is None else [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[preshape_pair[0]])), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(preshape_pair[1])) or str(preshape_pair[1])], body_ik_pos_mm=None if body_ik_res is None else round(1000*body_ik_res[0], 2), body_ik_rot_rad=None if body_ik_res is None else round(body_ik_res[1], 4), pre_arm_mm=None if pre_base_z is None else round(1000*(pre_z - pre_base_z), 1), track=TRACK or "baseline", stop_reason=stop_reason, pad_steps=pad_steps, contact_at_seek=contact_at_seek, first_contact=first_hit, pen_min_mm=round(1000*stats["pen"], 2), pen_hand_obj_mm=round(1000*stats.get("pen_ho", 0.0), 2), dt=dt, W_pos=round(W_pos, 3))
    res["reflex"] = None if RX is None else RX.summary()
    if approach is not None: res["approach"] = approach
    if state_snap:
        res["state_snaps"] = state_rows
        res["ctrl_trace"] = ctrl_trace
        res["tend_s"] = tend
    if meas is not None:
        lim_ok = all(np.allclose(m.actuator_forcerange[a], u) for a, u in zip(fa, finger_lim0))
        og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
        res["measure"] = dict(events=meas["events"], trace=meas["trace"], snaps=meas["snaps"], finger_limit_unchanged=bool(lim_ok),
                              intact_tangent_m=round(meas["max_tangent"], 4), intact_separation_m=round(meas["max_separ"], 4),
                              world_at_loss_m=None if meas["world_at_loss"] is None else round(meas["world_at_loss"], 4),
                              tangent_at_loss_m=None if meas["tangent_at_loss"] is None else round(meas["tangent_at_loss"], 4),
                              legacy_at_loss_m=None if meas["legacy_at_loss"] is None else round(meas["legacy_at_loss"], 4),
                              legacy_slip_m=round(slip, 4), contact_lost=bool(meas.get("saw_loss")), reflex="off" if not reflex else "constructed",
                              obj_mass=round(float(m.body_mass[ob]), 6), obj_mu=round(float(m.geom_friction[og][0]), 4))
        if contact_log:
            res["measure"]["dense"] = dense
            res["measure"]["dense_window_s"] = [log_t0, log_t1]
            res["measure"]["dense_reads_only"] = True
        if RX is not None:
            res["measure"]["reflex_summary"] = RX.summary()
            res["measure"]["reflex_trace"] = [dict(t=a, G=b, Ft=c, frac=d, slip=int(e), util=f, Gcmd=g) for a, b, c, d, e, f, g in RX.trace]
    if record: res["trace"] = np.array(trace)
    if record and RX is not None: res["reflex_trace"] = RX.trace
    if verbose: print({k: v for k, v in res.items() if k != "trace"}, flush=True)
    return res


PERTS = {   # fresh perturbations: object pose (perceived exactly; the controller re-plans from the true pose) + mass + friction
    "P1": dict(dx=0.010, dy=-0.008, yaw=0.20, mass=1.15, mu=0.9),
    "P2": dict(dx=-0.008, dy=0.010, yaw=-0.25, mass=0.85, mu=0.85),
    "P3": dict(dx=0.006, dy=0.012, yaw=0.10, mass=1.25, mu=0.8),
    "P4": dict(dx=-0.012, dy=-0.006, yaw=-0.12, mass=1.1, mu=0.9),
}
TRAIN = {"T1": dict(dx=0.007, dy=0.007, yaw=0.15, mass=1.2, mu=0.85), "T2": dict(dx=-0.007, dy=-0.007, yaw=-0.15, mass=0.9, mu=0.9)}
# wider training set (H2_TRAIN=4): adds the off-diagonal corners at the validation scale (still distinct from P1-P4)
TRAIN4 = dict(TRAIN, T3=dict(dx=0.011, dy=-0.004, yaw=-0.22, mass=0.85, mu=0.82), T4=dict(dx=-0.004, dy=0.011, yaw=0.22, mass=1.25, mu=0.88))


def apply_object_perturbation(m, name, pert):
    """The P3 write: object mass, inertia, and sliding friction. Pose stays in the scene file."""
    pert = pert or {}; ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    m.body_mass[ob] = OBJECTS[name]["mass"]*pert.get("mass", 1.0); m.body_inertia[ob] = m.body_inertia[ob]*pert.get("mass", 1.0)/max(1e-9, 1.0)
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == ob: m.geom_friction[g][0] = CONTACT["friction"][0]*pert.get("mu", 1.0)
        if int(m.geom_bodyid[g]) == ob and "condim" in pert: m.geom_condim[g] = int(pert["condim"])   # fidelity probes only
    return ob


def run_one(name, z, dt, pert=None, record=False, seed=None, reflex=True, measure=False):
    """Fresh plant at dt with the perturbation applied (object pose in the scene; mass and friction scaling on the model)."""
    pert = pert or {}; S = plant(name, dt, {k: pert[k] for k in ("dx", "dy", "yaw") if k in pert}); m = S["m"]
    apply_object_perturbation(m, name, pert)
    plan = load_plan(name)
    return rollout(S, name, z, plan, record=record, seed=seed, reflex=reflex, measure=measure)


def _eval(args):
    name, z, dt, pert = args
    try:
        r = run_one(name, z, dt, pert); return r
    except Exception as ex:
        return dict(ok=False, reasons=[f"error {ex}"], cost=10.0)


def search(name, iters=30, seed=1, workers=6, pop=12, sigma=0.5, x0=None):
    import cma
    from multiprocessing import Pool
    out_dir = f"{OUT}/{name}"; os.makedirs(out_dir, exist_ok=True); log = open(f"{out_dir}/search_s{seed}.log", "a")
    es = cma.CMAEvolutionStrategy(np.zeros(NZ) if x0 is None else np.asarray(x0, float), sigma, dict(seed=seed, popsize=pop, bounds=[-2.0, 2.0], verbose=-9))
    best = (1e9, None, None); t0 = time.time()
    with Pool(workers, maxtasksperchild=1) as pool:
        for it in range(iters):
            X = es.ask(); TR = TRAIN4 if os.environ.get("H2_TRAIN") == "4" else TRAIN; conds = [None] + list(TR.values()); jobs = [(name, x, core.DT_OPT, c) for x in X for c in conds]
            RR = pool.map(_eval, jobs, chunksize=1); nc = len(conds)
            R = []
            for i_ in range(len(X)):
                rs = RR[i_*nc:(i_ + 1)*nc]; r0 = dict(rs[0]); r0["cost"] = float(np.mean([r["cost"] for r in rs]) + 0.5*max(r["cost"] for r in rs))
                r0["ok"] = all(r["ok"] for r in rs); r0["train"] = [(r["ok"], r.get("reasons"), r.get("slip")) for r in rs[1:]]; R.append(r0)
            F = [r["cost"] for r in R]; es.tell(X, F)
            i = int(np.argmin(F))
            if F[i] < best[0]: best = (F[i], X[i].tolist(), R[i])
            msg = f"it {it} best {best[0]:.4f} gen-best {F[i]:.4f} ok {sum(r['ok'] for r in R)}/{len(R)} | {json.dumps({k: R[i].get(k) for k in ('reasons', 'lift', 'slip', 'contacts_lift', 'grip_frac', 'train')})} ({time.time() - t0:.0f} s)"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            json.dump(dict(name=name, seed=seed, it=it, best_cost=best[0], z=best[1], res=best[2]), open(f"{out_dir}/search_s{seed}_best.json", "w"), indent=1, default=float)
            if best[2] is not None and best[2]["ok"] and it >= 5: break
    return best


def validate(name, z, workers=6):
    """Hard gates on FRESH plants: nominal + P1-P4 at dt 1 ms and 0.5 ms."""
    from multiprocessing import Pool
    jobs = []
    for dt in (0.001, 0.0005):
        jobs.append((name, z, dt, None))
        for k in PERTS: jobs.append((name, z, dt, PERTS[k]))
    with Pool(int(os.environ.get("H2_WORKERS", workers)), maxtasksperchild=1) as pool: R = pool.map(_eval, jobs, chunksize=1)
    keys = ["nominal"] + list(PERTS)
    rows = {f"{k}@{dt*1000:g}ms": r for (dt, k), r in zip([(dt, k) for dt in (0.001, 0.0005) for k in keys], R)}
    nom_ok = rows["nominal@1ms"]["ok"] and rows["nominal@0.5ms"]["ok"]
    rob = sum(rows[f"{k}@1ms"]["ok"] and rows[f"{k}@0.5ms"]["ok"] for k in PERTS)
    out = dict(name=name, z=list(map(float, z)), valid_both_dt=bool(nom_ok), robust_pass=int(rob), robust=bool(nom_ok and rob >= 3), rows=rows)
    json.dump(out, open(f"{OUT}/{name}/validation{'_noslip' if NOSLIP else ''}{'_' + CCD.replace('+', '') if CCD else ''}{'_objoff' if OFFSET_FRAME == 'object' else ''}{'_sag' if SAGCORR else ''}.json", "w"), indent=1, default=float); return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "predict"
    if cmd == "predict": print(json.dumps(predict(), indent=1, default=float))
    elif cmd == "smoke":
        name = sys.argv[2]; dt = float(sys.argv[3]) if len(sys.argv) > 3 else 0.001; t = time.time()
        S = plant(name, dt); print("ratings", {k: v for k, v in ratings_report(S).items()}, flush=True)
        plan = load_plan(name)
        rollout(S, name, np.zeros(NZ), plan, verbose=True); print(f"{time.time() - t:.0f} s")
    elif cmd == "search":
        name = sys.argv[2]; it = int(sys.argv[3]) if len(sys.argv) > 3 else 30; sd = int(sys.argv[4]) if len(sys.argv) > 4 else 1
        x0 = json.load(open(os.environ["H2_X0"]))["z"] if os.environ.get("H2_X0") else None
        b = search(name, it, sd, workers=int(os.environ.get("H2_WORKERS", "6")), sigma=float(os.environ.get("H2_SIGMA", "0.5")), x0=x0, pop=int(os.environ.get("H2_POP", "12"))); print("BEST", b[0], b[1])
    elif cmd == "validate":
        name = sys.argv[2]; z = json.load(open(sys.argv[3]))["z"]; v = validate(name, z)
        print(json.dumps({k: v[k] for k in ("valid_both_dt", "robust_pass", "robust")}), {k: (r["ok"], r["reasons"], r.get("slip")) for k, r in v["rows"].items()})
