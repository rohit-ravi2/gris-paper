"""WALL PUSH, CONTACT SURFACE FROM HAND GEOMETRY (2026-10-26). Extends engine.wall_push (unchanged; reused by import).

wall_push showed that its binding limit above 20 N is the CONTACT: with the flattest in-range Dex3 hand the thumb tip stands
2.9 cm proud of the palm face, touches first, and the hands slide outward on point contacts. Here the touching surface is chosen
from the hand's collision geometry by one rule, then wall_push's predictor, plan, palm law, stand CoP shift and gates are reused
with that surface as the force point.

GEOMETRY (spec only). For a hand posture (Dex3 finger joints; index and middle share their values, a grid of N_GRID values over
each joint's range: 3 thumb joints x 2 finger joints) MuJoCo collides each hand geom through its convex hull, so the vertices a
flat wall can touch are the faces of the convex hull of the union of the hand geoms' hull vertices (wrist_yaw_link frame). Every
hull facet normal n is a candidate wall normal ("press with the hand surface whose outward normal is n"); by construction
nothing on the hand stands proud of that plane, so a protruding thumb tip is excluded unless it lies in the facet's band.
Per candidate:
  * band: hull vertices within BAND = 2 mm of the supporting plane;
  * vertex polygon: area of the convex hull of the band projected on the plane (geometric support);
  * REALISED polygon: MuJoCo 3.2.7 makes ONE contact per geom pair for a mesh against the wall box (no multiccd), so the
    support the simulator can realise is the hull of one point per touching geom (the geom's band centroid); fewer than 3
    non-collinear geoms = no moment support (a point/line contact pivots). SCORE = realised area (tie: vertex area);
  * force point C = mean of the per-geom band centroids (equal share per touching geom);
  * finger rating: each touching geom carries F_hand/n_geoms along -n at its centroid; finger joint utilisation
    |J^T f| / tau_max must be <= 1 at F_hand = F/2 (linear in F, so F_cap_fingers);
  * self-collision: postures with hand geoms interpenetrating are excluded.
SELECTION RULE (the same for every F): walk the candidates by descending score; the first one that passes
  (1) finger capacity >= F/2 per hand; (2) arm IK places C on the wall point with n along +x at the REFERENCE member (wall_push's
  spec-only F_max member: its end pose and its F ~ 0 ramp-start pose), IK error < IK_TOL; (3) clearance: no non-hand robot vertex
  within CLEAR of the wall plane at the reference end pose; (4) friction: the facet normal is within the friction cone of +x
  (margin = atan(mu) - angle > 0) and the palm law's per-hand force at the reference pose has |f_t| < mu f_n (margin reported);
  (5) wrist ratings: |J_wrist^T f| at F/2 per hand (pure normal force at C) <= tau_max for the 3 wrist joints.
The left hand uses the mirror (wrist-frame y -> -y) of the right hand's choice; the mirror posture is found by sign per joint and
its vertex mismatch is checked.

CONSTRUCTION: wall_push's PALM_C / PALM_N are bound to the chosen (C, n) per hand and wall_push.flat_hand to the chosen finger
posture (module attributes set at import of this module's run/predict, nothing edited on disk); RES points at
results/wall_push_contact. Everything else (pose family, capacity LP with the force at C, continuity-enforced ramp, stand
controller and CoP shift, arm gain rule, palm law at the measured contact centre, hybrid split, force loop, gates) is
wall_push's code. The palm-slip gate therefore measures the travel of C (a hand-fixed point at the contact) in the wall plane.

VARIANTS (after ladder.json, kept separate): law_variant 'normal' (pure wall-normal force per hand: no internal tangential force),
'seat' / 'seat_normal' (force at the planned centroid C instead of the measured contact), 'align' (plus a world-frame moment
aligning the facet with the wall, K = F_hand r^2 / BAND). CLI: choose | predict | run | ladder [--law_variant] | variants |
diagnose | heel | report. Results and the reading: results/wall_push_contact/RESULTS.md.
"""
import os, sys, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from scipy.spatial import ConvexHull
from scipy.spatial import QhullError
from engine import wall_push as WP

ROOT = WP.ROOT
RES = os.path.join(ROOT, "results", "wall_push_contact")
BAND = 0.002          # m: vertices within this of the wall plane form the contact set
N_GRID = 5            # values per finger joint (thumb 0/1/2, index=middle 0/1) over the joint range
CLEAR = 0.005         # m: non-hand robot vertices must stay this far from the wall plane at the reference end pose
TOPK = 200            # candidates walked by the selection rule before giving up
NORM_DEDUPE = 1e-3    # facet normals equal within this are one candidate
FINGER_JOINTS = ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]
FREE = ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1"]    # middle_k = index_k (one finger curl shared)


# ------------------------------------------------------------------------------------------------ hand geometry
_HULLV = {}
def _geom_hull_local(m, g):
    """Hull vertices of geom g in its own frame (mesh: convex hull of the mesh vertices; box: 8 corners)."""
    key = (id(m), g)
    if key not in _HULLV:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]; a = m.mesh_vertadr[mid]; V = np.array(m.mesh_vert[a:a + m.mesh_vertnum[mid]], float)
            V = V[ConvexHull(V).vertices]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            s = m.geom_size[g]; V = np.array([[sx*s[0], sy*s[1], sz*s[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        else:
            raise ValueError(f"hand geom {g} of type {m.geom_type[g]} not handled")
        _HULLV[key] = V
    return _HULLV[key]


def finger_joint_ids(m, s):
    side = "right" if s == "r" else "left"
    return {k: WP._jid(m, f"{side}_hand_{k}_joint") for k in FINGER_JOINTS}


def hand_points(m, d, H, s):
    """Hull vertices of every collision geom of hand s, in the wrist_yaw_link frame, and their geom ids (kinematics done)."""
    wb = H["wb"][s]; R = d.xmat[wb].reshape(3, 3); o = d.xpos[wb]; P = []; G_ = []
    for g in H["hand_g"][s]:
        V = _geom_hull_local(m, g) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        P.append((V - o) @ R); G_ += [g]*len(V)
    return np.vstack(P), np.array(G_)


def posture_grid(m, n=N_GRID):
    """Right-hand postures: n values over each FREE joint's range (index and middle shared). List of {joint key: value}."""
    J = finger_joint_ids(m, "r"); axes = [np.linspace(*m.jnt_range[J[k]], n) for k in FREE]
    out = []
    for vals in np.array(np.meshgrid(*axes, indexing="ij")).reshape(len(FREE), -1).T:
        p = dict(zip(FREE, map(float, vals))); p["middle_0"] = p["index_0"]; p["middle_1"] = p["index_1"]; out.append(p)
    return out


def apply_posture(m, q, s, post):
    q = np.array(q, float); J = finger_joint_ids(m, s)
    for k, v in post.items(): q[m.jnt_qposadr[J[k]]] = float(np.clip(v, *m.jnt_range[J[k]]))
    return q


def _area2d(X):
    if len(X) < 3: return 0.0
    try: return float(ConvexHull(X).volume)
    except QhullError: return 0.0


def _basis(nrm):
    a = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(nrm, a); e1 /= np.linalg.norm(e1); return e1, np.cross(nrm, e1)


def facet_candidates(P, G_, band=BAND, min_geoms=1):
    """Every distinct facet normal of the hand hull -> its contact band and polygon areas. Deterministic order. Candidates
    touching fewer than min_geoms geoms are skipped before the (costly) polygon areas."""
    hull = ConvexHull(P); eq = hull.equations[:, :3]; eq = eq/np.linalg.norm(eq, axis=1)[:, None]
    key = np.round(eq/NORM_DEDUPE).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True); N = eq[np.sort(first)]
    Ht = np.ascontiguousarray(N @ P.T); hmax = Ht.max(1); gl, gstart = np.unique(G_, return_index=True)   # G_ is grouped by geom
    hg = np.maximum.reduceat(Ht, gstart, axis=1); ng = (hg >= (hmax - band)[:, None]).sum(1)
    out = []
    for k in np.where(ng >= min_geoms)[0]:
        nrm = N[k]; idx = np.nonzero(Ht[k] >= hmax[k] - band)[0]; Pb = P[idx]
        e1, e2 = _basis(nrm); X = np.c_[Pb @ e1, Pb @ e2]
        gs, inv = np.unique(G_[idx], return_inverse=True); cnt = np.bincount(inv)
        cents = np.stack([np.bincount(inv, Pb[:, i]) for i in range(3)], 1)/cnt[:, None]; gs = gs.tolist()
        Xc = np.c_[cents @ e1, cents @ e2]
        out.append(dict(n=nrm, C=cents.mean(0), geoms=gs, area_vert=_area2d(X), area_real=_area2d(Xc), n_geoms=len(gs), h=float(hmax[k]),
                        cents=cents))
    return out


def _self_collides(m, d, H, s):
    hg = set(H["hand_g"][s])
    for i in range(d.ncon):
        c = d.contact[i]
        if c.geom1 in hg and c.geom2 in hg and c.dist < -1e-4: return True
    return False


def finger_util(m, d, H, s, cand, F_hand, tm):
    """Max finger-joint utilisation when each touching geom carries F_hand/n_geoms along -n (wall on hand) at its band centroid."""
    wb = H["wb"][s]; R = d.xmat[wb].reshape(3, 3); o = d.xpos[wb]; jp = np.zeros((3, m.nv)); tau = np.zeros(m.nv)
    fw = -(R @ cand["n"])*F_hand/cand["n_geoms"]
    for g, c in zip(cand["geoms"], cand["cents"]):
        mujoco.mj_jac(m, d, jp, None, o + R @ c, int(m.geom_bodyid[g])); tau += jp.T @ fw
    J = finger_joint_ids(m, s); u = 0.0; worst = None
    for k, j in J.items():
        a = [a_ for a_ in range(m.nu) if int(m.actuator_trnid[a_][0]) == j][0]; uk = abs(tau[m.jnt_dofadr[j]])/tm[a]
        if uk > u: u, worst = uk, k
    return float(u), worst


def wrist_obstacle_points(m, q_base, s="r"):
    """Hull vertices of the wrist_pitch_link geoms (the wrist housing right behind the palm) in the wrist_yaw_link frame at wrist
    yaw = 0: a wall plane must leave them >= CLEAR behind (screening; the IK-stage clearance check is the authoritative one)."""
    H = WP.handles(m); d = mujoco.MjData(m); q = np.array(q_base, float); side = "right" if s == "r" else "left"
    q[m.jnt_qposadr[WP._jid(m, f"{side}_wrist_yaw_joint")]] = 0.0; d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    pb = WP._bid(m, f"{side}_wrist_pitch_link"); wb = H["wb"][s]; R = d.xmat[wb].reshape(3, 3); o = d.xpos[wb]; P = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == pb and (m.geom_contype[g] or m.geom_conaffinity[g]):
            P.append((_geom_hull_local(m, g) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - o) @ R)
    return np.vstack(P)


def _enum_chunk(args):
    m, q_base, items = args
    from engine import leverage as LV
    H = WP.handles(m); d = mujoco.MjData(m); tm = LV.tau_max(m); out = []; O = wrist_obstacle_points(m, q_base)
    for ip, post in items:
        d.qpos[:] = apply_posture(m, q_base, "r", post); mujoco.mj_fwdPosition(m, d)
        if _self_collides(m, d, H, "r"): continue
        P, G_ = hand_points(m, d, H, "r")
        for ic, c in enumerate(facet_candidates(P, G_, min_geoms=3)):
            if c["n_geoms"] < 3 or c["area_real"] <= 0: continue
            gap = c["h"] - float((O @ c["n"]).max())
            if gap < CLEAR: continue
            c["wrist_gap"] = gap
            u1, wk = finger_util(m, d, H, "r", c, 1.0, tm)
            c.update(post=post, ip=ip, ic=ic, finger_util_per_N=u1, finger_worst=wk, F_hand_cap_fingers=(1.0/u1 if u1 > 1e-12 else np.inf),
                     bodies=sorted(set(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) for g in c["geoms"])))
            out.append(c)
    return out


def enumerate_candidates(m, q_base, n=N_GRID, posts=None, workers=1):
    """All (posture, facet) candidates of the right hand, scored, sorted by the rule's key (realised area, vertex area, index).
    Deterministic: the order does not depend on workers."""
    WP.park_wall(m); posts = posture_grid(m, n) if posts is None else posts; items = list(enumerate(posts))
    if workers > 1:
        import multiprocessing as mp
        chunks = [(m, q_base, items[i::workers*4]) for i in range(workers*4)]
        with mp.get_context("fork").Pool(workers) as pool: parts = pool.map(_enum_chunk, chunks, chunksize=1)
        out = [c for p_ in parts for c in p_]
    else: out = _enum_chunk((m, q_base, items))
    out.sort(key=lambda c: (-round(c["area_real"], 9), -round(c["area_vert"], 9), c["ip"], c["ic"]))
    return out


def _hausdorff(A, B):
    from scipy.spatial import cKDTree
    return float(max(cKDTree(B).query(A)[0].max(), cKDTree(A).query(B)[0].max()))


def mirror_posture(m, q_base, post):
    """Left-hand posture mirroring the right one (wrist-frame y -> -y). The vendor Dex3 meshes are NOT exact mirrors (palm mesh up to
    1 cm, finger links 4-7 mm), so each joint's sign is chosen, in chain order, to minimise the mismatch of the geoms it moves.
    Returns (left posture, Hausdorff mismatch of the whole hand, m)."""
    H = WP.handles(m); d = mujoco.MjData(m); Jr = finger_joint_ids(m, "r"); Jl = finger_joint_ids(m, "l")
    d.qpos[:] = apply_posture(m, q_base, "r", post); mujoco.mj_kinematics(m, d); Pr, Gr = hand_points(m, d, H, "r"); Pr = Pr @ MIRROR
    pos = {g: i for i, g in enumerate(H["hand_g"]["l"])}; posr = {g: i for i, g in enumerate(H["hand_g"]["r"])}
    pl = {k: -post[k] for k in FINGER_JOINTS}
    for k in FINGER_JOINTS:
        bl = int(m.jnt_bodyid[Jl[k]]); moved = [g for g in H["hand_g"]["l"] if WP._under(m, g, bl)]
        rg = [H["hand_g"]["r"][pos[g]] for g in moved]; best = (np.inf, None)
        for sg in (-1.0, 1.0):
            pl[k] = sg*post[k]; d.qpos[:] = apply_posture(m, q_base, "l", pl); mujoco.mj_kinematics(m, d); Pl, Gl = hand_points(m, d, H, "l")
            e = _hausdorff(Pl[np.isin(Gl, moved)], Pr[np.isin(Gr, rg)])
            if e < best[0] - 1e-12: best = (e, sg)
        pl[k] = best[1]*post[k]
    d.qpos[:] = apply_posture(m, q_base, "l", pl); mujoco.mj_kinematics(m, d); Pl, _ = hand_points(m, d, H, "l")
    return pl, _hausdorff(Pl, Pr)


def left_facet(m, q_base, pl, n_mirror):
    """The left hand's own hull facet (at the mirrored posture) whose normal is nearest the mirrored right normal."""
    H = WP.handles(m); d = mujoco.MjData(m); d.qpos[:] = apply_posture(m, q_base, "l", pl); mujoco.mj_kinematics(m, d)
    P, G_ = hand_points(m, d, H, "l"); fc = facet_candidates(P, G_, min_geoms=1)
    return max(fc, key=lambda c: float(c["n"] @ n_mirror))


MIRROR = np.diag([1.0, -1.0, 1.0])


# ------------------------------------------------------------------------------------------------ selection rule (spec only)
MIRROR_TOL = 0.015       # m: Hausdorff mismatch allowed between the left hand and the mirrored right hand (vendor meshes differ <= ~1 cm)
_MIR = {}


def reference_member():
    """wall_push's spec-only F_max member (end pose and F ~ 0 ramp-start pose): the fixed reference for reachability."""
    p = json.load(open(os.path.join(ROOT, "results", "wall_push", "prediction.json")))["prediction"]["pose"]
    return dict(waist_end=p["waist_pitch_end"], waist_start=p["waist_pitch_start"], crouch=p["crouch"], reach=p["reach"], dz=p["dz"],
                lean_end=p["lean_end_deg"], lean_start=p["lean_start_deg"])


class bound:
    """Bind wall_push's force point / normal / finger posture to a contact choice (module attributes, restored on exit)."""
    def __init__(self, ch, res=None): self.ch = ch; self.res = res
    def __enter__(self):
        self.old = (WP.PALM_C, WP.PALM_N, WP.flat_hand, WP.RES); bind(self.ch, self.res); return self
    def __exit__(self, *a): WP.PALM_C, WP.PALM_N, WP.flat_hand, WP.RES = self.old


def bind(ch, res=None):
    """Bind for the rest of the process (used by run/predict/ladder): PALM_C/PALM_N = the chosen force point and outward normal per
    hand (wrist_yaw_link frame), flat_hand = the chosen finger posture, RES = results/wall_push_contact (or res)."""
    WP.PALM_C = {s: np.asarray(ch["C"][s], float) for s in "rl"}
    WP.PALM_N = {s: np.asarray(ch["n"][s], float) for s in "rl"}
    posts = ch["post"]
    def hand_posture(m, q):
        out = {}
        for s in "rl":
            J = finger_joint_ids(m, s)
            for k, j in J.items(): out[int(m.jnt_qposadr[j])] = float(np.clip(posts[s][k], *m.jnt_range[j]))
        return out
    WP.flat_hand = hand_posture
    WP.RES = res or RES; _BOUND.clear(); _BOUND["ch"] = ch


def _choice_from(c, m, q_base):
    """Right-hand candidate -> two-hand choice (left = mirror), with the mirror check."""
    key = (id(m), c["ip"])
    if key not in _MIR: _MIR[key] = mirror_posture(m, q_base, c["post"])
    pl, err = _MIR[key]; lf = left_facet(m, q_base, pl, MIRROR @ c["n"])
    return dict(C={"r": np.asarray(c["C"]).tolist(), "l": lf["C"].tolist()}, n={"r": np.asarray(c["n"]).tolist(), "l": lf["n"].tolist()},
                post={"r": dict(c["post"]), "l": pl}, mirror_err=err, left_normal_dev_deg=float(np.degrees(np.arccos(np.clip(lf["n"] @ (MIRROR @ c["n"]), -1, 1)))),
                left_n_geoms=lf["n_geoms"], left_area_real=lf["area_real"], left_area_vert=lf["area_vert"],
                area_real=c["area_real"], area_vert=c["area_vert"], n_geoms=c["n_geoms"],
                poly_radius=float(np.linalg.norm(np.asarray(c["cents"]) - np.asarray(c["C"]), axis=1).max()),
                bodies=c["bodies"], F_hand_cap_fingers=c["F_hand_cap_fingers"], finger_worst=c["finger_worst"], ip=c["ip"], ic=c["ic"])


def law_allocation(m, d, H, tm, F_ref, pts):
    """wall_push.law_torques' force allocation (same equations) returning the per-hand world forces f_r, f_l before scaling."""
    jp = np.zeros((3, m.nv)); Bs = []; ps = []
    for s in "rl":
        p = d.xpos[H["wb"][s]] + d.xmat[H["wb"][s]].reshape(3, 3) @ pts[s]; ps.append(p); mujoco.mj_jac(m, d, jp, None, p, H["wb"][s])
        Bs.append(jp[:, [int(m.jnt_dofadr[j]) for j in H["arm"][s]]].T)
    c = 0.5*(ps[0] + ps[1]); Lr = max(0.05, 0.5*np.linalg.norm(ps[0] - ps[1])); A = np.zeros((4, 6))
    for i, p in enumerate(ps):
        A[:3, 3*i:3*i+3] = np.eye(3); r_ = p - c; A[3, 3*i:3*i+3] = np.array([-r_[1], r_[0], 0.0])/Lr
    tgt = np.array([F_ref, 0, 0, 0.0]); Wt = np.r_[1.0/tm[H["aid"]["r"]]**2, 1.0/tm[H["aid"]["l"]]**2]
    Bb = np.zeros((14, 6)); Bb[:7, :3] = Bs[0]; Bb[7:, 3:] = Bs[1]; rho = 1e-3*np.max(1.0/Wt)/14.0
    f = np.linalg.solve(A.T @ A + rho*(Bb.T @ (Wt[:, None]*Bb)) + 1e-9*np.eye(6), A.T @ tgt)
    return f[:3], f[3:]


def check_candidate(S, ch, F, ref=None):
    """The rule's admissibility checks (1)-(5) for a two-hand choice at force F. Returns dict(ok, fail, numbers)."""
    from engine import leverage as LV
    m = S["m"]; q0 = WP._settled(S); ref = ref or reference_member(); out = dict(F=float(F))
    if ch["F_hand_cap_fingers"] < F/2: return dict(out, ok=False, fail="FINGER_RATING")
    if ch["mirror_err"] > MIRROR_TOL or ch["left_n_geoms"] < 3 or ch["left_area_real"] <= 0: return dict(out, ok=False, fail="MIRROR")
    with bound(ch):
        qe = WP.body_pose(m, q0, ref["lean_end"], ref["waist_end"], ref["crouch"])
        x_face, tg = WP.wall_targets(m, qe, ref["reach"], ref["dz"])
        qa, e1, e2 = WP.arm_ik(m, qe, tg); out.update(ik_err_end=e1, ik_orient_err_end=e2)
        if not (e1 < WP.IK_TOL and e2 < 2*WP.IK_TOL): return dict(out, ok=False, fail="IK_END")
        qs_ = WP.body_pose(m, q0, ref["lean_start"], ref["waist_start"], ref["crouch"])
        qb, f1, f2 = WP.arm_ik(m, qs_, tg, warm=qa)
        if not (f1 < WP.IK_TOL and f2 < 2*WP.IK_TOL): qb, f1, f2 = WP.arm_ik(m, qs_, tg)
        out.update(ik_err_start=f1)
        if not (f1 < WP.IK_TOL and f2 < 2*WP.IK_TOL): return dict(out, ok=False, fail="IK_START")
        q = np.array(qa)
        for adr, v in WP.flat_hand(m, q).items(): q[adr] = v
        H = WP.handles(m); d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_forward(m, d)
        xw, body = WP.wall_contact_face(m, q); WP.set_wall(m, xw); mujoco.mj_forward(m, d)
        hand = set(H["hand_g"]["r"]) | set(H["hand_g"]["l"]); wall = S["wall"]; ft = np.zeros(6); dmin = (np.inf, None)
        for g in range(m.ngeom):
            if g in hand or g == wall or int(m.geom_bodyid[g]) not in S["robot_bodies"] or not (m.geom_contype[g] or m.geom_conaffinity[g]): continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:      # exact for a convex hull against the (large) wall face
                mid = m.geom_dataid[g]; a = m.mesh_vertadr[mid]
                dist = xw - float((m.mesh_vert[a:a + m.mesh_vertnum[mid]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 0].max())
            else: dist = mujoco.mj_geomDistance(m, d, g, wall, 0.2, ft)
            if dist < dmin[0]: dmin = (float(dist), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])))
        WP.park_wall(m); out.update(clearance=dmin[0], clearance_body=dmin[1], first_touch_pred=body)
        if dmin[0] < CLEAR: return dict(out, ok=False, fail="CLEARANCE")
        mu = float(m.geom_friction[wall][0]); ang = 0.0; tm = LV.tau_max(m)
        for s in "rl":
            nw = d.xmat[H["wb"][s]].reshape(3, 3) @ WP.PALM_N[s]; ang = max(ang, float(np.arccos(np.clip(nw[0], -1, 1))))
        out.update(normal_angle_deg=np.degrees(ang), friction_margin_deg=np.degrees(np.arctan(mu) - ang))
        fr, fl = law_allocation(m, d, H, tm, F, WP.PALM_C); rat = max(np.hypot(f[1], f[2])/max(mu*f[0], 1e-9) for f in (fr, fl))
        out.update(law_ft_over_mufn=float(rat), law_fn_r=float(fr[0]), law_fn_l=float(fl[0]))
        jp = np.zeros((3, m.nv)); uw = 0.0; wj = None
        for s in "rl":
            wb = H["wb"][s]; p = d.xpos[wb] + d.xmat[wb].reshape(3, 3) @ WP.PALM_C[s]; mujoco.mj_jac(m, d, jp, None, p, wb)
            tau = jp.T @ np.array([-F/2, 0, 0])            # wall on hand
            for j, a in zip(H["arm"][s][4:], H["aid"][s][4:]):
                u = abs(tau[m.jnt_dofadr[j]])/tm[a]
                if u > uw: uw, wj = float(u), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        out.update(wrist_util=uw, wrist_worst=wj)
        if out["friction_margin_deg"] <= 0 or rat >= 1.0: return dict(out, ok=False, fail="FRICTION")
        if uw > 1.0: return dict(out, ok=False, fail="WRIST_RATING")
    return dict(out, ok=True, fail=None)


def choose(S, cands, Fs, topk=TOPK, log=None):
    """The selection rule at each F: first candidate (by score) passing check_candidate. Returns {F: (choice, check, rank)}."""
    m = S["m"]; q0 = WP._settled(S); res = {}; ref = reference_member(); cache = {}
    for F in Fs:
        for i, c in enumerate(cands[:topk]):
            key = (c["ip"], c["ic"])
            if key not in cache: cache[key] = _choice_from(c, m, q0)
            ch = cache[key]; ck = check_candidate(S, ch, F, ref)
            if log: log(F, i, ch, ck)
            if ck["ok"]: res[F] = (ch, ck, i); break
        else: res[F] = (None, None, None)
    return res


# ------------------------------------------------------------------------------------------------ choice on disk
def choice_path(): return os.path.join(RES, "choice.json")


def load_choice(path=None):
    doc = json.load(open(path or choice_path())); return doc["choice"]


def surface_label(ch):
    """Readable name of a surface: the touching links (palm = wrist_yaw_link geoms)."""
    lab = []
    for b in ch["bodies"]:
        b = b.replace("right_", "").replace("left_", "").replace("wrist_yaw_link", "palm").replace("hand_", "").replace("_link", "")
        lab.append(b)
    return "+".join(lab)


# ------------------------------------------------------------------------------------------------ rollout (wall_push.run + contact diagnostics)
def _hand_of(name14):
    """wall_push diag records body names cut to 14 chars: 'right_wrist_ya' (palm), 'right_hand_thu', ... -> (side, link) or None."""
    for side, s in (("right_", "r"), ("left_", "l")):
        if name14.startswith(side):
            rest = name14[len(side):]
            if rest.startswith("wrist_ya") or rest.startswith("wrist_yaw"): return s, "palm"
            if rest.startswith("hand_"):
                for k in ("thumb", "index", "middle"):
                    if k.startswith(rest[5:]) or rest[5:].startswith(k[:len(rest[5:])]): return s, k
                return s, "finger"
    return None


def contact_diagnostics(diag, t_hold0):
    """From wall_push.run's 10 ms diag samples: first-touch link/time, per-hand hold contact counts, measured contact polygon area
    (hull of that hand's contact points in the wall plane), force-weighted contact-centre travel in the hold."""
    out = dict(first_touch_link="none", first_touch_t=float("nan"))
    for e in diag:
        if e["contacts"]:
            nm = e["contacts"][0][0]; hh = _hand_of(nm); out["first_touch_link"] = (f"{hh[0]}_{hh[1]}" if hh else nm); out["first_touch_t"] = float(e["t"]); break
    for s in "rl":
        n_c = []; areas = []; prev = None; trav = 0.0; tri = 0
        for e in diag:
            if e["t"] < t_hold0: continue
            pts = []; fs = []
            for nm, fn, pos in e["contacts"]:
                hh = _hand_of(nm)
                if hh and hh[0] == s: pts.append(pos); fs.append(abs(fn))
            n_c.append(len(pts)); P = np.array(pts) if pts else np.zeros((0, 3))
            areas.append(_area2d(P[:, 1:]) if len(P) >= 3 else 0.0); tri += int(len(P) >= 3)
            if pts and sum(fs) > 1e-6:
                cc = (np.array(fs)[:, None]*P).sum(0)/sum(fs)
                if prev is not None: trav += float(np.linalg.norm(cc[1:] - prev[1:]))
                prev = cc
        k = max(1, len(n_c))
        out[f"hold_n_contacts_{s}"] = float(np.mean(n_c)) if n_c else 0.0
        out[f"hold_poly_area_cm2_{s}"] = float(np.mean(areas))*1e4 if areas else 0.0
        out[f"hold_frac_ge3_contacts_{s}"] = tri/k
        out[f"contact_centre_travel_{s}"] = trav
    out["contact_centre_travel_m"] = max(out["contact_centre_travel_r"], out["contact_centre_travel_l"])
    return out


_WP_LAW = WP.law_torques
_WP_ORIG = (WP.PALM_C, WP.PALM_N, WP.flat_hand, WP.RES)     # wall_push's own contact binding (restored for its own-contact runs)


def law_torques_normal(m, d, F_ref, H, tm, jp, pts=None):
    """FRICTION-CONE ALLOCATION (variant 'normal'): the same palm law, but each hand's commanded force is pure wall-normal,
    f_s = (F_ref/2) x (the only split with zero yaw moment and zero tangential force for two normal forces), tau = J^T f, scaled
    uniformly so no arm joint exceeds 0.9 tau_max. wall_push's torque-weighted least squares instead adds equal-and-opposite
    tangential forces (hands pushed apart along the wall) to lower the arm torques; on a frictional unilateral contact those
    internal forces are carried by friction and drive outward slip. Same signature/returns as wall_push.law_torques."""
    tau = np.zeros(m.nu)
    if F_ref <= 0: return tau, 1.0
    ts = []
    for s in "rl":
        p = WP.palm_point(d, H["wb"], s) if pts is None else d.xpos[H["wb"][s]] + d.xmat[H["wb"][s]].reshape(3, 3) @ pts[s]
        mujoco.mj_jac(m, d, jp, None, p, H["wb"][s]); ts.append(jp[:, [int(m.jnt_dofadr[j]) for j in H["arm"][s]]].T @ np.array([0.5*F_ref, 0.0, 0.0]))
    ts = np.concatenate(ts); tmax = np.r_[tm[H["aid"]["r"]], tm[H["aid"]["l"]]]; k = min(1.0, 0.9/max(1e-9, float(np.max(np.abs(ts)/tmax))))
    for i, a in enumerate(H["aid"]["r"] + H["aid"]["l"]): tau[a] = k*ts[i]
    return tau, k


def law_torques_seat(m, d, F_ref, H, tm, jp, pts=None):
    """SEATING (variant 'seat'): wall_push's allocation, but the force point is the planned polygon centroid C (bound PALM_C) and
    not the measured contact centre. With a support polygon, a single touching vertex plus a force line through C (inside the
    polygon) gives a moment about that vertex that rotates the hand until the other vertices touch; at the measured centre the
    moment about the touching vertex is zero and the hand never seats (ladder.json: ~1 contact per hand)."""
    return _WP_LAW(m, d, F_ref, H, tm, jp, None)


def law_torques_seat_normal(m, d, F_ref, H, tm, jp, pts=None):
    """'seat' + 'normal': pure wall-normal force per hand applied at the planned centroid C."""
    return law_torques_normal(m, d, F_ref, H, tm, jp, None)


def _poly_radius(m, d, H):
    """Largest distance from the force point C to a touching geom's band centroid (right hand at its current finger posture; the
    support polygon's reach). Computed once per process from the hand geometry."""
    if "r_poly" not in _BOUND:
        P, G_ = hand_points(m, d, H, "r"); nrm = np.asarray(WP.PALM_N["r"]); h = P @ nrm; idx = h >= h.max() - BAND
        cents = np.array([P[idx & (G_ == g)].mean(0) for g in sorted(set(G_[idx].tolist()))])
        _BOUND["r_poly"] = float(np.linalg.norm(cents - cents.mean(0), axis=1).max())
    return _BOUND["r_poly"]


def law_torques_align(m, d, F_ref, H, tm, jp, pts=None):
    """'seat_normal' + NORMAL ALIGNMENT (variant 'align'): a world-frame moment on each hand turning the chosen facet normal onto
    the wall normal, tau_h = K (n_w x x) - D w_hand, mapped by the hand's rotational Jacobian. GAIN RULE (one formula for every F):
    a force misplaced anywhere in the polygon (moment <= F_hand r) must tilt the hand by less than the band over the polygon,
    K = F_hand r^2 / BAND; D = K / w_arm (w_arm = wall_push's arm rate). Forces and moments share one uniform 0.9-rating scale."""
    tau = np.zeros(m.nu)
    if F_ref <= 0: return tau, 1.0
    r = _poly_radius(m, d, H); Fh = 0.5*F_ref; K = Fh*r*r/BAND; w_arm = 2.0*np.sqrt(WP.G/0.6); D = K/w_arm
    jr = np.zeros((3, m.nv)); ts = []; ex = np.array([1.0, 0, 0])
    for s in "rl":
        wb = H["wb"][s]; R = d.xmat[wb].reshape(3, 3); p = d.xpos[wb] + R @ WP.PALM_C[s]
        mujoco.mj_jac(m, d, jp, jr, p, wb); dofs = [int(m.jnt_dofadr[j]) for j in H["arm"][s]]
        nw = R @ WP.PALM_N[s]; om = jr[:, dofs] @ d.qvel[dofs]
        mom = K*np.cross(nw, ex) - D*om
        ts.append(jp[:, dofs].T @ np.array([Fh, 0.0, 0.0]) + jr[:, dofs].T @ mom)
    ts = np.concatenate(ts); tmax = np.r_[tm[H["aid"]["r"]], tm[H["aid"]["l"]]]; k = min(1.0, 0.9/max(1e-9, float(np.max(np.abs(ts)/tmax))))
    for i, a in enumerate(H["aid"]["r"] + H["aid"]["l"]): tau[a] = k*ts[i]
    return tau, k


_BOUND = {}
LAWS = {"wall_push": _WP_LAW, "normal": law_torques_normal, "seat": law_torques_seat, "seat_normal": law_torques_seat_normal, "align": law_torques_align}


def run(F, dt=0.001, law=True, seed=0, choice=None, law_variant="wall_push", **kw):
    """One rollout of wall_push.run with the geometry-chosen contact surface bound. Flat dict: wall_push.run's outputs + contact
    diagnostics (surface chosen, predicted polygon areas, first-touch link, measured hold polygon, contact-centre travel)."""
    ch = choice or load_choice(); bind(ch); diag = []; WP.law_torques = LAWS[law_variant]
    try: r = WP.run(F, dt, law=law, seed=seed, diag=diag, **kw)
    finally: WP.law_torques = _WP_LAW
    r.pop("trace", None)
    t_hold0 = kw.get("t_pre", WP.T_PRE) + kw.get("T_ramp", WP.T_RAMP)
    r.update(law_variant=law_variant, contact_surface=surface_label(ch), surface_area_real_cm2=float(ch["area_real"])*1e4, surface_area_vert_cm2=float(ch["area_vert"])*1e4,
             surface_n_geoms=int(ch["n_geoms"]), surface_F_hand_cap_fingers=float(ch["F_hand_cap_fingers"]), **contact_diagnostics(diag, t_hold0))
    return r


def band_at(P, G_, nrm, band=BAND):
    """Contact band of a hand point set for an arbitrary wall normal nrm (support function, no hull facet needed)."""
    h = P @ nrm; idx = np.nonzero(h >= h.max() - band)[0]; e1, e2 = _basis(nrm); Pb = P[idx]
    gs = sorted(set(G_[idx].tolist())); cents = np.array([Pb[G_[idx] == g].mean(0) for g in gs])
    return dict(geoms=gs, n_geoms=len(gs), h=float(h.max()), area_vert=_area2d(np.c_[Pb @ e1, Pb @ e2]), area_real=_area2d(np.c_[cents @ e1, cents @ e2]))


def palm_heel_scan(m, q_base, tilts_deg=tuple(range(0, 61, 2))):
    """Candidate (a), the palm heel by wrist extension: wall_push's flat-hand posture, wall normal tilted from the palm normal (+y)
    toward the heel (-x) by theta. Per theta: touching links, realised/vertex areas, wrist-housing gap."""
    H = WP.handles(m); d = mujoco.MjData(m); J = finger_joint_ids(m, "r"); fh = WP.flat_hand(m, q_base)
    post = {k: float(fh[int(m.jnt_qposadr[j])]) for k, j in J.items()}
    d.qpos[:] = apply_posture(m, q_base, "r", post); mujoco.mj_fwdPosition(m, d); sc = _self_collides(m, d, H, "r")
    P, G_ = hand_points(m, d, H, "r"); O = wrist_obstacle_points(m, q_base); rows = []
    for th in tilts_deg:
        t = np.radians(th); nrm = np.array([-np.sin(t), np.cos(t), 0.0]); b = band_at(P, G_, nrm)
        rows.append(dict(tilt_deg=th, bodies=sorted(set(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) for g in b["geoms"])),
                         n_geoms=b["n_geoms"], area_real_cm2=b["area_real"]*1e4, area_vert_cm2=b["area_vert"]*1e4, wrist_gap_m=b["h"] - float((O @ nrm).max())))
    return dict(posture=post, self_collides=bool(sc), rows=rows)


# ------------------------------------------------------------------------------------------------ CLI steps
LADDER_F = (20.0, 40.0, 60.0, 80.0)


def _enc(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, (set, tuple)): return list(o)
    return float(o)


def cmd_choose(workers=4, Fs=LADDER_F, n=N_GRID):
    """Geometry scoring + the selection rule at every ladder F; writes candidates.json and choice.json (spec only)."""
    os.makedirs(RES, exist_ok=True); t0 = time.time()
    S = WP._plant_cached(0.001); m = S["m"]; q0 = WP._settled(S)
    cands = enumerate_candidates(m, q0, n=n, workers=workers); t_enum = time.time() - t0
    lines = []
    def log(F, i, ch, ck): lines.append(dict(F=F, rank=i, surface=surface_label(ch), area_real_cm2=ch["area_real"]*1e4, **{k: v for k, v in ck.items() if k != "F"}))
    res = choose(S, cands, Fs, log=log)
    # named families from the brief, for the record: (a) flat hand (wall_push's posture) best facet, (b) closed fist, (c) global best
    fh = WP.flat_hand(m, q0); J = finger_joint_ids(m, "r")
    post_flat = {k: float(fh[int(m.jnt_qposadr[j])]) for k, j in J.items()}
    curl = {k: float(m.jnt_range[J[k]][1] if abs(m.jnt_range[J[k]][1]) > abs(m.jnt_range[J[k]][0]) else m.jnt_range[J[k]][0]) for k in ("index_0", "index_1", "middle_0", "middle_1")}
    posts_fist = [p_ for p_ in posture_grid(m, n) if all(abs(p_[k] - v) < 1e-9 for k, v in curl.items())]    # fingers fully curled, thumb over the grid
    named = {}
    for name, posts in (("a_flat_hand", [post_flat]), ("b_closed_hand", posts_fist)):
        cs = enumerate_candidates(m, q0, posts=posts); post = cs[0]["post"] if cs else posts[0]
        d = mujoco.MjData(m); d.qpos[:] = apply_posture(m, q0, "r", post); mujoco.mj_fwdPosition(m, d); H = WP.handles(m)
        P, G_ = hand_points(m, d, H, "r"); palm_n = np.array([0, 1.0, 0])
        band_palm = facet_candidates(P, G_, min_geoms=1)
        k = int(np.argmax([c_["n"] @ palm_n for c_ in band_palm])); cp = band_palm[k]
        named[name] = dict(posture=post, n_postures=len(posts), self_collides=bool(_self_collides(m, d, H, "r")), n_candidates_ge3=len(cs),
                           best=(dict(surface="+".join(cs[0]["bodies"]), area_real_cm2=cs[0]["area_real"]*1e4, area_vert_cm2=cs[0]["area_vert"]*1e4, n=cs[0]["n"],
                                      F_hand_cap_fingers=cs[0]["F_hand_cap_fingers"], global_rank=next((i for i, c_ in enumerate(cands) if np.allclose(c_["n"], cs[0]["n"]) and c_["post"] == cs[0]["post"]), None)) if cs else None),
                           facet_nearest_palm_normal=dict(n=cp["n"], geoms_bodies=sorted(set(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) for g in cp["geoms"])),
                                                          n_geoms=cp["n_geoms"], area_real_cm2=cp["area_real"]*1e4, area_vert_cm2=cp["area_vert"]*1e4))
    # (a') palm heel: flat-hand posture, facets tilted from the palm normal toward the heel (n_x < 0), best realised area
    cs_a = [c_ for c_ in enumerate_candidates(m, q0, posts=[post_flat]) if c_["n"][1] > 0.5 and c_["n"][0] < 0]
    named["a_palm_heel"] = (dict(surface="+".join(cs_a[0]["bodies"]), area_real_cm2=cs_a[0]["area_real"]*1e4, area_vert_cm2=cs_a[0]["area_vert"]*1e4, n=cs_a[0]["n"],
                                 tilt_from_palm_deg=float(np.degrees(np.arccos(cs_a[0]["n"][1]))), F_hand_cap_fingers=cs_a[0]["F_hand_cap_fingers"]) if cs_a else None)
    top = [dict(rank=i, surface="+".join(c_["bodies"]), area_real_cm2=c_["area_real"]*1e4, area_vert_cm2=c_["area_vert"]*1e4, n=c_["n"], C=c_["C"], post=c_["post"],
                F_hand_cap_fingers=c_["F_hand_cap_fingers"], finger_worst=c_["finger_worst"]) for i, c_ in enumerate(cands[:50])]
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(dict(created=stamp, n_grid=n, band=BAND, n_candidates=len(cands), enum_s=t_enum, top50=top, named=named, rule_log=lines), open(os.path.join(RES, "candidates.json"), "w"), indent=1, default=_enc)
    per_F = {str(F): (dict(rank=r_[2], surface=surface_label(r_[0]), check=r_[1]) if r_[0] else None) for F, r_ in res.items()}
    chosen = [r_[0] for r_ in res.values() if r_[0] is not None]
    same = all(c_["ip"] == chosen[0]["ip"] and c_["ic"] == chosen[0]["ic"] for c_ in chosen) if chosen else False
    if not chosen: raise RuntimeError("no admissible contact surface at any F")
    ch = res[max(F for F in Fs if res[F][0] is not None)][0]
    doc = dict(created=stamp, rule="first candidate by (realised polygon area, vertex polygon area) passing finger rating, IK end+start at the wall_push reference member, clearance, friction, wrist rating",
               same_surface_all_F=same, per_F=per_F, surface=surface_label(ch), choice=ch, wall_s=time.time() - t0)
    json.dump(doc, open(choice_path(), "w"), indent=1, default=_enc)
    return doc


def cmd_predict(workers=4, dt=0.001):
    """Spec-only prediction for the chosen contact (wall_push.predict with the force point bound): prediction.json, timestamped."""
    ch = load_choice(); bind(ch); t0 = time.time()
    p = WP.predict(dt, workers=workers, verbose=True); scan = p.pop("scan", None); stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(dict(created=stamp, dt=dt, scan=scan), open(os.path.join(RES, "prediction_scan.json"), "w"), default=_enc)
    doc = dict(created=stamp, note="spec-only prediction for the geometry-chosen contact surface (wall_push.predict with PALM_C/PALM_N bound to the "
               "chosen force point and normal), written before any wall_push_contact ladder rollout", surface=surface_label(ch), choice=ch, prediction=p, wall_s=time.time() - t0)
    json.dump(doc, open(os.path.join(RES, "prediction.json"), "w"), indent=1, default=_enc)
    return doc


def _run_job(args):
    F, dt, law, lv = args
    try: return run(F, dt, law=law, law_variant=lv)
    except Exception as ex: return dict(F_target=F, dt=dt, law=int(law), ok=0, reason=f"ERROR {type(ex).__name__}: {ex}", fail_gates="ERROR")


def _plan_job(args):
    F, dt = args; bind(load_choice()); WP.plan(F, dt); return F, dt


def cmd_ladder(out="ladder.json", workers=4, Fs=LADDER_F, law_variant="wall_push", note=""):
    bind(load_choice()); t0 = time.time()
    jobs = [(float(F), dt) for F in Fs for dt in (0.001, 0.0005)]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as p: p.map(_plan_job, jobs, chunksize=1)
    rjobs = [(F, dt, law, law_variant) for (F, dt) in jobs for law in (True, False)]
    with mp.get_context("fork").Pool(workers) as p: R = p.map(_run_job, rjobs, chunksize=1)
    pred = json.load(open(os.path.join(RES, "prediction.json")))
    doc = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), F_pred_max=pred["prediction"].get("F_max"), surface=pred["surface"], law_variant=law_variant, note=note, ladder=list(Fs), wall_s=time.time() - t0, runs=R)
    json.dump(doc, open(os.path.join(RES, out), "w"), indent=1, default=_enc)
    return doc


def _variant_job(args):
    contact, lv, F, dt = args
    try:
        if contact == "chosen": r = run(F, dt, law=True, law_variant=lv)
        else:                                   # wall_push's own contact (flat hand, palm centre), only the allocation swapped
            WP.PALM_C, WP.PALM_N, WP.flat_hand, WP.RES = _WP_ORIG; _BOUND.clear(); WP.law_torques = LAWS[lv]
            try: r = WP.run(F, dt, law=True)
            finally: WP.law_torques = _WP_LAW
            r.pop("trace", None)
        return dict(r, contact=contact, law_variant=lv)
    except Exception as ex: return dict(F_target=F, dt=dt, contact=contact, law_variant=lv, ok=0, fail_gates="ERROR", reason=f"{type(ex).__name__}: {ex}")


def cmd_variants(out="variants_F40.json", workers=4, F=40.0, dt=0.001):
    """Single-run diagnostics (not ladders) at one F: the chosen contact under each law variant, and wall_push's own contact with
    the friction-cone ('normal') allocation. Run AFTER ladder.json; recorded so every number in RESULTS.md is on disk."""
    jobs = [("chosen", lv, F, dt) for lv in ("wall_push", "normal", "seat", "seat_normal", "align")] + [("wall_push_flat_hand", "normal", F, dt)]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as p: R = p.map(_variant_job, jobs, chunksize=1)
    doc = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), F=F, dt=dt, runs=R)
    json.dump(doc, open(os.path.join(RES, out), "w"), indent=1, default=_enc); return doc


def _self_penetration(m, d, q):
    """Deepest robot-robot contact at q (m, bodies)."""
    d.qpos[:] = q; mujoco.mj_fwdPosition(m, d); w = (0.0, None)
    for i in range(d.ncon):
        c = d.contact[i]; b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 == 0 or b2 == 0: continue
        if c.dist < w[0]: w = (float(c.dist), f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1)}/{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2)}")
    return w


def cmd_diagnose(out="diagnostics.json", F_trace=40.0):
    """Mechanism numbers for RESULTS.md: (1) self-penetration of the plans' arm postures (wall_push's IK has no self-collision
    constraint), old and new contact; (2) the chosen facet's normal vs the wall normal over the hold of the F_trace / 1 ms law-on
    run, and the arm joint tracking error; (3) the palm law's internal tangential force at the reference pose per force point."""
    from engine import leverage as LV
    doc = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"))
    S = WP._plant_cached(0.001); m = S["m"]; d = mujoco.MjData(m); WP.park_wall(m); q0 = WP._settled(S); H = WP.handles(m); tm = LV.tau_max(m)
    pen = {}
    for tag, binder in (("old_flat_hand", None), ("chosen", load_choice())):
        if binder is None: WP.PALM_C, WP.PALM_N, WP.flat_hand, WP.RES = _WP_ORIG
        else: bind(binder)
        fh = WP.flat_hand(m, q0); rows = {}
        for F in LADDER_F:
            P_ = WP.plan(F, 0.001); ks = list(range(0, len(P_["qk"]), 6)) + [len(P_["qk"]) - 1]; ws = []
            for k in ks:
                q = np.array(P_["qk"][k])
                for a, v in fh.items(): q[a] = v
                ws.append(_self_penetration(m, d, q))
            rows[str(F)] = dict(knots=ks, deepest=min(w[0] for w in ws), pair=min(ws)[1], per_knot=[w[0] for w in ws])
        pen[tag] = rows
    doc["plan_self_penetration_m"] = pen
    # (3) internal tangential force of wall_push's allocation at the reference pose
    WP.PALM_C, WP.PALM_N, WP.flat_hand, WP.RES = _WP_ORIG; ref = reference_member()
    qe = WP.body_pose(m, q0, ref["lean_end"], ref["waist_end"], ref["crouch"]); x_face, tg = WP.wall_targets(m, qe, ref["reach"], ref["dz"])
    qa, _, _ = WP.arm_ik(m, qe, tg); q = np.array(qa)
    for a, v in WP.flat_hand(m, q0).items(): q[a] = v
    d.qpos[:] = q; mujoco.mj_forward(m, d); mu = float(m.geom_friction[S["wall"]][0]); lat = {}
    for tag, pts in (("old_palm_centre", WP.PALM_C), ("old_first_touch_vertex", WP.touch_points(m, q))):
        fr, fl = law_allocation(m, d, H, tm, 80.0, pts); lat[tag] = dict(f_r=fr, f_l=fl, ft_over_mufn=float(max(np.hypot(f[1], f[2])/(mu*f[0]) for f in (fr, fl))))
    ch = load_choice(); lat["chosen"] = json.load(open(choice_path()))["per_F"]["80.0"]["check"]["law_ft_over_mufn"]
    doc["law_internal_tangential_at_reference_80N"] = lat
    # (2) hand orientation over the hold
    bind(ch); r = WP.run(F_trace, 0.001, law=True, record=True); tr = r.pop("trace"); P_ = WP.plan(F_trace, 0.001); ang = []
    for qh in tr[::40]:
        d.qpos[:] = qh; mujoco.mj_kinematics(m, d)
        ang.append([float(np.degrees(np.arccos(np.clip((d.xmat[H["wb"][s]].reshape(3, 3) @ WP.PALM_N[s])[0], -1, 1)))) for s in "rl"])
    qa_plan = np.array(P_["qk"][-1]); X = WP._arm_index(m)
    doc["hold_facet_normal_angle_deg"] = dict(F=F_trace, every_s=40*WP.F_SAMPLE_DT, r_l=ang, final_arm_err_rad=(qa_plan[X["qa"]] - tr[-1][X["qa"]]).tolist(), arm_joints=WP.ARMS)
    WP.park_wall(m)
    json.dump(doc, open(os.path.join(RES, out), "w"), indent=1, default=_enc); return doc


def cmd_report(ladder_file="ladder.json", out="RESULTS.md", notes=""):
    """RESULTS.md: chosen surface and why, prediction vs found, every run with gates and contact diagnostics, the old ladder alongside."""
    pr = json.load(open(os.path.join(RES, "prediction.json"))); p = pr["prediction"]; L = json.load(open(os.path.join(RES, ladder_file)))
    chd = json.load(open(choice_path())); ch = chd["choice"]; cand = json.load(open(os.path.join(RES, "candidates.json")))
    old = json.load(open(os.path.join(ROOT, "results", "wall_push", "ladder.json")))["runs"]
    R = L["runs"]; Fs = sorted(set(r["F_target"] for r in R))
    def get(RR, F, dt, law): return next((r for r in RR if r["F_target"] == F and r["dt"] == dt and r["law"] == int(law)), None)
    found = [F for F in Fs if all((get(R, F, dt, True) or {}).get("ok") for dt in (0.001, 0.0005))]
    found_old = [F for F in Fs if all((get(old, F, dt, True) or {}).get("ok") for dt in (0.001, 0.0005))]
    found_off = [F for F in Fs if all((get(R, F, dt, False) or {}).get("ok") for dt in (0.001, 0.0005))]
    ck = chd["per_F"][str(max(float(k) for k, v in chd["per_F"].items() if v))]["check"]
    nm = cand["named"]; po = p.get("pose") or {}
    lines = [f"# Wall push with a geometry-chosen contact surface: {ladder_file}", "",
             f"Ladder created {L['created']}; palm-law allocation: **{L.get('law_variant', 'wall_push')}**. {L.get('note', '')}", "",
             f"**Surface chosen** (rule in `choice.json`, {chd['created']}): **{chd['surface']}**, the same at every F: {chd['same_surface_all_F']}. "
             f"Realised support polygon {ch['area_real']*1e4:.1f} cm^2 ({ch['n_geoms']} touching geoms; vertex polygon {ch['area_vert']*1e4:.1f} cm^2); "
             f"outward normal (wrist frame) {np.round(ch['n']['r'], 3).tolist()}, force point {np.round(ch['C']['r'], 3).tolist()} m; "
             f"finger capacity {ch['F_hand_cap_fingers']:.0f} N per hand ({ch['finger_worst']}); at 80 N: wrist util {ck['wrist_util']:.2f} ({ck['wrist_worst']}), "
             f"normal angle {ck['normal_angle_deg']:.2f} deg (friction margin {ck['friction_margin_deg']:.1f} deg), law |f_t|/(mu f_n) {ck['law_ft_over_mufn']:.3f}, "
             f"clearance {ck['clearance']*1e3:.0f} mm ({ck['clearance_body']}); rank {chd['per_F'][str(max(float(k) for k in chd['per_F']))]['rank']} of {cand['n_candidates']} candidates.", "",
             "Named candidates (right hand):",
             f"- (a) flat hand (wall_push posture), palm-normal facet: {json.dumps(nm['a_flat_hand']['facet_nearest_palm_normal']['geoms_bodies'])}, {nm['a_flat_hand']['facet_nearest_palm_normal']['n_geoms']} geom(s), "
             f"realised area {nm['a_flat_hand']['facet_nearest_palm_normal']['area_real_cm2']:.1f} cm^2; best facet of that posture: {json.dumps(nm['a_flat_hand']['best'], default=_enc)}",
             f"- (a') palm heel (flat hand tilted heel-first): {json.dumps(nm['a_palm_heel'], default=_enc)}",
             f"- (b) closed hand (fingers fully curled, thumb over the grid): {json.dumps(nm['b_closed_hand']['best'], default=_enc)}",
             f"- (c) global best over {cand['n_candidates']} (posture, facet) candidates = the rule's walk; see `candidates.json`.", "",
             f"- **Prediction** (spec only, `prediction.json`, written {pr['created']} before any ladder rollout): **F_max = {p.get('F_max', float('nan')):.1f} N** "
             f"(wall_push.predict with the force point at the chosen contact; old palm-centre prediction 76.6 N).",
             f"  - pose: lean {po.get('lean_end_deg')} deg (start {po.get('lean_start_deg')}), waist {po.get('waist_pitch_start')} -> {po.get('waist_pitch_end')}, crouch {po.get('crouch')}, reach {po.get('reach')}, dz {po.get('dz')}; "
             f"binding: {json.dumps(p.get('binding'), default=_enc)}",
             f"- **Found** (law on, every gate at BOTH dt): **{max(found) if found else 'none'} N** of {Fs} (old wall_push: {max(found_old) if found_old else 'none'} N). Law off passes at: {found_off or 'none'}.", "",
             "| F | dt | law | ok | failing gates | F_mean | err | contact | C slip (m) | foot (m) | pelvis (m) | body-wall | util_max | sat (joint) | first touch | hold contacts r/l | hold poly cm^2 r/l | ctr travel (m) | wall s | OLD ok | OLD gates | OLD F_mean | OLD slip |",
             "|" + "---|"*24]
    for F in Fs:
        for dt in (0.001, 0.0005):
            for law in (True, False):
                r = get(R, F, dt, law); o = get(old, F, dt, law) or {}
                if r is None: continue
                if r.get("fail_gates") == "ERROR": lines.append(f"| {F:g} | {dt*1e3:g} ms | {'on' if law else 'off'} | 0 | {r.get('reason')} |" + " |"*19); continue
                lines.append(f"| {F:g} | {dt*1e3:g} ms | {'on' if law else 'off'} | {r['ok']} | {r['fail_gates'] or '-'}{' @ %.2f s of hold' % r['t_held'] if r.get('reason') else ''} | {r['F_mean']:.1f} | {r['F_err_frac']:+.2f} | "
                             f"{r['palm_contact_frac']:.2f} | {r['palm_slip_m']:.3f} | {r['foot_travel_max']:.3f} | {r['pelvis_drift']:.3f} | {r['body_wall_frac']:.2f} | {r['util_max']:.2f} | "
                             f"{r['sat_frac']:.2f} ({r.get('sat_joint') or '-'}) | {r['first_touch_link']} @ {r['first_touch_t']:.2f} s | {r['hold_n_contacts_r']:.1f}/{r['hold_n_contacts_l']:.1f} | "
                             f"{r['hold_poly_area_cm2_r']:.1f}/{r['hold_poly_area_cm2_l']:.1f} | {r['contact_centre_travel_m']:.3f} | {r['wall_s']:.0f} | "
                             f"{o.get('ok', '-')} | {o.get('fail_gates') or '-'} | {o.get('F_mean', float('nan')):.1f} | {o.get('palm_slip_m', float('nan')):.3f} |")
    lines += ["", "Gates (unchanged from wall_push): no fall/divergence; |F_mean - F|/F <= 0.15 over the 4 s hold; each hand in contact >= 95% of hold samples; "
              "tangential travel of the hand-fixed contact point C < 2 cm (wall_push's palm-slip gate with the palm centre replaced by C); loaded foot travel < 3 cm; "
              "pelvis drift < 10 cm; only the hands touch the wall (<= 5%). 'ctr travel' = force-weighted measured contact-centre path in the hold (diagnostic, "
              "jumps when contacts appear/vanish). util/sat reported, not gated. OLD = results/wall_push/ladder.json, same F/dt/law.", "", notes]
    open(os.path.join(RES, out), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["choose", "predict", "ladder", "run", "report", "heel", "variants", "diagnose"])
    ap.add_argument("--F", type=float, default=40.0); ap.add_argument("--dt", type=float, default=0.001); ap.add_argument("--law", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default="ladder.json"); ap.add_argument("--T_hold", type=float, default=WP.T_HOLD)
    ap.add_argument("--law_variant", default="wall_push", choices=sorted(LAWS)); ap.add_argument("--note", default="")
    a = ap.parse_args(); os.makedirs(RES, exist_ok=True)
    if a.cmd == "choose":
        doc = cmd_choose(a.workers); print(json.dumps({k: doc[k] for k in ("surface", "same_surface_all_F", "per_F", "wall_s")}, indent=1, default=_enc))
    elif a.cmd == "predict":
        doc = cmd_predict(a.workers); p = doc["prediction"]
        print(json.dumps({k: p.get(k) for k in ("F_max", "pose", "at_F_max", "binding", "ratings_only_no_stops", "wall_s")}, indent=1, default=_enc))
    elif a.cmd == "run":
        r = run(a.F, a.dt, law=bool(a.law), T_hold=a.T_hold, law_variant=a.law_variant); print(json.dumps(r, indent=1, default=_enc))
    elif a.cmd == "heel":
        S = WP._plant_cached(0.001); doc = palm_heel_scan(S["m"], WP._settled(S)); doc["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(doc, open(os.path.join(RES, "palm_heel.json"), "w"), indent=1, default=_enc)
        for r_ in doc["rows"]: print(r_)
    elif a.cmd == "variants":
        doc = cmd_variants(workers=a.workers, F=a.F, dt=a.dt)
        for r_ in doc["runs"]: print(r_.get("contact"), r_.get("law_variant"), r_.get("fail_gates"), {k: r_.get(k) for k in ("F_mean", "palm_slip_m", "hold_n_contacts_r", "law_scale_min")})
    elif a.cmd == "diagnose":
        doc = cmd_diagnose(); print(json.dumps({k: v for k, v in doc.items() if k != "hold_facet_normal_angle_deg"}, indent=1, default=_enc)[:3000])
        print(doc["hold_facet_normal_angle_deg"]["r_l"][:3], doc["hold_facet_normal_angle_deg"]["r_l"][-2:])
    elif a.cmd == "report":
        cmd_report(a.out, a.out.replace("ladder", "RESULTS").replace(".json", ".md"))
    else:
        doc = cmd_ladder(a.out, a.workers, law_variant=a.law_variant, note=a.note); cmd_report(a.out, a.out.replace("ladder", "RESULTS").replace(".json", ".md"))
        print(json.dumps([{k: r.get(k) for k in ("F_target", "dt", "law", "ok", "fail_gates", "F_mean", "wall_s")} for r in doc["runs"]], indent=0, default=_enc))
