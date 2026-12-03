"""Read a humanoid's balance facts from its MuJoCo model.

Foot bodies are the project's declared foot bodies (the plant contract). Every length,
torque, inertia and reachable placement below is computed from that model at the settled
pose. Nothing here is a per-robot gain.
"""
import os
import sys

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import branch_i as BI

from balance_law import geom as G


def _cfg(robot):
    """Registry entry: the legacy dict for the robots in branch_i.ROBOTS (unchanged), else the body spec's entry (spec bodies, 2026-11-23)."""
    if robot in BI.ROBOTS: return BI.ROBOTS[robot]
    if robot in _CFG: return _CFG[robot]
    e = dict(BI._BS.get(robot).registry_entry())
    if not e.get("foot_bodies"):            # v1 specs declare contacts (geom or body): the support feet's body names
        try:
            from movement_law.spec import load_body
            b = load_body(robot); m = b.model(); e["foot_bodies"] = tuple(m.body(i).name for i, _ in b.support_feet(m))
        except Exception: pass
    _CFG[robot] = e; return e


_CFG = {}

HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)
MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
SCENE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                         "results", "balance", "scenes")


def _nm(m, typ, i):
    return mujoco.mj_id2name(m, typ, int(i)) or ""


def _chain(m, body):
    out = []
    b = int(body)
    while b > 0:
        out.append(b)
        b = int(m.body_parentid[b])
    return out


def _hinges(m, body):
    return [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == int(body) and int(m.jnt_type[j]) == HINGE]


def _axis_kind(axis):
    a = np.abs(np.asarray(axis, float))
    i = int(np.argmax(a))
    if a[i] < 0.7:
        return "mixed"
    return ("roll", "pitch", "yaw")[i]


def _world_axis(m, d, j):
    b = int(m.jnt_bodyid[j])
    R = d.xmat[b].reshape(3, 3)
    return R @ np.asarray(m.jnt_axis[j], float)


def _ratings(S):
    out = {}
    for n, r in S["rb"].J.items():
        jid = int(r["id"])
        aids = [a for a in range(S["m"].nu) if int(S["m"].actuator_trnid[a][0]) == jid]
        out[jid] = dict(name=n, tau=float(r["tau"]), omega=float(r["omega"]),
                        lo=float(r["lo"]), hi=float(r["hi"]), qadr=int(r["qadr"]),
                        dof=int(S["m"].jnt_dofadr[jid]), aid=(None if not aids else int(aids[0])))
    return out


def _sole_pts(m, d, gid):
    """World points on the bottom of one collision primitive."""
    R = d.geom_xmat[gid].reshape(3, 3)
    p = np.asarray(d.geom_xpos[gid], float)
    s = np.asarray(m.geom_size[gid], float)
    typ = int(m.geom_type[gid])
    pts = []
    if typ == BOX:
        for x in (-s[0], s[0]):
            for y in (-s[1], s[1]):
                pts.append(p + R @ np.array([x, y, -s[2]]))
    elif typ == CAPSULE:
        r, h = float(s[0]), float(s[1])
        for z in (-h, 0.0, h):
            c = p + R @ np.array([0.0, 0.0, z])
            pts.append(c + np.array([0.0, 0.0, -r]))
            pts.append(c + R @ np.array([r, 0.0, 0.0]))
            pts.append(c + R @ np.array([-r, 0.0, 0.0]))
            pts.append(c + R @ np.array([0.0, r, 0.0]))
            pts.append(c + R @ np.array([0.0, -r, 0.0]))
    elif typ == SPHERE:
        pts.append(p + np.array([0.0, 0.0, -s[0]]))
    return pts


def _mesh_sole(m, d, gid, z_tol=0.015):
    """Lowest vertices of a mesh geom, used only when a foot has no primitive."""
    mid = int(m.geom_dataid[gid])
    if mid < 0:
        return []
    adr = int(m.mesh_vertadr[mid])
    n = int(m.mesh_vertnum[mid])
    if n <= 0:
        return []
    verts = np.asarray(m.mesh_vert[adr:adr + n], float)
    R = d.geom_xmat[gid].reshape(3, 3)
    p = np.asarray(d.geom_xpos[gid], float)
    world = verts @ R.T + p
    zmin = float(world[:, 2].min())
    return [v for v in world if v[2] <= zmin + z_tol]


def _inertia_about(m, d, bodies, axis, origin):
    """Scalar inertia of `bodies` about `axis` through `origin`."""
    axis = np.asarray(axis, float)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    It = np.zeros((3, 3))
    for b in bodies:
        R = d.ximat[b].reshape(3, 3)
        Ic = R @ np.diag(m.body_inertia[b]) @ R.T
        r = np.asarray(d.xipos[b], float) - origin
        It += Ic + float(m.body_mass[b]) * ((r @ r) * np.eye(3) - np.outer(r, r))
    return float(axis @ It @ axis)


def _subtree(m, root):
    kids = {i: [] for i in range(m.nbody)}
    for b in range(1, m.nbody):
        kids[int(m.body_parentid[b])].append(b)
    out = []
    stack = [int(root)]
    while stack:
        b = stack.pop()
        out.append(b)
        stack.extend(kids[b])
    return out


def discover(S, posture=True):
    """Facts of a settled model. `S` must already have been through BI.settle.

    `posture=False` skips the foot-constrained lean sweep. The placement pass uses that
    so it does not pay for a sweep whose facts are thrown away.
    """
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    robot = S["robot"]
    ratings = _ratings(S)
    foot_names = _cfg(robot)["foot_bodies"]
    feet = []
    for fn in foot_names:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, fn)
        if bid < 0:
            raise RuntimeError(f"{robot}: declared foot body {fn} missing")
        side = "left" if "left" in fn else "right" if "right" in fn else ("left" if d.xpos[bid][1] >= 0 else "right")
        chain_bodies = list(reversed(_chain(m, bid)))
        joints = []
        for b in chain_bodies:
            joints.extend(_hinges(m, b))
        kinds = [(j, _axis_kind(_world_axis(m, d, j))) for j in joints]
        pitches = [j for j, k in kinds if k == "pitch"]
        rolls = [j for j, k in kinds if k == "roll"]
        yaws = [j for j, k in kinds if k == "yaw"]
        geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid or _nm(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])).startswith(fn.split("_")[0] + "_ankle")]
        # geoms on the foot body and its parent (ankle pitch link often holds the sole)
        parent = int(m.body_parentid[bid])
        geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in (bid, parent)]
        prim = [g for g in geoms if int(m.geom_type[g]) != MESH]
        use = prim if prim else geoms
        pts = []
        for g in use:
            got = _sole_pts(m, d, g) if int(m.geom_type[g]) != MESH else _mesh_sole(m, d, g)
            pts.extend(got)
        xy = np.array([[p[0], p[1]] for p in pts], float) if pts else np.zeros((0, 2))
        sole = G.hull(xy) if len(xy) else None
        center = np.mean(xy, 0) if len(xy) else np.asarray(d.xpos[bid][:2], float)
        ankle_j = pitches[-1] if pitches else None
        ankle_xy = np.asarray(d.xanchor[ankle_j][:2], float) if ankle_j is not None else center.copy()
        hip_j = pitches[0] if pitches else None
        knee_j = pitches[1] if len(pitches) >= 3 else None
        hip_xy = np.asarray(d.xanchor[hip_j][:2], float) if hip_j is not None else center.copy()
        shank = 0.3
        if knee_j is not None and ankle_j is not None:
            shank = float(np.linalg.norm(d.xanchor[knee_j] - d.xanchor[ankle_j]))
        leg_len = float(np.linalg.norm(d.xanchor[hip_j] - d.xpos[bid])) if hip_j is not None else shank * 2
        feet.append(dict(name=fn, side=side, body=int(bid), parent=parent, geoms=use,
                         sole=sole, center=center, ankle_xy=ankle_xy, hip_xy=hip_xy,
                         pitches=pitches, rolls=rolls, yaws=yaws,
                         ankle_pitch=ankle_j, ankle_roll=(rolls[-1] if len(rolls) >= 2 else None),
                         hip_pitch=hip_j, hip_roll=(rolls[0] if rolls else None),
                         hip_yaw=(yaws[0] if yaws else None), knee=knee_j,
                         shank=max(shank, 0.05), leg_len=max(leg_len, 0.1),
                         chain_bodies=chain_bodies))
    # torso and arms. Prefer a body named torso/trunk. Otherwise the most proximal
    # common ancestor of the two feet: the most distal one is the waist, and on T1 the
    # arms attach above that waist.
    torso = None
    for b in range(m.nbody):
        nm = _nm(m, mujoco.mjtObj.mjOBJ_BODY, b).lower()
        if "torso" in nm or "trunk" in nm:
            torso = b
            break
    if torso is None:
        common = set(_chain(m, feet[0]["body"])) & set(_chain(m, feet[1]["body"]))
        roots = [b for b in common if int(m.body_parentid[b]) not in common]
        torso = int(roots[0]) if roots else 1
    leg_bodies = set()
    for f in feet:
        leg_bodies.update(_chain(m, f["body"]))
    kids = {i: [] for i in range(m.nbody)}
    for b in range(1, m.nbody):
        kids[int(m.body_parentid[b])].append(b)
    leaves = [b for b in range(1, m.nbody) if not kids[b] and b not in leg_bodies]
    arms = []
    torso_sub = set(_subtree(m, torso))
    for leaf in leaves:
        chain = list(reversed(_chain(m, leaf)))  # root -> leaf
        if torso not in chain and not (set(chain) & torso_sub):
            continue
        # the arm starts at the first body past the torso. Waist joints sit on the torso
        # chain and are not part of the arm flywheel or the grab Jacobian.
        if torso in chain:
            arm_bodies = chain[chain.index(torso) + 1:]
        else:
            arm_bodies = [b for b in chain if b in torso_sub and b != torso]
        joints = []
        for b in arm_bodies:
            joints.extend(_hinges(m, b))
        if len(joints) < 2:
            continue
        kinds = [(j, _axis_kind(_world_axis(m, d, j))) for j in joints]
        pitches = [j for j, k in kinds if k == "pitch"]
        rolls = [j for j, k in kinds if k == "roll"]
        if not pitches:
            continue
        hand_bodies = [leaf, int(m.body_parentid[leaf])]
        hand_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hand_bodies and int(m.geom_type[g]) != MESH]
        if not hand_geoms:
            hand_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hand_bodies]
        side = "left" if d.xpos[leaf][1] >= 0 else "right"
        arms.append(dict(side=side, leaf=int(leaf), joints=joints, pitches=pitches, rolls=rolls,
                         shoulder_pitch=pitches[0], shoulder_roll=(rolls[0] if rolls else None),
                         hand_geoms=hand_geoms, hand_xy=np.asarray(d.xpos[leaf][:2], float),
                         hand=np.asarray(d.xpos[leaf], float),
                         shoulder=np.asarray(d.xanchor[pitches[0]], float)))
    # two arms, widest apart
    arms = sorted(arms, key=lambda a: -abs(a["hand"][1]))[:2]
    # waist: hinges on the torso chain that are not leg joints
    torso_chain = list(reversed(_chain(m, torso)))
    waist = []
    for b in torso_chain:
        for j in _hinges(m, b):
            if j not in waist:
                waist.append(j)
    waist_pitch = [j for j in waist if _axis_kind(_world_axis(m, d, j)) == "pitch"]
    waist_roll = [j for j in waist if _axis_kind(_world_axis(m, d, j)) == "roll"]

    com = np.asarray(d.subtree_com[0], float)
    mass = float(sum(m.body_mass))
    gvec = np.asarray(m.opt.gravity, float).copy()
    # sole of both feet
    both = []
    for f in feet:
        if f["sole"] is not None:
            both.extend(list(f["sole"]["pts"]))
    sole = G.hull(np.array(both, float)) if both else None
    # reach clouds, then restore the settled pose before any inertia is read from d
    for f in feet:
        f["reach"], f["max_lift"] = _reach(m, d, S["q_settled"], f, ratings)
    d.qpos[:] = S["q_settled"]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    for f in feet:
        f["tau_pitch"] = ratings[f["ankle_pitch"]]["tau"] if f["ankle_pitch"] in ratings else 0.0
        f["tau_roll"] = ratings[f["ankle_roll"]]["tau"] if f["ankle_roll"] is not None and f["ankle_roll"] in ratings else 0.0
        f["has_roll"] = f["ankle_roll"] is not None
        origin = np.asarray(d.xanchor[f["hip_pitch"]], float) if f["hip_pitch"] is not None else com
        axis = _world_axis(m, d, f["hip_pitch"]) if f["hip_pitch"] is not None else np.array([0.0, 1.0, 0.0])
        hip_body = int(m.jnt_bodyid[f["hip_pitch"]]) if f["hip_pitch"] is not None else f["body"]
        leg_ids = [b for b in _subtree(m, hip_body)]
        f["I_leg"] = _inertia_about(m, d, leg_ids, axis, origin)
        if f["knee"] is not None:
            kaxis = _world_axis(m, d, f["knee"])
            korigin = np.asarray(d.xanchor[f["knee"]], float)
            knee_body = int(m.jnt_bodyid[f["knee"]])
            f["I_shank"] = _inertia_about(m, d, _subtree(m, knee_body), kaxis, korigin)
            f["tau_knee"] = ratings[f["knee"]]["tau"] if f["knee"] in ratings else 0.0
            f["w_knee"] = ratings[f["knee"]]["omega"] if f["knee"] in ratings else 1.0
        else:
            f["I_shank"], f["tau_knee"], f["w_knee"] = f["I_leg"], f["tau_pitch"], 1.0
        f["tau_hip"] = ratings[f["hip_pitch"]]["tau"] if f["hip_pitch"] in ratings else 0.0
        f["w_hip"] = ratings[f["hip_pitch"]]["omega"] if f["hip_pitch"] in ratings else 1.0
        f["hip_room"] = _room(m, S["q_settled"], f["hip_pitch"]) if f["hip_pitch"] is not None else 0.0
        # local sole hull about the foot center, for "does the placed foot cover the capture point"
        if f["sole"] is not None:
            local = f["sole"]["pts"] - f["center"]
            f["local_sole"] = G.hull(local)
            f["cover"] = G.inradius(f["local_sole"], np.zeros(2))
        else:
            f["local_sole"], f["cover"] = None, 0.0

    # trunk inertia about the COM, pitch (world y) and roll (world x).
    # The flywheel is the body above the hips. Leg links are not part of it.
    leg_only = set()
    for f in feet:
        if f["hip_pitch"] is not None:
            leg_only.update(_subtree(m, int(m.jnt_bodyid[f["hip_pitch"]])))
    trunk_bodies = [b for b in _subtree(m, torso) if b not in leg_only]
    I_pitch = _inertia_about(m, d, trunk_bodies, np.array([0.0, 1.0, 0.0]), com)
    I_roll = _inertia_about(m, d, trunk_bodies, np.array([1.0, 0.0, 0.0]), com)
    tau_hip_pitch = sum(f["tau_hip"] for f in feet)
    tau_hip_roll = 0.0
    w_hip = min(f["w_hip"] for f in feet)
    room = min(f["hip_room"] for f in feet)
    for f in feet:
        if f["hip_roll"] is not None and f["hip_roll"] in ratings:
            tau_hip_roll += ratings[f["hip_roll"]]["tau"]
    # arms
    arm_facts = []
    for a in arms:
        d.qpos[:] = S["q_settled"]
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        ids = _subtree(m, int(m.jnt_bodyid[a["shoulder_pitch"]]))
        Ip = _inertia_about(m, d, ids, np.array([0.0, 1.0, 0.0]), com)
        Ir = _inertia_about(m, d, ids, np.array([1.0, 0.0, 0.0]), com)
        tau_p = ratings[a["shoulder_pitch"]]["tau"] if a["shoulder_pitch"] in ratings else 0.0
        w_p = ratings[a["shoulder_pitch"]]["omega"] if a["shoulder_pitch"] in ratings else 1.0
        room_p = _room(m, S["q_settled"], a["shoulder_pitch"])
        tau_r, room_r = 0.0, 0.0
        if a["shoulder_roll"] is not None and a["shoulder_roll"] in ratings:
            tau_r = ratings[a["shoulder_roll"]]["tau"]
            room_r = _room(m, S["q_settled"], a["shoulder_roll"])
        L = float(np.linalg.norm(a["hand"] - a["shoulder"]))
        # max reach: sample elbow/shoulder
        reach = _arm_reach(m, d, S["q_settled"], a, ratings)
        arm_facts.append(dict(a, I_pitch=Ip, I_roll=Ir, tau_pitch=tau_p, w_pitch=w_p, room_pitch=room_p,
                              tau_roll=tau_r, room_roll=room_r, length=max(L, 0.05), reach=reach))

    fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    bar = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "support_bar")
    stair = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "stair")
    rail = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "support_rail")
    gn = max(-float(gvec[2]), 1e-3)
    h = max(float(com[2]), 0.05)
    groups = []
    if posture:
        world = [g for g in (int(fl), int(bar), int(stair)) if g >= 0]
        groups = _posture_groups(S, d, feet, arm_facts, waist_pitch, waist_roll,
                                 ratings, gvec, max(I_pitch, 1e-4), max(I_roll, 1e-4),
                                 int(torso), world)
    return dict(robot=robot, mass=mass, com=com, gvec=gvec, gn=gn, h=h,
                omega=float(np.sqrt(gn / h)), sole=sole, feet=feet, arms=arm_facts,
                torso=int(torso), waist_pitch=waist_pitch, waist_roll=waist_roll,
                I_pitch=max(I_pitch, 1e-4), I_roll=max(I_roll, 1e-4),
                tau_hip_pitch=tau_hip_pitch, tau_hip_roll=tau_hip_roll, w_hip=w_hip, hip_room=room,
                groups=groups,
                ratings=ratings, q_stand=np.array(S["q_settled"], float),
                floor=int(fl), bar=int(bar), stair=int(stair), rail=int(rail),
                foot_geoms=set(g for f in feet for g in f["geoms"]),
                hand_geoms=set(g for a in arm_facts for g in a["hand_geoms"]))


def _room(m, q, j):
    if j is None or not m.jnt_limited[j]:
        return 0.4
    qa = int(m.jnt_qposadr[j])
    lo, hi = m.jnt_range[j]
    return float(min(q[qa] - lo, hi - q[qa]))


def _gravity_xy(com, gvec):
    com = np.asarray(com, float)
    t = -com[2] / gvec[2]
    return com[:2] + gvec[:2] * t


def _foot_jac(m, d, bodies):
    rows = []
    for b in bodies:
        Jp = np.zeros((3, m.nv))
        Jr = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, Jp, Jr, int(b))
        rows.append(Jp)
        rows.append(Jr)
    return np.vstack(rows)


def _foot_drift(d, poses):
    worst_p, worst_a = 0.0, 0.0
    for b, x0, R0 in poses:
        dp = float(np.linalg.norm(d.xpos[b] - x0))
        R = d.xmat[b].reshape(3, 3)
        c = float(np.clip((np.trace(R0.T @ R) - 1.0) / 2.0, -1.0, 1.0))
        ang = float(np.arccos(c))
        worst_p, worst_a = max(worst_p, dp), max(worst_a, ang)
    return worst_p, worst_a


def _sweep_lean(m, q_stand, joints, ratings, foot_bodies, gvec, room, sign):
    """Move `joints` together by up to `sign * room`, pinning the feet with the free base.

    Samples stop at the first step whose feet leave the settled pose. The shift is the
    gravity-line intersection, so a slope is the same quantity the capture point uses.
    """
    free = [j for j in range(m.njnt) if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)]
    if not free or not joints:
        return []
    base = int(m.jnt_dofadr[free[0]])
    dofs = [ratings[j]["dof"] for j in joints if j in ratings]
    if len(dofs) != len(joints):
        return []
    d = mujoco.MjData(m)
    d.qpos[:] = q_stand
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    poses = [(int(b), d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()) for b in foot_bodies]
    xg0 = _gravity_xy(d.subtree_com[0], gvec)
    step = 0.05 * sign
    n = max(1, int(np.ceil(abs(room) / 0.05)))
    out = []
    moved = 0.0
    for _ in range(n):
        dq = step if abs(moved + step) <= abs(room) + 1e-9 else (sign * abs(room) - moved)
        if abs(dq) < 1e-6:
            break
        mujoco.mj_forward(m, d)
        Jf = _foot_jac(m, d, foot_bodies)
        vb = -np.linalg.lstsq(Jf[:, base:base + 6], Jf[:, dofs] @ np.full(len(dofs), dq), rcond=None)[0]
        v = np.zeros(m.nv)
        v[base:base + 6] = vb
        for dof in dofs:
            v[dof] = dq
        mujoco.mj_integratePos(m, d.qpos, v, 1.0)
        mujoco.mj_forward(m, d)
        drift_p, drift_a = _foot_drift(d, poses)
        if drift_p > 0.025 or drift_a > 0.30:
            break
        moved += dq
        shift = _gravity_xy(d.subtree_com[0], gvec) - xg0
        out.append((abs(moved), shift, drift_p))
    return out


def _symmetric_vec(sp, sm):
    """Shift available in both directions, as the +command's vector trimmed to the shorter side."""
    if sp is None or sm is None:
        return np.zeros(2)
    n = float(np.linalg.norm(sp))
    if n < 1e-8:
        return np.zeros(2)
    unit = sp / n
    back = max(0.0, -float(np.dot(sm, unit)))
    return unit * min(n, back)


def _sample_sweep(sweep, theta):
    """Shift at the farthest sample that did not pass `theta`."""
    got_th, got = 0.0, None
    for th, shift, _drift in sweep:
        if th <= theta + 1e-9:
            got_th, got = th, shift
    return got_th, got


# Same numbers as the pass rule: up_end, h_frac, quiet_s, h_fall, and the tip cut used in the trial.
# The angle list is the body's own range, sampled. It is not fit to a dev residual.
HOLD_ANGLES = (0.05, 0.10, 0.20, 0.35, 0.50, 0.80, 1.10, 1.60)
HOLD_QUIET_S = 0.40
HOLD_UP = 0.90
HOLD_H_FRAC = 0.75
HOLD_H_FALL = 0.55
HOLD_TIP = 0.50
HOLD_NCON = 2
HOLD_STIFF = 250.0
HOLD_CTRL_DT = 0.01
_HOLD_CACHE = {}


def _hold_key(S, gvec):
    m = S["m"]
    q = np.round(np.asarray(S["q_settled"], float), 4)
    fr = []
    for name in ("floor", "support_bar", "stair"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0:
            fr.append((name, tuple(np.round(np.asarray(m.geom_friction[gid, :2], float), 4))))
    mass = round(float(np.sum(m.body_mass)), 3)
    return (S.get("robot"), mass, tuple(np.round(np.asarray(gvec, float), 5)), tuple(q), tuple(fr), int(m.ngeom))


def _up_align(d, torso, gvec):
    z = d.xmat[int(torso)].reshape(3, 3)[:, 2]
    up = -np.asarray(gvec, float)
    up = up / max(float(np.linalg.norm(up)), 1e-9)
    return float(np.dot(z, up))


def _support_contacts(d, foot_geoms, world):
    n = 0
    for i in range(d.ncon):
        g1 = int(d.contact[i].geom1)
        g2 = int(d.contact[i].geom2)
        if (g1 in world and g2 in foot_geoms) or (g2 in world and g1 in foot_geoms):
            n += 1
    return n


def _servo_targets(m, q):
    tgt = np.zeros(m.nu)
    for a in range(m.nu):
        jid = int(m.actuator_trnid[a][0])
        qa = int(m.jnt_qposadr[jid])
        if int(m.jnt_limited[jid]):
            lo, hi = m.jnt_range[jid]
        else:
            lo, hi = -np.pi, np.pi
        tgt[a] = float(np.clip(q[qa], lo, hi))
    return tgt


def _hold_once(S, q_stand, v_stand, joints, ratings, sign, theta, T, gvec, torso, foot_geoms, world):
    """Ramp one group to `sign * theta` and hold. Returns the mean gravity-line shift, or None.

    The servo is the shared one. There is no push. A hold is the quiet window: mean foot
    contacts, mean up-alignment, and mean COM height. A collapse during the ramp ends it.
    """
    import branch_i as BI

    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = q_stand
    d.qvel[:] = v_stand
    mujoco.mj_forward(m, d)
    xg0 = _gravity_xy(d.subtree_com[0], gvec)
    h0 = float(d.subtree_com[0][2])
    qadrs = [ratings[j]["qadr"] for j in joints]
    dt = float(m.opt.timestep)
    n_ramp = max(1, int(round(max(T, dt) / dt)))
    n_hold = max(1, int(round(HOLD_QUIET_S / dt)))
    kc = None
    ups, zs, ns, xgs = [], [], [], []
    for s in range(n_ramp + n_hold):
        frac = min(1.0, (s + 1) / n_ramp)
        q = np.array(q_stand, float, copy=True)
        for qa in qadrs:
            q[qa] = q_stand[qa] + sign * theta * frac
        t = s * dt
        k_c = int(round(t / HOLD_CTRL_DT, 6))
        if k_c != kc:
            kc = k_c
            d.ctrl[:] = _servo_targets(m, q)
        d.xfrc_applied[:] = 0
        BI.backemf_brake(m, d, S)
        mujoco.mj_step(m, d)
        com = np.asarray(d.subtree_com[0], float)
        if not np.isfinite(com).all():
            return None
        up = _up_align(d, torso, gvec)
        z = float(com[2])
        if up < HOLD_TIP or z < HOLD_H_FALL * h0:
            return None
        if s >= n_ramp:
            ups.append(up)
            zs.append(z)
            ns.append(_support_contacts(d, foot_geoms, world))
            xgs.append(_gravity_xy(com, gvec))
    if not ups:
        return None
    up_m = float(np.mean(ups))
    z_m = float(np.mean(zs))
    n_m = float(np.mean(ns))
    shift = np.mean(np.asarray(xgs, float), axis=0) - xg0
    ok = n_m >= HOLD_NCON and up_m >= HOLD_UP and z_m >= HOLD_H_FRAC * h0
    return shift if ok else None


def _physics_grid(S, name, joints, limits, room, ratings, gvec, torso, foot_geoms, world):
    """Symmetric gravity-line shift at each offset the servo can hold. Both signs, shared angle."""
    from balance_law.law import rest_to_rest

    joints = [int(j) for j in joints if j is not None and j in ratings]
    if not joints or room <= 1e-3:
        return None
    if not limits or min(L["tau"] for L in limits) <= 0 or min(L["inertia"] for L in limits) <= 0:
        return None
    q_stand = np.asarray(S["q_settled"], float)
    v_stand = np.asarray(S.get("v_settled", np.zeros(S["m"].nv)), float)
    alive = {1.0, -1.0}
    grid = []
    for theta in HOLD_ANGLES:
        if theta > room + 1e-9:
            break
        T = max(rest_to_rest(theta, L["tau"], L["inertia"], L["w"]) for L in limits)
        shifts = {}
        for sign in (1.0, -1.0):
            if sign not in alive:
                continue
            shift = _hold_once(S, q_stand, v_stand, joints, ratings, sign, float(theta), T,
                               gvec, torso, foot_geoms, world)
            mark = "HOLD" if shift is not None else "FAIL"
            dx = 0.0 if shift is None else float(shift[0])
            dy = 0.0 if shift is None else float(shift[1])
            print(f"HOLD {name} {sign:+.0f} {theta:.2f} T={T:.3f} dx={dx:+.4f} dy={dy:+.4f} {mark}", flush=True)
            if shift is None:
                alive.discard(sign)
            else:
                shifts[sign] = shift
        if 1.0 in shifts and -1.0 in shifts:
            vec = _symmetric_vec(shifts[1.0], shifts[-1.0])
            if float(np.linalg.norm(vec)) >= 1e-5:
                grid.append(dict(theta=float(theta), vec=[float(vec[0]), float(vec[1])]))
        if len(alive) < 2:
            break
    if not grid:
        return None
    w = min(ratings[j]["omega"] for j in joints)
    return dict(name=name, joints=joints, w=float(w), room=float(room),
                reached=float(grid[-1]["theta"]), source="physics-hold",
                limits=[dict(tau=float(L["tau"]), inertia=float(L["inertia"]), w=float(L["w"])) for L in limits],
                grid=grid)


def _grid_group(m, q, name, joints, limits, room, ratings, foot_bodies, gvec):
    """Kinematic pin sweep. lipm-v4 does not call this. The scored grid is _physics_grid."""
    joints = [int(j) for j in joints if j is not None and j in ratings]
    if not joints or room <= 1e-3:
        return None
    if not limits or min(L["tau"] for L in limits) <= 0 or min(L["inertia"] for L in limits) <= 0:
        return None
    pos = _sweep_lean(m, q, joints, ratings, foot_bodies, gvec, room, +1.0)
    neg = _sweep_lean(m, q, joints, ratings, foot_bodies, gvec, room, -1.0)
    if not pos or not neg:
        return None
    reached = min(pos[-1][0], neg[-1][0])
    if reached <= 1e-3:
        return None
    thetas = np.linspace(reached / 6.0, reached, 6)
    grid = []
    for th in thetas:
        th_p, sp = _sample_sweep(pos, th)
        th_m, sm = _sample_sweep(neg, th)
        vec = _symmetric_vec(sp, sm)
        theta = float(min(th, th_p, th_m))
        if theta <= 1e-4 or np.linalg.norm(vec) < 1e-5:
            continue
        grid.append(dict(theta=theta, vec=[float(vec[0]), float(vec[1])]))
    if not grid:
        return None
    w = min(ratings[j]["omega"] for j in joints)
    return dict(name=name, joints=joints, w=float(w), room=float(room),
                reached=float(reached),
                drift_m=float(max(pos[-1][2], neg[-1][2])),
                limits=[dict(tau=float(L["tau"]), inertia=float(L["inertia"]), w=float(L["w"])) for L in limits],
                grid=grid)


def _joint_limit(m, d, ratings, j):
    """Torque, speed, and inertia of the bodies that joint actually swings."""
    axis = _world_axis(m, d, j)
    origin = np.asarray(d.xanchor[j], float)
    ids = _subtree(m, int(m.jnt_bodyid[j]))
    return dict(tau=ratings[j]["tau"], w=ratings[j]["omega"],
                inertia=max(_inertia_about(m, d, ids, axis, origin), 1e-4))


def _posture_groups(S, d, feet, arms, waist_pitch, waist_roll, ratings, gvec, I_pitch, I_roll, torso, world):
    """Gravity-line shift of every upper-body group, measured by a hold.

    Hips share the trunk inertia and the sum of their torques. A waist hinge and an arm
    swing their own subtrees. The grid is the offsets the shared servo can hold with no
    push. The time discount is applied later, where ω is known. A repeated situation
    reuses the measurement.
    """
    import balance as B

    key = _hold_key(S, gvec)
    cached = _HOLD_CACHE.get(key)
    if cached is not None:
        return cached
    m = S["m"]
    q = np.asarray(S["q_settled"], float)
    d.qpos[:] = q
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    if not world:
        world = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == 0]
    foot_geoms = set(int(g) for f in feet for g in f["geoms"])
    world = set(int(g) for g in world)
    specs = []
    hip_p = [f["hip_pitch"] for f in feet if f["hip_pitch"] is not None and f["hip_pitch"] in ratings]
    if hip_p:
        w = min(ratings[j]["omega"] for j in hip_p)
        specs.append(("hip_pitch", hip_p,
                      [dict(tau=sum(ratings[j]["tau"] for j in hip_p), inertia=I_pitch, w=w)],
                      min(_room(m, q, j) for j in hip_p)))
    hip_r = [f["hip_roll"] for f in feet if f["hip_roll"] is not None and f["hip_roll"] in ratings]
    if hip_r and I_roll > 0:
        w = min(ratings[j]["omega"] for j in hip_r)
        specs.append(("hip_roll", hip_r,
                      [dict(tau=sum(ratings[j]["tau"] for j in hip_r), inertia=I_roll, w=w)],
                      min(_room(m, q, j) for j in hip_r)))
    for j in list(waist_pitch) + list(waist_roll):
        if j not in ratings:
            continue
        specs.append(("waist_" + _axis_kind(_world_axis(m, d, j)), [j],
                      [_joint_limit(m, d, ratings, j)], _room(m, q, j)))
    pitches = [a for a in arms if a["shoulder_pitch"] in ratings]
    if pitches:
        specs.append(("arm_pitch", [a["shoulder_pitch"] for a in pitches],
                      [_joint_limit(m, d, ratings, a["shoulder_pitch"]) for a in pitches],
                      min(_room(m, q, a["shoulder_pitch"]) for a in pitches)))
    rolls = [a for a in arms if a.get("shoulder_roll") is not None and a["shoulder_roll"] in ratings]
    if rolls:
        specs.append(("arm_roll", [a["shoulder_roll"] for a in rolls],
                      [_joint_limit(m, d, ratings, a["shoulder_roll"]) for a in rolls],
                      min(_room(m, q, a["shoulder_roll"]) for a in rolls)))
    restore = B.all_servos(S, HOLD_STIFF)
    groups = []
    try:
        for name, joints, limits, room in specs:
            g = _physics_grid(S, name, joints, limits, room, ratings, gvec, torso, foot_geoms, world)
            if g:
                groups.append(g)
    finally:
        restore()
    _HOLD_CACHE[key] = groups
    return groups


def _reach(m, d, q, foot, ratings, n_hip=4, n_knee=4, n_ank=2, n_roll=2):
    """Foot placements near the ground, relative to the hip, plus the highest the foot can lift."""
    joints = [foot["hip_pitch"], foot["knee"], foot["ankle_pitch"], foot["hip_roll"]]
    joints = [j for j in joints if j is not None]
    if len(joints) < 2:
        return np.zeros((0, 2)), 0.0
    d.qpos[:] = q
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    grids = []
    for j, n in zip(joints, (n_hip, n_knee, n_ank, n_roll)):
        qa = int(m.jnt_qposadr[j])
        if not m.jnt_limited[j]:
            grids.append(np.array([q[qa]]))
            continue
        lo, hi = m.jnt_range[j]
        # stay 5% inside the stops, and always keep the settled angle: it is reachable
        span = (hi - lo) * 0.05
        grids.append(np.unique(np.concatenate([np.linspace(lo + span, hi - span, n), [q[qa]]])))
    hip = foot["hip_xy"]
    nominal_z = float(d.xpos[foot["body"]][2])
    pts = []
    max_lift = 0.0
    # meshgrid can be large; 4*4*2*2 = 64
    for vals in np.ndindex(*[len(g) for g in grids]):
        d.qpos[:] = q
        for j, g, k in zip(joints, grids, vals):
            d.qpos[int(m.jnt_qposadr[j])] = g[k]
        mujoco.mj_forward(m, d)
        foot_z = float(d.xpos[foot["body"]][2])
        max_lift = max(max_lift, foot_z - nominal_z)
        if foot_z <= nominal_z + 0.03:
            xy = np.asarray(d.xpos[foot["body"]][:2], float) - hip
            pts.append(xy)
    if not pts:
        return np.zeros((0, 2)), max_lift
    return np.unique(np.round(np.array(pts), 3), axis=0), max_lift


def _arm_reach(m, d, q, arm, ratings):
    """Max distance from the shoulder to the hand over a small joint grid."""
    joints = arm["pitches"][:2] + ([arm["shoulder_roll"]] if arm["shoulder_roll"] is not None else [])
    grids = []
    for j in joints:
        if j is None or not m.jnt_limited[j]:
            grids.append([q[int(m.jnt_qposadr[j])] if j is not None else 0.0])
            continue
        lo, hi = m.jnt_range[j]
        span = (hi - lo) * 0.05
        grids.append(np.linspace(lo + span, hi - span, 3))
    best = 0.0
    best_hand = arm["hand"].copy()
    shoulder = arm["shoulder"]
    for vals in np.ndindex(*[len(g) for g in grids]):
        d.qpos[:] = q
        for j, g, k in zip(joints, grids, vals):
            d.qpos[int(m.jnt_qposadr[j])] = g[k]
        mujoco.mj_forward(m, d)
        hand = np.asarray(d.xpos[arm["leaf"]], float)
        dist = float(np.linalg.norm(hand - shoulder))
        if dist > best:
            best, best_hand = dist, hand
    return dict(length=best, hand=best_hand)


def _walk_geoms(body, acc):
    for g in body.geoms:
        acc.append(g)
    for ch in body.bodies:
        _walk_geoms(ch, acc)


def write_scene(robot, bar=None, stair=None, rail=None):
    """Compile a scene xml with optional bar, stair and rail. Floor pairs are kept so the
    plant can still recognise the feet; the caller disables them when the bar is the support."""
    src = _cfg(robot)["mjcf"]
    spec = mujoco.MjSpec.from_file(src)
    # Keep an absolute meshdir (T1's include already has one). A relative meshdir is
    # resolved from the source file, then stored absolute so the copied scene still loads.
    md = spec.meshdir or ""
    if not (os.path.isabs(md) and os.path.isdir(md)):
        base = os.path.dirname(src)
        candidate = os.path.join(base, md) if md else os.path.join(base, "assets")
        if not os.path.isdir(candidate):
            assets = os.path.join(base, "assets")
            candidate = assets if os.path.isdir(assets) else base
        spec.meshdir = candidate
    foot_names = []
    pairs = list(spec.pairs)
    for p in pairs:
        if p.geomname2 == "floor":
            foot_names.append(p.geomname1)
        elif p.geomname1 == "floor":
            foot_names.append(p.geomname2)
    ref = pairs[0] if pairs else None

    def add_pair(a, b, name):
        p = spec.add_pair()
        p.name = name
        p.geomname1 = a
        p.geomname2 = b
        p.condim = 3 if ref is None else int(ref.condim)
        if ref is not None:
            p.friction[:] = ref.friction
            p.solref[:] = ref.solref
        p.margin = 0.0

    if bar is not None:
        g = spec.worldbody.add_geom()
        g.name = "support_bar"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size[:] = bar["size"]
        g.pos[:] = bar["pos"]
        g.friction[0] = 1.0
        if foot_names:
            for i, name in enumerate(sorted(set(foot_names))):
                add_pair(name, "support_bar", f"barpair_{i}")
        else:
            g.contype = 1
            g.conaffinity = 1
    if stair is not None:
        g = spec.worldbody.add_geom()
        g.name = "stair"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size[:] = stair["size"]
        g.pos[:] = stair["pos"]
        g.friction[0] = 1.0
        if foot_names:
            for i, name in enumerate(sorted(set(foot_names))):
                add_pair(name, "stair", f"stairpair_{i}")
        else:
            g.contype = 1
            g.conaffinity = 1
    if rail is not None:
        g = spec.worldbody.add_geom()
        g.name = "support_rail"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size[:] = rail["size"]
        g.pos[:] = rail["pos"]
        g.friction[0] = 1.0
        g.contype = 1
        g.conaffinity = 1
        # G1-style scenes have contype 0, so a hand never touches the rail unless the
        # pair is explicit. Names come from the settled model's hand geoms.
        for i, name in enumerate(rail.get("hands") or []):
            add_pair(name, "support_rail", f"railpair_{i}")
    spec.compile()
    os.makedirs(SCENE_DIR, exist_ok=True)
    tag = f"{robot}"
    if bar: tag += f"_bar{bar['size'][0]:.3f}"
    if stair: tag += f"_stair{stair['size'][2]*2:.3f}"
    if rail: tag += "_rail"
    path = os.path.join(SCENE_DIR, tag + ".xml")
    # atomic replace: pool workers building the same situation concurrently must never see a half-written scene
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        f.write(spec.to_xml())
    os.replace(tmp, path)
    return path


def _load(robot, mjcf):
    cfg = _cfg(robot)
    old = cfg["mjcf"]
    if mjcf:
        cfg["mjcf"] = mjcf
    try:
        S = BI._build(None, {}, robot)
    finally:
        cfg["mjcf"] = old
    return S


def _disable_floor_pairs(m):
    fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if fl < 0:
        return
    for i in range(m.npair):
        if fl in (int(m.pair_geom1[i]), int(m.pair_geom2[i])):
            m.pair_margin[i] = -100.0
    # models without pairs collide through contype; turn the floor off there too
    m.geom_contype[fl] = 0
    m.geom_conaffinity[fl] = 0


def _apply_friction(m, mu):
    m.geom_friction[:, 0] = float(mu)
    if m.npair:
        m.pair_friction[:, 0] = float(mu)


def _apply_gravity(m, deg):
    g = float(np.linalg.norm(m.opt.gravity))
    th = np.radians(float(deg))
    m.opt.gravity[:] = [g * np.sin(th), 0.0, -g * np.cos(th)]


def _apply_payload(m, mass, offset):
    """Add a point mass on the trunk. Offset is metres in that body frame."""
    torso = None
    for b in range(m.nbody):
        nm = _nm(m, mujoco.mjtObj.mjOBJ_BODY, b).lower()
        if "torso" in nm or "trunk" in nm:
            torso = b
            break
    if torso is None:
        for b in range(m.nbody):
            if "pelvis" in _nm(m, mujoco.mjtObj.mjOBJ_BODY, b).lower():
                torso = b
                break
    if torso is None:
        raise RuntimeError("no torso body for the payload")
    offset = np.asarray(offset, float)
    old_m = float(m.body_mass[torso])
    old_ipos = np.asarray(m.body_ipos[torso], float).copy()
    new_m = old_m + float(mass)
    new_ipos = (old_m * old_ipos + float(mass) * offset) / new_m
    r = offset - new_ipos
    m.body_inertia[torso] = np.asarray(m.body_inertia[torso], float) + float(mass) * np.array(
        [r[1] ** 2 + r[2] ** 2, r[0] ** 2 + r[2] ** 2, r[0] ** 2 + r[1] ** 2])
    m.body_mass[torso] = new_m
    m.body_ipos[torso] = new_ipos


def prepare(robot, cond):
    """Settle `robot` in `cond` and return (S, facts).

    cond keys: friction, slope_deg, payload=(kg, offset_xyz), narrow_x, stair_h, rail.
    """
    # first settle the stock scene so the bar, stair and rail can be placed on the body
    S0 = _load(robot, None)
    BI.settle(S0)
    d0 = mujoco.MjData(S0["m"])
    d0.qpos[:] = S0["q_settled"]
    mujoco.mj_forward(S0["m"], d0)
    facts0 = discover(S0, posture=False)
    bar = stair = rail = None
    if cond.get("narrow_x"):
        w = float(cond["narrow_x"])
        # centre the strip on the contacts that actually carry the stance, and set the
        # top 3 mm above z=0. A box whose top is exactly tangent to the sole makes no
        # contact, so the settle falls through.
        # Put the strip under the gravity line. A strip centred on the contact cloud can
        # leave the COM a centimetre from the edge, and the settle then tips off it.
        foot_g = set(g for f in facts0["feet"] for g in f["geoms"])
        xs = [float(d0.contact[i].pos[0]) for i in range(d0.ncon)
              if int(d0.contact[i].geom1) in foot_g or int(d0.contact[i].geom2) in foot_g]
        cx = float(facts0["com"][0])
        if xs:
            cx = float(np.clip(cx, min(xs), max(xs)))
        bar = dict(size=[w / 2, 0.5, 0.02], pos=[cx, 0.0, -0.017])
    if cond.get("stair_h"):
        h = float(cond["stair_h"])
        toe = max(float(np.max(f["sole"]["pts"][:, 0])) for f in facts0["feet"] if f["sole"] is not None)
        stair = dict(size=[0.12, 0.45, h / 2], pos=[toe + 0.04 + 0.12, 0.0, h / 2])
    if cond.get("rail") and facts0["arms"]:
        arm = max(facts0["arms"], key=lambda a: a["reach"]["length"])
        direction = np.array([0.3, 1.0 if arm["hand"][1] >= 0 else -1.0, 0.0], float)
        direction /= np.linalg.norm(direction)
        # 90% of the sampled maximum reach, in the forward-out direction, at shoulder height
        target = arm["shoulder"] + direction * (0.90 * arm["reach"]["length"])
        target[2] = arm["shoulder"][2]
        hands = []
        for a in facts0["arms"]:
            for gid in a["hand_geoms"]:
                nm = mujoco.mj_id2name(S0["m"], mujoco.mjtObj.mjOBJ_GEOM, int(gid))
                if nm:
                    hands.append(nm)
        rail = dict(size=[0.025, 0.025, 0.12], pos=target.tolist(), hands=hands)
    mjcf = None
    if bar or stair or rail:
        mjcf = write_scene(robot, bar=bar, stair=stair, rail=rail)
    S = _load(robot, mjcf)
    if bar is not None:
        _disable_floor_pairs(S["m"])
        # H1's settle holds the pose with the flat-ground certificate. Recomputing it after
        # the floor pairs are disabled skips the preload and the statue walks off the bar.
        if _cfg(robot).get("settle_feedforward") and S0.get("settle_cert_tau") is not None:
            S["settle_tau_ff"] = np.array(S0["settle_cert_tau"], float)
    if cond.get("payload"):
        mass, offset = cond["payload"]
        _apply_payload(S["m"], mass, offset)
    if cond.get("slope_deg"):
        _apply_gravity(S["m"], cond["slope_deg"])
    if cond.get("friction"):
        _apply_friction(S["m"], cond["friction"])
    mujoco.mj_setConst(S["m"], mujoco.MjData(S["m"]))
    BI.settle(S)
    # An open-loop settle can leave a slope, a slippery floor, or a narrow strip. The set
    # and the trial then start from the flat stance placed at rest in the new situation.
    d = mujoco.MjData(S["m"])
    d.qpos[:] = S["q_settled"]
    mujoco.mj_forward(S["m"], d)
    fallen = (float(d.subtree_com[0][2]) < 0.45 or d.ncon == 0
              or float(np.max(np.abs(S["v_settled"]))) > 0.5)
    if fallen:
        d.qpos[:] = S0["q_settled"]
        d.qvel[:] = 0.0
        if bar is not None:
            mujoco.mj_forward(S["m"], d)
            S["rb"].d.qpos[:] = d.qpos
            mujoco.mj_forward(S["m"], S["rb"].d)
            # bar top is at z = 0.003; sit the sole 1 mm into it
            d.qpos[2] -= S["rb"].lowest_z() - 0.002
        d.qvel[:] = 0.0
        mujoco.mj_forward(S["m"], d)
        S["q_settled"] = d.qpos.copy()
        S["v_settled"] = np.zeros(S["m"].nv)
        S["placed_at_rest"] = True
    facts = discover(S)
    facts["cond"] = dict(cond)
    facts["stair_rect"] = None
    facts["bar_rect"] = None
    facts["rail_pos"] = None
    if bar is not None:
        cx, _, _ = bar["pos"]
        hx = bar["size"][0]
        facts["bar_rect"] = (cx - hx, cx + hx, -bar["size"][1], bar["size"][1])
    if stair is not None:
        cx, _, cz = stair["pos"]
        hx, _, hz = stair["size"]
        facts["stair_rect"] = (cx - hx, cx + hx, -stair["size"][1], stair["size"][1], 2 * hz)
    if rail is not None:
        facts["rail_pos"] = np.asarray(rail["pos"], float)
    return S, facts
