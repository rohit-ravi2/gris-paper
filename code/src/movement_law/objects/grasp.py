"""COM-aware grasping and held-load compensation from an ObjectSpec. MIT licence.

  cap = jaw_capacity(mp, m, spec)                  torque the jaws can resist about their own axis (pivot of the held tool), N m
  g = choose_grasp(spec, cap, clear, swing_acc)    where on the handle to hold: the most leverage whose predicted pivot torque the
                                                   jaws can carry with SAFETY margin; else the point closest to the COM
  tau = load_ff(m, d, mp, spec, held_body)          joint feed-forward that carries the held object's weight at its own COM

DERIVED: squeeze per jaw (finger actuator force range, else kp x travel, times the jaw share of a split/tendon drive), friction
(MuJoCo's pair rule: the larger of the two geoms' coefficients; torsional only when the pair's condim >= 4), pad length along the
handle (finger collision geoms' extent), the tool's mass, COM and inertia (ObjectSpec).
DECLARED (part of OBJECTS_VERSION): the pad pressure model (v3: two point contacts on the jaw axis, so only torsional friction
mu_t F per pad resists pivoting; the v2 uniform-strip term mu F a / 4 is dropped after a measured torque ramp), SAFETY = 2, gravity 9.81 (read from the model when given), and the swing-acceleration estimate the caller passes."""
import numpy as np

SAFETY = 2.0


def _mj():
    import mujoco
    return mujoco


def jaw_capacity(mp, m, spec=None, d=None):
    """{'tau': pivot torque capacity about the jaw axis (N m), 'F': squeeze per jaw, 'mu', 'mu_t', 'pad': pad length along the handle}."""
    from movement_law.skills.library17 import _jaw_share
    mj = _mj(); d = d if d is not None else mj.MjData(m)
    if d.time == 0: mj.mj_forward(m, d)
    width = None
    if spec is not None and spec.handle is not None:
        hg = next(gg for gg in spec.geoms if gg["id"] == spec.handle["id"]); a = spec.handle["axis"]
        ext = [float(abs(hg["R"][:, k] @ a)) for k in range(3)]; width = 2.0 * float(min(hg["half"][k] for k in range(3) if ext[k] < 0.5))
    sq = jaw_squeeze(mp, m, d, width)
    Fs = sq["per_jaw"]
    F = float(min(Fs)) if Fs else 0.0
    from movement_law.spec.derive import subtree
    eff = set(subtree(m, mp.eb)); fg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in eff and int(m.geom_bodyid[g]) != mp.eb
                                        and (m.geom_contype[g] or m.geom_conaffinity[g])]
    if not fg: fg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in eff and (m.geom_contype[g] or m.geom_conaffinity[g])]
    og = [spec.handle["id"]] if (spec is not None and spec.handle is not None) else []
    # MuJoCo's pair rule per (finger, handle) pair: the higher-priority geom's friction and condim when priorities differ, else the
    # element-wise max; the weakest pair bounds the grip
    pairs = []
    for a in fg:
        for b in (og or [a]):
            pa, pb = int(m.geom_priority[a]), int(m.geom_priority[b])
            if pa != pb:
                w = a if pa > pb else b; fr = m.geom_friction[w]; cd = int(m.geom_condim[w])
            else:
                fr = np.maximum(m.geom_friction[a], m.geom_friction[b]); cd = max(int(m.geom_condim[a]), int(m.geom_condim[b]))
            pairs.append((float(fr[0]), float(fr[1]) if cd >= 4 else 0.0))
    mu, mu_t = min(pairs) if pairs else (1.0, 0.0)
    # pad length along the handle: the finger geoms' extent along the horizontal direction perpendicular to the jaw axis and the
    # approach axis, in the probe pose (top-down tool grasp: the handle runs along it)
    Rp = mp._world_axis(d) if hasattr(mp, "_world_axis") else None
    ga = mp.grip_axis
    if ga is not None:
        Rpt = d.site_xmat[mp.point[1]].reshape(3, 3) if mp.point[0] == "site" else d.xmat[mp.point[1]].reshape(3, 3)
        jaw = Rpt @ np.asarray(ga, float); app = Rpt @ np.asarray(mp.axis, float); t = np.cross(jaw, app); t /= max(np.linalg.norm(t), 1e-9)
    else: t = np.array([1.0, 0, 0])
    pad = 0.0
    for g in fg:
        R = d.geom_xmat[g].reshape(3, 3); h = np.array(m.geom_aabb[g][3:6]); pad = max(pad, 2.0 * float(np.abs(R.T @ t) @ h))
    # v3 (measured, docs §8): both pad contacts lie on the jaw axis, so their tangential friction has no lever about it; only the
    # torsional friction resists pivoting. The uniform-strip term mu a / 4 (kept below for reference) overstated the grip: a static
    # torque ramp on the toy jaw slipped grossly at 0.17-0.19 N m against 2 F mu_t = 0.192 N m and 2 F (mu_t + mu a/4) = 0.250 N m.
    tau = 2.0 * F * mu_t
    return dict(tau=float(tau), F=F, mu=mu, mu_t=mu_t, pad=float(pad), n_jaws=len(Fs), width=width, squeeze=sq,
                tau_strip_model=float(2.0 * F * (mu_t + mu * pad / 4.0)), model="2 pads x F x mu_t (contacts on the jaw axis)")


def pivot_torque(spec, s, swing_acc=0.0, g=9.81):
    """Torque about the jaw axis at handle arc length s: static weight (handle horizontal) + swinging the tool about the grasp at
    angular acceleration swing_acc (rad/s^2) with its inertia about the grasp (parallel axis)."""
    if spec.mass <= 0: return 0.0
    gp = spec.along(s); dvec = spec.com - gp; a = spec.handle["axis"]
    lever = float(np.linalg.norm(dvec - (dvec @ a) * a * 0.0))              # distance grasp -> COM (handle horizontal: horizontal lever)
    n = spec.head["axis"] if spec.head is not None else np.array([0, 0, 1.0])
    jaw = np.cross(n, a); jaw = jaw / max(np.linalg.norm(jaw), 1e-9)          # pivot axis: perpendicular to handle and striking face normal
    I_g = float(jaw @ spec.inertia @ jaw) + spec.mass * float(np.linalg.norm(np.cross(jaw, dvec)) ** 2)
    return spec.mass * g * float(abs(dvec @ a)) + I_g * float(swing_acc)


def choose_grasp(spec, cap, finger_half, margin=0.004, swing_acc=0.0, g=9.81, safety=SAFETY, s_min=None, prefer="leverage"):
    """Handle arc length to grasp at. Candidates span the handle with the pads clear of its end and of the head. The pick is the
    candidate FARTHEST from the head (most swing leverage) whose predicted pivot torque x safety <= the jaw capacity; when none is,
    the candidate with the smallest predicted torque (closest to the COM). prefer="margin" (carrying a load, no swing to speed
    up): the feasible candidate with the smallest predicted torque. A massless (object-unaware) spec predicts 0 everywhere and so
    gets the first candidate, the grip end. Returns a dict with the pick and the evidence."""
    h = spec.handle; L = h["length"]; lo = finger_half + margin
    if s_min is not None: lo = max(lo, float(s_min))                          # e.g. keep the pads off a support under the handle
    hi = L - finger_half - margin
    if spec.head is not None:
        hd = next(gg for gg in spec.geoms if gg["id"] == spec.head["id"])
        near = spec.head["s"] - float(np.abs(hd["R"].T @ h["axis"]) @ hd["half"])        # head's near face along the handle
        hi = min(hi, near - finger_half - margin)
    S = np.linspace(lo, max(lo, hi), 41)
    T = np.array([pivot_torque(spec, s, swing_acc, g) for s in S]); ok = safety * T <= cap["tau"]
    if ok.any() and prefer == "margin":                                       # carrying a load (dig): the candidate with the
        i = int(np.argmin(np.where(ok, T, np.inf))); why = "most grip margin within the jaw capacity"   # smallest torque; ties -> first
    elif ok.any(): i = int(np.argmax(ok)); why = "most leverage within the jaw capacity"
    else: i = int(np.argmin(T)); why = "no candidate within capacity: smallest pivot torque"
    return dict(s=float(S[i]), point=spec.along(S[i]), torque=float(T[i]), capacity=float(cap["tau"]), safety=safety, feasible=bool(ok.any()),
                s_range=(float(S[0]), float(S[-1])), why=why, lever_to_head=float((spec.head["s"] if spec.head else L) - S[i]))


def load_ff(m, d, mp, spec, held_body, g=None):
    """Generalized force (servo-row order) that carries the held object's weight at its COM: J_com^T (m g), J at the COM point taken
    on the effector body (the object is rigidly held). Zero for a massless (object-unaware) spec."""
    mj = _mj()
    if spec.mass <= 0: return np.zeros(len(mp.servo.rows))
    gz = -float(m.opt.gravity[2]) if g is None else g
    x, R = np.array(d.xpos[held_body]), np.array(d.xmat[held_body]).reshape(3, 3); c = x + R @ spec.com
    jp = np.zeros((3, m.nv)); mj.mj_jac(m, d, jp, None, c, mp.eb)
    return jp[2, mp.servo.dof] * spec.mass * gz


def inertia_ff(m, d, mp, spec, held_body, qdd):
    """Generalized force (servo-row order) to accelerate the held object with the arm at joint acceleration qdd: J_c^T m J_c qdd +
    J_w^T I_world J_w qdd (rigidly held; velocity-product terms neglected). The tool-inertia half of swing dynamics. Zero for a
    massless (object-unaware) spec."""
    mj = _mj(); n = len(mp.servo.rows)
    if spec.mass <= 0: return np.zeros(n)
    x, R = np.array(d.xpos[held_body]), np.array(d.xmat[held_body]).reshape(3, 3); c = x + R @ spec.com
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mj.mj_jac(m, d, jp, jr, c, mp.eb)
    J, Jw = jp[:, mp.servo.dof], jr[:, mp.servo.dof]; Iw = R @ spec.inertia @ R.T; qdd = np.asarray(qdd, float)
    return spec.mass * J.T @ (J @ qdd) + Jw.T @ (Iw @ (Jw @ qdd))


def arm_inertia_ff(m, d, mp, qdd):
    """M_arm(q) qdd over the servo rows (the robot's own links; object-independent, used by aware and unaware controllers alike)."""
    mj = _mj(); M = np.zeros((m.nv, m.nv)); mj.mj_fullM(m, M, d.qM); dof = mp.servo.dof
    return M[np.ix_(dof, dof)] @ np.asarray(qdd, float)


def jaw_squeeze(mp, m, d, width=None):
    """Squeeze per jaw when the jaws close on an object `width` wide, from each finger actuator's own force law at the CLOSE
    command evaluated at the finger configuration where the pads touch the object (gain x ctrl + bias0 + bias1 x length,
    clamped to the force range), times the jaw share of a split / tendon drive. The touch configuration: the finger joints are
    swept over their range (equality-coupled fingers move together) and the pad gap along the jaw axis is measured from the finger
    collision geoms. width None: the force-range bound (no geometry). DERIVED from the model; nothing typed in."""
    from movement_law.skills.library17 import _jaw_share
    from movement_law.spec.derive import subtree
    mj = _mj(); eff = set(subtree(m, mp.eb)); chain = set(int(j) for j in mp.joints)
    fj = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in eff and j not in chain and int(m.jnt_type[j]) in (2, 3)]
    fg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in eff and int(m.geom_bodyid[g]) != mp.eb and (m.geom_contype[g] or m.geom_conaffinity[g])]
    d2 = mj.MjData(m); d2.qpos[:] = d.qpos; out = []; gaps = []
    def at(alpha):
        for j in fj:
            lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-0.05, 0.05); d2.qpos[m.jnt_qposadr[j]] = lo + alpha * (hi - lo)
        mj.mj_fwdPosition(m, d2)
        R = d2.site_xmat[mp.point[1]].reshape(3, 3) if mp.point[0] == "site" else d2.xmat[mp.point[1]].reshape(3, 3)
        ja = R @ np.asarray(mp.grip_axis if mp.grip_axis is not None else [1, 0, 0], float)
        lohi = []
        for g in fg:
            Rg = d2.geom_xmat[g].reshape(3, 3); c = d2.geom_xpos[g] + Rg @ m.geom_aabb[g][:3]; h = float(np.abs(Rg.T @ ja) @ m.geom_aabb[g][3:])
            lohi.append((float(c @ ja) - h, float(c @ ja) + h))
        if len(lohi) < 2: return None
        lohi.sort(); return lohi[-1][0] - lohi[0][1]                           # inner gap between the outermost pads
    A = np.linspace(0, 1, 41); G_ = [at(a) for a in A]
    cmd = getattr(mp, "squeeze_cmd", None) or mp.close_cmd
    hinge = [r for r in mp.fingers if r.joint_id is not None and r.joint_id >= 0 and int(m.jnt_type[r.joint_id]) == 3]
    if width is not None and fj and hinge and len(hinge) == len(mp.fingers) and all(g is not None for g in G_):
        return _hinge_squeeze(mp, m, d2, at, A, G_, width, cmd)
    for r in mp.fingers:
        a = r.index; share = _jaw_share(m, a) or 1.0; c = float(mp.close_cmd[a])
        if width is None or any(g is None for g in G_) or not fj:
            F = float(max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1]))) if m.actuator_forcelimited[a] else float(abs(r.kp or 0.0) * abs(c - mp.open_cmd[a]))
            out.append(F * share); continue
        gg = np.array(G_, float); order = np.argsort(gg)
        if width < gg.min() or width > gg.max(): out.append(0.0); continue
        alpha = float(np.interp(width, gg[order], A[order])); at(alpha)
        L = float(d2.actuator_length[a]); g0 = float(m.actuator_gainprm[a][0]); b = m.actuator_biasprm[a]
        F = g0 * c + float(b[0]) + float(b[1]) * L
        if m.actuator_forcelimited[a]: F = float(np.clip(F, m.actuator_forcerange[a][0], m.actuator_forcerange[a][1]))
        gaps.append(dict(actuator=a, alpha=alpha, length=L, force=F))
        out.append(abs(F) * share)
    return dict(per_jaw=out, width=width, at_touch=gaps, model="actuator force law at the close command, pads touching")


def _hinge_squeeze(mp, m, d2, at, A, G_, width, cmd):
    """Squeeze of a hand whose closing fingers are HINGES (G1 Dex3, Inspire...): a finger joint's actuator limit is a TORQUE (N m),
    so the pad force is torque / moment arm, not the torque read as newtons. At the touch configuration (fingers swept until the
    pad gap equals `width`): each closing joint's torque = its force law at the command, clamped to the actuator force range AND
    the joint's actuatorfrcrange (MuJoCo applies both); its pad force = |tau| / r, r = moment arm of the finger's distal collision
    geom about the joint axis along the jaw axis; a serial finger presses with its weakest joint; the fingers on each side of
    the jaw axis add; the squeeze is the weaker side (the other side cannot push harder than it is resisted). Joints whose close
    command equals the open command do not close and add nothing. DERIVED from the model; nothing typed in."""
    from movement_law.skills.library17 import _jaw_share
    from movement_law.spec.derive import subtree
    mj = _mj(); gg = np.array(G_, float); order = np.argsort(gg)
    if width < gg.min() or width > gg.max(): return dict(per_jaw=[0.0, 0.0], width=width, at_touch=[], model="hinge fingers: width outside the hand's span")
    alpha = float(np.interp(width, gg[order], A[order])); at(alpha)
    R = d2.site_xmat[mp.point[1]].reshape(3, 3) if mp.point[0] == "site" else d2.xmat[mp.point[1]].reshape(3, 3)
    ja = R @ np.asarray(mp.grip_axis if mp.grip_axis is not None else [1, 0, 0], float); p0 = mp.point_pos(d2)
    fingers = {}; rows = []
    for r in mp.fingers:
        a = r.index; j = int(r.joint_id); c = float(cmd.get(a, mp.close_cmd[a]))
        if abs(c - float(mp.open_cmd.get(a, c))) < 1e-9: continue
        L = float(d2.actuator_length[a]); b = m.actuator_biasprm[a]
        tau = float(m.actuator_gainprm[a][0]) * c + float(b[0]) + float(b[1]) * L
        if m.actuator_forcelimited[a]: tau = float(np.clip(tau, m.actuator_forcerange[a][0], m.actuator_forcerange[a][1]))
        if m.jnt_actfrclimited[j]: tau = float(np.clip(tau, m.jnt_actfrcrange[j][0], m.jnt_actfrcrange[j][1]))
        tau *= (_jaw_share(m, a) or 1.0)
        sub = subtree(m, int(m.jnt_bodyid[j])); gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub and (m.geom_contype[g] or m.geom_conaffinity[g])]
        if not gs: continue
        tipb = max(sub, key=lambda bb: len(subtree(m, bb)) == 1 and bb in {int(m.geom_bodyid[g]) for g in gs})
        gtip = [g for g in gs if int(m.geom_bodyid[g]) == tipb] or gs
        pt = np.mean([d2.geom_xpos[g] + d2.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g][:3] for g in gtip], axis=0)
        ax = d2.xaxis[j]; arm = float(abs(np.cross(ax, pt - d2.xanchor[j]) @ ja))
        F = abs(tau) / max(arm, 0.01); side = 1 if float((pt - p0) @ ja) >= 0 else -1
        fingers.setdefault(tipb, dict(side=side, F=[]))["F"].append(F)
        rows.append(dict(actuator=a, joint=m.joint(j).name, alpha=alpha, tau=tau, arm=arm, force=F, side=side))
    sides = {1: 0.0, -1: 0.0}
    for f in fingers.values(): sides[f["side"]] += min(f["F"])
    return dict(per_jaw=[sides[1], sides[-1]], width=width, at_touch=rows,
                model="hinge fingers: |tau| (actuator + joint force range) / moment arm; weakest joint per finger; fingers per side add")
