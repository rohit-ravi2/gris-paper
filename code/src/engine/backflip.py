"""STANDING BACKFLIP, stock G1 (overnight 2026-11-13). Construction: (1) PUSH: torque knots per sagittal joint type over a searched
push window, on the jump plant (model torque limits, first-order actuator lag LAG, torque-speed droop), from the jump's knees-bent
start; (2) FLIGHT: at liftoff (both feet unloaded 10 ms) every driven joint becomes a servo toward a searched TUCK posture; the tuck
opens on a STATE gate: predicted rotation at touchdown (rotation so far + pitch rate x time to touchdown from the ballistic COM)
passes a searched fraction of the full turn; (3) LANDING: the Phase 14 balance/landing controller (soles parallel, absorbing crouch,
capture-point feedback); (4) BUFFER STEP (variant "step"): after touchdown, when the capture point leaves the support backward by a
searched margin, one leg steps toward it (hip pitch from the capture-point offset, knee lift then plant), gated on that foot unloading.
Pass = full backward turn (pelvis pitch within 0.6 rad of -2 pi at the end), upright (torso z . world z > 0.85), COM above 0.6 of
standing height, COM speed < 0.5 m/s, no non-foot contact with the floor, at 1 ms and 0.5 ms.
usage: python -m engine.backflip probe | drive <variant> <seed> <hours>"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.environ.get("REMOTE_OUT") or os.path.join(ROOT, "results", "unified", "cycle3", "backflip"); os.makedirs(OUT, exist_ok=True)
LAND_GENES = os.environ.get("BF_LAND", "0") == "1"
FB = os.environ.get("BF_FB", "0") == "1"      # rotation feedback through the flight posture's inertia
FB_OPEN = float(os.environ.get("BF_FB_OPEN", "0.12"))   # s before predicted touchdown at which the landing shape opens (feedback mode)
ROBUST = os.environ.get("BF_ROBUST", "0") == "1"; DRAWS = (301, 302)      # in-loop draws (validation draws are disjoint: 401-408)
COLLIDE = os.environ.get("BF_COLLIDE", "0") == "1"   # 2026-11-14: the body's own collision capsules made physical (limbs vs trunk, limbs vs limbs, everything vs floor)
SELF = os.environ.get("BF_SELF", "0") == "1"     # self-collision gate (2026-11-14): penetration between non-adjacent body groups in flight and landing
G = 9.81; VZ_NEED = 2.2; LAG = float(os.environ.get("BF_LAG", "0.010")); NK = 8
_P = {}


def plant(dt):
    if dt not in _P:
        from tasks.jump import JumpTask
        import balance as B
        T = JumpTask("G1"); S = T.plant(dict(land=True, prior=False), dt=dt, fresh=True); m = S["m"]      # fresh: the cached plant is ONE model shared across dt
        assert abs(m.opt.timestep - dt) < 1e-12
        S["pelvis"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis"); S["torso"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        root = int(m.body_rootid[S["pelvis"]]); S["robot_geoms"] = {g for g in range(m.ngeom) if int(m.body_rootid[int(m.geom_bodyid[g])]) == root}
        if COLLIDE: _enable_body_collision(S)
        S["B"] = B; _P[dt] = S
    return _P[dt]


def n_params(S, variant):
    nT = len(S["types"]); return nT*NK + 1 + nT + 1 + (3 if variant == "step" else 0) + (3 if LAND_GENES else 0)


def unpack(S, z, variant):
    z = np.clip(np.asarray(z, float), -1, 1); nT = len(S["types"]); i = nT*NK
    p = dict(kn=z[:i].reshape(nT, NK), T_push=0.30 + 0.45*(z[i] + 1)/2, tuck=1.6*z[i + 1:i + 1 + nT], open_frac=0.55 + 0.4*(z[i + 1 + nT] + 1)/2)
    if variant == "step": j = i + 2 + nT; p.update(step_margin=0.0 + 0.05*(z[j] + 1)/2, step_gain=1.5*z[j + 1], step_lift=0.2 + 0.8*(z[j + 2] + 1)/2)
    if LAND_GENES:      # the landing is part of the movement: absorbing depth, its timing and the pre-touchdown bend searched with the flip (z = 0 = the Phase 14 values)
        k = n_params(S, variant) - 3; p.update(land=dict(crouch=0.632*(1 + 0.6*z[k]), t_down=0.0654*(1 + 0.8*z[k + 1]), pre_bend=max(0.0, 0.009 + 0.15*z[k + 2])))
    return p


def rollout(S, p, variant="plain", record=False, T_land=2.0, pert=None):
    m = S["m"]
    if pert is not None:      # a perturbation draw: body masses x N(1, 0.03), actuator lag x U(0.8, 1.2), start joint angles + N(0, 0.01 rad); restored after
        rg = np.random.default_rng(int(pert)); mass0 = m.body_mass.copy(); inert0 = m.body_inertia.copy(); sc = np.clip(1 + 0.03*rg.standard_normal(m.nbody), 0.9, 1.1)
        m.body_mass[:] = mass0*sc; m.body_inertia[:] = inert0*sc[:, None]; mujoco.mj_setConst(m, mujoco.MjData(m)); lag_s = float(rg.uniform(0.8, 1.2)); dq0 = 0.01*rg.standard_normal(len(S["jarr"]["qad"]))
        try: return _rollout(S, p, variant, record, T_land, lag_s, dq0)
        finally: m.body_mass[:] = mass0; m.body_inertia[:] = inert0; mujoco.mj_setConst(m, mujoco.MjData(m))
    return _rollout(S, p, variant, record, T_land, 1.0, None)


def _rollout(S, p, variant, record, T_land, lag_s, dq0):
    m = S["m"]; d = mujoco.MjData(m); B = S["B"]; dt = m.opt.timestep; J = S["jarr"]; nT = len(S["types"])
    assert S is _P.get(dt), "plant/timestep mismatch"
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]
    if dq0 is not None: d.qpos[J["qad"]] += dq0
    mujoco.mj_forward(m, d)
    import branch_i as BI
    for (a_, dof, qad, tau, kp, kd) in S["held"]: d.ctrl[a_] = S["q_settled"][qad]
    for i, aid in enumerate(J["aid"]): BI._as_motor(m, int(aid), float(J["tau"][i]))
    a_hold = np.array([S["a_hold"][t] for t in S["types"]]); act = (a_hold[J["ti"]]*J["sgn"]).copy()
    alpha = 1.0 - np.exp(-dt/(LAG*lag_s)); fl = S["floor"]; feet = S["foot_geoms"]; zs = float(d.subtree_com[0][2])
    n_body = 0; self_pen = 0.0; th_pred = None; T_fl_lift = None; th_touch = None; L_lift = None; vz_lift = 0.0; phase = "push"; th = 0.0; t = 0.0; zero_t = 0.0; t_lift = None; t_open = None; t_touch = None; nonfoot = False; peak_vz = 0.0
    ctl = None; restore = None; vel6 = np.zeros(6); qs = []; step = {}; t_end = None
    q_tuck = S["q_settled"].copy()
    for i, (aid, qad, sg) in enumerate(zip(J["aid"], J["qad"], J["sgn"])):
        jid = int(m.actuator_trnid[aid][0]); lo, hi = m.jnt_range[jid]; q_tuck[qad] = np.clip(S["q_settled"][qad] + sg*p["tuck"][J["ti"][i]], lo, hi)
    T_max = p["T_push"] + 0.25 + 1.2 + T_land
    fb_next = None; fb_q = q_tuck; fb_tr = []
    if FB: I_tk = _tuck_inertia(S, q_tuck); I_st = _tuck_inertia(S, np.array(S["q_settled"]))
    while t < T_max:
        fz = 0.0
        for ci in range(d.ncon):
            c = d.contact[ci]
            if fl in (c.geom1, c.geom2):
                o = c.geom2 if c.geom1 == fl else c.geom1; f6 = np.zeros(6); mujoco.mj_contactForce(m, d, ci, f6)
                if o in feet: fz += f6[0]
                elif o in S["robot_geoms"] and f6[0] > 1.0: nonfoot = True
        if COLLIDE and d.ncon:
            for ci in range(d.ncon):
                c = d.contact[ci]
                if c.geom1 != fl and c.geom2 != fl and c.geom1 in S["robot_geoms"] and c.geom2 in S["robot_geoms"]: n_body += 1
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, S["pelvis"], vel6, 0); th += vel6[1]*dt
        mujoco.mj_subtreeVel(m, d); vz = float(d.subtree_linvel[0][2]); peak_vz = max(peak_vz, vz)
        if phase == "push":
            k_ = min(int(t/(p["T_push"]/NK)), NK - 1); k2 = min(k_ + 1, NK - 1); f = min(1.0, (t - k_*p["T_push"]/NK)/(p["T_push"]/NK)) if k_ < NK - 1 else 0.0
            cmd = np.clip(a_hold + p["kn"][:, k_] + (p["kn"][:, k2] - p["kn"][:, k_])*f, -1, 1)[J["ti"]]*J["sgn"]
            act += alpha*(cmd - act); w = d.qvel[J["dof"]]; fr = np.maximum(0.0, 1.0 - np.abs(w)/J["om"])
            hi = np.where(w > 0, J["tau"]*fr, J["tau"]); lo = np.where(w < 0, J["tau"]*fr, J["tau"]); d.ctrl[J["aid"]] = np.clip(act*J["tau"], -lo, hi)
            zero_t = zero_t + dt if (fz < 1.0 and vz > 0.3) else 0.0          # liftoff: feet unloaded AND the COM rising (a collapse also unloads the feet)
            if zero_t >= 0.010:
                phase = "tuck"; t_lift = t; restore = B.all_servos(S, 368.0)
                # predicted turn from the liftoff state: rotation so far + (angular momentum / tucked inertia) x ballistic flight time
                Ly = float(d.subtree_angmom[0][1]); zc = float(d.subtree_com[0][2]); hh = zc - 0.9*zs
                T_fl = (vz + np.sqrt(max(vz*vz + 2*G*hh, 0.0)))/G; L_lift = Ly; vz_lift = vz; T_fl_lift = T_fl
                # the spin the TUCK can reach: angular momentum over the inertia of the searched tuck posture (computed, not assumed)
                th_pred = th + Ly/_tuck_inertia(S, q_tuck)*T_fl
            elif t > p["T_push"] + 0.25: break
        elif phase == "tuck":
            zc = float(d.subtree_com[0][2]); vzc = float(d.subtree_linvel[0][2]); h = zc - 0.9*zs
            t_rem = (vzc + np.sqrt(max(vzc*vzc + 2*G*h, 0.0)))/G
            if FB:
                # ROTATION FEEDBACK BY INERTIA (2026-11-15), as a diver does: angular momentum is fixed in flight, so the spin rate is set by
                # the posture. Every 10 ms: the spin the remaining turn needs = (target - turned) / time to touchdown; the inertia that gives it
                # = L / that spin; the posture is the blend between the searched tuck (small inertia) and the standing shape (large inertia)
                # whose inertia matches (linear in the blend, clipped). The open gate below still decides when the landing shape takes over.
                if fb_next is None or t >= fb_next:
                    # target = the TOUCHDOWN angle open_frac*2pi (the passing arch flips land ~0.75 turn round and finish over the feet); the extended
                    # shape is the default (a = 1) and the flight tucks only as far as the deficit needs; the turn the extended landing shape adds
                    # in its last FB_OPEN seconds is counted
                    mujoco.mj_subtreeVel(m, d); Ly = abs(float(d.subtree_angmom[0][1])); left = 2*np.pi*p["open_frac"] - abs(th) - Ly/I_st*min(FB_OPEN, t_rem)
                    w_need = max(left, 0.0)/max(t_rem - FB_OPEN, 0.02); I_need = Ly/max(w_need, 1e-3)
                    a = float(np.clip((I_need - I_tk)/max(I_st - I_tk, 1e-6), 0.0, 1.0)); fb_q = q_tuck + a*(S["q_settled"] - q_tuck); fb_next = t + 0.01; fb_tr.append(round(a, 2))
                d.ctrl[J["aid"]] = fb_q[J["qad"]]
            else: d.ctrl[J["aid"]] = q_tuck[J["qad"]]
            # with feedback the flight shape owns the rotation, so the landing shape opens on time to touchdown (or on the turn being complete)
            open_now = (t_rem <= FB_OPEN or abs(th) >= p["open_frac"]*2*np.pi) if FB else abs(th + vel6[1]*t_rem) >= p["open_frac"]*2*np.pi
            if open_now or fz > 1.0:
                phase = "open"; t_open = t; ctl = B.BalanceController(S, np.array(S["q_settled"]), params=dict(json.load(open(_landing_par()))["best"], **(p.get("land") or {}))); ctl._kc = None
        if phase in ("open", "land"):
            if phase == "open" and fz > 1.0: phase = "land"; t_touch = t; t_end = t + T_land; th_touch = th
            k_c = int(round(t/0.002, 6))
            if k_c != ctl._kc:
                ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz > 1.0)
                if variant == "step" and phase == "land": tg = _step(S, d, ctl, tg, p, t, step)
                d.ctrl[J["aid"]] = tg[J["aid"]]
            if t_end is not None and t >= t_end: break
        if SELF and phase != "push" and (t_touch is None or t < t_touch + 0.3) and int(round(t/dt)) % max(1, int(round(0.02/dt))) == 0:      # flight and landing impact, every 20 ms
            pen = _self_pen(S, d)
            if pen > self_pen: self_pen = pen
        mujoco.mj_step(m, d); t += dt
        if record and int(round(t/dt)) % 10 == 0: qs.append(d.qpos.copy())
        if nonfoot or float(d.subtree_com[0][2]) < 0.2: break
    if restore: restore()
    mujoco.mj_subtreeVel(m, d); R_ = d.xmat[S["torso"]].reshape(3, 3); up = float(R_[2, 2]); zr = float(d.subtree_com[0][2])/zs; v_end = float(np.linalg.norm(d.subtree_linvel[0]))
    rot_err = abs(th + 2*np.pi); landed = t_touch is not None
    selfhit = self_pen > 0.01
    ok = bool(not selfhit and landed and rot_err < 0.6 and up > 0.85 and zr > 0.6 and v_end < 0.5 and not nonfoot and t_end is not None and t >= t_end - 2*dt)
    if t_lift is None: score = 20.0 + 3.0*max(0.0, 1.0 - peak_vz/2.5) + rot_err/np.pi
    else:
        # height is part of the flip (spin without flight time lands on the back); the landing terms MUST stay in the sum
        # (2026-11-14: an inline comment swallowed them from 22:20 to 01:00 and the search optimised flips that crash)
        score = (rot_err + abs(th_pred + 2*np.pi) + (3.0*max(0.0, VZ_NEED - vz_lift) if rot_err > 0.6 else 0.0) + 4.0*max(0.0, 1.0 - up) + 3.0*max(0.0, 0.6 - zr)
                 + (5.0 if nonfoot else 0.0) + (0.0 if ok else 1.0) + (2.0 if not landed else 0.0) + 20.0*self_pen
                 # 2026-11-15: the flip happens in the AIR. A skim (feet retouch ms after liftoff) then a roll on the ground scored almost like a flip;
                 # charge touchdown well before the ballistic flight time predicted at liftoff
                 + (4.0*max(0.0, 1.0 - (t_touch - t_lift)/(0.7*T_fl_lift)) if (landed and T_fl_lift) else 0.0))
    out = dict(ok=ok, score=float(score), rot=float(th), rot_err=float(rot_err), up_end=up, z_ratio=zr, v_end=v_end, nonfoot=nonfoot, t_lift=t_lift, t_open=t_open, t_touch=t_touch,
               peak_vz=peak_vz, self_pen=self_pen, body_contact_steps=n_body, vz_lift=vz_lift, th_pred=th_pred, L_lift=L_lift, flight=(None if t_lift is None or t_touch is None else t_touch - t_lift), stepped=bool(step and step.get("on")), fb_blend=fb_tr, T_fl_pred=T_fl_lift, th_touch=th_touch)
    if record: out["qpos"] = np.asarray(qs)
    return out


CGROUPS = dict(trunk=("pelvis_collision", "torso_collision", "head_collision"), l_leg=("left_thigh_collision", "left_shin_collision", "left_linkage_brace_collision"),
               r_leg=("right_thigh_collision", "right_shin_collision", "right_linkage_brace_collision"), l_arm=("left_elbow_yaw_collision", "left_wrist_collision", "left_hand_collision"),
               r_arm=("right_elbow_yaw_collision", "right_wrist_collision", "right_hand_collision"))


def _enable_body_collision(S):
    """Make the body's own shapes physical (2026-11-14). The stock G1 MJX model disables all contacts but explicit foot-floor pairs.
    Every mesh hull AND collision capsule of the bodies below gets a group bit and collides with the groups listed in AFF (MuJoCo
    already excludes parent-child pairs); pairs that overlap in the settled stance are kept out of AFF and the remaining rest overlaps
    are reported in S["rest_contacts"]. Everything collides with the floor."""
    m = S["m"]; grp_of = {}
    bodyof = {b: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "") for b in range(m.nbody)}
    for g in range(m.ngeom):
        bn = bodyof[int(m.geom_bodyid[g])]
        for grp, pre in BODY_GROUPS.items():
            if any(bn.startswith(x) for x in pre): grp_of[g] = grp; break
    bit = {gname: 1 << (k + 1) for k, gname in enumerate(BODY_GROUPS)}
    for g, grp in grp_of.items():
        if g in S["foot_geoms"] and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX: continue
        m.geom_contype[g] = bit[grp]; m.geom_conaffinity[g] = sum(bit[o] for o in AFF[grp]) | 1; m.geom_condim[g] = 3
    fl = S["floor"]; m.geom_contype[fl] = 1; m.geom_conaffinity[fl] = sum(bit.values()) | int(m.geom_conaffinity[fl])
    # the broadphase filters BODY pairs with the body-level OR of their geoms' bits, computed at compile time: refresh it, or the new
    # geom bits are never reached (the first two versions of this function changed nothing for exactly this reason)
    for b in range(m.nbody):
        gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b]
        m.body_contype[b] = int(np.bitwise_or.reduce([int(m.geom_contype[g]) for g in gs])) if gs else 0
        m.body_conaffinity[b] = int(np.bitwise_or.reduce([int(m.geom_conaffinity[g]) for g in gs])) if gs else 0
    d0 = mujoco.MjData(m); d0.qpos[:] = S["q_settled"]; mujoco.mj_forward(m, d0)
    S["rest_contacts"] = sorted({tuple(sorted((bodyof[int(m.geom_bodyid[c.geom1])], bodyof[int(m.geom_bodyid[c.geom2])]))) for c in d0.contact[:d0.ncon]
                                 if fl not in (c.geom1, c.geom2) and c.dist < 0})


BODY_GROUPS = dict(T=("pelvis", "torso_link", "waist"), LH=("left_hip",), RH=("right_hip",), LK=("left_knee", "left_ankle"), RK=("right_knee", "right_ankle"),
                   LA=("left_shoulder_yaw", "left_elbow", "left_wrist", "left_rubber_hand", "left_hand"), RA=("right_shoulder_yaw", "right_elbow", "right_wrist", "right_rubber_hand", "right_hand"))
AFF = dict(T=("LK", "RK", "LA", "RA"), LH=("RH", "RK", "LA", "RA"), RH=("LH", "LK", "LA", "RA"), LK=("T", "RH", "RK", "LA", "RA"), RK=("T", "LH", "LK", "LA", "RA"),
           LA=("T", "LH", "RH", "LK", "RK", "RA"), RA=("T", "LH", "RH", "LK", "RK", "LA"))

GROUPS = dict(trunk=("pelvis", "torso_link", "head"), l_thigh=("left_hip", "left_knee"), r_thigh=("right_hip", "right_knee"),
              l_shin=("left_ankle",), r_shin=("right_ankle",), l_arm=("left_elbow", "left_wrist", "left_shoulder_yaw"), r_arm=("right_elbow", "right_wrist", "right_shoulder_yaw"))
PAIRS = [("trunk", "l_shin"), ("trunk", "r_shin"), ("trunk", "l_thigh"), ("trunk", "r_thigh"), ("l_arm", "l_thigh"), ("r_arm", "r_thigh"), ("l_arm", "l_shin"), ("r_arm", "r_shin"),
         ("l_thigh", "r_thigh"), ("l_shin", "r_shin"), ("l_arm", "trunk"), ("r_arm", "trunk")]


def _self_pen(S, d):
    """Deepest penetration (m) between the declared body groups' geoms (mesh hulls), via mj_geomDistance; trunk-thigh pairs count only
    beyond 2 cm because the hip joint's own meshes overlap at rest."""
    m = S["m"]
    if "sg" not in S:
        names = {b: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "") for b in range(m.nbody)}
        S["sg"] = {g: [gi for gi in range(m.ngeom) if any(names[int(m.geom_bodyid[gi])].startswith(k) for k in ks) and m.geom_type[gi] in (2, 3, 5, 6, 7)] for g, ks in GROUPS.items()}
        # rest-pose baseline per pair, so overlaps the model has at rest are not counted
        d0 = mujoco.MjData(m); d0.qpos[:] = S["q_settled"]; mujoco.mj_forward(m, d0); S["sg0"] = {pr: _pair_pen(m, d0, S["sg"], pr) for pr in PAIRS}
    return max(max(0.0, _pair_pen(m, d, S["sg"], pr) - S["sg0"][pr]) for pr in PAIRS)


def _pair_pen(m, d, sg, pr):
    worst = 0.0
    for g1 in sg[pr[0]]:
        for g2 in sg[pr[1]]:
            dist = mujoco.mj_geomDistance(m, d, g1, g2, 0.05, None)
            if dist < -worst: worst = -dist
    return worst


_TI = {}
def _tuck_inertia(S, q_tuck):
    """Pitch inertia about the COM in the tuck posture (rigid-body sum), floored at 0.6 kg m^2."""
    key = (id(S), q_tuck.tobytes())
    if key not in _TI:
        m = S["m"]; dd = mujoco.MjData(m); dd.qpos[:] = q_tuck; mujoco.mj_forward(m, dd); c = dd.subtree_com[0]; I = 0.0
        for b in range(1, m.nbody):
            R = dd.xmat[b].reshape(3, 3); r = dd.xipos[b] - c; I += (R @ np.diag(m.body_inertia[b]) @ R.T)[1, 1] + m.body_mass[b]*(r[0]**2 + r[2]**2)
        _TI[key] = max(0.6, float(I))
    return _TI[key]


def _landing_par():
    from engine import core; return core.LANDING_PAR["G1"]


def _step(S, d, ctl, tg, p, t, st):
    """Buffer step: when the capture point leaves the support backward (behind the rearmost foot point) by more than step_margin, the
    left leg steps toward it: knee lifted by step_lift for 0.12 s, hip pitch offset by step_gain x (capture point - foot) / leg length,
    then held until the foot carries load again; the balance controller keeps every other joint."""
    m = S["m"]; B = S["B"]
    if "jid" not in st:
        jn = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        st["hp"] = [a for a in range(m.nu) if int(m.actuator_trnid[a][0]) == jn("left_hip_pitch_joint")][0]
        st["kn"] = [a for a in range(m.nu) if int(m.actuator_trnid[a][0]) == jn("left_knee_joint")][0]
        st["fp"] = B.foot_points(S); st["jid"] = True; st["on"] = False
    com = d.subtree_com[0]; v = d.subtree_linvel[0]; w0 = np.sqrt(G/max(com[2], 0.2)); cp = com[:2] + v[:2]/w0
    cp = cp + v[:2]*0.06       # anticipate: the capture point 60 ms ahead (the step decision should not wait for the landing to fail)
    fx = min(float(B.foot_xy(d, fp)[0]) for fp in st["fp"]) - 0.06      # the heel: foot reference point minus ~6 cm
    if not st["on"] and cp[0] < fx - p["step_margin"]: st.update(on=True, t0=t, dx=float(cp[0] - fx))
    if st["on"] and t - st["t0"] < 0.6:
        tg = tg.copy(); ph = t - st["t0"]
        tg[st["hp"]] = tg[st["hp"]] + p["step_gain"]*st["dx"]/0.6
        if ph < 0.12: tg[st["kn"]] = tg[st["kn"]] + p["step_lift"]
    return tg


def evaluate(z, variant, dt=1e-3, record=False, pert=None):
    S = plant(dt); return rollout(S, unpack(S, z, variant), variant, record=record, pert=pert)


def _eval(args):
    z, variant = args
    try: return evaluate(z, variant)
    except Exception as ex: return dict(ok=False, score=60.0, error=str(ex)[:160])


def drive(variant, seed, hours):
    """Autonomous: CMA-ES stages of 60 generations x 16 from the archive best; each stage validated at 0.5 ms and logged; a stall
    widens sigma and reseeds, two stalls restart from a perturbed best; after a pass, the objective becomes the worse of 1 and 0.5 ms."""
    import cma
    S = plant(1e-3); n = n_params(S, variant); rng = np.random.default_rng(seed); t0 = time.time()
    z0 = np.zeros(n)
    if os.environ.get("BF_WARM") and os.path.exists(os.environ["BF_WARM"]): _w = json.load(open(os.environ["BF_WARM"])); zw = np.array(_w.get("best_z", _w.get("z"))); z0[:min(n, len(zw))] = zw[:n]      # a step-variant warm start fits the plain layout (the step genes are last)
    best = dict(score=1e9, z=z0); sigma = 0.25; stalls = 0; stage = 0; both = os.environ.get("BF_BOTH") == "1"; hist = []
    while time.time() - t0 < hours*3600:
        stage += 1; s0 = best["score"]
        es = cma.CMAEvolutionStrategy(best["z"], sigma, {"bounds": [-1, 1], "seed": int(seed*1000 + stage), "verbose": -9, "maxiter": int(os.environ.get("BF_GENS", "60")), "popsize": 16})
        while not es.stop() and time.time() - t0 < hours*3600:
            X = es.ask(); R = [_eval((x, variant)) for x in X]
            if ROBUST:      # the landing must tolerate variation: worst over 0.5 ms and the draws as well as 1 ms
                for i, x in enumerate(X):
                    if "error" in R[i]: continue
                    rs = [evaluate(x, variant, dt=5e-4)] + [evaluate(x, variant, pert=k) for k in DRAWS]
                    R[i] = dict(R[i], score=max([R[i]["score"]] + [r_["score"] for r_ in rs]), ok=R[i]["ok"] and all(r_["ok"] for r_ in rs), n_ok=1 + sum(r_["ok"] for r_ in rs))
            if both:      # EVERY candidate scored as the worse of 1 ms and 0.5 ms (scoring only 1 ms passes this way let a 1 ms failure outrank a 1 ms pass)
                for i, x in enumerate(X):
                    if "error" not in R[i]: r5 = evaluate(x, variant, dt=5e-4); R[i] = dict(R[i], score=max(R[i]["score"], r5["score"]), ok=R[i]["ok"] and r5["ok"])
            F = [r["score"] for r in R]
            if all("error" in r for r in R): raise RuntimeError(R[0]["error"])
            es.tell(X, F); k = int(np.argmin(F))
            if F[k] < best["score"]: best = dict(score=F[k], z=np.array(X[k]), rec={kk: v for kk, v in R[k].items() if kk != "qpos"})
        r5 = evaluate(best["z"], variant, dt=5e-4); r1 = evaluate(best["z"], variant, dt=1e-3, record=True)
        if ROBUST: vd = [evaluate(best["z"], variant, pert=k)["ok"] for k in range(401, 409)]; r1["val_draws_ok"] = int(sum(vd))
        np.savez_compressed(f"{OUT}/best_{variant}_s{seed}.npz", qpos=r1.pop("qpos"), dt=0.01, z=best["z"])
        improved = best["score"] < s0 - 1e-3
        stalls = 0 if improved else stalls + 1
        if r1["ok"] and r5["ok"]: both = True
        line = dict(stage=stage, hours=round((time.time() - t0)/3600, 2), score=round(best["score"], 3), sigma=sigma, r1={k: (round(v, 3) if isinstance(v, float) else v) for k, v in r1.items()},
                    ok_05=r5["ok"], rot_05=round(r5["rot"], 2), up_05=round(r5["up_end"], 2), both_dt_objective=both)
        hist.append(line); print("STAGE", json.dumps(line), flush=True)
        json.dump(dict(variant=variant, seed=seed, best_z=best["z"].tolist(), history=hist, lag=LAG), open(f"{OUT}/drive_{variant}_s{seed}.json", "w"), indent=1, default=float)
        if stalls == 1: sigma = min(0.5, sigma*1.5)
        elif stalls >= 2:       # stalled: a wider search from the SAME best (a perturbed restart that replaced the best kept losing passing flips)
            sigma = 0.35; stalls = 0
            json.dump(dict(score=best["score"], z=best["z"].tolist()), open(f"{OUT}/archive_{variant}_s{seed}_stage{stage}.json", "w"))
        else: sigma = max(0.05, sigma*0.8)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        for v in ("plain", "step"):
            S = plant(1e-3); print("REST_CONTACTS", S.get("rest_contacts"), flush=True); n = n_params(S, v); z = np.zeros(n); z[:6*NK] = np.repeat(np.array([0.6, 0.8, 0.6, 0.3, 0.0, 0.0]), NK)*np.tile(np.linspace(1, 1, NK), 6)
            t0 = time.time(); r = evaluate(z, v); print("PROBE", v, "types", S["types"], "n", n_params(S, v), round(time.time() - t0, 1), "s", {k: v_ for k, v_ in r.items()}, flush=True)
    elif sys.argv[1] == "drive": drive(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
