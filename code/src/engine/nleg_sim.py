"""N-legged locomotion: scaffold, controller, gates, search, validation (track W3). The construction is documented in engine/nleg.py;
this file never names a leg or a gait. Usage (from src/):
  python engine/nleg_sim.py smoke Go2 v                      prior (random phases, seed 1) at 1 ms, timing
  python engine/nleg_sim.py search Go2 v iters pop seed      CMA-ES restart `seed` (phases initialised from the seed)
  python engine/nleg_sim.py validate <best json> [workers]   fresh plants, seeds 0-2, nominal + P1-P5, 1 and 0.5 ms
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from scipy.optimize import nnls
from engine import nleg as NL

G, LAG = NL.G, NL.LAG
OM_Z = min(1.0/NL.TC_LAG, 0.5/LAG)
SUPPLIED = dict(
    defaults="z = 0: prior stride (spec, nleg.preferred); KV 1.0; KA 2.0 (om_a = KA sqrt(g/z_c), engine.walk default); om_c 3 rad/s; om_sw 25 rad/s (engine.sprint OM_LEG); TDD 0.02 m (engine.walk TD_DEPTH); set before any run, not tuned on the Go2",
    ranges="beta = prior + 0.25 y, T = prior x 2^(0.6 y), hr = prior + 0.1 y, KV x 2^y, KA x 2^y, om_c x 2^y, om_sw x 2^(y/2), TDD x 2^y, y in [-1, 1]; phases mod 1",
    start="every leg at its scheduled phase on the prior scaffold (stance feet on the floor, swing feet on the swing path), base level at z = h + r with velocity v; start offset 1e-9 (1 + seed) on every qpos (throw.start_offset rule)",
    solver="stock Go2 MJCF options (elliptic cone, impratio 100, Newton, 100 iterations); timestep 1 ms / 0.5 ms; control every physics step",
)


def params(z, N, prior):
    z = np.asarray(z, float); ph = np.concatenate([[0.0], np.mod(z[:N - 1], 1.0)]); y = np.clip(z[N - 1:], -1, 1)
    return dict(phis=ph, beta=float(np.clip(prior["beta"] + 0.25*y[0], 0.2, 0.85)), T=float(prior["T"]*2**(0.6*y[1])),
                hr=float(np.clip(prior["hr"] + 0.1*y[2], 0.5, 0.95)), kv=float(2**y[3]), ka=float(2.0*2**y[4]), omc=float(3.0*2**y[5]),
                omsw=float(25.0*2**(y[6]/2)), tdd=float(0.02*2**y[7]))
NZ_EXTRA = 8
PUSH_EXTRA = int(os.environ.get("NLEG_PUSH_EXTRA", 10))   # extra cycles for push runs (v0 used 4: a push at cycle 5-6 left < 10 post-push pairs, so
                                                        # NOT_PERIODIC was guaranteed unless recovery took < 1 cycle; fixed 2026-10-21, both reported)
RAMP = 0.15                         # scaffold leg-load window: linear ramps over 15 % of the stance at touchdown and liftoff


def rpy(R):
    return np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def rotz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def leg_ik(m, d, L, target, iters=30):
    for _ in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); p = d.geom_xpos[L["geom"]].copy(); e = target - p
        if np.linalg.norm(e) < 1e-6: break
        jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, p, L["body"]); Jl = jp[:, L["dof"]]
        dq = np.linalg.lstsq(Jl, e, rcond=None)[0]
        for k, qa in enumerate(L["qad"]): d.qpos[qa] += dq[k]


def swing_path(lo, fh, p, Tw, r, tdd):
    """World foot target, velocity, acceleration on the swing: xy rest-to-rest quintic lo -> fh, z = bump + liftoff-height decay - TDD."""
    s = min(max(p, 0.0), 1.0); m5 = 10*s**3 - 15*s**4 + 6*s**5; dm5 = (30*s**2 - 60*s**3 + 30*s**4)/Tw; ddm5 = (60*s - 180*s**2 + 120*s**3)/Tw**2
    b = 64*s**3*(1 - s)**3; db = 64*(3*s**2*(1 - s)**3 - 3*s**3*(1 - s)**2)/Tw
    ddb = 64*(6*s*(1 - s)**3 - 18*s**2*(1 - s)**2 + 6*s**3*(1 - s))/Tw**2
    if p >= 1: dm5 = ddm5 = db = ddb = 0.0
    x = np.empty(3); v = np.empty(3); a = np.empty(3)
    x[:2] = lo[:2] + (fh - lo[:2])*m5; v[:2] = (fh - lo[:2])*dm5; a[:2] = (fh - lo[:2])*ddm5
    z0 = lo[2] - r
    x[2] = r + NL.CLEAR*b + z0*(1 - m5) - tdd*m5; v[2] = NL.CLEAR*db - (z0 + tdd)*dm5; a[2] = NL.CLEAR*ddb - (z0 + tdd)*ddm5
    return x, v, a


class Ctx:
    """Body spec + prior for one robot (computed once per process)."""
    def __init__(self, robot):
        self.robot = robot; self.B = NL.body_spec(robot); self.N = len(self.B["legs"])
        pr = json.load(open(f"{NL.RES}/prediction_{robot}.json"))
        self.prior = {float(c["v"]): c["stride"] for c in pr["ceiling"]}
        self.pred = pr

    def prior_at(self, v):
        if float(v) in self.prior and self.prior[float(v)]: return self.prior[float(v)]
        return NL.preferred(self.B, v)


def rollout(C, v, z, dt, seed=0, n_cyc=None, record=False, pert=None):
    """One gait on a FRESH plant. pert: dict(mass=seed, push=(fx_bw, fy_bw, cycle, dur), mu=, lag=, qnoise=)."""
    pert = pert or {}; S = NL.load(C.robot, dt); m = S["m"]; d = mujoco.MjData(m); N = C.N; legs = S["legs"]; B = C.B
    P = params(z, N, C.prior_at(v)); beta, T, hr = P["beta"], P["T"], P["hr"]; Ts, Tw = beta*T, (1 - beta)*T
    if n_cyc is None: n_cyc = NL.N_TRANS + NL.N_PER + 2 + (PUSH_EXTRA if pert.get("push") else 0)
    rng = np.random.default_rng(1000 + seed)
    if "mass" in pert:
        r_ = np.random.default_rng(pert["mass"])
        for b in range(1, m.nbody): f = 1 + 0.10*(2*r_.random() - 1); m.body_mass[b] *= f; m.body_inertia[b] *= f
    if "mu" in pert:
        for g in [S["floor"]] + list(S["foot_geoms"]): m.geom_friction[g, 0] = pert["mu"]
    lagp = pert.get("lag", LAG)
    Lm = np.mean([l["L1"] + l["L2"] for l in B["legs"]]); h = hr*Lm; r = B["legs"][0]["r"]
    zb = h + r - B["hip_z_b"]; Mtot = float(sum(m.body_mass)); Mg = Mtot*G; s = v*Ts
    # ---------------- initial state on the scaffold
    mujoco.mj_resetDataKeyframe(m, d, S["key"]); d.qpos[:3] = [0, 0, zb]; d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_kinematics(m, d)
    hipw = [np.array(l["hip_b"]) + np.array([0, 0, zb]) for l in B["legs"]]
    ph = P["phis"]; mode = []; t_lo = np.zeros(N); lo = [None]*N; t_lo_s = np.zeros(N); t_td_next = np.zeros(N); fh = [None]*N; latched = [False]*N
    def foot_init(i, tt):
        u = (tt/T - ph[i]) % 1.0; fy = B["legs"][i]["foot_y_b"]
        if u < beta: return np.array([hipw[i][0] + v*tt + s/2 - v*T*u, fy, r]), True, u
        pp = (u - beta)/(1 - beta); lo_ = np.array([hipw[i][0] + v*tt - v*T*(u - beta) - s/2, fy, r]); fh_ = lo_[:2] + np.array([v*T, 0])
        x, _, _ = swing_path(lo_, fh_, pp, Tw, r, 0.0); return x, False, u
    for i, L in enumerate(legs):
        x, st, u = foot_init(i, 0.0); leg_ik(m, d, L, x)
    q0 = d.qpos.copy(); dq = np.zeros(m.nv)
    d2 = mujoco.MjData(m); d2.qpos[:] = q0; d2.qpos[0] += v*1e-3
    for i, L in enumerate(legs): x, _, _ = foot_init(i, 1e-3); leg_ik(m, d2, L, x)
    dq[6:] = 0.0
    for L in legs:
        for k in range(len(L["dof"])): dq[L["dof"][k]] = (d2.qpos[L["qad"][k]] - q0[L["qad"][k]])/1e-3
    dq[0] = v
    q0[7:] += 1e-9*(1 + seed)                                         # throw.start_offset rule
    if pert.get("qnoise"): q0[S["qads"]] += pert["qnoise"]*rng.standard_normal(len(S["qads"]))
    d.qpos[:] = q0; d.qvel[:] = dq; mujoco.mj_forward(m, d)
    for i in range(N):
        u = (0.0 - ph[i]) % 1.0
        k0 = np.floor(0.0/T - ph[i])
        if u < beta:
            mode.append("st"); t_lo_s[i] = (k0 + ph[i] + beta)*T; t_td_ev = (k0 + ph[i])*T; t_lo[i] = t_td_ev
        else:
            mode.append("sw"); t_lo[i] = 0.0; lo[i] = d.geom_xpos[legs[i]["geom"]].copy(); t_td_next[i] = (k0 + 1 + ph[i])*T
    t_tdin = np.full(N, -1.0)                                          # time of the current stance's touchdown
    # ---------------- controller constants
    Ic = NL.composite_inertia(m, d, S["base"]); Icd = np.diag(Ic).copy()
    zc_ref = d.subtree_com[S["base"]][2]; c0 = d.subtree_com[S["base"]].copy()
    # scaffold COM height: every scheduled stance carries a tapered-window vertical force (RAMP) with the equal impulse share M g T / N
    # (the ceiling's impulse rule; its half-sine peak is the conservative bound); the COM height reference is that profile's periodic
    # solution about zc (flight phases ballistic). A half-sine scaffold (v0) dropped the total support to ~0 at every trot pair switch.
    K = 1000; uu = np.arange(K)/K; Fff = np.zeros(K)
    def shape(x): return np.clip(np.minimum(x, 1 - x)/RAMP, 0, 1)        # tapered window over the stance (ramps RAMP x stance at both ends)
    for i in range(N):
        ui = (uu - ph[i]) % 1.0; w_ = np.where(ui < beta, shape(np.clip(ui/beta, 0, 1)), 0.0); Fff += w_*(Mg*T/N)/(np.sum(w_)*T/K)
    az = Fff/Mtot - G; az -= az.mean(); vz_ = np.cumsum(az)*T/K; vz_ -= vz_.mean(); zz_ = np.cumsum(vz_)*T/K; zz_ -= zz_.mean()
    def zref(tt): k = int((tt/T % 1.0)*K) % K; return zc_ref + zz_[k], vz_[k], Fff[k]
    oma = P["ka"]*np.sqrt(G/zc_ref); Ka, Da = oma**2, 2*oma; omc = P["omc"]; Kz, Dz = OM_Z**2, 2*OM_Z; oms = P["omsw"]
    edges = np.array([[MU, 0, 1] for MU in (NL.MU_C, -NL.MU_C)] + [[0, MU, 1] for MU in (NL.MU_C, -NL.MU_C)])
    alpha = 1.0 - np.exp(-dt/lagp); act = np.zeros(len(S["dofs"])); tau = S["tau"]; om = S["om"]; dofs = S["dofs"]; aids = S["aids"]
    Wt = np.array([1, 1, 1, 5, 5, 5])/Mg; bdamp = m.dof_damping[dofs].copy(); flos = m.dof_frictionloss[dofs].copy()
    T_end = n_cyc*T; nst = int(round(T_end/dt)); base = S["base"]
    # ---------------- measurement state
    loaded = np.zeros(N, bool); unl_t = np.full(N, 1.0); td_meas = [[] for _ in range(N)]; slip0 = [None]*N; slip_max = 0.0
    load_time = np.zeros(N); flight_time = 0.0; win_time = 0.0; wpos = 0.0; over = 0.0; nonfoot = False; fell = False; t_fall = None
    bounds = []; nb = 1; jpos = np.zeros((3, m.nv)); trace = dict(t=[], qpos=[]) if record else None; rec_every = max(1, int(round((1/120)/dt)))
    push = None
    if pert.get("push"):
        fx, fy, cyc, dur = pert["push"]; t0p = (cyc + rng.random())*T; push = (np.array([fx, fy, 0.0])*Mg, t0p, dur)
    Mfull = np.zeros((m.nv, m.nv)); ctrl_log = []
    for it in range(nst):
        t = it*dt
        # ---- state
        mujoco.mj_subtreeVel(m, d)
        c = d.subtree_com[base].copy(); vc = d.subtree_linvel[base].copy(); Rb = d.xmat[base].reshape(3, 3); att = rpy(Rb); wW = Rb @ d.qvel[3:6]
        c_p = c + vc*LAG; att_p = att + wW*LAG
        # ---- contacts
        Fn = np.zeros(N); f6 = np.zeros(6)
        for k in range(d.ncon):
            con = d.contact[k]; g1, g2 = con.geom1, con.geom2
            if S["floor"] not in (g1, g2): continue
            g = g2 if g1 == S["floor"] else g1
            if g in S["foot_geoms"]:
                mujoco.mj_contactForce(m, d, k, f6); Fn[[L["geom"] for L in legs].index(g)] += f6[0]
            elif g in S["robot_geoms"]: nonfoot = True
        # ---- measurement (independent of the controller's modes)
        thr = 0.02*Mg
        for i in range(N):
            if Fn[i] > thr and not loaded[i]:
                if unl_t[i] >= 0.02: td_meas[i].append(t); slip0[i] = np.zeros(2)     # a fresh (>= 20 ms unloaded) touchdown starts a new stance
                loaded[i] = True
            elif Fn[i] <= thr and loaded[i]: loaded[i] = False; unl_t[i] = 0.0
            if not loaded[i]: unl_t[i] += dt
            elif slip0[i] is not None:
                # SLIP = sliding of the foot's material point AT THE CONTACT (bottom of the sole sphere), integrated over the stance;
                # rolling of the sphere is not slip (engine.walk's slide measure). v0 measured the sphere centre and counted rolling.
                ov = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, legs[i]["geom"], ov, 0)
                vp = ov[3:5] + np.cross(ov[:3], np.array([0.0, 0.0, -r]))[:2]
                slip0[i] = slip0[i] + vp*dt; slip_max = max(slip_max, float(np.linalg.norm(slip0[i])))
        if t >= NL.N_TRANS*T:
            win_time += dt; load_time += loaded*dt; flight_time += dt*(not loaded.any())
        if t >= nb*T - 1e-9:
            bounds.append(dict(t=t, z=float(d.qpos[2]), roll=float(att[0]), pitch=float(att[1]), yaw=float(att[2]), q=d.qpos[S["qads"]].copy(), qd=d.qvel[dofs].copy(), vx=float(vc[0]), x=float(c[0]))); nb += 1
        if d.qpos[2] < 0.5*zb or abs(att[0]) > 0.8 or abs(att[1]) > 0.8: fell = True; t_fall = t; break
        # ---- leg modes (timed schedule)
        for i in range(N):
            if mode[i] == "sw":
                pp = (t - t_lo[i])/max(t_td_next[i] - t_lo[i], 1e-3)
                if Fn[i] > 2.0 and pp >= 0.75:
                    mode[i] = "st"; k_ = np.round(t/T - ph[i]); t_tdin[i] = t; t_lo_s[i] = (k_ + ph[i] + beta)*T
                    if t_lo_s[i] - t < 0.5*Ts: t_lo_s[i] = t + 0.5*Ts      # very late touchdown: keep at least half a stance
            elif t >= t_lo_s[i]:
                mode[i] = "sw"; t_lo[i] = t; lo[i] = d.geom_xpos[legs[i]["geom"]].copy(); latched[i] = False
                k_ = np.floor(t/T - ph[i] + 1e-9); t_td_next[i] = (k_ + 1 + ph[i])*T
                if t_td_next[i] - t < 0.5*Tw: t_td_next[i] += T
        # ---- support wrench
        t_ref = t + LAG
        c_ref = np.array([c0[0] + v*t_ref, c0[1], zc_ref]); v_ref = np.array([v, 0.0, 0.0])
        F = np.zeros(3); F[:2] = Mtot*(omc**2*(c_ref[:2] - c_p[:2]) + 2*omc*(v_ref[:2] - vc[:2]))
        zr, vzr, fff = zref(t_ref)
        F[2] = Mtot*(Kz*(zr - c_p[2]) + Dz*(vzr - vc[2])) + fff
        F[2] = max(F[2], 0.2*Mg); nx = np.linalg.norm(F[:2])
        if nx > 0.5*F[2]: F[:2] *= 0.5*F[2]/nx
        Mo = Icd*(-Ka*np.array([att_p[0], att_p[1], att_p[2]]) - Da*wW)
        Wd = np.concatenate([F, Mo])
        st_idx = [i for i in range(N) if mode[i] == "st"]
        mujoco.mj_fullM(m, Mfull, d.qM); Minv = None
        cmd = np.zeros(len(dofs)); off = 0; offs = []
        for L in legs: offs.append(off); off += len(L["dof"])
        if st_idx:
            cols = []; wts = []
            for i in st_idx:
                px, py, pz = d.geom_xpos[legs[i]["geom"]] - c
                Sk = np.array([[0, -pz, py], [pz, 0, -px], [-py, px, 0]])
                cols.append(np.vstack([edges.T, Sk @ edges.T]))
                w_in = min(max((t - t_tdin[i])/0.02, 0.05), 1.0) if t_tdin[i] >= 0 else 1.0
                w_out = min(max((t_lo_s[i] - t)/(0.1*Ts), 0.05), 1.0); wts += [min(w_in, w_out)]*4
            A = np.hstack(cols); reg = np.diag(1e-2/np.array(wts))
            lam, _ = nnls(np.vstack([Wt[:, None]*A, reg]), np.concatenate([Wt*Wd, np.zeros(A.shape[1])]))
            for j, i in enumerate(st_idx):
                f = edges.T @ lam[4*j:4*j + 4]; L = legs[i]
                jpos[:] = 0; mujoco.mj_jac(m, d, jpos, None, d.geom_xpos[L["geom"]], L["body"])
                cmd[offs[i]:offs[i] + len(L["dof"])] = -jpos[:, L["dof"]].T @ f
        # ---- swing legs: operational-space PD on the swing path
        sw_idx = [i for i in range(N) if mode[i] == "sw"]
        if sw_idx:
            Minv = np.linalg.inv(Mfull)
            for i in sw_idx:
                L = legs[i]; Tw_i = max(t_td_next[i] - t_lo[i], 1e-3); pp = (t_ref - t_lo[i])/Tw_i
                if not latched[i]:
                    hip = d.xpos[base] + Rb @ np.array(B["legs"][i]["hip_b"]); trem = max(t_td_next[i] - t, 0.0)
                    yaw = att[2]; Rz = rotz(yaw)[:2, :2]
                    nom = hip[:2] + v_ref[:2]*trem + Rz @ np.array([v*Ts/2, B["legs"][i]["foot_y_b"] - B["legs"][i]["hip_b"][1]])
                    corr = np.minimum(np.maximum(P["kv"]*(vc[:2] - v_ref[:2])*np.sqrt(zc_ref/G), -0.10), 0.10)
                    fh[i] = nom + corr
                    if pp >= 0.8: latched[i] = True
                xt, vt, at = swing_path(lo[i], fh[i], pp, Tw_i, r, P["tdd"])
                jpos[:] = 0; pf = d.geom_xpos[L["geom"]]; mujoco.mj_jac(m, d, jpos, None, pf, L["body"])
                vf = jpos @ d.qvel; pf_p = pf + vf*LAG
                Lam = np.linalg.inv(jpos @ Minv @ jpos.T + 1e-6*np.eye(3))
                Fsw = Lam @ (at + oms**2*(xt - pf_p) + 2*oms*(vt - vf))
                cmd[offs[i]:offs[i] + len(L["dof"])] = jpos[:, L["dof"]].T @ Fsw + d.qfrc_bias[L["dof"]]
                if record == "debug" and it % rec_every == 0: trace.setdefault("sw", []).append((round(t, 3), i, round(pp, 2), np.round(xt - pf, 3).tolist(), np.round(Fsw, 1).tolist()))
        # ---- the model's own passive joint losses (MJCF damping + frictionloss) compensated in the feedforward, on the lag-ahead rate
        w_p = d.qvel[dofs] + d.qacc[dofs]*LAG
        cmd += bdamp*w_p + flos*np.tanh(w_p/0.05)
        # ---- actuator: lag, envelope, back-EMF
        act += alpha*(cmd - act); w = d.qvel[dofs]; aw = np.abs(w)
        tq = act.copy(); drive = np.sign(tq) == np.sign(w); cap = tau*np.clip(1.0 - aw/om, 0.0, 1.0)
        tq = np.where(drive, np.clip(tq, -cap, cap), np.clip(tq, -tau, tau)); tq = np.where(aw > om, -tau*np.sign(w), tq)
        d.ctrl[aids] = tq; d.qfrc_applied[:] = 0.0
        d.qfrc_applied[dofs] = -tau*np.sign(w)*np.clip((aw - om)/(0.1*om), 0.0, 1.0)
        over = max(over, float(np.max(aw/om)))
        if push is not None and push[1] <= t < push[1] + push[2]: d.xfrc_applied[base, :3] = push[0]
        else: d.xfrc_applied[base, :3] = 0.0
        if t >= NL.N_TRANS*T: wpos += float(np.sum(np.maximum(d.actuator_force[aids]*w, 0.0)))*dt
        if record and it % rec_every == 0:
            trace["t"].append(t); trace["qpos"].append(d.qpos.copy())
            if record == "debug": trace.setdefault("dbg", []).append(dict(t=round(t, 3), mode="".join(x[1] for x in mode), Fn=np.round(Fn, 1).tolist(),
                                   fz=[round(float(d.geom_xpos[L["geom"]][2]), 3) for L in legs], fx=[round(float(d.geom_xpos[L["geom"]][0] - c[0]), 3) for L in legs],
                                   F=np.round(Wd, 1).tolist(), c=np.round(c, 3).tolist(), vc=np.round(vc, 2).tolist(), att=np.round(att, 3).tolist()))
        mujoco.mj_step(m, d)
    # ---------------- gates
    out = dict(v_cmd=v, dt=dt, seed=seed, params={k: (np.round(x, 4).tolist() if isinstance(x, np.ndarray) else round(x, 4)) for k, x in P.items()},
               fell=fell, t_fall=t_fall, nonfoot=nonfoot, slip_max=round(slip_max, 4), overspeed=round(over, 3))
    reasons = []
    if fell: reasons.append("FALL")
    if nonfoot: reasons.append("NONFOOT")
    if slip_max > NL.SLIP_MAX: reasons.append("SLIP")
    if over > NL.OVERSPEED_TOL: reasons.append("OVERSPEED")
    run, best_run, best_end = 0, 0, None
    for k in range(1, len(bounds)):
        a, b = bounds[k - 1], bounds[k]
        ok = (abs(b["z"] - a["z"]) <= NL.PER_TOL["z"] and abs(b["roll"] - a["roll"]) <= NL.PER_TOL["roll"] and abs(b["pitch"] - a["pitch"]) <= NL.PER_TOL["pitch"]
              and np.sqrt(np.mean((b["q"] - a["q"])**2)) <= NL.PER_TOL["q"] and np.sqrt(np.mean((b["qd"] - a["qd"])**2)) <= NL.PER_TOL["qd"] and abs(b["vx"] - a["vx"]) <= NL.PER_TOL["v"]
              and k >= NL.N_TRANS)
        run = run + 1 if ok else 0
        if run > best_run: best_run, best_end = run, k
    out["periodic_run"] = best_run
    if best_run < NL.N_PER: reasons.append("NOT_PERIODIC")
    if best_end is not None and best_run >= 1:
        a, b = bounds[best_end - best_run], bounds[best_end]; vm = (b["x"] - a["x"])/(b["t"] - a["t"]); t_a, t_b = a["t"], b["t"]
    elif len(bounds) >= NL.N_TRANS + 2:
        a, b = bounds[NL.N_TRANS], bounds[-1]; vm = (b["x"] - a["x"])/max(b["t"] - a["t"], 1e-6); t_a, t_b = a["t"], b["t"]
    else: vm, t_a, t_b = 0.0, 0.0, 0.0
    out["v_meas"] = round(float(vm), 4)
    if abs(vm - v) > NL.SPEED_TOL*v: reasons.append("SPEED")
    if bounds and abs(bounds[-1]["yaw"]) > NL.HEADING_TOL: reasons.append("HEADING")
    # contact schedule realised: one measured touchdown per leg per cycle inside the measured window
    cnt_ok = True; rel = []
    if t_b > t_a:
        ncyc_w = int(round((t_b - t_a)/T))
        for i in range(N):
            n_i = sum(1 for x in td_meas[i] if t_a <= x < t_b)
            if n_i != ncyc_w: cnt_ok = False
        z0c = np.angle(np.mean(np.exp(2j*np.pi*np.array([x/T for x in td_meas[0] if t_a <= x < t_b] or [0.0]))))
        for i in range(N):
            xs = [x/T for x in td_meas[i] if t_a <= x < t_b] or [0.0]
            rel.append(round(float(((np.angle(np.mean(np.exp(2j*np.pi*np.array(xs)))) - z0c)/(2*np.pi)) % 1.0), 3))
    else: cnt_ok = False
    if not cnt_ok: reasons.append("SCHEDULE")
    out["phase_measured"] = rel; out["label_measured"] = NL.classify(rel, [L["name"] for L in legs]) if rel else None
    out["duty_measured"] = np.round(load_time/max(win_time, 1e-9), 3).tolist(); out["flight_frac"] = round(flight_time/max(win_time, 1e-9), 3)
    dist = max(bounds[-1]["x"] - bounds[min(NL.N_TRANS, len(bounds) - 1)]["x"], 1e-6) if bounds else 1e-6
    out["cot"] = round(wpos/(Mg*dist), 4) if not fell else None; out["work_per_m"] = round(wpos/dist, 3) if not fell else None
    out["reasons"] = reasons; out["valid"] = not reasons
    if record: out["trace"] = trace
    return out


def score(r, T_end_frac=None):
    if r["valid"]: return float(r["cot"])
    if r["fell"]: return 100.0 + 10.0*(1.0 - r["t_fall"]/max(r.get("T_end", 1.0), 1e-9))
    return (10.0 + len(r["reasons"]) + 0.5*(1 - min(r["periodic_run"]/NL.N_PER, 1.0)) + min(abs(r["v_meas"] - r["v_cmd"])/r["v_cmd"], 1.0)
            + min(20.0*max(r["slip_max"] - NL.SLIP_MAX, 0.0), 1.0))                # graded slip violation (engine.walk: 20 x excess)


_C = {}
def evaluate(args):
    robot, v, z = args
    if robot not in _C: _C[robot] = Ctx(robot)
    C = _C[robot]; P = params(z, C.N, C.prior_at(v)); T_end = (NL.N_TRANS + NL.N_PER + 2)*P["T"]
    r1 = rollout(C, v, z, 0.001); r1["T_end"] = T_end; s1 = score(r1); r2 = None; s = s1
    if r1["valid"]:
        r2 = rollout(C, v, z, 0.0005); r2["T_end"] = T_end; s = max(s1, score(r2))
    strip = lambda r: None if r is None else {k: r[k] for k in ("valid", "reasons", "v_meas", "cot", "periodic_run", "label_measured", "phase_measured", "flight_frac", "duty_measured", "overspeed", "slip_max")}
    return s, strip(r1), strip(r2)


def search(robot, v, iters, pop, seed, workers=1, fixed=None, tag="", z_init=None):
    """fixed: a phase vector (leg 0 first) held FIXED (the pattern-ablation control: same construction and budget, phases not searched)."""
    import cma, multiprocessing as mp
    assert seed >= 1
    C = Ctx(robot); N = C.N; rng = np.random.default_rng(seed)
    x0 = np.concatenate([rng.random(N - 1), np.zeros(NZ_EXTRA)])
    if z_init is not None: x0 = np.asarray(z_init, float).copy()          # speed-ladder warm start (engine.sprint ladder rule): a neighbour speed's best z
    nfix = 0
    if fixed is not None: fz = np.asarray(fixed, float)[1:]; nfix = N - 1; x0 = x0[nfix:]
    full = (lambda x: np.concatenate([fz, x])) if fixed is not None else (lambda x: np.asarray(x))
    out_dir = f"{NL.RES}/{robot}/v{v}"; os.makedirs(out_dir, exist_ok=True); name = f"{out_dir}/search{tag}_s{seed}"
    lg = open(name + ".log", "a"); lg.write(f"# start {time.ctime()} x0 {np.round(x0, 3).tolist()} prior {C.prior_at(v)}\n"); lg.flush()
    stds = np.concatenate([0.25*np.ones(N - 1), 0.5*np.ones(NZ_EXTRA)])[nfix:]
    es = cma.CMAEvolutionStrategy(x0, 1.0, dict(seed=seed, popsize=pop, CMA_stds=stds, verbose=-9, maxiter=iters))
    pool = mp.get_context("fork").Pool(workers) if workers > 1 else None
    best = None; t0 = time.time(); hist = []
    for gi in range(iters):
        X = es.ask(); args = [(robot, v, full(x)) for x in X]
        R = pool.map(evaluate, args) if pool else [evaluate(a) for a in args]
        es.tell(X, [r[0] for r in R])
        for x, (s_, r1, r2) in zip(X, R):
            if best is None or s_ < best["score"]: best = dict(score=s_, z=full(x).tolist(), r1=r1, r2=r2, it=gi)
        nval = sum(1 for r in R if r[1]["valid"] and r[2] and r[2]["valid"])
        hist.append(dict(it=gi, best=round(best["score"], 4), gen_min=round(min(r[0] for r in R), 4), n_valid_both=nval, t=round(time.time() - t0)))
        lg.write(json.dumps(hist[-1]) + f" best_label {best['r1']['label_measured']} reasons {best['r1']['reasons']}\n"); lg.flush()
        json.dump(dict(robot=robot, v=v, seed=seed, iters=iters, pop=pop, x0=x0.tolist(), fixed_phases=fixed, prior=C.prior_at(v), best=best, hist=hist,
                       params=params(best["z"], N, C.prior_at(v)), supplied=SUPPLIED), open(name + ".json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    if pool: pool.close()
    return best


PERTS = dict(nominal={}, P1_mass={"mass": None}, P2_push_lat={"push": (0.0, 0.5, 5, 0.1)}, P3_mu_lag={"mu": 0.6, "lag": 0.0125},
             P4_push_back={"push": (-0.5, 0.0, 5, 0.1)}, P5_start_noise={"qnoise": 0.03})


def _val(a):
    robot, v, z, dt, seed, pk = a
    if robot not in _C: _C[robot] = Ctx(robot)
    pert = dict(PERTS[pk]);
    if "mass" in pert: pert["mass"] = 500 + seed
    r = rollout(_C[robot], v, z, dt, seed=seed, pert=pert)
    return dict(pert=pk, dt=dt, seed=seed, **{k: r[k] for k in ("valid", "reasons", "v_meas", "cot", "periodic_run", "label_measured", "phase_measured", "flight_frac", "duty_measured", "overspeed", "slip_max")})


def validate(path, workers=1, perts=None, tag=""):
    import multiprocessing as mp
    G_ = json.load(open(path)); robot, v, z = G_["robot"], G_["v"], G_["best"]["z"]
    perts = perts or list(PERTS)
    jobs = [(robot, v, z, dt, s, pk) for pk in perts for s in (0, 1, 2) for dt in NL.DTS]
    pool = mp.get_context("fork").Pool(workers) if workers > 1 else None
    R = pool.map(_val, jobs) if pool else [_val(j) for j in jobs]
    summ = {}
    for pk in perts:
        rs = [r for r in R if r["pert"] == pk]
        both = [all(r["valid"] for r in rs if r["seed"] == s) for s in (0, 1, 2)]
        summ[pk] = dict(pass_both_dt_seeds=f"{sum(both)}/3", runs_valid=f"{sum(r['valid'] for r in rs)}/{len(rs)}")
    out = dict(source=path, robot=robot, v=v, z=z, summary=summ, runs=R, perts={k: PERTS[k] for k in perts}, push_extra_cycles=PUSH_EXTRA)
    json.dump(out, open(path.replace(".json", f"_validation{tag}.json"), "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "smoke":
        C = Ctx(sys.argv[2]); v = float(sys.argv[3]); rng = np.random.default_rng(1)
        z = np.concatenate([rng.random(C.N - 1), np.zeros(NZ_EXTRA)]) if len(sys.argv) < 5 else np.array(json.loads(sys.argv[4]))
        t0 = time.time(); r = rollout(C, v, z, 0.001); print(round(time.time() - t0, 1), "s", json.dumps({k: r[k] for k in r if k != "trace"}))
    elif cmd == "search":
        b = search(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]) if len(sys.argv) > 7 else 1)
        print(json.dumps(b))
    elif cmd == "search_fixed":                       # search_fixed Go2 v iters pop seed tag "[phases]"
        b = search(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), 1, json.loads(sys.argv[8]), "_" + sys.argv[7])
        print(json.dumps(b))
    elif cmd == "search_warm":                        # search_warm Go2 v iters pop seed tag <json whose best z starts the search>
        b = search(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), 1, None, "_" + sys.argv[7], json.load(open(sys.argv[8]))["best"]["z"])
        print(json.dumps(b))
    elif cmd == "validate_push":                      # validate_push <best json> [workers]: P2/P4 only, -> *_validation_push10.json
        o = validate(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1, ["P2_push_lat", "P4_push_back"], "_push10"); print(json.dumps(o["summary"]))
    elif cmd == "validate":
        o = validate(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1); print(json.dumps(o["summary"]))
