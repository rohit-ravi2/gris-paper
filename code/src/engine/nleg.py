"""N-LEGGED LOCOMOTION FROM THE SPEC (track W3, 2026-10-21): the walk/sprint construction generalised to any leg count, first
applied to an UNSEEN non-humanoid body (Unitree Go2). Nothing in this file names a quadruped gait.

Same pipeline as engine.walk / engine.sprint (body spec -> spec-derived stride/ceiling -> scaffold -> search -> gates at 1 and
0.5 ms); what generalises:
  legs     = discovered from the MJCF: one leg per DECLARED foot geom (declared-source rule), its joints = the hinge chain from the
             floating base to the foot body; the two sagittal hinges (local axis ~ y) are the leg's hip-pitch and knee for the
             planar spec model, every other hinge is lateral (abduction). Works for any number of legs and any leg order.
  ratings  = stock MJCF torque (branch_i.stock_tau), rated speed from the vendor spec file (spec/<robot>.yaml, cited there).
  ceiling  = (v2, 2026-10-21, before any search: v1 omitted the MJCF's own joint damping 2 N m s/rad + frictionloss 0.2 N m, which
             at swing speeds is a large share of the 23.7 N m hip rating; v1 output kept as prediction_Go2_v1.json)
             per leg, schedule-free: a stride (duty factor beta, cycle time T, hip height h = hr L) at speed v is feasible when, for
             EVERY leg, (stance) the foot pinned for beta T while the hip sweeps v beta T over it stays inside 0.97 L and the joint
             ranges, the stance force (half-sine, impulse = the leg's equal share M g T / N, along the foot->hip line) is inside the
             driving envelope tau (1 - |w|/om) / braking tau with |w| <= 1.1 om; (swing) the rest-to-rest world quintic over
             (1 - beta) T with the 3 cm sole bump has planar inverse-dynamics torques and speeds inside 80 % of the rating; contact
             time >= pi x lag. PRIOR stride at v = the feasible one with the least predicted positive joint work per metre;
             predicted max speed = the largest v with any feasible stride.
  schedule = the per-leg phase offsets phi_i (leg 0 at 0) are SEARCH VARIABLES, initialised uniformly at random per restart (seeded);
             no pattern is supplied. A spec-only pattern PREDICTION (made before any search) scores every schedule on a 1/8 grid
             with a quasi-static support model: at each instant the vertical support M g is distributed over the stance feet by
             least squares with zero moment about the COM (f >= 0); the unbalanced moment drives the trunk inertia (periodic
             solution), and the predicted pattern is the one with the least predicted trunk attitude excursion (ties: least
             peak leg load).
  scaffold = COM at constant v (heading 0) at the stride's height; stance feet pinned; swing feet a world rest-to-rest quintic from
             the latched liftoff point to the foothold with the sole bump CLEAR x 64 s^3 (1 - s)^3, ending TDD below the floor
             (touchdown seeking). Foothold (latched at 80 % swing) = the hip's predicted position at touchdown + v beta T / 2 +
             KV (v_actual - v_ref) sqrt(z_c/g) (sagittal and lateral; Raibert / the walk's capture-point correction), clipped
             +-0.10 m.
  control  = timed phase clock per leg (the walk's TIMED mode); a leg enters stance at foot contact after 75 % of its swing (or
             later, seeking) and leaves at its scheduled liftoff. FORCE-CONTROLLED SUPPORT (the walk's): desired wrench
             F = M (om_c^2 (c_ref - c) + 2 om_c (v_ref - v)) + M g z,  om_z = min(1/0.040, 0.5/lag) vertically,
             M = I_c (-om_a^2 att - 2 om_a rate), om_a = KA sqrt(g/z_c), distributed over the stance feet by NNLS on the friction
             pyramid (mu_c = 0.6) with each foot's share ramped in over 20 ms after touchdown and out over the last 10 % of stance;
             tau = -J^T f. Swing: operational-space PD (om_sw, zeta 1, leg-block Lambda) + the leg's bias torques. Feedback on the
             state predicted one actuator lag ahead (lag-aware rule).
  plant    = stock MJCF (contact, solver, joint damping/frictionloss unchanged), torque motors at the stock rating, first-order
             actuator lag (10 ms), torque-speed envelope + back-EMF brake (branch_i formulas), fresh model per rollout at each dt.
  search   = CMA-ES (seed >= 1) over [phi_1..phi_{N-1}, beta, T, hr, KV, KA, om_c, om_sw, TDD]; score worse-of-dt among
             candidates valid at 1 ms; valid gaits ranked by positive actuator work per metre (cost of transport).
  gates    = envelope + back-EMF + OVERSPEED 1.1, lag, no non-foot floor contact, slip <= 0.02 m per stance, no fall, every leg
             one touchdown per cycle, >= 10 consecutive periodic cycles (sprint tolerances), speed within +-5 %, heading
             |yaw| <= 0.10 rad; all at 1 ms AND 0.5 ms. The walk's double-support / no-flight gates are biped-walk contracts and
             are NOT imposed (a schedule may have flight; the measured flight fraction is reported). Energy closure: NOT gated here.
usage (from src/):
  python engine/nleg.py predict Go2
  python engine/nleg.py search Go2 v iters pop seed restart_tag
  python engine/nleg.py validate <gait json> [workers]
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import os, sys, json, time
import numpy as np, mujoco
from scipy.optimize import nnls

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MEN = f"{_MODELS}/mujoco_menagerie"
ROBOTS = dict(Go2=dict(mjcf=f"{MEN}/unitree_go2/scene.xml", spec=f"{ROOT}/spec/go2.yaml"))
RES = f"{ROOT}/results/movements/W3_quadruped"
G = 9.81
LAG = float(os.environ.get("NLEG_LAG", 0.010))
TC_LAG = 0.040                      # project lag (support-height bandwidth cap, as engine.walk)
CLEAR = 0.03                        # swing sole clearance (project constant)
U_SW = 0.80                         # swing may use 80 % of rated torque and speed (KNEE_U)
REACH = 0.97                        # predictor reach limit (x L)
SLIP_MAX = 0.02
SPEED_TOL = 0.05
HEADING_TOL = 0.10
N_TRANS, N_PER = 2, 10
PER_TOL = dict(z=0.02, pitch=0.05, roll=0.05, q=0.08, qd=1.5, v=0.10)   # engine.sprint PER_TOL
OVERSPEED_TOL = 1.10
MU_C = 0.6
DTS = (0.001, 0.0005)


# ====================================================================== body / legs (general)
def _spec(robot):
    import yaml
    return yaml.safe_load(open(ROBOTS[robot]["spec"]))


def stock_tau(m, a):
    """branch_i.stock_tau (copied verbatim in behaviour; importing branch_i loads the humanoid stack)."""
    jid = int(m.actuator_trnid[a][0]); lims = []
    if m.jnt_actfrclimited[jid] and m.jnt_actfrcrange[jid][1] > 0: lims.append(float(m.jnt_actfrcrange[jid][1]))
    if m.actuator_forcelimited[a]: lims.append(float(m.actuator_forcerange[a][1]))
    if (m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE and m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
            and m.actuator_ctrllimited[a]):
        lims.append(float(max(abs(m.actuator_ctrlrange[a][0]), abs(m.actuator_ctrlrange[a][1]))*abs(m.actuator_gainprm[a][0])))
    if not lims: raise ValueError(f"actuator {a}: the model declares no torque limit (no silent fallback)")
    return min(lims)


def load(robot, dt):
    """FRESH plant: stock model, timestep dt, legs discovered from the declared foot geoms."""
    sp = _spec(robot); m = mujoco.MjModel.from_xml_path(ROBOTS[robot]["mjcf"]); m.opt.timestep = dt
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    base = [int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    floor = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE][0]
    legs = []
    for fg in sp["foot_geoms"]:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, fg); b = int(m.geom_bodyid[gid]); chain = []; bb = b
        while bb != base:
            js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == bb and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
            chain = js + chain; bb = int(m.body_parentid[bb])
        aid = [[a for a in range(m.nu) if m.actuator_trnid[a][0] == j][0] for j in chain]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in chain]
        om = []
        for n in names:
            k = [key for key in sp["omega"] if n.endswith(key)]
            if not k: raise ValueError(f"no rated speed declared for {n}")
            om.append(float(sp["omega"][k[0]]))
        sag = [i for i, j in enumerate(chain) if abs(m.jnt_axis[j][1]) > 0.9]
        legs.append(dict(name=fg, geom=gid, body=b, jnt=chain, names=names, dof=[int(m.jnt_dofadr[j]) for j in chain],
                         qad=[int(m.jnt_qposadr[j]) for j in chain], aid=aid, tau=np.array([stock_tau(m, a) for a in aid]),
                         om=np.array(om), sag=sag, rng=np.array([m.jnt_range[j] for j in chain])))
    for L in legs:                                                    # torque motors at the stock rating (Go2: already gain-1 motors)
        for a, t in zip(L["aid"], L["tau"]): m.actuator_ctrlrange[a] = [-t, t]; m.actuator_forcerange[a] = [-t, t]; m.actuator_forcelimited[a] = 1
    S = dict(robot=robot, m=m, base=base, floor=floor, legs=legs, M=float(sum(m.body_mass)), spec=sp, dt=dt,
             key=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, sp["keyframe"]))
    S["dofs"] = np.array(sum([L["dof"] for L in legs], [])); S["qads"] = np.array(sum([L["qad"] for L in legs], []))
    S["aids"] = np.array(sum([L["aid"] for L in legs], [])); S["tau"] = np.concatenate([L["tau"] for L in legs]); S["om"] = np.concatenate([L["om"] for L in legs])
    S["foot_geoms"] = set(L["geom"] for L in legs); S["robot_geoms"] = set(g for g in range(m.ngeom) if m.geom_bodyid[g] != 0)
    return S


def body_spec(robot):
    """Planar per-leg spec + whole-body quantities at the keyframe (read from the model)."""
    S = load(robot, 0.001); m = S["m"]; d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, S["key"]); mujoco.mj_forward(m, d)
    base = S["base"]; Rb = d.xmat[base].reshape(3, 3); pb = d.xpos[base]
    B = dict(M=S["M"], legs=[], com_b=(Rb.T @ (d.subtree_com[base] - pb)).tolist())
    B["I_c"] = composite_inertia(m, d, base).tolist()
    for L in S["legs"]:
        jh, jk = L["jnt"][L["sag"][0]], L["jnt"][L["sag"][1]]
        ph, pk = d.xanchor[jh].copy(), d.xanchor[jk].copy(); pf = d.geom_xpos[L["geom"]].copy(); r = float(m.geom_size[L["geom"]][0])
        bt, bc = int(m.jnt_bodyid[jh]), int(m.jnt_bodyid[jk])
        def seg(b, p0, p1):                                           # segment mass, COM distance along the segment axis, inertia about y
            ms = float(m.body_subtreemass[b] if b == bc else m.body_mass[b]); ax = (p1 - p0)/np.linalg.norm(p1 - p0)
            if b == bc: cm = d.subtree_com[b]
            else: cm = d.xipos[b]
            I = float(np.max(m.body_inertia[b]))
            return ms, float(np.dot(cm - p0, ax)), I
        m1, c1, I1 = seg(bt, ph, pk); m2, c2, I2 = seg(bc, pk, pf)
        hb = Rb.T @ (ph - pb); fb = Rb.T @ (pf - pb)
        B["legs"].append(dict(name=L["name"], L1=float(np.linalg.norm(pk - ph)), L2=float(np.linalg.norm(pf - pk)), r=r, m1=m1, c1=c1, I1=I1, m2=m2, c2=c2, I2=I2,
                              hip_b=hb.tolist(), foot_y_b=float(fb[1]), tau_h=float(L["tau"][L["sag"][0]]), tau_k=float(L["tau"][L["sag"][1]]),
                              om_h=float(L["om"][L["sag"][0]]), om_k=float(L["om"][L["sag"][1]]),
                              rng_h=L["rng"][L["sag"][0]].tolist(), rng_k=L["rng"][L["sag"][1]].tolist(), q_h0=float(d.qpos[L["qad"][L["sag"][0]]]),
                              q_k0=float(d.qpos[L["qad"][L["sag"][1]]]),
                              b_h=float(m.dof_damping[L["dof"][L["sag"][0]]]), b_k=float(m.dof_damping[L["dof"][L["sag"][1]]]),
                              fl_h=float(m.dof_frictionloss[L["dof"][L["sag"][0]]]), fl_k=float(m.dof_frictionloss[L["dof"][L["sag"][1]]])))
    B["hip_z_b"] = float(np.mean([l["hip_b"][2] for l in B["legs"]]))
    return B


def composite_inertia(m, d, root):
    """Composite inertia (world frame) of root's subtree about its COM."""
    c = d.subtree_com[root]; I = np.zeros((3, 3))
    for b in range(m.nbody):
        bb = b
        while bb not in (0, root): bb = int(m.body_parentid[bb])
        if bb != root: continue
        R = d.ximat[b].reshape(3, 3); Ib = R @ np.diag(m.body_inertia[b]) @ R.T; r = d.xipos[b] - c
        I += Ib + m.body_mass[b]*(np.dot(r, r)*np.eye(3) - np.outer(r, r))
    return I


# ====================================================================== planar leg model (MuJoCo convention: angles about +y)
def fk(th1, th2, L1, L2):
    x = -L1*np.sin(th1) - L2*np.sin(th1 + th2); z = -L1*np.cos(th1) - L2*np.cos(th1 + th2); return x, z


def ik(x, z, L1, L2, knee_sign):
    """Foot (x fwd, z up) relative to the hip -> (th1, th2) on the knee branch whose th2 sign matches the model's knee range."""
    d2 = x*x + z*z; c2 = np.clip((d2 - L1*L1 - L2*L2)/(2*L1*L2), -1, 1); th2 = knee_sign*np.arccos(c2)
    # foot = -(L1 + L2 cos th2) (sin th1, cos th1) - L2 sin th2 (cos th1, -sin th1)
    a = L1 + L2*np.cos(th2); b = L2*np.sin(th2)
    th1 = np.arctan2(-x, -z) - np.arctan2(b, a)
    return th1, th2


def jac(th1, th2, L1, L2):
    """d(x, z)/d(th1, th2), shape (..., 2, 2)."""
    s1, c1, s12, c12 = np.sin(th1), np.cos(th1), np.sin(th1 + th2), np.cos(th1 + th2)
    J = np.empty(np.shape(th1) + (2, 2))
    J[..., 0, 0] = -L1*c1 - L2*c12; J[..., 0, 1] = -L2*c12; J[..., 1, 0] = L1*s1 + L2*s12; J[..., 1, 1] = L2*s12
    return J


def planar_id(th, thd, thdd, lg):
    """Planar 2-link inverse dynamics (hip fixed): returns (tau_h, tau_k)."""
    m1, c1, I1, m2, c2, I2, L1 = lg["m1"], lg["c1"], lg["I1"], lg["m2"], lg["c2"], lg["I2"], lg["L1"]
    t1, t2 = th; d1, d2 = thd; a1, a2 = thdd; cq, sq = np.cos(t2), np.sin(t2)
    M11 = I1 + I2 + m1*c1**2 + m2*(L1**2 + c2**2 + 2*L1*c2*cq); M12 = I2 + m2*(c2**2 + L1*c2*cq); M22 = I2 + m2*c2**2
    h = m2*L1*c2*sq
    g1 = G*((m1*c1 + m2*L1)*np.sin(t1) + m2*c2*np.sin(t1 + t2)); g2 = G*m2*c2*np.sin(t1 + t2)
    tau1 = M11*a1 + M12*a2 - h*(2*d1*d2 + d2**2) + g1; tau2 = M12*a1 + M22*a2 + h*d1**2 + g2
    return tau1, tau2


def util(tau, w, tmax, om, u=1.0):
    drive = tau*w > 0; cap = u*tmax*np.where(drive, np.clip(1.0 - np.abs(w)/om, 1e-3, 1.0), 1.0)
    sp = np.max(np.abs(w))/(1.1*om) if u == 1.0 else np.max(np.abs(w))/(u*om)
    return float(max(np.max(np.abs(tau)/cap), sp))


def mj5(s): s = np.clip(s, 0, 1); return 10*s**3 - 15*s**4 + 6*s**5


def leg_check(lg, v, beta, T, h, fpk, n=40):
    """One leg's stance + swing on the spec. fpk: peak vertical stance force (N). Returns (feasible, work per cycle, utils)."""
    L1, L2 = lg["L1"], lg["L2"]; L = L1 + L2; ksg = np.sign(lg["q_k0"]); Ts = beta*T; Tw = T - Ts; s = v*Ts
    if Ts < np.pi*LAG - 1e-9 or Tw < 0.04: return False, 0.0, None
    if np.hypot(s/2, h) > REACH*L: return False, 0.0, None
    # stance: foot pinned, hip sweeps; foot rel hip x from +s/2 to -s/2, z = -h
    tt = (np.arange(n) + 0.5)/n; x = s/2 - s*tt; z = -h*np.ones(n)
    th1, th2 = ik(x, z, L1, L2, ksg)
    if (np.min(th1) < lg["rng_h"][0] or np.max(th1) > lg["rng_h"][1] or np.min(th2) < lg["rng_k"][0] or np.max(th2) > lg["rng_k"][1]): return False, 0.0, None
    Jm = jac(th1, th2, L1, L2); xd = np.stack([-v*np.ones(n), np.zeros(n)], -1)
    w = np.linalg.solve(Jm, xd[..., None])[..., 0]
    fz = fpk*np.sin(np.pi*tt); F = np.stack([-x/h*fz, fz], -1)           # along foot->hip line (ground pushes the hip)
    tq = -np.einsum("nij,ni->nj", Jm, F)                                  # tau = -J^T F (robot-side reaction convention)
    tq = tq + np.stack([lg["b_h"]*w[:, 0] + lg["fl_h"]*np.sign(w[:, 0]), lg["b_k"]*w[:, 1] + lg["fl_k"]*np.sign(w[:, 1])], -1)   # the MJCF's own joint damping + frictionloss (v2)
    uh = util(tq[:, 0], w[:, 0], lg["tau_h"], lg["om_h"]); uk = util(tq[:, 1], w[:, 1], lg["tau_k"], lg["om_k"])
    work = float(np.sum(np.maximum(tq*w, 0))*Ts/n)
    # swing: world quintic over Tw from liftoff to touchdown (distance v T), rel hip; sole bump
    m_ = 2*n; uu = (np.arange(m_) + 0.5)/m_; xs = -s/2 + v*T*mj5(uu) - v*Tw*uu; zs = -h + CLEAR*64*uu**3*(1 - uu)**3
    a1, a2 = ik(xs, zs, L1, L2, ksg); dtt = Tw/m_
    if (np.min(a1) < lg["rng_h"][0] or np.max(a1) > lg["rng_h"][1] or np.min(a2) < lg["rng_k"][0] or np.max(a2) > lg["rng_k"][1]): return False, 0.0, None
    d1, d2 = np.gradient(a1, dtt), np.gradient(a2, dtt); dd1, dd2 = np.gradient(d1, dtt), np.gradient(d2, dtt)
    t1, t2 = planar_id((a1, a2), (d1, d2), (dd1, dd2), lg)
    t1 = t1 + lg["b_h"]*d1 + lg["fl_h"]*np.sign(d1); t2 = t2 + lg["b_k"]*d2 + lg["fl_k"]*np.sign(d2)                               # MJCF passive joint losses (v2)
    sh = util(t1, d1, lg["tau_h"], lg["om_h"], U_SW); sk = util(t2, d2, lg["tau_k"], lg["om_k"], U_SW)
    work += float((np.sum(np.maximum(t1*d1, 0)) + np.sum(np.maximum(t2*d2, 0)))*dtt)
    u = dict(stance_h=uh, stance_k=uk, swing_h=sh, swing_k=sk)
    return max(u.values()) <= 1.0, work, u


BETAS = np.round(np.arange(0.25, 0.801, 0.05), 3); TS = np.round(np.arange(0.20, 0.801, 0.04), 3); HRS = np.round(np.arange(0.55, 0.951, 0.05), 3)


def com_vertical_work(M, N, beta, T, K=400, phis=None):
    """Positive work per cycle on the COM's vertical motion when N equal half-sine leg forces (impulse M g T / N each) are spread at
    phases i/N (the schedule-neutral spread; the searched schedule is free): a = sum f / M - g, periodic zero-mean v_z."""
    tt = np.arange(K)/K; Fz = np.zeros(K); fpk = np.pi*M*G/(2*N*beta)
    for i in range(N):
        u = (tt - (i/N if phis is None else phis[i])) % 1.0; Fz += np.where(u < beta, fpk*np.sin(np.pi*np.clip(u/beta, 0, 1)), 0.0)
    a = Fz/M - G; a -= a.mean(); vz = np.cumsum(a)*T/K; vz -= vz.mean()
    return float(np.sum(np.maximum(Fz*vz, 0))*T/K)


def stride_grid(B, v, all_=False):
    """Schedule-free per-leg feasibility: every leg takes an equal impulse share (M g T / N) as a half-sine over its stance.
    Predicted work per metre = joint positive work of every leg (stance at constant hip height + swing) + COM vertical positive work."""
    N = len(B["legs"]); out = []
    for beta in BETAS:
        fpk = np.pi*B["M"]*G/(2*N*beta)
        for T in TS:
            Wz = com_vertical_work(B["M"], N, beta, T)
            for hr in HRS:
                ok = True; W = Wz; U = 0.0; geo = True
                for lg in B["legs"]:
                    h = hr*(lg["L1"] + lg["L2"]); f, w, u = leg_check(lg, v, beta, T, h, fpk)
                    if u is None: geo = False; ok = False; break
                    if not f: ok = False
                    W += w; U = max(U, max(u.values()))
                if ok or (all_ and geo): out.append(dict(beta=float(beta), T=float(T), hr=float(hr), work_per_m=W/(v*T), u=U, feasible=ok))
    return out


def preferred(B, v):
    g = stride_grid(B, v); return min(g, key=lambda r: r["work_per_m"]) if g else None


def least_utilised(B, v):
    """Above the predicted ceiling: the geometrically valid stride with the least peak utilisation (the search prior there; flagged)."""
    g = stride_grid(B, v, all_=True); return min(g, key=lambda r: r["u"]) if g else None


# ====================================================================== schedule (pattern) predictor
def support_moments(B, v, phis, beta, T, hr, K=96):
    """Quasi-static support: vertical M g (scaled over the supported fraction) distributed over the stance feet, least squares with
    zero moment about the COM (f >= 0). Returns per-instant residual moments (roll, pitch) and leg loads."""
    N = len(B["legs"]); Mg = B["M"]*G; tt = np.arange(K)/K
    hx = np.array([l["hip_b"][0] for l in B["legs"]]) - B["com_b"][0]; fy = np.array([l["foot_y_b"] for l in B["legs"]]) - B["com_b"][1]
    s = v*beta*T; st = np.zeros((K, N), bool); fx = np.zeros((K, N))
    for i in range(N):
        u = (tt - phis[i]) % 1.0; st[:, i] = u < beta; fx[:, i] = hx[i] + s/2 - v*T*u
    sup = st.any(1); Fz = Mg/max(sup.mean(), 1e-6)
    Mr = np.zeros((K, 2)); F = np.zeros((K, N))
    for k in range(K):
        idx = np.where(st[k])[0]
        if len(idx) == 0: continue
        A = np.vstack([np.ones(len(idx)), fx[k, idx], fy[idx]]); b = np.array([Fz, 0.0, 0.0])
        Aw = np.vstack([A*np.array([[1.0], [20.0], [20.0]]), 1e-3*np.eye(len(idx))]); bw = np.concatenate([b*np.array([1.0, 20.0, 20.0]), np.zeros(len(idx))])
        f, _ = nnls(Aw, bw); F[k, idx] = f; r = A @ f - b
        Mr[k] = [r[2], -r[1]]                                             # roll moment ~ sum f y, pitch moment ~ -sum f x
    return Mr, F, st


def attitude_excursion(Mr, I, T):
    """Periodic trunk angle under the zero-mean part of the residual moment: theta_k = -M_k / (I w_k^2)."""
    K = len(Mr); out = []
    for ax, Ii in ((0, I[0][0]), (1, I[1][1])):
        Mk = np.fft.rfft(Mr[:, ax] - Mr[:, ax].mean()); wk = 2*np.pi*np.arange(len(Mk))/T; th = np.zeros_like(Mk)
        th[1:] = -Mk[1:]/(Ii*wk[1:]**2); x = np.fft.irfft(th, K); out.append(float(np.max(np.abs(x))))
    return out


def classify(phis, names):
    """Report-only label of a relative-phase vector (uses leg NAMES; the construction never does). Circular distance to canonical."""
    canon = dict(trot=dict(FL=0, RR=0, FR=.5, RL=.5), pace=dict(FL=0, RL=0, FR=.5, RR=.5), bound=dict(FL=0, FR=0, RL=.5, RR=.5),
                 pronk=dict(FL=0, FR=0, RL=0, RR=0),
                 lateral_seq_walk=dict(FL=0, RR=.25, FR=.5, RL=.75), diagonal_seq_walk=dict(FL=0, RL=.25, FR=.5, RR=.75),
                 transverse_4beat=dict(FL=0, FR=.25, RL=.5, RR=.75), rotary_4beat=dict(FL=0, FR=.25, RR=.5, RL=.75),
                 rotary_gallop=dict(FL=0, FR=.1, RR=.5, RL=.6), transverse_gallop=dict(FL=0, FR=.1, RL=.5, RR=.6),
                 half_bound=dict(FL=0, FR=.15, RL=.5, RR=.5))
    ph = dict(zip(names, phis)); best = None
    sw = dict(FL="FR", FR="FL", RL="RR", RR="RL")
    for k, c0 in canon.items():
      for c in (c0, {sw[n]: x for n, x in c0.items()}):                  # left/right mirror images share a label
        for sh in np.linspace(0, 1, 40, endpoint=False):
            e = max(abs(((ph[n] - c[n] - sh) + 0.5) % 1.0 - 0.5) for n in names)
            if best is None or e < best[1]: best = (k, e)
    return best[0], round(float(best[1]), 3)


def predict(robot="Go2", speeds=(0.5, 1.0, 1.5), vgrid=np.round(np.arange(0.25, 4.01, 0.125), 3)):
    B = body_spec(robot); N = len(B["legs"]); names = [l["name"] for l in B["legs"]]
    vmax = None; ceil = []
    for v in vgrid:
        p = preferred(B, v)
        ceil.append(dict(v=float(v), feasible=p is not None, stride=p if p is not None else least_utilised(B, v)))
        if p is not None: vmax = float(v)
    import itertools
    grid = np.arange(8)/8.0; scheds = [np.concatenate([[0.0], np.array(t)]) for t in itertools.product(grid, repeat=N - 1)]   # any leg count (8^(N-1) schedules)
    per_speed = {}
    for v in speeds:
        p = preferred(B, v) or least_utilised(B, v); rows = []
        for ph in scheds:
            Mr, F, st = support_moments(B, v, ph, p["beta"], p["T"], p["hr"])
            ex = attitude_excursion(Mr, B["I_c"], p["T"])
            wz = com_vertical_work(B["M"], N, p["beta"], p["T"], phis=ph); w0 = com_vertical_work(B["M"], N, p["beta"], p["T"])
            wpm = p["work_per_m"] + (wz - w0)/(v*p["T"])
            rows.append(dict(phis=ph.round(3).tolist(), label=classify(ph, names), roll=round(ex[0], 4), pitch=round(ex[1], 4), work_per_m=round(float(wpm), 3),
                             ok=bool(max(ex) <= PER_TOL["pitch"]),
                             att=round(max(ex), 4), peak_load_bw=round(float(F.max()/(B["M"]*G)), 3), flight=round(float(1 - st.any(1).mean()), 3)))
        rows.sort(key=lambda r: (not r["ok"], r["work_per_m"], r["att"]))
        lab = {}
        for r in rows: lab.setdefault(r["label"][0] if r["label"][1] < 0.07 else "other", r)
        per_speed[str(v)] = dict(prior_stride=p, predicted=rows[0], best_per_label=lab, top5=rows[:5])
    out = dict(robot=robot, made="2026-10-21, spec only, before any search", body=B, lag=LAG, vmax_predicted=vmax, ceiling=ceil, schedules=per_speed,
               rule="pattern prediction = least predicted work per metre (schedule-free leg joint work + the schedule's COM vertical positive work) among schedules whose quasi-static trunk attitude excursion <= the 0.05 rad periodicity tolerance (v1 of this rule ranked by attitude alone and picked pronk, which ignores the bounce cost; replaced 2026-10-21 before any simulation); max speed = largest v with any feasible stride (schedule-free equal-impulse leg model)")
    os.makedirs(RES, exist_ok=True); json.dump(out, open(f"{RES}/prediction_{robot}.json", "w"), indent=1, default=float)
    return out


if __name__ == "__main__" and sys.argv[1] == "predict":
    o = predict(sys.argv[2] if len(sys.argv) > 2 else "Go2")
    print("vmax", o["vmax_predicted"])
    for v, r in o["schedules"].items():
        print(v, r["prior_stride"], r["predicted"]["label"], r["predicted"]["phis"], r["predicted"]["att"], r["predicted"]["work_per_m"], {k: (x["att"], x["work_per_m"], x["phis"]) for k, x in r["best_per_label"].items()})
