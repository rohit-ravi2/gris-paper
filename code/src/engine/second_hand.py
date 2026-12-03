"""H5b SECOND HAND (2026-10-21): the FROZEN H2/H3 hand construction on a second stock Menagerie hand.

The hand is REGISTERED BY ITS SPEC ONLY (HANDS below: MJCF path, palm body, the distal bodies of thumb / index / middle,
the wrist flexion joint). Everything else is derived from the MJCF: finger chains (joints palm -> distal), coupled joints
(fixed tendons), pad profiles (distal collision geometry), joint/actuator ratings (actuator forcerange), servo kp
(actuator gainprm), finger span (index-middle pad distance), shake radius (wrist axis -> pads).

What is the H2 construction, unchanged (constants imported from precision_pinch, never re-typed):
  contact contract (condim 4, mu 0.8, torsional 0.003, solref 0.004, solimp 0.99/0.999, priority 2 on the object), noslip 10,
  native+multi CCD, the G1H solver options (pyramidal cone, impratio 1, implicitfast); 10 ms first-order target lag;
  grasp-type rule (tripod iff the object is longer than the finger span + 2 cm); synth least squares (aperture, pad
  normals along the opposition axis, tripod thumb in the index/middle mid-plane) with the table-clearance scan over the
  approach direction; grasp_plan scan over pad depth e and normal tilt phi; force prediction through the fingertip
  Jacobians and the declared ratings; schedule (pre-shape 2.0 s, descend 3.2 s, close 3.8 s, lift 4.2-5.7 s, hold 3 s,
  shake 0.2 rad 2 Hz 2 s); grip torque cap frac = 0.6 + 0.4 z; the 7 search parameters and their scalings; the cost;
  the gates (dropped / lift >= 9 cm / slip < 5 mm in the palm frame / no table contact after the lift); CMA settings
  (pop 12, sigma 0.5, bounds +-2, T1/T2 training perturbations, stop at the first ok after it 5); validation = fresh plants
  at 1 ms and 0.5 ms, P1-P4 and V1-V3, seeds 0-2 of the 1 nm start offset.

What is ADAPTED (no G1 under this hand; each item is reported as '_adapted'):
  A1 positioning base: 3 slides + 3 hinges on the forearm body (declared ratings 200 N / 50 N m; servo at the H2 arm rule,
     natural frequency OMEGA_ARM = 120 rad/s on the joint's effective inertia, critically damped). Replaces the G1 arm +
     the balance controller; the 'balanced' gate becomes 'no hand/forearm-table or floor contact except the pads'.
  A2 wrist joints are servoed with the H2 ARM rule (they were arm joints on G1; ratings = their declared forcerange).
  A3 finger servos: the H2 rule is 'the stock servo as the model declares it, critically damped'; for Dex3 that was kp 500,
     for this hand the stock kp (0.4-1.5 N m/rad). Torque cap = frac x declared actuator forcerange (thumb base at 1.0, as H2).
  A4 coupled distal joints (one actuator on a J1+J2 fixed tendon): synth uses the equal split J1 = J2.
  A5 idle fingers (not in the grasp): flexion joints at 0.9 of their upper range, abduction 0 (H2: Dex3 middle curled 1.5/1.7).
  A6 the 'via' pose (G1: beside the body below the table edge) is directly above the grasp centre at table + 0.22 m;
     the base starts there.
  A7 synth multistart: 24 seeded uniform starts in the joint box (H2: a 16-point grid over the 5 Dex3 dofs).
  A8 no back-EMF brake (the stock model declares no speed rating).

usage: second_hand.py predict <hand> | smoke <hand> <obj> [dt] | search <hand> <obj> [iters] [seed] |
       validate <hand> <obj> <z json|zero> [seeds]"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import core, precision_pinch as PP

OUT = f"{core.RES}/hands/H5b_second_hand"
MENH = f"{_MODELS}/menagerie_hands"
HANDS = {
    "shadow": dict(xml=f"{MENH}/shadow_hand/right_hand.xml", palm="rh_palm", wrist_pitch="rh_WRJ1", root="rh_forearm",
                   distal=dict(thumb="rh_thdistal", index="rh_ffdistal", middle="rh_mfdistal")),
    "leap": dict(xml=f"{MENH}/leap_hand/right_hand.xml", palm="palm", wrist_pitch=None, root="palm",
                 distal=dict(thumb="th_tip", index="if_ds", middle="mf_ds")),
}
TOP = PP.TOP; OBJ_XY = PP.OBJ_XY; CONTACT = PP.CONTACT; TABLE_CONTACT = PP.TABLE_CONTACT; LAG = PP.LAG; OMEGA_ARM = PP.OMEGA_ARM
SHAKE = PP.SHAKE; LIFT = PP.LIFT; HOLD = PP.HOLD; SLIP_MAX = PP.SLIP_MAX; G = PP.G; NZ = PP.NZ
OBJECTS = PP.OBJECTS; PERTS = PP.PERTS; TRAIN = PP.TRAIN
VPERTS = {   # verifier set of the H2 verify (verify_h2_physics.VPERTS), copied verbatim
    "V1": dict(dx=0.009, dy=0.009, yaw=-0.18, mass=1.2, mu=0.82),
    "V2": dict(dx=-0.010, dy=-0.009, yaw=0.22, mass=0.9, mu=0.88),
    "V3": dict(dx=0.004, dy=-0.012, yaw=0.15, mass=1.3, mu=0.80),
}
BASE_RATING = dict(slide=200.0, hinge=50.0)          # A1, declared
BASE_RANGE = dict(slide=0.40, hinge=1.5)
REC_EVERY = int(os.environ.get("H5_REC_EVERY", "20"))
H2_SOLVER = None


def _solver():
    """Solver options of the stock G1H scene the H2 contract was validated on (part of the contract)."""
    global H2_SOLVER
    if H2_SOLVER is None:
        from engine import world as W
        m = mujoco.MjModel.from_xml_path(W.BASE["G1H"]); H2_SOLVER = dict(cone=int(m.opt.cone), impratio=float(m.opt.impratio), integrator=int(m.opt.integrator))
    return H2_SOLVER


# ------------------------------------------------------------------------------------------------ registration (from the MJCF)
class Reg:
    """Hand registration derived from the stock MJCF and the 4 registered names."""
    def __init__(self, m, hand):
        H = HANDS[hand]; self.hand = hand; self.m = m
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.palm = bid(H["palm"]); self.distal = {f: bid(b) for f, b in H["distal"].items()}
        hb = {b for b in range(m.nbody) if self._under(b, bid(H["root"]))}
        self.hand_bodies = hb
        # finger chains: joints on the path palm -> distal body
        self.chain = {}
        for f, b in self.distal.items():
            js = []; x = b
            while x != self.palm and x > 0:
                js += [j for j in range(m.njnt) if m.jnt_bodyid[j] == x][::-1]; x = int(m.body_parentid[x])
            self.chain[f] = js[::-1]
        # all hand joints (hinge) and their actuators
        self.act_of_joint = {}; self.act_tendon = {}
        for a in range(m.nu):
            if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT: self.act_of_joint[int(m.actuator_trnid[a][0])] = a
            elif m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
                t = int(m.actuator_trnid[a][0]); adr, num = m.tendon_adr[t], m.tendon_num[t]
                self.act_tendon[a] = [(int(m.wrap_objid[w]), float(m.wrap_prm[w])) for w in range(adr, adr + num)]
        self.coupled = {}                      # joint -> leader joint of its tendon group (equal split, A4)
        for a, js in self.act_tendon.items():
            for j, _ in js: self.coupled[j] = js[0][0]
        self.wrist_pitch = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, H["wrist_pitch"]) if H["wrist_pitch"] else -1
        fing = set(j for c in self.chain.values() for j in c)
        self.finger_joints = sorted(j for j in range(m.njnt) if m.jnt_bodyid[j] in hb and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                                    and (j in fing or self._is_finger(j)))
        self.wrist_joints = sorted(j for j in range(m.njnt) if m.jnt_bodyid[j] in hb and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                                   and j not in self.finger_joints and not (self.name(j) or "").startswith("h5_base"))
        self.finger_acts = sorted({a for j, a in self.act_of_joint.items() if j in self.finger_joints} | set(self.act_tendon))
    def _under(self, b, root):
        while b > 0:
            if b == root: return True
            b = int(self.m.body_parentid[b])
        return b == root
    def _is_finger(self, j):
        b = int(self.m.jnt_bodyid[j])
        return self._under(b, self.palm) and b != self.palm
    def name(self, j): return mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)
    def rating(self, a):
        return float(self.m.actuator_forcerange[a][1]) if self.m.actuator_forcelimited[a] else np.inf
    def idle_q(self):
        if getattr(self, "_idle", None) is None: self._idle = self._idle_q()
        return dict(self._idle)
    def _idle_q(self):
        """A5: every finger joint not in a grasp chain: flexion (range mostly positive) at 0.9 of its upper range, else 0."""
        out = {}
        for j in self.finger_joints:
            lo, hi = self.m.jnt_range[j]
            out[j] = float(lo + 0.9*(hi - lo)) if abs(hi) > 2*abs(lo) + 1e-6 else float(np.clip(0.0, lo, hi))
        return out
    def report(self):
        m = self.m
        return dict(palm=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, self.palm),
                    chains={f: [self.name(j) for j in c] for f, c in self.chain.items()},
                    coupled={self.name(j): self.name(l) for j, l in self.coupled.items()},
                    finger_joints=[self.name(j) for j in self.finger_joints], wrist_joints=[self.name(j) for j in self.wrist_joints],
                    ratings_Nm={mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a): self.rating(a) for a in range(m.nu)},
                    stock_kp={mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a): float(m.actuator_gainprm[a][0]) for a in range(m.nu)})


def pad_profile(m, reg):
    """Distal-link pad surface from the stock collision geometry (generalises PP.pad_profile): tip axis = the link axis of
    largest positive extent; pad side = the direction the tip moves when the distal joint CLOSES (the side of its range
    with the larger magnitude); profile f(e) = pad-side extent at distance e from the tip within a 4 mm lateral slab."""
    out = {}
    for fn, b in reg.distal.items():
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
        V = []
        for g in gs:
            Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); Rg = Rg.reshape(3, 3)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            else:   # primitive: sample its surface densely via a unit-sphere point cloud scaled by the half sizes / radius
                u = np.random.default_rng(0).normal(size=(4000, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True); s = m.geom_size[g]
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX: v = np.clip(u*3, -1, 1)*s
                elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE: v = u*s[0] + np.outer(np.sign(u[:, 2]), [0, 0, s[1]])
                elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER: v = np.c_[u[:, :2]/np.linalg.norm(u[:, :2], axis=1, keepdims=True)*s[0], np.clip(u[:, 2]*3, -1, 1)*s[1]]
                else: v = u*s[0]
            V.append(v @ Rg.T + m.geom_pos[g])
        V = np.vstack(V)
        tip_ax = int(np.argmax(V.max(0))); L = float(V[:, tip_ax].max())
        j = reg.chain[fn][-1]; a = m.jnt_axis[j]; lo, hi = m.jnt_range[j]; close = 1.0 if abs(hi) >= abs(lo) else -1.0
        p_tip = np.zeros(3); p_tip[tip_ax] = L; v = close*np.cross(a, p_tip); v[tip_ax] = 0
        pad_ax = int(np.argmax(np.abs(v))); sgn = float(np.sign(v[pad_ax])); lat = 3 - tip_ax - pad_ax
        es = np.linspace(0.0005, 0.03, 60); f = []
        for e in es:
            sel = (V[:, tip_ax] > L - e) & (np.abs(V[:, lat]) < 0.004)
            if not sel.any(): sel = V[:, tip_ax] > L - e
            f.append(float((sgn*V[sel, pad_ax]).max()))
        out[fn] = dict(b=b, L=L, es=es, f=np.array(f), df=np.gradient(np.array(f), es), tip_ax=tip_ax, pad_ax=pad_ax, sgn=sgn)
    def pad(fn, e):
        P = out[fn]; fe = float(np.interp(e, P["es"], P["f"])); df = float(np.interp(e, P["es"], P["df"]))
        p = np.zeros(3); p[P["tip_ax"]] = P["L"] - e; p[P["pad_ax"]] = P["sgn"]*fe
        n = np.zeros(3); n[P["pad_ax"]] = P["sgn"]; n[P["tip_ax"]] = df; n /= np.linalg.norm(n)
        return p, n
    return out, pad


class Hand:
    """Kinematics of the registered hand in the palm frame, on a private MjData (generalises PP.Hand)."""
    def __init__(self, m, reg):
        self.m = m; self.reg = reg; self.d = mujoco.MjData(m); self.hb = reg.palm
        self.prof, self.padf = pad_profile(m, reg)
        self.d.qpos[:] = m.qpos0
    def set(self, q):
        for j, v in q.items(): self.d.qpos[self.m.jnt_qposadr[j]] = v
        mujoco.mj_kinematics(self.m, self.d)
    def pad_world(self, fn, e):
        p, n = self.padf(fn, e); b = self.prof[fn]["b"]; R = self.d.xmat[b].reshape(3, 3)
        return self.d.xpos[b] + R @ p, R @ n
    def to_hand(self, p, n=None):
        R = self.d.xmat[self.hb].reshape(3, 3); ph = R.T @ (p - self.d.xpos[self.hb])
        return ph if n is None else (ph, R.T @ n)
    def jac(self, fn, e):
        mujoco.mj_comPos(self.m, self.d); pw, _ = self.pad_world(fn, e); b = self.prof[fn]["b"]; jp = np.zeros((3, self.m.nv)); mujoco.mj_jac(self.m, self.d, jp, None, pw, b)
        R = self.d.xmat[self.hb].reshape(3, 3); return R.T @ jp
    def _geom_verts(self, g, stride):
        m = self.m
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]; return m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]][::stride]
        s = m.geom_size[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE: s = np.array([s[0]]*3)
        elif m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE,): s = np.array([s[0], s[0], s[1] + s[0]])
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER: s = np.array([s[0], s[0], s[1]])
        return np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])*s
    def verts_hand(self, stride=5):
        out = {}; R = self.d.xmat[self.hb].reshape(3, 3); p0 = self.d.xpos[self.hb]
        for g in range(self.m.ngeom):
            b = int(self.m.geom_bodyid[g])
            if not (self.m.geom_contype[g] or self.m.geom_conaffinity[g]) or b not in self.reg.hand_bodies: continue
            Rg = self.d.geom_xmat[g].reshape(3, 3); Vh = (self._geom_verts(g, stride) @ Rg.T + self.d.geom_xpos[g] - p0) @ R
            out[b] = Vh if b not in out else np.vstack([out[b], Vh])
        return out


def finger_span(hand):
    """Index-middle pad centre distance at the registered hand's zero pose (Dex3: 5.7 cm)."""
    hand.set({j: 0.0 for j in hand.reg.finger_joints}); e = 0.005
    return float(np.linalg.norm(hand.pad_world("index", e)[0] - hand.pad_world("middle", e)[0]))


def grasp_type(name, span):
    """The H2 rule with this hand's span: TRIPOD iff the object's long extent > span + 2 cm, else PINCH."""
    o = OBJECTS[name]; long_ext = 2*max(o["size"][:2]) if o["kind"] == "box" else (2*o["size"][1] if o.get("axis") else 2*o["size"][0])
    return "tripod" if long_ext > span + 0.02 else "pinch"


COUPLE = os.environ.get("H5_COUPLE", "equal")   # 'equal' = A4 (J1 = J2); 'j2min' = COUPLE_adapted (declared before its runs)


def _vars(reg, gtype):
    """Synth variables: thumb chain + index chain joints, coupled joints merged (A4). COUPLE_adapted ('j2min'): one tendon
    torque acts equally on J2 and J1, and a distal pad load demands more torque at J2 (longer lever), so under load the pair
    rests with J2 at its lower limit and J1 carrying the flexion (seen in the smoke: 0.64/0.64 planned -> 0.07/1.59); the
    group's variable is then its distal-most joint and the others sit at their lower limits."""
    js = []
    for j in reg.chain["thumb"] + reg.chain["index"]:
        if j in reg.coupled and COUPLE == "j2min":
            grp = [k for k, l in reg.coupled.items() if l == reg.coupled[j]]; lead = max(grp, key=lambda k: reg.chain["index"].index(k) if k in reg.chain["index"] else -1)
        else: lead = reg.coupled.get(j, j)
        if lead not in js: js.append(lead)
    return js


def q_of_x(reg, gtype, x, js):
    q = reg.idle_q()
    for j in reg.chain["middle"]: q[j] = 0.0
    for j, v in zip(js, x): q[j] = v
    for j, l in reg.coupled.items():
        if COUPLE == "j2min":
            grp = [k for k, l2 in reg.coupled.items() if l2 == l]
            if any(k in js for k in grp) and j not in js: q[j] = float(reg.m.jnt_range[j][0])
        elif l in q and l in js: q[j] = q[l]
    if gtype == "tripod":       # middle mirrored onto the index (same chain position)
        for jm, ji in zip(reg.chain["middle"], reg.chain["index"]): q[jm] = q[ji]
    else:
        idle = reg.idle_q()
        for jm in reg.chain["middle"]: q[jm] = idle[jm]
    return q


def synth(hand, gtype, w, e, h_c=0.01, H=0.02, x0=None, phi=0.0):
    """PP.synth on the registered chains (same residuals, same clearance scan)."""
    from scipy.optimize import least_squares
    reg = hand.reg; js = _vars(reg, gtype); m = hand.m
    lo = np.array([m.jnt_range[j][0] for j in js]); hi = np.array([m.jnt_range[j][1] for j in js])
    for i, j in enumerate(js):     # coupled leader: the intersection of its group's ranges
        grp = [k for k, l in reg.coupled.items() if l == j] if COUPLE == "equal" else []
        for k in grp: lo[i] = max(lo[i], m.jnt_range[k][0]); hi[i] = min(hi[i], m.jnt_range[k][1])
    def frame(x):
        hand.set(q_of_x(reg, gtype, x, js)); pT, nT = hand.to_hand(*hand.pad_world("thumb", e)); pI, nI = hand.to_hand(*hand.pad_world("index", e))
        if gtype == "tripod":
            pM, nM = hand.to_hand(*hand.pad_world("middle", e)); pF = 0.5*(pI + pM); nF = nI + nM; nF /= np.linalg.norm(nF); lat = pI - pM
        else: pF, nF, lat = pI, nI, None
        return pT, nT, pF, nF, lat
    def res(x):
        pT, nT, pF, nF, lat = frame(x); s = pT - pF; dist = np.linalg.norm(s); u = s/max(dist, 1e-9)
        if phi == 0.0: r = [20*(dist - w), 1 - nF @ u, 1 + nT @ u]
        else:
            pf = nF - (nF @ u)*u; pt = nT - (nT @ u)*u; pf /= max(np.linalg.norm(pf), 1e-9); pt /= max(np.linalg.norm(pt), 1e-9)
            r = [20*(dist - w), nF @ u - np.cos(phi), -nT @ u - np.cos(phi), 1 - pf @ pt]
        if gtype == "tripod": r += [5*((pT - pF) @ (lat/max(np.linalg.norm(lat), 1e-9))), 0.1*x[0]]
        return np.array(r)
    contact_b = {reg.distal["thumb"], reg.distal["index"]} | ({reg.distal["middle"]} if gtype == "tripod" else set())
    def clearance(x):
        pT, nT, pF, nF, _ = frame(x); u = (pT - pF)/np.linalg.norm(pT - pF); c = 0.5*(pT + pF); V = hand.verts_hand()
        a = np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(u, a); best = (-1e9, None, 0, 0)
        pf = nF - (nF @ u)*u; pf /= max(np.linalg.norm(pf), 1e-9)
        for th in (np.linspace(-np.pi, np.pi, 72, endpoint=False) if phi == 0.0 else [None]):
            dn = (np.cos(th)*a + np.sin(th)*b) if th is not None else pf; cd = c @ dn
            tip = max(float((V[k] @ dn).max()) for k in contact_b if k in V) - cd
            oth = max(float((V[k] @ dn).max()) for k in V if k not in contact_b)
            v1 = max(0.0, tip - (h_c - 0.0005)); v2 = max(0.0, (H - h_c + 0.003) - (cd - oth))
            sc = -(v1 + v2) + 1e-3*(cd - oth)
            if sc > best[0]: best = (sc, dn, tip, cd - oth)
        return best
    if x0 is not None: starts = [x0]
    else:
        rng = np.random.default_rng(0); starts = [0.5*(lo + hi)] + [lo + (hi - lo)*rng.random(len(js)) for _ in range(23)]   # A7
    sols = []
    for x_s in starts:
        sol = least_squares(res, np.clip(x_s, lo + 1e-3, hi - 1e-3), bounds=(lo, hi))
        if x0 is not None or sol.cost < 1e-3: sols.append((clearance(sol.x), sol))
    if not sols:
        sol = min((least_squares(res, np.clip(x_s, lo + 1e-3, hi - 1e-3), bounds=(lo, hi)) for x_s in starts), key=lambda s: s.cost); sols = [(clearance(sol.x), sol)]
    (sc, dn, tip, oth), best = max(sols, key=lambda s: s[0][0])
    pT, nT, pF, nF, _ = frame(best.x); u = (pT - pF)/np.linalg.norm(pT - pF)
    q = q_of_x(reg, gtype, best.x, js)
    return q, dict(cost=float(best.cost), pT=pT, pF=pF, nT=nT, nF=nF, u=u, c=0.5*(pT + pF), x=best.x, down=dn, clear_score=float(sc), tip_below_c=float(tip), others_above_c=float(oth))


def grasp_plan(hand, name, span, h_box=None, verbose=False):
    """PP.grasp_plan with this hand's synth (same e / phi scan, same contact-height rules, same pick order)."""
    o = OBJECTS[name]; gt = grasp_type(name, span); H = o["h"]; cands = []
    for phi_d in (0, 10, 20, 30):
        phi = np.radians(phi_d)
        if o["kind"] in ("box",) and phi_d > 0: continue
        for e in (0.0015, 0.003, 0.005, 0.008):
            if o["kind"] == "box": h_c, w = H - 0.004, o["width"]
            elif name == "disc": h_c, w = (H if phi_d > 0 else H/2), o["width"]
            elif name == "peg": h_c, w = (h_box if h_box is not None else H - 0.004), o["width"]
            else: r = o["size"][0]; h_c, w = r*(1 + np.sin(phi)), 2*r*np.cos(phi)
            q, fr = synth(hand, gt, w, e, h_c, H, phi=phi)
            if o["kind"] == "box": h_c = float(np.clip(fr["tip_below_c"] + 0.0015, H/2, H - 0.004))
            feas = fr["cost"] < 1e-3 and fr["clear_score"] > -1e-4
            cands.append((feas, -phi_d, fr["clear_score"], dict(gtype=gt, e=e, h_c=float(h_c), H=H, w=float(w), phi=float(phi), q=q, frame=fr)))
            if verbose: print(name, phi_d, e, round(fr["cost"], 5), round(1000*fr["tip_below_c"], 1), round(1000*h_c, 1), round(1000*fr["others_above_c"], 1), feas, flush=True)
            if feas: break
        if any(c[0] for c in cands): break
    best = max(cands, key=lambda c: (c[0], c[1], c[2]))
    P = best[3]; P["feasible"] = bool(best[0])
    P["scan"] = [dict(phi_deg=-c[1], e_mm=1000*c[3]["e"], feasible=c[0], tip_below_mm=round(1000*c[3]["frame"]["tip_below_c"], 1), h_c_mm=round(1000*c[3]["h_c"], 1), others_above_mm=round(1000*c[3]["frame"]["others_above_c"], 1), opp_cost=round(c[3]["frame"]["cost"], 5)) for c in cands]
    return P


def _plans_path(hand): return f"{OUT}/{hand}/plans{'_j2min' if COUPLE == 'j2min' else ''}.json"


def save_plans(hand, plans, reg):
    ser = {k: dict({kk: vv for kk, vv in P.items() if kk not in ("frame", "q")}, q={reg.name(j): v for j, v in P["q"].items()},
                   frame={kk: (np.asarray(vv).tolist() if hasattr(vv, "__len__") else vv) for kk, vv in P["frame"].items()}) for k, P in plans.items()}
    old = json.load(open(_plans_path(hand))) if os.path.exists(_plans_path(hand)) else {}
    old.update(ser); json.dump(old, open(_plans_path(hand), "w"), indent=1, default=float)


def load_plan(hand, name):
    P = json.load(open(_plans_path(hand)))[name]; P["frame"] = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in P["frame"].items()}
    return P      # P["q"] is keyed by joint NAME (ids differ between the bare hand and the scene with the base)


def qids(m, qn): return {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n): v for n, v in qn.items()}


# ------------------------------------------------------------------------------------------------ scene / plant
def hand_model(hand):
    return mujoco.MjModel.from_xml_path(HANDS[hand]["xml"])


def nominal_R(hand, plan):
    """Palm orientation of the plan at the nominal object pose: hand-frame (u, down) -> world (opposition dir 0, -z)."""
    o = OBJECTS[plan["name"]]; fr = plan["frame"]; u_h = np.asarray(fr["u"]); down_h = np.asarray(fr["down"]); third_h = np.cross(down_h, u_h)
    if o["kind"] == "box": ux = np.array([1.0, 0, 0])
    elif o.get("axis") == "y": ux = np.array([1.0, 0, 0])
    else: ux = np.array([1.0, 0, 0])
    third_w = np.cross([0, 0, -1.0], ux)
    return np.stack([ux, [0, 0, -1.0], third_w], 1) @ np.stack([u_h, down_h, third_h], 1).T


def scene(hand, name, pert=None, extra=None):
    """Registered hand (stock MJCF) + a 6-DoF positioning base on its root body (A1) + the H2 table and object (+ extra
    builder for H3's block). The base nominal pose: the plan's palm orientation, grasp centre 0.22 m above the table (A6)."""
    pert = pert or {}; o = OBJECTS[name]; plan = load_plan(hand, name)
    dx, dy, yaw = pert.get("dx", 0.0), pert.get("dy", 0.0), pert.get("yaw", 0.0)
    xd = None if extra is None else extra.get("desc")
    desc = json.dumps(dict(v=2, hand=hand, xml=hashlib.sha256(open(HANDS[hand]["xml"], "rb").read()).hexdigest()[:10], o=o, name=name, c=CONTACT, t=TABLE_CONTACT,
                           top=TOP, xy=OBJ_XY, d=[dx, dy, yaw], plan=[float(v) for v in plan["frame"]["c"]] + [plan["e"]], br=BASE_RATING, x=xd), sort_keys=True)
    path = f"{os.path.dirname(HANDS[hand]['xml'])}/scene_h5b_{hashlib.sha256(desc.encode()).hexdigest()[:10]}.xml"
    if os.path.exists(path): return path
    spec = mujoco.MjSpec.from_file(HANDS[hand]["xml"])
    # A1 base: palm pose relative to the root at zero joints -> root pose such that the palm takes nominal_R and the
    # planned grasp centre sits 0.22 m above the table over the object
    m0 = spec.compile(); d0 = mujoco.MjData(m0); mujoco.mj_forward(m0, d0)
    rb = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, HANDS[hand]["root"]); pb = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, HANDS[hand]["palm"])
    Rr = d0.xmat[rb].reshape(3, 3); Rp = d0.xmat[pb].reshape(3, 3); R_rp = Rr.T @ Rp; p_rp = Rr.T @ (d0.xpos[pb] - d0.xpos[rb])
    plan["name"] = name; Rpal = nominal_R(hand, plan); Rroot = Rpal @ R_rp.T
    c_w = np.array([OBJ_XY[0], OBJ_XY[1], TOP + 0.22]); p_pal = c_w - Rpal @ np.asarray(plan["frame"]["c"]); p_root = p_pal - Rroot @ p_rp
    qr = np.zeros(4); mujoco.mju_mat2Quat(qr, Rroot.flatten())
    root = spec.find_body(HANDS[hand]["root"]); root.pos = p_root.tolist(); root.quat = qr.tolist()
    for k, (typ, ax) in enumerate([("slide", [1, 0, 0]), ("slide", [0, 1, 0]), ("slide", [0, 0, 1]), ("hinge", [1, 0, 0]), ("hinge", [0, 1, 0]), ("hinge", [0, 0, 1])]):
        Rax = Rroot.T @ np.array(ax, float)      # world-aligned axes at the nominal pose
        jt = root.add_joint(name=f"h5_base_{k}", type=(mujoco.mjtJoint.mjJNT_SLIDE if typ == "slide" else mujoco.mjtJoint.mjJNT_HINGE), axis=Rax.tolist(),
                            range=[-BASE_RANGE[typ], BASE_RANGE[typ]], damping=0.0, armature=0.0, frictionloss=0.0)
        jt.limited = 1
        a = spec.add_actuator(name=f"h5_base_a{k}", target=f"h5_base_{k}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gainprm[0] = 1.0; a.biasprm[1] = -1.0; a.forcelimited = 1; a.forcerange = [-BASE_RATING[typ], BASE_RATING[typ]]
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    # if root is the base, put the root first in joint order: MjSpec adds joints after existing ones; check none existed
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05], rgba=[0.3, 0.35, 0.4, 1])
    spec.worldbody.add_light(pos=[0.3, -0.2, 2.0], dir=[0, 0, -1], directional=True)
    b = spec.worldbody.add_body(name="table", pos=[0.45, -0.15, TOP - 0.02])
    g = b.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.20, 0.30, 0.02], mass=0.0, rgba=[0.6, 0.45, 0.3, 1])
    g.solref = list(TABLE_CONTACT["solref"]); g.solimp = list(TABLE_CONTACT["solimp"])
    if extra is not None: extra["build"](spec)
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, [0, 0, 1], yaw)
    if o.get("axis") == "y":
        q2 = np.zeros(4); mujoco.mju_axisAngle2Quat(q2, [1, 0, 0], np.pi/2); qq = np.zeros(4); mujoco.mju_mulQuat(qq, q, q2); q = qq
    pos = [OBJ_XY[0] + dx, OBJ_XY[1] + dy, TOP + o["h"]/2 + 1e-4]
    ob = spec.worldbody.add_body(name="obj", pos=pos, quat=q.tolist()); ob.add_freejoint(name="obj_free")
    kind = dict(box=mujoco.mjtGeom.mjGEOM_BOX, cylinder=mujoco.mjtGeom.mjGEOM_CYLINDER, capsule=mujoco.mjtGeom.mjGEOM_CAPSULE)[o["kind"]]
    g = ob.add_geom(name="obj_geom", type=kind, size=list(o["size"]), mass=o["mass"], rgba=[0.9, 0.3, 0.2, 1])
    g.condim = CONTACT["condim"]; g.friction = list(CONTACT["friction"]); g.solref = list(CONTACT["solref"]); g.solimp = list(CONTACT["solimp"]); g.priority = CONTACT["priority"]
    assert len(spec.keys) == 0
    assert len(spec.equalities) == 0, "no welds"
    spec.compile(); open(path, "w").write(spec.to_xml()); return path


def _seed_offset():
    sd = int(os.environ.get("H2_SEED", 0)); return float(np.random.default_rng(sd).random())


def plant(hand, name, dt, pert=None, extra=None):
    path = scene(hand, name, pert, extra); m = mujoco.MjModel.from_xml_path(path)
    sv = _solver(); m.opt.cone = sv["cone"]; m.opt.impratio = sv["impratio"]; m.opt.integrator = sv["integrator"]
    m.opt.noslip_iterations = PP.NOSLIP
    if "native" in PP.CCD: m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD)
    if "multi" in PP.CCD: m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    m.opt.timestep = dt
    assert m.neq == 0
    reg = Reg(m, hand)
    return dict(m=m, reg=reg, path=path, seed=int(os.environ.get("H2_SEED", 0)), q0=m.qpos0.copy() + 1e-9*_seed_offset())


def servos(S, frac):
    """A1-A3 servo setup on S['m']; returns dicts of actuator ids."""
    m = S["m"]; reg = S["reg"]; d = mujoco.MjData(m); d.qpos[:] = S["q0"]; mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, M, d.qM); Minv = np.linalg.inv(M)
    base_j = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"h5_base_{k}") for k in range(6)]
    base_a = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"h5_base_a{k}") for k in range(6)]
    def servo(a, kp, kd, tau):
        m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED; m.actuator_gainprm[a][:] = 0; m.actuator_gainprm[a][0] = kp
        m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE; m.actuator_biasprm[a][:] = 0; m.actuator_biasprm[a][1] = -kp; m.actuator_biasprm[a][2] = -kd
        m.actuator_forcelimited[a] = 1; m.actuator_forcerange[a][:] = [-tau, tau]; m.actuator_ctrllimited[a] = 0
    rating0 = {a: reg.rating(a) for a in range(m.nu)}
    arm_a = []
    for j, a in zip(base_j, base_a):
        dof = int(m.jnt_dofadr[j]); ieff = 1.0/Minv[dof, dof]; kp = OMEGA_ARM**2*ieff; servo(a, kp, 2*np.sqrt(kp*ieff), rating0[a]); arm_a.append(a)
    wrist_a = []
    for j in reg.wrist_joints:
        a = reg.act_of_joint.get(j)
        if a is None: continue
        dof = int(m.jnt_dofadr[j]); ieff = 1.0/Minv[dof, dof]; kp = OMEGA_ARM**2*ieff; servo(a, kp, 2*np.sqrt(kp*ieff), rating0[a]); wrist_a.append(a)   # A2
    th0 = reg.chain["thumb"][0]
    for a in reg.finger_acts:   # A3: stock kp, critically damped on the joint (or tendon) inertia, cap frac x rating
        kp = float(m.actuator_gainprm[a][0])
        if a in reg.act_tendon: I = sum(c*c*M[m.jnt_dofadr[j], m.jnt_dofadr[j]] for j, c in reg.act_tendon[a]); first = False
        else: j = int(m.actuator_trnid[a][0]); I = M[m.jnt_dofadr[j], m.jnt_dofadr[j]]; first = (j == th0)
        servo(a, kp, 2*np.sqrt(kp*I), rating0[a]*(1.0 if first else frac))
    return dict(arm_a=arm_a, base_j=base_j, wrist_a=wrist_a, rating0=rating0)


def act_target(m, reg, a, q):
    """Actuator target for a joint configuration q (joint id -> value): joint -> q, tendon -> sum coef q."""
    if a in reg.act_tendon: return float(sum(c*q[j] for j, c in reg.act_tendon[a]))
    return float(q[int(m.actuator_trnid[a][0])])


CLOSE = os.environ.get("H5_CLOSE", "h2")    # 'h2' = the frozen close target (aperture w - 3 cm); 'rated' = CLOSE_adapted


def close_targets(m, reg, fa, q_plan, t_close, plan=None, hand=None):
    """CLOSE_adapted (declared in PREDICTION.md before any run; mechanism amended after the first smoke, see RESULTS.md):
    the H2 close target (aperture w - 3 cm) presumes a stiff stock servo (Dex3 kp 500 saturates the frac x rating cap
    within mrad). With this hand's stock kp (0.4-1.5 N m/rad) the same target squeezes 0.03-0.35 N. Adapted: the close
    target is the planned contact configuration plus the servo deflection tau/kp that produces the pad force N along the
    opposition axis through the fingertip Jacobians: tau = J_pad^T F, with N the largest force all actuators of both sides
    can hold within their caps (frac x rating) -- the H2 Jacobian force prediction used as the command.
    (First smoke version 'cap/kp along each joint's closing direction' rotated non-squeezing joints, e.g. THJ5 by 7.5 rad.)"""
    if CLOSE != "rated": return t_close
    hand.set(q_plan); u = np.asarray(plan["frame"]["u"]); e = plan["e"]
    sides = [("thumb", -1.0, 1.0), ("index", 1.0, 1.0 if plan["gtype"] == "pinch" else 0.5)] + ([("middle", 1.0, 0.5)] if plan["gtype"] == "tripod" else [])
    cols = {}
    for fn, sgn, share in sides:
        Jh = hand.jac(fn, e)
        for a in fa:
            js = [j for j, _ in reg.act_tendon[a]] if a in reg.act_tendon else [int(m.actuator_trnid[a][0])]
            if not any(j in reg.chain[fn] for j in js): continue
            col = sum(c*Jh[:, m.jnt_dofadr[j]] for j, c in reg.act_tendon[a]) if a in reg.act_tendon else Jh[:, m.jnt_dofadr[js[0]]]
            cols[a] = cols.get(a, 0.0) + share*sgn*float(col @ u)        # actuator torque per newton of grip N
    N = min(float(m.actuator_forcerange[a][1])/abs(k) for a, k in cols.items() if abs(k) > 1e-9)
    out = np.array([act_target(m, reg, a, q_plan) for a in fa])
    for i, a in enumerate(fa):
        if a in cols: out[i] += N*cols[a]/max(float(m.actuator_gainprm[a][0]), 1e-9)
    close_targets.N = N
    return out


def rot(axis, ang):
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, axis, ang); Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, q); return Rm.reshape(3, 3)


# ------------------------------------------------------------------------------------------------ prediction (no simulation)
def predict(hand, objs=("cube2", "cube3", "pen"), write=True, extra_plans=None):
    m = hand_model(hand); reg = Reg(m, hand); H = Hand(m, reg); span = finger_span(H)
    mu = CONTACT["friction"][0]; rows = {}; plans = {}; os.makedirs(f"{OUT}/{hand}", exist_ok=True)
    for name in objs:
        o = OBJECTS[name]
        P = grasp_plan(H, name, span, h_box=(extra_plans or {}).get(name), verbose=True); P["name"] = name; plans[name] = P; fr = P["frame"]; H.set(P["q"]); u = fr["u"]
        d = H.d; mujoco.mj_forward(m, d)
        def nmax(fn, sign):
            Jh = H.jac(fn, P["e"]); lim = []
            for a in reg.finger_acts:
                if a in reg.act_tendon: col = sum(c*Jh[:, m.jnt_dofadr[j]] for j, c in reg.act_tendon[a]); js = [j for j, _ in reg.act_tendon[a]]
                else: j = int(m.actuator_trnid[a][0]); col = Jh[:, m.jnt_dofadr[j]]; js = [j]
                if not any(j in reg.chain[fn] for j in js): continue
                k = abs(float(col @ (sign*u)))
                if k > 1e-6: lim.append((reg.rating(a)/k, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)))
            return min(lim) if lim else (0.0, None)
        NT = nmax("thumb", 1.0); NI = nmax("index", -1.0); NM = nmax("middle", -1.0) if P["gtype"] == "tripod" else (np.inf, None)
        N_grip = min(NT[0], NI[0] + (NM[0] if P["gtype"] == "tripod" else 0.0))
        # coupled-distal statics (A4 risk): a pad force F along -u on the index loads J1 and J2 with J_i . F; one tendon
        # actuator applies the SAME torque to both, so the pair is in equilibrium only if the two loads match
        imb = {}
        for fn in (["index", "middle"] if P["gtype"] == "tripod" else ["index"]):
            Jh = H.jac(fn, P["e"]); grp = [(j, l) for j, l in reg.coupled.items() if j in reg.chain[fn]]
            if grp:
                jj = sorted({j for j, _ in grp}); t = [float(Jh[:, m.jnt_dofadr[j]] @ (-u)) for j in jj]; imb[fn] = [round(v, 4) for v in t]
        # shake radius: wrist-pitch axis -> grasp centre
        if reg.wrist_pitch >= 0:
            jb = int(m.jnt_bodyid[reg.wrist_pitch]); ax = d.xmat[jb].reshape(3, 3) @ m.jnt_axis[reg.wrist_pitch]; pa = d.xpos[jb] + d.xmat[jb].reshape(3, 3) @ m.jnt_pos[reg.wrist_pitch]
            cw = d.xpos[reg.palm] + d.xmat[reg.palm].reshape(3, 3) @ fr["c"]; v = cw - pa; r_sh = float(np.linalg.norm(v - (v @ ax)*ax))
        else: r_sh = 0.0
        a_shake = SHAKE["amp"]*(2*np.pi*SHAKE["f"])**2*r_sh + SHAKE["amp"]**2*(2*np.pi*SHAKE["f"])**2*r_sh
        a_tot = G + a_shake; N_req = o["mass"]*1.3*a_tot/(2*(mu*np.cos(P["phi"]) - np.sin(P["phi"])))   # 1.3: the heaviest declared perturbation
        # servo squeeze at the close target (stock kp x closure overshoot), frac = 0.6 (z = 0)
        q_cl, _ = synth(H, P["gtype"], max(P["w"] - 0.03, 0.002), P["e"], P["h_c"], P["H"], x0=fr["x"], phi=P["phi"])
        H.set(P["q"]); sq = {}
        for fn, sign in (("thumb", 1.0), ("index", -1.0)):
            Jh = H.jac(fn, P["e"]); best = []
            for a in reg.finger_acts:
                js = [j for j, _ in reg.act_tendon[a]] if a in reg.act_tendon else [int(m.actuator_trnid[a][0])]
                if not any(j in reg.chain[fn] for j in js): continue
                col = sum(c*Jh[:, m.jnt_dofadr[j]] for j, c in reg.act_tendon[a]) if a in reg.act_tendon else Jh[:, m.jnt_dofadr[js[0]]]
                dq = act_target(m, reg, a, q_cl) - act_target(m, reg, a, P["q"]); tau = min(abs(float(m.actuator_gainprm[a][0])*dq), 0.6*reg.rating(a))
                k = abs(float(col @ (sign*u)))
                if k > 1e-6: best.append(tau/k)
            sq[fn] = round(float(min(best)) if best else 0.0, 2)   # the weakest actuator in the chain bounds the pad force
        N_servo = min(sq.values())
        rows[name] = dict(gtype=P["gtype"], feasible=P["feasible"], pad_e_mm=round(1000*P["e"], 1), synth_cost=round(fr["cost"], 6),
                          q={reg.name(j): round(float(v), 3) for j, v in P["q"].items()}, aperture_mm=round(1000*float(np.linalg.norm(fr["pT"] - fr["pF"])), 1),
                          N_thumb_max=round(NT[0], 2), thumb_limiting=NT[1], N_index_max=round(NI[0], 2), index_limiting=NI[1],
                          N_middle_max=(round(NM[0], 2) if P["gtype"] == "tripod" else None), N_grip_max=round(N_grip, 2), r_shake_m=round(r_sh, 3), a_design=round(a_tot, 1),
                          N_req=round(N_req, 3), slip_margin_rated=round(N_grip/N_req, 1), N_servo_squeeze_z0=N_servo, squeeze_by_side=sq, slip_margin_servo=round(N_servo/N_req, 2),
                          coupled_distal_load_Nm_per_N=imb, phi_deg=round(float(np.degrees(P["phi"])), 1), contact_h_mm=round(1000*P["h_c"], 1),
                          tip_below_contact_mm=round(1000*fr["tip_below_c"], 1), other_links_above_contact_mm=round(1000*fr["others_above_c"], 1), scan=P["scan"])
    out = dict(hand=hand, registration=reg.report(), finger_span_mm=round(1000*span, 1), tripod_threshold_mm=round(1000*(span + 0.02), 1), mu=mu, contact=CONTACT,
               solver=_solver(), objects=rows)
    save_plans(hand, plans, reg)
    if write: json.dump(out, open(f"{OUT}/{hand}/prediction{'_' + '_'.join(objs) if extra_plans else ''}.json", "w"), indent=1, default=float)
    return out


# ------------------------------------------------------------------------------------------------ rollout (H2 protocol)
def rollout(S, name, z, plan, record=False, verbose=False):
    m = S["m"]; reg = S["reg"]; d = mujoco.MjData(m); dt = m.opt.timestep; o = OBJECTS[name]
    z = np.asarray(z, float); off = np.array(z[0:3])*0.01; margin = 0.010 + 0.01*z[3]; frac = PP.grip_frac(z[4]); yaw = 0.3*z[5]; tilt = 0.3*z[6]
    SV = servos(S, frac); hb = reg.palm
    d.qpos[:] = S["q0"]; mujoco.mj_forward(m, d)
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj"); oa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")])
    arm_q = [int(m.jnt_qposadr[j]) for j in SV["base_j"]]; arm_d = [int(m.jnt_dofadr[j]) for j in SV["base_j"]]
    hand = Hand(m, reg); hand.d.qpos[:] = d.qpos
    q_open, _ = synth(hand, plan["gtype"], plan["w"] + 2*margin, plan["e"], plan["h_c"], plan["H"], x0=plan["frame"]["x"], phi=plan["phi"])
    q_close, _ = synth(hand, plan["gtype"], max(plan["w"] - 0.03, 0.002), plan["e"], plan["h_c"], plan["H"], x0=plan["frame"]["x"], phi=plan["phi"])
    fr = plan["frame"]; u_h = np.asarray(fr["u"]); c_h = np.asarray(fr["c"]); down_h = rot(u_h, tilt) @ np.asarray(fr["down"], float); third_h = np.cross(down_h, u_h)
    # settle the object on the table with the hand at its start (0.3 s, before the clock starts)
    fa = reg.finger_acts; tg = np.zeros(m.nu)
    for a in range(m.nu):
        tg[a] = act_target(m, reg, a, {j: d.qpos[m.jnt_qposadr[j]] for j in range(m.njnt) if m.jnt_type[j] in (2, 3)}) if (a in reg.act_tendon or m.jnt_type[int(m.actuator_trnid[a][0])] in (2, 3)) else 0.0
    d.ctrl[:] = tg
    for _ in range(int(0.3/dt)): mujoco.mj_step(m, d)
    obj_q = d.qpos[oa + 3:oa + 7].copy(); Ro = np.zeros(9); mujoco.mju_quat2Mat(Ro, obj_q); Ro = Ro.reshape(3, 3)
    if o["kind"] == "box": base = [Ro[:, 0], -Ro[:, 0], Ro[:, 1], -Ro[:, 1]]
    elif o.get("axis") == "y": ax = Ro[:, 2]; nrm = np.cross(ax, [0, 0, 1.0]); base = [nrm, -nrm]
    else: base = [np.array([np.cos(a_), np.sin(a_), 0.0]) for a_ in np.arange(8)*np.pi/4]
    def R_of(ux):
        ux = np.array(ux, float); ux[2] = 0; ux /= np.linalg.norm(ux); uw = rot([0, 0, 1], yaw) @ ux; third_w = np.cross([0, 0, -1.0], uw)
        return np.stack([uw, [0, 0, -1.0], third_w], 1) @ np.stack([u_h, down_h, third_h], 1).T
    q_nom = np.array([1.0, 0, 0, 0])
    if o.get("axis") == "y": mujoco.mju_axisAngle2Quat(q_nom, [1, 0, 0], np.pi/2)
    Rn = np.zeros(9); mujoco.mju_quat2Mat(Rn, q_nom); Rrel = Ro @ Rn.reshape(3, 3).T; oyaw = float(np.arctan2(Rrel[1, 0], Rrel[0, 0])); off = rot([0, 0, 1.0], oyaw) @ off
    p_obj = d.xpos[ob].copy(); p_c = np.array([p_obj[0], p_obj[1], TOP + plan["h_c"]]) + off
    lo = np.array([m.jnt_range[j][0] + 0.01 for j in SV["base_j"]]); hi = np.array([m.jnt_range[j][1] - 0.01 for j in SV["base_j"]])
    def dk_new():
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
        for j, v in q_open.items(): dk.qpos[m.jnt_qposadr[j]] = v
        return dk
    cands = []
    for ux in base:
        dk = dk_new(); e_ = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c + np.array([0, 0, 0.12]), R_of(ux)); e2 = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c, R_of(ux))
        cands.append((e_[0] + e2[0] + 0.05*(e_[1] + e2[1]), ux))
    R_star = R_of(min(cands, key=lambda c: c[0])[1]); dk = dk_new(); ik_e = []
    for dz in (0.12, 0.0, LIFT):
        ik_e.append(PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c + np.array([0, 0, dz]), R_star))
        if dz == 0.12: q_pre = dk.qpos[arm_q].copy()
        elif dz == 0.0: q_grasp = dk.qpos[arm_q].copy()
        else: q_lift = dk.qpos[arm_q].copy()
    dk.qpos[arm_q] = q_pre; PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, np.array([p_c[0], p_c[1], TOP + 0.22]), R_star); q_via = dk.qpos[arm_q].copy()   # A6
    q_arm0 = d.qpos[arm_q].copy()
    fq_now = {j: d.qpos[m.jnt_qposadr[j]] for j in reg.finger_joints}
    t_open = np.array([act_target(m, reg, a, q_open) for a in fa]); t_close = close_targets(m, reg, fa, qids(m, plan["q"]), np.array([act_target(m, reg, a, q_close) for a in fa]), plan, hand); t_f0 = np.array([act_target(m, reg, a, fq_now) for a in fa])
    wp_a = reg.act_of_joint.get(reg.wrist_pitch) if reg.wrist_pitch >= 0 else None
    wq = {a: float(d.qpos[m.jnt_qposadr[int(m.actuator_trnid[a][0])]]) for a in SV["wrist_a"]}
    t_pre, t_desc, t_cl, t_lift = 2.0, 3.2, 3.8, 4.2; t_lift_end = t_lift + 1.5; t_shake = t_lift_end + HOLD; t_end = t_shake + SHAKE["T"] + 0.5
    def smooth(x): x = float(np.clip(x, 0, 1)); return x*x*(3 - 2*x)
    tbl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top"); og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom"); fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    pads = set(reg.distal.values())
    stats = dict(hand_table=False, hand_table_nonpad=False, pen=0.0); tgt_f = None; alpha = dt/(LAG + dt)
    rise_max = 0.0; c_err = 0.0; rel0 = None; slip = 0.0; slip_hold = 0.0; z_obj0 = float(d.xpos[ob][2]); z_lift = None; trace = []; contacts_at = {}; fmax_tbl = 0.0
    nsteps = int(t_end/dt); tg = d.ctrl.copy()
    for s in range(nsteps):
        t = s*dt
        if s % max(1, int(round(0.002/dt))) == 0:      # 500 Hz control, as H2
            if t < 1.2: qa_t = q_arm0 + smooth((t - 0.3)/0.9)*(q_via - q_arm0); qf_t = t_f0 + smooth((t - 0.3)/1.0)*(t_open - t_f0)
            elif t < t_pre: qa_t = q_via + smooth((t - 1.2)/(t_pre - 1.2))*(q_pre - q_via); qf_t = t_open
            elif t < t_desc: qa_t = q_pre + smooth((t - t_pre)/(t_desc - t_pre))*(q_grasp - q_pre); qf_t = t_open
            elif t < t_cl: qa_t = q_grasp; qf_t = t_open + smooth((t - t_desc)/(t_cl - t_desc))*(t_close - t_open)
            elif t < t_lift: qa_t = q_grasp; qf_t = t_close
            else: qa_t = q_grasp + smooth((t - t_lift)/(t_lift_end - t_lift))*(q_lift - q_grasp); qf_t = t_close
            tg[SV["arm_a"]] = qa_t; tg[fa] = qf_t
            for a, v in wq.items(): tg[a] = v
            if wp_a is not None and t_shake <= t < t_shake + SHAKE["T"]: tg[wp_a] = wq[wp_a] + SHAKE["amp"]*np.sin(2*np.pi*SHAKE["f"]*(t - t_shake))
            tgt_f = tg.copy() if tgt_f is None else tgt_f
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        mujoco.mj_step(m, d)
        if s % 5 == 0:
            obj_tbl = False; hl = set()
            for ci in range(d.ncon):
                c = d.contact[ci]; b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                if og in (c.geom1, c.geom2):
                    oth = c.geom2 if c.geom1 == og else c.geom1
                    if oth == tbl: obj_tbl = True
                    elif int(m.geom_bodyid[oth]) in reg.hand_bodies: hl.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])))
                    stats["pen"] = min(stats["pen"], float(c.dist))
                elif (tbl in (c.geom1, c.geom2) or fl in (c.geom1, c.geom2)) and (b1 in reg.hand_bodies or b2 in reg.hand_bodies):
                    hbod = b1 if b1 in reg.hand_bodies else b2; stats["hand_table"] = True
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fmax_tbl = max(fmax_tbl, float(fv[0]))
                    if hbod not in pads: stats["hand_table_nonpad"] = True
            R = d.xmat[hb].reshape(3, 3); rel = R.T @ (d.xpos[ob] - d.xpos[hb])
            if t >= t_lift_end and rel0 is None: rel0 = rel.copy(); z_lift = float(d.xpos[ob][2]); contacts_at["lift_end"] = sorted(hl)
            if rel0 is not None:
                sl = float(np.linalg.norm(rel - rel0)); slip = max(slip, sl)
                if t < t_shake: slip_hold = max(slip_hold, sl)
                if obj_tbl: stats["obj_table_after_lift"] = True
            if abs(t - t_lift) < 2.5*dt:
                contacts_at["close"] = sorted(hl); c_err = float((d.xpos[hb] + R @ c_h)[2] - (TOP + plan["h_c"]))
            if t >= t_lift: rise_max = max(rise_max, float(d.xpos[ob][2]) - z_obj0)
            if record and s % REC_EVERY == 0: trace.append(d.qpos.copy())
    z_end = float(d.xpos[ob][2]); lift = (z_lift - z_obj0) if z_lift is not None else 0.0
    in_hand_end = bool(z_end > TOP + o["h"]/2 + 0.05)
    clean = not stats["hand_table_nonpad"]      # A1: replaces the G1 balance gate (only the pads may touch the table)
    ok = bool(in_hand_end and lift >= LIFT - 0.01 and slip < SLIP_MAX and clean and not stats.get("obj_table_after_lift"))
    reasons = [r for r, bad in (("dropped", not in_hand_end), ("lift<9cm", lift < LIFT - 0.01), ("slip>=5mm", slip >= SLIP_MAX), ("hand_link_table", not clean), ("on_table_after_lift", stats.get("obj_table_after_lift", False))) if bad]
    cost = (0 if in_hand_end else 1.0) + max(0.0, LIFT - 0.01 - max(lift, min(rise_max, LIFT)))*20 + min(slip, 0.02)*50 + (0 if clean else 2.0) + (0.05*frac if in_hand_end else 20*abs(c_err))
    res = dict(ok=ok, reasons=reasons, cost=round(float(cost), 4), lift=round(lift, 4), slip=round(slip, 4), slip_hold=round(slip_hold, 4), z_end=round(z_end - TOP, 4),
               contacts_close=contacts_at.get("close"), contacts_lift=contacts_at.get("lift_end"), hand_table_fmax=round(fmax_tbl, 2), ik_err_mm=[round(1000*e[0], 1) for e in ik_e],
               grip_frac=round(frac, 3), close_rule=CLOSE, N_cmd=(round(getattr(close_targets, "N", 0.0), 2) if CLOSE == "rated" else None), rise_max=round(rise_max, 4), c_err_mm=round(1000*c_err, 1), pen_min_mm=round(1000*stats["pen"], 2), dt=dt, seed=S["seed"])
    if record: res["trace"] = np.array(trace)
    if verbose: print({k: v for k, v in res.items() if k != "trace"}, flush=True)
    return res


def run_one(hand, name, z, dt, pert=None, record=False):
    pert = pert or {}; S = plant(hand, name, dt, {k: pert[k] for k in ("dx", "dy", "yaw") if k in pert}); m = S["m"]
    og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom"); ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    m.body_mass[ob] = OBJECTS[name]["mass"]*pert.get("mass", 1.0); m.body_inertia[ob] = m.body_inertia[ob]*pert.get("mass", 1.0)
    m.geom_friction[og][0] = CONTACT["friction"][0]*pert.get("mu", 1.0)
    plan = load_plan(hand, name); plan["name"] = name
    return rollout(S, name, z, plan, record=record)


def _eval(args):
    hand, name, z, dt, pert, seed = args
    if seed is not None: os.environ["H2_SEED"] = str(seed)
    try: return run_one(hand, name, z, dt, pert)
    except Exception as ex:
        import traceback; return dict(ok=False, reasons=[f"error {ex!r} {traceback.format_exc()[-300:]}"], cost=10.0)


def search(hand, name, iters=30, seed=1, workers=4, pop=12, sigma=0.5):
    import cma
    from multiprocessing import Pool
    out_dir = f"{OUT}/{hand}/{name}"; os.makedirs(out_dir, exist_ok=True); log = open(f"{out_dir}/search_s{seed}.log", "a")
    es = cma.CMAEvolutionStrategy(np.zeros(NZ), sigma, dict(seed=seed, popsize=pop, bounds=[-2.0, 2.0], verbose=-9))
    best = (1e9, None, None); t0 = time.time()
    with Pool(workers, maxtasksperchild=1) as pool:
        for it in range(iters):
            X = es.ask(); conds = [None] + list(TRAIN.values()); jobs = [(hand, name, x, PP.core.DT_OPT if hasattr(PP.core, "DT_OPT") else 0.001, c, 0) for x in X for c in conds]
            RR = pool.map(_eval, jobs, chunksize=1); nc = len(conds); R = []
            for i_ in range(len(X)):
                rs = RR[i_*nc:(i_ + 1)*nc]; r0 = dict(rs[0]); r0["cost"] = float(np.mean([r["cost"] for r in rs]) + 0.5*max(r["cost"] for r in rs))
                r0["ok"] = all(r["ok"] for r in rs); r0["train"] = [(r["ok"], r.get("reasons"), r.get("slip")) for r in rs[1:]]; R.append(r0)
            F = [r["cost"] for r in R]; es.tell(X, F); i = int(np.argmin(F))
            if F[i] < best[0]: best = (F[i], X[i].tolist(), R[i])
            msg = f"it {it} best {best[0]:.4f} gen-best {F[i]:.4f} ok {sum(r['ok'] for r in R)}/{len(R)} | {json.dumps({k: R[i].get(k) for k in ('reasons', 'lift', 'slip', 'contacts_lift', 'grip_frac', 'train')})} ({time.time() - t0:.0f} s)"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            json.dump(dict(hand=hand, name=name, seed=seed, it=it, best_cost=best[0], z=best[1], res=best[2]), open(f"{out_dir}/search_s{seed}_best.json", "w"), indent=1, default=float)
            if best[2] is not None and best[2]["ok"] and it >= 5: break
    return best


def validate(hand, name, z, seeds=(0, 1, 2), workers=4, tag=""):
    """Fresh plants: nominal + P1-P4 + V1-V3 at 1 ms and 0.5 ms, seeds 0-2."""
    from multiprocessing import Pool
    keys = ["nominal"] + list(PERTS) + list(VPERTS); allp = dict(PERTS, **VPERTS)
    jobs = [(hand, name, z, dt, (allp.get(k) if k != "nominal" else None), sd) for sd in seeds for k in keys for dt in (0.001, 0.0005)]
    with Pool(workers, maxtasksperchild=1) as pool: R = pool.map(_eval, jobs, chunksize=1)
    rows = {f"s{j[5]}/{k}@{j[3]*1000:g}ms": r for j, k, r in zip(jobs, [k for sd in seeds for k in keys for dt in (0, 1)], R)}
    def both(sd, k): return rows[f"s{sd}/{k}@1ms"]["ok"] and rows[f"s{sd}/{k}@0.5ms"]["ok"]
    per = {f"s{sd}": dict(nominal=both(sd, "nominal"), P=sum(both(sd, k) for k in PERTS), V=sum(both(sd, k) for k in VPERTS)) for sd in seeds}
    nom = sum(p["nominal"] for p in per.values()); P = sum(p["P"] for p in per.values()); V = sum(p["V"] for p in per.values())
    summ = dict(valid_nominal=f"{nom}/{len(seeds)}", P_pooled=f"{P}/{4*len(seeds)}", V_pooled=f"{V}/{3*len(seeds)}",
                robust=bool(nom == len(seeds) and P >= 0.75*4*len(seeds) and V >= 0.75*3*len(seeds)), per_seed=per)
    out = dict(hand=hand, name=name, z=list(map(float, z)), summary=summ, rows={k: {kk: vv for kk, vv in r.items() if kk != "trace"} for k, r in rows.items()})
    os.makedirs(f"{OUT}/{hand}/{name}", exist_ok=True)
    json.dump(out, open(f"{OUT}/{hand}/{name}/validation{tag}.json", "w"), indent=1, default=float); return out


if __name__ == "__main__":
    cmd = sys.argv[1]; hand = sys.argv[2]
    if cmd == "predict": print(json.dumps({k: v for k, v in predict(hand).items()}, indent=1, default=float)[:6000])
    elif cmd == "smoke":
        name = sys.argv[3]; dt = float(sys.argv[4]) if len(sys.argv) > 4 else 0.001; t = time.time()
        r = run_one(hand, name, np.zeros(NZ), dt); print({k: v for k, v in r.items() if k != "trace"}); print(f"{time.time() - t:.1f} s")
    elif cmd == "search":
        name = sys.argv[3]; it = int(sys.argv[4]) if len(sys.argv) > 4 else 30; sd = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        b = search(hand, name, it, sd, workers=int(os.environ.get("H5_WORKERS", "4"))); print("BEST", b[0], b[1])
    elif cmd == "validate":
        name = sys.argv[3]; z = np.zeros(NZ).tolist() if sys.argv[4] == "zero" else json.load(open(sys.argv[4]))["z"]
        seeds = tuple(int(s) for s in sys.argv[5].split(",")) if len(sys.argv) > 5 else (0, 1, 2)
        v = validate(hand, name, z, seeds, workers=int(os.environ.get("H5_WORKERS", "4")), tag=os.environ.get("H5_TAG", ""))
        print(json.dumps(v["summary"]))
