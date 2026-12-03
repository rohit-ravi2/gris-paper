"""OBJECT SUPPORT PATH (2026-11-12). The held object is a body; its supports are the table and the fingertip pads; the
finger joints' declared ratings are its actuation. A grasp is a path over EVOLVING CONTACT SETS from {table} to {pads}
(lifted), each node certified by one LP (object force and moment balance under gravity + the shake's design acceleration,
friction cones, soft-finger torsion, every finger torque inside its rating) and by the hand's clearance geometry (no hand
vertex inside the table, no non-contacting link inside the object). Nothing is authored per object: the pairs of object
surface points the pads can oppose, the hand orientation about the opposition axis, the overhang past the table edge the
object must be pushed to before a pad can get under it, and the pushing contact are all searched, and the sequence of
contact events (direct pick; or push to the edge, then a vertical pinch) is the output.
usage: object_path.py plan <names...>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from scipy.optimize import linprog
from engine import precision_pinch as PP, world as W
from engine import h5a_heldout as _H5A   # registers sphere15, cube4, cyl2x8, plate_slot, mug, block

OUT = f"{PP.core.RES}/unified/cycle3/grasp"
TOP = PP.TOP; TABLE_C = np.array([0.45, -0.15*PP.MIRROR]); TABLE_H = np.array([0.20, 0.30])      # the scene's table top: centre, half sizes (precision_pinch.scene)
# 2026-11-23: the centre is mirrored for the left hand as precision_pinch.scene mirrors the table (it was the right hand's at -0.15, so the
# left hand's route and pre-grasp checks guarded a table that was not there and the hand was dragged across the real one: LEFT_PREREG.md).
# Right hand: unchanged. Still not followed (either hand): the wide world's TABLE_DX/DY/HY/CY shifts (an open item, its own A/B).
X_EDGE = TABLE_C[0] - TABLE_H[0]
# WIDE_TABLE_TRUE (2026-11-23, opt-in until its A/B: TABLE_PREREG.md): the executor's route check guards the table tops this step's scene
# built (precision_pinch.scene: the main top at TABLE_DX/DY/CY, TABLE_HY long, and the corner world's EXTRA_TABLES), not the nominal top
# above, which the wide world shifts and lengthens. Off: the nominal top, as before. The planner keeps the nominal top (a class's plan is
# derived once, in the nominal scene, and cached by name).
TABLE_TRUE = os.environ.get("WIDE_TABLE_TRUE") == "1"


def table_tops():
    """The table tops precision_pinch.scene builds for the current state: (centre xy, half sizes xy, yaw), the main top first."""
    out = [(np.array([0.45 + PP.TABLE_DX, -0.15*PP.MIRROR + PP.TABLE_DY + PP.TABLE_CY]), np.array([0.20, float(PP.TABLE_HY)]), 0.0)]
    return out + [(np.asarray(t["pos"][:2], float), np.asarray(t["half"][:2], float), float(t.get("yaw", 0.0))) for t in PP.EXTRA_TABLES]


def route_on_table(Pw, true=None, m=0.005):
    """Which points (n x 3, world) lie in a table top's slab (within m of its top face, down to 4.5 cm below it): the executor's route
    check. true (default TABLE_TRUE): the tops the scene built; else the nominal top (TABLE_C, TABLE_H)."""
    zok = (Pw[:, 2] < TOP + m) & (Pw[:, 2] > TOP - 0.045)
    if not (TABLE_TRUE if true is None else true):
        return (np.abs(Pw[:, 0] - TABLE_C[0]) < TABLE_H[0] + m) & (np.abs(Pw[:, 1] - TABLE_C[1]) < TABLE_H[1] + m) & zok
    hit = np.zeros(len(Pw), bool)
    for c, h, yw in table_tops():
        dx, dy = Pw[:, 0] - c[0], Pw[:, 1] - c[1]; cy, sy = np.cos(yw), np.sin(yw)
        hit |= (np.abs(cy*dx + sy*dy) < h[0] + m) & (np.abs(-sy*dx + cy*dy) < h[1] + m)
    return hit & zok
# every edge of the table top the object could be pushed over: (unit vector off the table, coordinate of the edge along it)
EDGES = [dict(t=np.array([-1.0, 0, 0]), c=-(TABLE_C[0] - TABLE_H[0])), dict(t=np.array([0, -1.0, 0]), c=-(TABLE_C[1] - TABLE_H[1])), dict(t=np.array([0, 1.0, 0]), c=TABLE_C[1] + TABLE_H[1])]
G = 9.80665; MU, MU_T = PP.CONTACT["friction"][0], PP.CONTACT["friction"][1]
A_SHAKE = PP.SHAKE["amp"]*(2*np.pi*PP.SHAKE["f"])**2*0.17*(1 + PP.SHAKE["amp"])
M_TABLE, M_OBJ = 0.0005, 0.003                                # clearance margins: hand vertex over the table top; other links off the object
CONTACT_LINK = {k: PP.side(v) for k, v in PP._DEX["pads"].items()}     # spec/bodies/g1h.yaml pads (2026-11-23)
PP.OBJECTS.setdefault("nail", dict(kind="capsule", size=(0.0015, 0.0235, 0), mass=0.002, h=0.003, width=0.003, axis="y"))


# ------------------------------------------------------------------------------------------------ object geometry (frame: bottom centre, z up)
def extent(o, t):
    """Half extent of the object along the unit direction t (object frame axes = world axes at yaw 0)."""
    k = o["kind"]; s = o["size"]; t = np.abs(np.asarray(t, float))
    if k == "box": return float(t[0]*s[0] + t[1]*s[1])
    if k == "sphere": return float(s[0])
    if k == "capsule": ax = 1 if o.get("axis", "y") == "y" else 0; return float(s[0] + t[ax]*s[1])
    if k == "cylinder": return float(s[0])
    raise ValueError(k)


def inside(o, P, m, mz=None):
    """bool mask: points P (n x 3, object frame) inside the object dilated by m in plane and mz (default m) in height
    (multi-part objects: any part)."""
    mz = m if mz is None else mz
    if "parts" in o:
        mask = np.zeros(len(P), bool)
        for pt in o["parts"]:
            po = dict(kind=pt["kind"], size=pt["size"]); q = P - np.asarray(pt["pos"]) - [0, 0, 0.5*o["h"]] + [0, 0, (pt["size"][1] if pt["kind"] == "cylinder" else pt["size"][2] if pt["kind"] == "box" else pt["size"][0])]
            mask |= inside(po, q, m, mz)
        return mask
    k = o["kind"]; s = o["size"]
    if k == "box": return (np.abs(P[:, 0]) < s[0] + m) & (np.abs(P[:, 1]) < s[1] + m) & (P[:, 2] > -mz) & (P[:, 2] < 2*s[2] + mz)
    if k == "sphere": return np.linalg.norm(P - [0, 0, s[0]], axis=1) < s[0] + m
    if k == "capsule":
        r, L = s[0], s[1]; ax = 1 if o.get("axis", "y") == "y" else 0
        Q = P.copy(); Q[:, 2] -= r; t = np.clip(Q[:, ax], -L, L); Q[:, ax] -= t
        return np.linalg.norm(Q, axis=1) < r + m
    if k == "cylinder": return (np.hypot(P[:, 0], P[:, 1]) < s[0] + m) & (P[:, 2] > -mz) & (P[:, 2] < 2*s[1] + mz)
    raise ValueError(k)


def com(o):
    return np.array([0, 0, 0.5*o["h"]])


def pairs(o):
    """Opposable surface point pairs (p, n outward) in the object frame, the thumb side first; w = aperture."""
    k = o["kind"]; s = o["size"]; out = []
    def add(pA, nA, pB, nB, tag):
        out.append(dict(pA=np.asarray(pA, float), nA=np.asarray(nA, float), pB=np.asarray(pB, float), nB=np.asarray(nB, float), w=float(np.linalg.norm(np.asarray(pA) - pB)), tag=tag))
    if k == "box":
        sx, sy, sz = s; h = 2*sz
        for hc in np.linspace(0.003, h - 0.004, max(2, int((h - 0.007)/0.004) + 1)):
            add([sx, 0, hc], [1, 0, 0], [-sx, 0, hc], [-1, 0, 0], f"x@{1000*hc:.0f}"); add([0, sy, hc], [0, 1, 0], [0, -sy, hc], [0, -1, 0], f"y@{1000*hc:.0f}")
        for dx in np.linspace(-sx + 0.002, sx - 0.002, 5):
            for dy in np.linspace(-sy + 0.002, sy - 0.002, 5):
                add([dx, dy, h], [0, 0, 1], [dx, dy, 0], [0, 0, -1], f"z@{1000*dx:+.0f},{1000*dy:+.0f}")
    elif k in ("capsule", "sphere"):
        r = s[0]; ax = (1 if o.get("axis", "y") == "y" else 0) if k == "capsule" else 1; L = s[1] if k == "capsule" else 0.0
        offs = np.linspace(-L, L, 7) if L > 0 else [0.0]
        for off in offs:                                                    # pair axis in the plane normal to the long axis, vertical (0) through horizontal (pi/2)
            c0 = np.array([0, 0, r], float); c0[ax] = off
            for th in np.linspace(0, np.pi, 36, endpoint=False):
                n = np.zeros(3); n[1 - ax] = np.sin(th); n[2] = np.cos(th); add(c0 + r*n, n, c0 - r*n, -n, f"n@{np.degrees(th):.0f}/{1000*off:+.0f}")
        if k == "sphere": add([0, r, r], [0, 1, 0], [0, -r, r], [0, -1, 0], "y")
    elif k == "cylinder":
        R, hz = s[0], s[1]; h = 2*hz
        for ph in np.linspace(0, np.pi, 7, endpoint=False):
            n = np.array([np.cos(ph), np.sin(ph), 0])
            for hc in np.linspace(0.0005, h - 0.0005, 3): add([0, 0, hc] + R*n, n, [0, 0, hc] - R*n, -n, f"rim@{np.degrees(ph):.0f}/{1000*hc:.1f}")
        for dx in np.linspace(-R + 0.002, R - 0.002, 7): add([dx, 0, h], [0, 0, 1], [dx, 0, 0], [0, 0, -1], f"z@{1000*dx:+.0f}")
    return out


# ------------------------------------------------------------------------------------------------ the certificate
def balance_lp(contacts, r_com, mass, loads, ratings, dofs):
    """contacts: list of (p_w, n_w into the object, J_w 3 x nv or None for a passive surface). min s: |tau_j| <= s rating_j."""
    nc = len(contacts); nj = len(dofs); n = 4*nc + nj + 1; k = MU/np.sqrt(2.0); worst = dict(s=0.0)
    for ld in loads:
        Aeq = np.zeros((6 + nj, n)); beq = np.zeros(6 + nj); beq[:3] = -mass*ld
        for i, (p, nrm, J) in enumerate(contacts):
            t1 = np.cross(nrm, [0, 0, 1.0]); t1 = t1 if np.linalg.norm(t1) > 1e-6 else np.cross(nrm, [1.0, 0, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(nrm, t1)
            B = np.stack([nrm, t1, t2], 1); o4 = 4*i; Aeq[:3, o4:o4+3] = B; r = p - r_com
            Aeq[3:6, o4:o4+3] = np.array([np.cross(r, B[:, c]) for c in range(3)]).T; Aeq[3:6, o4+3] = nrm
            if J is not None:
                for j, dof in enumerate(dofs):
                    if np.linalg.norm(J[:, dof]) > 1e-9: Aeq[6+j, o4:o4+3] += J[:, dof] @ B        # pad feels -f; tau_j = J^T(-f): tau + J^T f = 0
        for j in range(nj): Aeq[6+j, 4*nc+j] = 1.0
        rows, rhs = [], []
        for i in range(nc):
            o4 = 4*i; r = np.zeros(n); r[o4] = -1.0; rows.append(r); rhs.append(0.0)
            for t in (1, 2):
                for sg in (1.0, -1.0): r = np.zeros(n); r[o4+t] = sg; r[o4] = -k; rows.append(r); rhs.append(0.0)
            for sg in (1.0, -1.0): r = np.zeros(n); r[o4+3] = sg; r[o4] = -MU_T; rows.append(r); rhs.append(0.0)
        for j in range(nj):
            for sg in (1.0, -1.0): r = np.zeros(n); r[4*nc+j] = sg; r[-1] = -ratings[j]; rows.append(r); rhs.append(0.0)
        c = np.zeros(n); c[-1] = 1.0
        sol = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=Aeq, b_eq=beq, bounds=[(None, None)]*n, method="highs")
        if not sol.success: return dict(ok=False, s=np.inf, status="BALANCE_INFEASIBLE")
        if sol.x[-1] >= worst["s"]:
            tau = sol.x[4*nc:4*nc+nj]; jb = int(np.argmax(np.abs(tau)/np.array(ratings))) if nj else -1
            worst = dict(s=float(sol.x[-1]), fN=[round(float(sol.x[4*i]), 2) for i in range(nc)], binding=jb)
    worst["ok"] = worst["s"] <= 1.0; worst["status"] = "OK" if worst["ok"] else "RATING_EXCEEDED"
    return worst


# ------------------------------------------------------------------------------------------------ nodes
class Planner:
    def __init__(self, name):
        self.name = name; self.o = PP.OBJECTS[name]; self.m = mujoco.MjModel.from_xml_path(W.BASE["G1H"]); self.hand = PP.Hand(self.m)
        self.gt = os.environ.get("OBJECT_PATH_GT") or PP.grasp_type(name); jid, _ = PP._ids(self.m)
        self.ratings = [float(self.m.jnt_actfrcrange[jid(n)][1]) for n in PP.FJ]; self.dofs = [self.hand.dof[n] for n in PP.FJ]
        self.cache = {}; self.start = np.array([PP.OBJ_XY[0], PP.OBJ_XY[1], TOP])

    def obj_origin(self, edge, ov):
        """World position of the object frame origin (bottom centre) with overhang ov past `edge` (None: the start pose)."""
        if edge is None or ov is None: return self.start.copy()
        t = edge["t"]; p = self.start.copy(); s = float(p @ t)                      # coordinate of the origin along t
        return p + (edge["c"] - extent(self.o, t) + ov - s)*t                         # extreme toward the edge sits ov past it

    def on_table(self, Pw):
        """Hand vertices inside the table top slab (plus the clearance margin)."""
        return ((np.abs(Pw[:, 0] - TABLE_C[0]) < TABLE_H[0] + M_TABLE) & (np.abs(Pw[:, 1] - TABLE_C[1]) < TABLE_H[1] + M_TABLE) & (Pw[:, 2] < TOP + M_TABLE))

    def synth(self, w):
        key = round(w, 5)
        if key not in self.cache:
            best = None
            for e in (0.0015, 0.003, 0.005, 0.008):
                q, fr = PP.synth(self.hand, self.gt, w, e, h_c=0.05, H=0.06)
                if fr["cost"] < 1e-3: best = (e, q, fr); break
            self.cache[key] = best
        return self.cache[key]

    def grasp_nodes(self, org, loads):
        """Every certified pad placement on the object whose origin is org (lifted state: no table in the support set)."""
        o = self.o; out = []; down_w_best = np.array([0, 0, -1.0])
        for pr in pairs(o):
            sy = self.synth(pr["w"])
            if sy is None: continue
            e, q, fr = sy; self.hand.set(q); V = self.hand.verts_hand(stride=3)
            u_h, c_h, down_h = np.asarray(fr["u"]), np.asarray(fr["c"]), np.asarray(fr["down"]); a_h = np.cross(u_h, down_h); a_h /= np.linalg.norm(a_h)
            pads = ["thumb", "index"] + (["middle"] if self.gt == "tripod" else [])
            Jh = {fn: self.hand.jac(fn, e) for fn in pads}; links = {CONTACT_LINK[f] for f in pads}
            for sgn in (1, -1):                           # which pad takes which side of the pair
                u_w = sgn*(pr["pA"] - pr["pB"])/pr["w"]; c_w = org + 0.5*(pr["pA"] + pr["pB"])
                a0 = np.cross(u_w, [0, 0, 1.0]) if abs(u_w[2]) < 0.9 else np.cross(u_w, [1.0, 0, 0]); a0 /= np.linalg.norm(a0)
                for al in np.linspace(-np.pi, np.pi, 36, endpoint=False):        # the free rotation about the opposition axis
                    a_w = np.cos(al)*a0 + np.sin(al)*np.cross(u_w, a0)
                    R = np.stack([u_w, a_w, np.cross(u_w, a_w)], 1) @ np.stack([u_h, a_h, np.cross(u_h, a_h)], 1).T
                    ok = True
                    for kname, Vk in V.items():
                        Pw = c_w + (Vk - c_h) @ R.T
                        if self.on_table(Pw).any(): ok = False; break
                        if kname not in links and inside(o, Pw - org, M_OBJ).any(): ok = False; break
                    if not ok: continue
                    cs = []
                    for fn in pads:
                        p_h, n_h = self.hand.to_hand(*self.hand.pad_world(fn, e)); cs.append((c_w + R @ (p_h - c_h), R @ n_h, R @ Jh[fn]))
                    cert = balance_lp(cs, org + com(o), o["mass"], loads, self.ratings, self.dofs)
                    if not cert["ok"]: continue
                    down_w = R @ down_h                                              # the plan's approach direction in the world
                    score = -cert["s"] + float(down_w @ down_w_best) - 0.3*max(0.0, float(down_w[0]))     # from above, not from beyond the object
                    out.append(dict(pair=pr["tag"], sgn=sgn, e=e, alpha=float(al), score=score, s=cert["s"], R=R, c_w=c_w, q=q, u_w=u_w, down_w=down_w, c_h=c_h, x=np.asarray(fr["x"]), w=pr["w"]))
        out.sort(key=lambda n: -n["score"]); return out

    def reachable(self, R, c_w, c_h, q, tol=0.02, n=8):
        """Multi-start arm IK on the standing model (keyframe pose): can the arm put the hand reference c_h at c_w with R?"""
        m = self.m; jid, bid = PP._ids(m); hb = bid(PP.side("right_wrist_yaw_link")); rng = np.random.default_rng(0)
        arm_q = [int(m.jnt_qposadr[jid(n_)]) for n_ in PP.ARM]; arm_d = [int(m.jnt_dofadr[jid(n_)]) for n_ in PP.ARM]
        lo = np.array([m.jnt_range[jid(n_)][0] + 0.01 for n_ in PP.ARM]); hi = np.array([m.jnt_range[jid(n_)][1] - 0.01 for n_ in PP.ARM]); best = 9.0
        for i in range(n):
            dk = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, dk, 0) if m.nkey else None
            for n_, v in q.items(): dk.qpos[int(m.jnt_qposadr[jid(n_)])] = v
            if i: dk.qpos[arm_q] = lo + rng.random(len(lo))*(hi - lo)
            e = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, np.asarray(c_h), np.asarray(c_w), np.asarray(R), iters=300); best = min(best, e[0] + 0.05*e[1])
            if best < tol: return True
        return False

    def rest_ok(self, edge, ov):
        """The object stays on the table at overhang ov: its COM over the table with 1 mm margin."""
        c = self.obj_origin(edge, ov) + com(self.o); return float(c @ edge["t"]) < edge["c"] - 0.001

    def push_node(self, edge, ov):
        """One pad pushing the object along the edge direction t while the table carries it: the open pinch hand (aperture +
        2 cm, opposition along t) lowered until its lowest vertex is M_TABLE over the table; the pushing contact is the hand
        vertex that reaches the object first along t within the object's height band. Certified quasi-statically with the
        table friction fully developed against the motion."""
        o = self.o; t = edge["t"]; sy = self.synth(o["width"] + 0.02)
        if sy is None: return dict(ok=False, reason="no open pre-shape")
        e, q, fr = sy; self.hand.set(q); V = self.hand.verts_hand(stride=2); u_h, c_h, down_h = np.asarray(fr["u"]), np.asarray(fr["c"]), np.asarray(fr["down"])
        R = np.stack([t, [0, 0, -1.0], np.cross(t, [0, 0, -1.0])], 1) @ np.stack([u_h, down_h, np.cross(u_h, down_h)], 1).T
        names = list(V); allv = np.vstack([(V[k] - c_h) @ R.T for k in names]); owner = np.concatenate([[k]*len(V[k]) for k in names])
        zmin = allv[:, 2].min(); band = (allv[:, 2] - zmin + M_TABLE <= o["h"])      # vertices inside the object's height band once the hand is lowered
        org0 = self.obj_origin(None, None); far = org0 - extent(o, t)*t + [0, 0, 0.5*o["h"]]          # the object's trailing point (opposite the edge), mid height
        # the pushing vertex: the band vertex that, placed on the object's trailing face, keeps the hand closest to the body
        # (largest coordinate against t) while no band vertex sits inside the object: the hand straddles a small object
        idx = np.flatnonzero(band); order = idx[np.argsort(-(allv[idx] @ (-t)))]; i_lead = None
        for i in order:
            c_try = far - allv[i]; c_try[2] = TOP + M_TABLE - zmin
            if not inside(o, (c_try + allv) - org0, -0.001, 0.0005).any(): i_lead = i; break        # no hand vertex inside the object (1 mm of pad compliance in plane, full height)
        if i_lead is None: return dict(ok=False, reason="every hand placement penetrates the object")
        lead = allv[i_lead]; c_w = far - lead; c_w[2] = TOP + M_TABLE - zmin; cp = c_w + lead
        if cp[2] > TOP + o["h"]: return dict(ok=False, reason="pushing vertex above the object", cp_z_mm=1000*(cp[2] - TOP))
        link = owner[i_lead]; b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, link); jp = np.zeros((3, self.m.nv))
        Rh = self.hand.d.xmat[self.hand.hb].reshape(3, 3); pw = self.hand.d.xpos[self.hand.hb] + Rh @ (c_h + R.T @ lead)
        mujoco.mj_jac(self.m, self.hand.d, jp, None, pw, b); Jw = R @ (Rh.T @ jp)
        cs = [(cp, t, Jw), (org0, np.array([0, 0, 1.0]), None)]                           # pad normal into the object along t; table passive
        cert = balance_lp(cs, org0 + com(o), o["mass"], [np.array([0, 0, -G]) - MU*G*t], self.ratings, self.dofs)    # sliding: table friction mu m g opposes t
        travel = float((self.obj_origin(edge, ov) - org0) @ t)
        return dict(ok=cert["ok"], s=cert["s"], link=link, contact=cp, c_w=c_w, R=R, q=q, e=e, push_N=MU*o["mass"]*G, travel=travel, lowest_z_mm=1000*(c_w[2] + zmin - TOP))

    def plan(self, verbose=True):
        o = self.o; up = np.array([0, 0, 1.0]); loads = [-G*up] + [-G*up + A_SHAKE*v for v in map(np.array, (up, -up, [1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]))]
        nodes = [n_ for n_ in self.grasp_nodes(self.obj_origin(None, None), loads)[:24] if self.reachable(n_["R"], n_["c_w"], n_["c_h"], n_["q"])]
        if verbose: print(f"  at the start pose: {len(nodes)} certified reachable placements (of the best 24)" + (f"  best {nodes[0]['pair']} sgn {nodes[0]['sgn']} s {nodes[0]['s']:.3f}" if nodes else ""), flush=True)
        found = None
        if nodes: found = (None, 0.0, nodes[0]); cands = nodes[:12]
        else:
            # push to an edge: the edges in order of travel, the overhang grid from 1 mm up to where the COM would leave the table
            for edge in sorted(EDGES, key=lambda E: abs((self.obj_origin(E, 0.0) - self.start) @ E["t"])):
                for ov in np.arange(0.001, extent(o, edge["t"]), 0.001):
                    if not self.rest_ok(edge, ov): break
                    nodes = self.grasp_nodes(self.obj_origin(edge, ov), loads)
                    if nodes: nodes = [n_ for n_ in nodes[:24] if self.reachable(n_["R"], n_["c_w"], n_["c_h"], n_["q"])]
                    if verbose and (nodes or int(round(1000*ov)) % 5 == 0): print(f"  edge t={edge['t'].tolist()} overhang {1000*ov:5.1f} mm: {len(nodes)} certified reachable placements" + (f"  best {nodes[0]['pair']} sgn {nodes[0]['sgn']} s {nodes[0]['s']:.3f}" if nodes else ""), flush=True)
                    if nodes: found = (edge, float(ov), nodes[0]); cands = nodes[:12]; break
                if found: break
        if found is None: return dict(name=self.name, feasible=False, reason="no certified pad placement at the start pose or at any overhang the object can rest at")
        edge, ov, g = found; path = [dict(event="start", supports=["table"])]
        if edge is not None:
            ps = self.push_node(edge, ov)
            if not ps["ok"]: return dict(name=self.name, feasible=False, reason="push contact not certified", push={k: v for k, v in ps.items() if k not in ("R", "q")}, grasp_overhang_mm=1000*ov)
            path += [dict(event="acquire push pad", supports=["table", ps["link"].replace(PP.HAND + "_", "")], push_N=ps["push_N"], s=ps["s"], lowest_z_mm=ps["lowest_z_mm"]),
                     dict(event="slide", supports=["table", ps["link"].replace(PP.HAND + "_", "")], direction=edge["t"].tolist(), travel_mm=1000*ps["travel"], overhang_mm=1000*ov),
                     dict(event="release push pad", supports=["table"])]
        pads = ["thumb", "index"] + (["middle"] if self.gt == "tripod" else [])
        path += [dict(event="acquire " + " + ".join(pads), supports=["table"] + pads, pair=g["pair"], sgn=g["sgn"], e_mm=1000*g["e"], alpha_deg=float(np.degrees(g["alpha"])), s=g["s"], u_w=[round(float(v), 3) for v in g["u_w"]], approach_w=[round(float(v), 3) for v in g["down_w"]]),
                 dict(event="release table (lift)", supports=pads, s=g["s"])]
        nd = lambda g: dict(q=g["q"], R=g["R"].tolist(), c_w=g["c_w"].tolist(), c_h=g["c_h"].tolist(), x=g["x"].tolist(), w=g["w"], e=g["e"], pair=g["pair"], sgn=g["sgn"], s=g["s"], down_w=g["down_w"].tolist())
        return dict(name=self.name, feasible=True, grasp_type=self.gt, edge=(edge["t"].tolist() if edge is not None else None), overhang_mm=1000*ov, direct=edge is None, path=path,
                    node=nd(g), candidates=[nd(c) for c in cands], obj_origin=self.obj_origin(edge, ov).tolist(),
                    push=(None if edge is None else dict(q=ps["q"], R=ps["R"].tolist(), c_w=ps["c_w"].tolist(), c_h=np.asarray(self.synth(o["width"] + 0.02)[2]["c"]).tolist(), link=ps["link"], contact=ps["contact"].tolist(), travel=ps["travel"], t=edge["t"].tolist())))


def plan_file(name):
    """Where load_plan caches the plan of `name` for this process's hand side (and grasp-type override)."""
    return f"{OUT}/plan_{name}{'_' + os.environ['OBJECT_PATH_GT'] if os.environ.get('OBJECT_PATH_GT') else ''}{'_' + PP.SIDE if PP.SIDE != 'right' else ''}.json"


def _under(m, b, root):
    """Is body b in the subtree of body root (root included)?"""
    while b > 0 and b != root: b = int(m.body_parentid[b])
    return b == root


def load_plan(name, force=False):
    """The derived plan, cached per object (results/unified/cycle3/grasp/plan_<name>.json; OBJECT_PATH_REPLAN=1 recomputes)."""
    f = plan_file(name); os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f) and not force and not os.environ.get("OBJECT_PATH_REPLAN"): return json.load(open(f))
    P = Planner(name).plan(verbose=False); json.dump(P, open(f, "w"), indent=1, default=float); return json.load(open(f))


# ------------------------------------------------------------------------------------------------ execution (the derived events, gated on contact)
TRACE = os.environ.get("OBJECT_PATH_TRACE") == "1"
GATE_MAX = 1.0
CMD_W = float(os.environ.get("CMD_W", "0"))     # rad/s: band limit on the arm command (0 = off); 1/tau_lag = 100 rad/s is the actuator's own bandwidth
LAT_ALIGN = os.environ.get("LAT_ALIGN", "1") == "1"     # lateral alignment of the pads on the object before the close (default on from 2026-11-13)
# PLACE_AIM (2026-11-20, opt-in until its A/B): set-downs land with a constant offset from the destination. Measured on 902
# successful set-downs (release_v1 benches + v101 held-out/wide, "on"/"in"/"relay" alike): obj - target = (+0.8, +8.0) mm,
# sd 3 mm, the same at 1 ms (7.7) and 0.5 ms (8.2), no slope on the target position (0.02 mm/mm) or the carry length. On a
# 2 cm cube top (half width 10 mm) that leaves ~2 mm, and the level-3 set-downs onto one tip at 8/32 (results/v101/wide/
# PLACE_AIM_PREREG.md). PLACE_AIM=1 moves the hand command by -bias so the object, not the hand, lands on the destination;
# the recorded target and the error stay measured against the destination. The bias is in the scene (= robot) frame; the left
# hand gets it mirrored in y (an assumption: no left set-down has run yet; the left certification measures it).
AIM_BIAS = (0.0008, 0.0080)
def aim_bias(side=None):
    """The set-down bias (bx, by) in the scene frame of the side's hand: AIM_BIAS (or PLACE_AIM_BIAS) for the right; for the left,
    PLACE_AIM_BIAS_LEFT when set (the measured left bias, results/v101/grasp/left_bias.py), else the right one mirrored in y."""
    b = [float(v) for v in os.environ["PLACE_AIM_BIAS"].split(",")] if os.environ.get("PLACE_AIM_BIAS") else list(AIM_BIAS)
    if (side or PP.SIDE) != "left": return np.array(b[:2])
    if os.environ.get("PLACE_AIM_BIAS_LEFT"): return np.array([float(v) for v in os.environ["PLACE_AIM_BIAS_LEFT"].split(",")][:2])
    return np.array([b[0], -b[1]])


def aim_offset(side=None):
    """Hand-command correction (3-vector, m) for a set-down; zero unless PLACE_AIM=1."""
    if os.environ.get("PLACE_AIM") != "1": return np.zeros(3)
    b = aim_bias(side); return -np.array([b[0], b[1], 0.0])
# YAW (2026-11-21, opt-in until its probe and A/B): the grasp candidates are planned for the object at yaw 0 and only TRANSLATED onto the
# perceived object (shift0). On a box picked at 35-45 deg the pads then close on a rotated box and turn it ~45 deg in the hand (block32
# 40.8 -> -4.5 deg), and the set-down lands +13-22 mm along the carry instead of +8 (column A/B seed 97). Two fixes:
# PICK_YAW_ALIGN=1  rotate the grasp candidate about the object's vertical axis by the object's yaw folded by its top's symmetry (the
#                   smallest equivalent turn), so the pads close square on the faces; ψ, then ψ/2, then 0 when the arm cannot reach it.
# PLACE_INHAND=1    after the lift and shake, the object's measured shift relative to the hand since the descent ended (inhand_xy, always
#                   recorded) is taken off the carry and lowering targets, so the object, not the hand, arrives over the destination.
YAW_ALIGN_MIN = np.radians(5.0)


def yaw_of(xmat):
    """Yaw (rad) of a body from its 3x3 (or flat 9) rotation matrix."""
    R = np.asarray(xmat, float).reshape(3, 3); return float(np.arctan2(R[1, 0], R[0, 0]))


def fold_yaw(yaw, o):
    """The smallest turn that maps the object's top onto itself at yaw 0: square box tops fold by 90 deg, rectangles by 180, round or
    non-box objects never turn (0)."""
    if o.get("kind") != "box": return 0.0
    sx, sy = o["size"][0], o["size"][1]; sym = np.pi/2 if abs(sx - sy) < 1e-6 else np.pi
    return float((yaw + sym/2) % sym - sym/2)


def rot_z(psi):
    c, s_ = np.cos(psi), np.sin(psi); return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def rotate_grasp(R, c_w, centre, psi):
    """A top-down grasp (hand rotation R, grasp centre c_w, world) turned by psi about the vertical through `centre` (the object)."""
    Rz = rot_z(psi); cw = np.asarray(c_w, float); d_ = cw[:2] - np.asarray(centre, float)[:2]
    return Rz @ np.asarray(R, float), np.r_[np.asarray(centre, float)[:2] + Rz[:2, :2] @ d_, cw[2]]


def inhand_xy(ref_rel, obj_now, c_now):
    """The object's shift relative to the hand's grasp reference since ref_rel (= obj - c at the end of the descent), in the table plane."""
    return (np.asarray(obj_now, float) - np.asarray(c_now, float))[:2] - np.asarray(ref_rel, float)[:2]


def shift_place_events(ev, delta, names=("carry", "lower")):
    """Move the xy of the carry's end and the lowering's start and end by -delta (the object then arrives where the hand was aimed)."""
    D = np.array([-float(delta[0]), -float(delta[1]), 0.0]); out = []
    for e in ev:
        nm, (pa, Ra), (pb, Rb), vf, T, g = e
        if nm == "carry": e = (nm, (pa, Ra), (np.asarray(pb) + D, Rb), vf, T, g)
        elif nm == "lower": e = (nm, (np.asarray(pa) + D, Ra), (np.asarray(pb) + D, Rb), vf, T, g)
        out.append(e)
    return out


# YAW PROBE DIAGNOSIS (2026-11-21, probe 05:09-05:44): PICK_YAW_ALIGN passed 24/24 runs whose turn was positive (counter-clockwise from
# above, always the half turn: the full one never reached) and failed 12/12 whose turn was negative. The half-turn misses sat 66-99 mm
# SHORT along the carry with x ~0 and no in-hand shift. A sign error in the turned geometry would rotate the carry (the hand is carried
# by dxy with its pick rotation, c_p = c_g + dxy): -22.5 deg predicts (+61, -12) mm. The misses instead match the carry's "arrived" gate
# giving up at a reach limit (the turn is reach-checked only at the pick pose) and lowering from there. classify_place_miss names which.
# PICK_YAW_HALF=1 (opt-in, prereg YAW_TURN_PREREG.md): the deliberate-sign half turn. The hand turns by half the object's yaw, taken in
# the direction that hand reached (right: counter-clockwise; the left mirrors it, untested), only when that half is <= YAW_HALF_MAX.
# The turned grasp is accepted only when the arm also reaches the place path's carry end and set-down pose with it; otherwise the
# unturned grasp is used.
YAW_HALF_MAX = np.radians(30.0)


def half_turn_sign(side):
    """+1 (counter-clockwise from above) for the right hand: the direction that reached its pick, carry and set-down in the yaw probe."""
    return 1.0 if (side or "right") == "right" else -1.0


def signed_half_turn(yaw, o, sign):
    """Half of the object's yaw, taken as the equivalent turn (by its top's symmetry) whose sign is `sign`; 0 for round or non-box kinds,
    for a half turn below YAW_ALIGN_MIN, and for one above YAW_HALF_MAX (the hand stays unturned there)."""
    if o.get("kind") != "box": return 0.0
    sym = np.pi/2 if abs(o["size"][0] - o["size"][1]) < 1e-6 else np.pi
    p = float(yaw % sym)                                   # [0, sym): the counter-clockwise equivalent
    if p < 1e-9 or sym - p < 1e-9: return 0.0
    h = 0.5*(p if sign > 0 else p - sym)
    return h if YAW_ALIGN_MIN < abs(h) <= YAW_HALF_MAX + 1e-9 else 0.0


def place_path_poses(c_w, dxy, aim, lift):
    """The grasp-centre targets the place path asks of the hand for a grasp centre c_w: the carry's end (lifted) and the set-down pose
    over the destination at the pick's own height (a table-to-table move)."""
    dv = np.zeros(3); dv[:len(dxy)] = np.asarray(dxy, float)[:3]
    c_p = np.asarray(c_w, float) + dv + np.asarray(aim, float)
    return [c_p + np.array([0.0, 0.0, float(lift)]), c_p]


def path_reachable(ik, R, poses, tol_p=0.003, tol_r=0.05):
    """(ok, [(e_p, e_r), ...]): ik(R, pose) -> (e_p, e_r, ...) for every pose; ok when each is within the pick's own acceptance."""
    errs = [tuple(float(v) for v in ik(R, p)[:2]) for p in poses]
    return all(e_p < tol_p and e_r < tol_r for e_p, e_r in errs), errs


def classify_place_miss(res_xy, dxy, turn, tol=0.015):
    """Which defect a set-down miss looks like. 'rotated_target': res ~ (rot_z(turn) - I) dxy, the carry turned with the grasp (a sign
    or frame error). 'short_along_carry': res lies along -dxy (the hand stopped short: reach). 'other' otherwise; 'none' within tol."""
    r = np.asarray(res_xy, float)[:2]; dv = np.asarray(dxy, float)[:2]
    if np.linalg.norm(r) < tol: return "none"
    pred = (rot_z(turn)[:2, :2] - np.eye(2)) @ dv
    if abs(turn) > 1e-9 and np.linalg.norm(r - pred) < tol: return "rotated_target"
    u = dv/np.linalg.norm(dv); along = float(r @ u); perp = float(np.linalg.norm(r - along*u))
    return "short_along_carry" if along < -tol and perp < tol else "other"


IK_JUMP_MAX = float(os.environ.get("IK_JUMP_MAX", "1.0"))   # rad: the largest joint change an IK re-solve may command between two solves (0.2 s apart)           # a gated event may wait this long for its declared contact before the run fails
LIFT, HOLD, SLIP_MAX = PP.LIFT, PP.HOLD, PP.SLIP_MAX


def execute(name, plan, dt=1e-3, seed=0, pert=None, record=None, verbose=True, target="obj"):
    """Run the derived path on a fresh plant: same balance controller, arm and finger servos, 10 ms lag and pass gates as the
    sealed pinch suites (precision_pinch.rollout). No timetable: each event ends when its declared contacts exist (pause up
    to GATE_MAX) and the arm IK is re-solved on the body as it stands every 0.2 s."""
    from engine import precision_pinch_edge as PE
    import branch_i as BI, balance as B_
    S = PP.plant(name, dt, pert); m = S["m"]; d = mujoco.MjData(m); BI.settle(S); BI._set_capacity_limits(m, S, None)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; d.qpos[0] += 1e-9*(1 + int(seed)); mujoco.mj_forward(m, d)
    o = PP.OBJECTS[name]; jid, bid = PP._ids(m); hb = bid(PP.side("right_wrist_yaw_link")); ob = bid(target)
    J = S["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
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
    # fingers at their declared rating (pinch_v2); GRIP_SCALE > 1 is a DIAGNOSTIC only (torque beyond the hardware's rating)
    GRIP_SCALE = float(os.environ.get("GRIP_SCALE", "1"))
    for n, a in zip(PP.FJ, fa):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); BI._as_servo(m, a, PP.FINGER_KP, 2*np.sqrt(PP.FINGER_KP*I), GRIP_SCALE*float(m.jnt_actfrcrange[j][1]))
        if GRIP_SCALE > 1: m.jnt_actfrclimited[j] = 0
    for (a_, dof, qad, tau, kp, kd) in S["held"]:
        if a_ not in fa: d.ctrl[a_] = S["q_settled"][qad]
    lo = np.array([m.jnt_range[jid(n)][0] + 0.01 for n in PP.ARM]); hi = np.array([m.jnt_range[jid(n)][1] - 0.01 for n in PP.ARM])
    gt = plan["grasp_type"]
    # ---- choose the grasp node the arm reaches (multi-start IK on the standing body), best certified first
    node = None; reach = []
    shift0 = d.xpos[ob] - (np.asarray(plan["obj_origin"]) + com(o)); shift0[2] = 0.0 if plan.get("push") else shift0[2]   # the object as perceived vs the plan's nominal pose
    psi = fold_yaw(yaw_of(d.xmat[ob]), o) if (os.environ.get("PICK_YAW_ALIGN") == "1" and plan.get("push") is None) else 0.0
    turns = (psi, 0.5*psi, 0.0) if abs(psi) > YAW_ALIGN_MIN else (0.0,)
    half = os.environ.get("PICK_YAW_HALF") == "1" and plan.get("push") is None; path_chk = []
    if half:
        assert os.environ.get("PICK_YAW_ALIGN") != "1", "PICK_YAW_HALF and PICK_YAW_ALIGN are never combined"
        h_ = signed_half_turn(yaw_of(d.xmat[ob]), o, half_turn_sign(PP.SIDE)); turns = (h_, 0.0) if h_ else (0.0,)
        dxy_h = np.array([float(v) for v in os.environ["PLACE"].split(",")] + [0.0]) if os.environ.get("PLACE") else None
    for cnd in plan["candidates"]:
        R0 = np.asarray(cnd["R"]); cw0 = np.asarray(cnd["c_w"]) + (shift0 if plan.get("push") is None else 0.0); c_h = np.asarray(cnd["c_h"])
        top_down = abs(float(np.asarray(cnd.get("down_w", [0, 0, -1.0]))[2])) > 0.99          # only a vertical approach turns about the vertical
        for turn in (turns if top_down else (0.0,)):
            R, c_w = rotate_grasp(R0, cw0, d.xpos[ob], turn) if turn else (R0, cw0)
            e_p, e_r, qarm, _ = PE.ik_multi(S, R, c_h, cnd["q"], c_w, n=16, seed=seed)
            reach.append(dict(pair=cnd["pair"], sgn=cnd["sgn"], s=cnd["s"], ik_mm=round(1000*e_p, 1), rot=round(e_r, 3), **({"turn_deg": round(float(np.degrees(turn)), 1)} if turns != (0.0,) else {})))
            if e_p < 0.003 and e_r < 0.05 and half and turn and dxy_h is not None:     # a turned grasp must also reach its place path
                ok_, errs = path_reachable(lambda R_, p_: PE.ik_multi(S, R_, c_h, cnd["q"], p_, n=8, seed=seed), R, place_path_poses(c_w, dxy_h, aim_offset(), LIFT))
                path_chk.append(dict(pair=cnd["pair"], turn_deg=round(float(np.degrees(turn)), 1), ok=ok_, ik_mm=[round(1000*e[0], 1) for e in errs]))
                if not ok_: continue
            if e_p < 0.003 and e_r < 0.05: node = dict(cnd, R=R, c_w=c_w, c_h=c_h, q_arm=qarm, yaw_turn=float(turn)); break
        if node is not None: break
    if verbose: print("reach:", reach, flush=True)
    if node is None: return dict(ok=False, reasons=["no reachable certified node"], reach=reach)
    push = plan.get("push")
    if push is not None:
        Rp = np.asarray(push["R"]); cp_w = np.asarray(push["c_w"]); cp_h = np.asarray(push["c_h"]); tdir = np.asarray(push["t"])
        # the push hand's yaw about the vertical through the pushing vertex is free (the contact normal stays inside the cone
        # for |yaw| < atan(mu)): the yaw the arm reaches best over the whole slide is used
        cp0 = np.asarray(push["contact"]); best = None
        for yaw in np.linspace(-0.6, 0.6, 9):
            Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]]); Ry = Rz @ Rp; cy = cp0 + Rz @ (cp_w - cp0)
            e_p, e_r, qa, _ = PE.ik_multi(S, Ry, cp_h, push["q"], cy, n=12, seed=seed); e_p2, e_r2, _, _ = PE.ik_multi(S, Ry, cp_h, push["q"], cy + push["travel"]*tdir, n=12, seed=seed)
            sc = max(e_p, e_p2) + 0.05*max(e_r, e_r2) + 0.01*abs(yaw)          # a square push when the arm reaches it (1 cm per rad of yaw)
            if best is None or sc < best[0]: best = (sc, yaw, Ry, cy, qa, e_p, e_p2, e_r, e_r2)
        _, yaw, Rp, cp_w, q_arm_push, e_p, e_p2, e_r, e_r2 = best
        if verbose: print(f"push reach: yaw {np.degrees(yaw):.0f} deg, start {1000*e_p:.1f} mm / {e_r:.3f}, end {1000*e_p2:.1f} mm / {e_r2:.3f}", flush=True)
        if max(e_p, e_p2) > 0.003 or max(e_r, e_r2) > 0.05: return dict(ok=False, reasons=["push pose out of reach"], push_reach=[1000*e_p, 1000*e_p2], push_yaw=float(yaw), reach=reach)
    # ---- finger targets: open (aperture + 2 cm) and closed (aperture - 3 cm) around the node's synth state
    # the aperture family about the node's grasp centre: the pads open and close along the opposition axis through the object
    q_open, fr_o = PP.synth(hand, gt, node["w"] + 0.02, node["e"], 0.05, 0.06, x0=np.asarray(node["x"]), c_keep=node["c_h"])
    q_close, fr_c = PP.synth(hand, gt, max(node["w"] - 0.03, 0.002), node["e"], 0.05, 0.06, x0=np.asarray(node["x"]), c_keep=node["c_h"])
    if verbose: print(f"aperture family: open centre off {1000*np.linalg.norm(np.asarray(fr_o['c']) - node['c_h']):.1f} mm, closed centre off {1000*np.linalg.norm(np.asarray(fr_c['c']) - node['c_h']):.1f} mm (costs {fr_o['cost']:.4f}, {fr_c['cost']:.4f})", flush=True)
    vo = np.array([q_open[n] for n in PP.FJ]); vc = np.array([q_close[n] for n in PP.FJ]); vp = np.array([push["q"][n] for n in PP.FJ]) if push else vo
    appr = np.asarray(node["down_w"]); up = np.array([0, 0, 1.0]); c_g = node["c_w"].copy()
    # approach clearance from the hand's own geometry: how far the OPEN hand extends along the approach beyond its reference
    # point, plus the object's height above the grasp centre, plus 2 cm; the pre-grasp pose sits that far back along the approach
    hand.set(q_open); Vo = hand.verts_hand(stride=3); R_n = np.asarray(node["R"]); down_h_n = R_n.T @ appr
    ext_below = max(float(((Vk - node["c_h"]) @ down_h_n).max()) for Vk in Vo.values())
    obj_top = TOP + o.get("z0", 0.0) + o["h"]; z_cg = float(c_g[2]); clear = ext_below + max(0.0, obj_top - z_cg) + 0.02
    if verbose: print(f"approach clearance: hand extends {1000*ext_below:.0f} mm below its reference, object top {1000*(obj_top - z_cg):.0f} mm above the grasp centre -> pre-grasp {1000*clear:.0f} mm back", flush=True)
    # the object as perceived now (the plan placed it at the nominal pose): shift the grasp with the object
    # (c_g already carries the perceived shift through the node's c_w; nothing is added here)
    # ---- events: (name, pose at start, pose at end, finger target, duration, gate)
    ev = []; via = np.array([0.12, c_g[1], max(TOP + 0.22, obj_top + ext_below + 0.04)])
    if push is not None:
        p0 = cp_w; p1 = cp_w + push["travel"]*tdir; plink = push["link"].replace(PP.HAND + "_", "")
        ev += [("via", (via, Rp), (via, Rp), vp, 1.8, None), ("approach", (via, Rp), (p0 + 0.06*up, Rp), vp, 1.5, None), ("push_down", (p0 + 0.06*up, Rp), (p0, Rp), vp, 0.8, None),
               ("slide", (p0, Rp), (p1, Rp), vp, max(1.0, push["travel"]/0.03), "push"), ("push_up", (p1, Rp), (p1 + 0.05*up, Rp), vp, 0.6, None),
               ("pre", (p1 + 0.05*up, Rp), (c_g - clear*appr, node["R"]), vo, 1.5, None), ("pre2", (c_g - clear*appr, node["R"]), (c_g - 0.04*appr, node["R"]), vo, max(0.6, (clear - 0.04)/0.08), None)]
    else:
        ev += [("via", (via, node["R"]), (via, node["R"]), vo, 1.8, None), ("approach", (via, node["R"]), (c_g - clear*appr, node["R"]), vo, 1.5, None),
               ("pre", (c_g - clear*appr, node["R"]), (c_g - 0.04*appr, node["R"]), vo, max(0.6, (clear - 0.04)/0.08), None)]
    # the planned pad height on the object: pad midpoint minus object centre along the approach, at the node pose with the open hand
    hand.set(q_open); pad_mid_h = np.asarray(hand.to_hand(0.5*(hand.pad_world("thumb", node["e"])[0] + hand.pad_world("index", node["e"])[0])))      # hand frame
    planned_level = float((R_n @ (pad_mid_h - node["c_h"])) @ appr)                                             # + = pads beyond the grasp centre along the approach
    ev += [("descend", (c_g - 0.04*appr, node["R"]), (c_g + 0.02*appr, node["R"]), vo, 1.1, "level"), ("close", (c_g, node["R"]), (c_g, node["R"]), vc, 0.6, "pads"),
           ("lift", (c_g, node["R"]), (c_g + LIFT*up, node["R"]), vc, 1.5, None), ("hold", (c_g + LIFT*up, node["R"]), (c_g + LIFT*up, node["R"]), vc, HOLD, None),
           ("shake", (c_g + LIFT*up, node["R"]), (c_g + LIFT*up, node["R"]), vc, PP.SHAKE["T"], None), ("end", (c_g + LIFT*up, node["R"]), (c_g + LIFT*up, node["R"]), vc, 0.5, None)]
    # PLACE (2026-11-12): the support path run backwards. PLACE="dx,dy" carries the held object over a destination on the table,
    # lowers it until the object meets a support (gate "placed": the object touches something that is not the hand), opens the
    # fingers until no pad touches it (gate "free"), and retreats. The pass adds: the object rests off the hand within 2 cm of the
    # destination, upright, and the body still balanced.
    place = None
    if os.environ.get("PLACE"):
        dxy = np.array([float(v) for v in os.environ["PLACE"].split(",")] + [0.0]); place = dict(target_xy=(obj_origin_now := (d.xpos[ob] - com(o)))[:2] + dxy[:2], dxy=dxy)
        place["aim"] = (aim := aim_offset()).tolist(); c_p = c_g + dxy + aim; z_drop = -(float(c_g[2]) - TOP) - 0.04                 # the lowering aims 4 cm below the table top: the support contact ends it, not a computed height
        ev += [("carry", (c_g + LIFT*up, node["R"]), (c_p + LIFT*up, node["R"]), vc, 2.0, "arrived"),
               ("lower", (c_p + LIFT*up, node["R"]), (c_p + z_drop*up, node["R"]), vc, max(1.5, (LIFT - z_drop)/0.08), "placed"),
               ("open", ("hold_pose", None), ("hold_pose", None), vo, 0.8, "free"), ("retreat", ("hold_pose", None), (("up", LIFT), None), vo, 1.2, None), ("settle", ("hold_pose", None), ("hold_pose", None), vo, 1.0, None)]
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(PP.HAND) or b == hb}
    # the via pose is solved once from the reach solution (continuity: the pre-grasp first, then the via from it); the first
    # event blends to it in joint space; every later solve is seeded from the previous target so the arm stays on one branch
    def solve(pose, seed_q, c_loc, iters=600):
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = seed_q
        for n_, qa_ in zip(PP.FJ, fq): dk.qpos[qa_] = vo[PP.FJ.index(n_)]
        e = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_loc, pose[0], pose[1], iters=iters); return dk.qpos[arm_q].copy(), e
    first = ev[0]; q_seed0 = q_arm_push if push is not None else node["q_arm"]; c_loc0 = cp_h if push is not None else node["c_h"]
    q_end0, e_end = solve(ev[1][2], q_seed0, c_loc0); q_arm0 = d.qpos[arm_q].copy()          # the end of the approach, solved from the reach solution
    # the first move is a joint-space blend from rest to the via solution: the via is raised until the blend's swept hand
    # clears the object (and the table) by 1 cm, checked on 25 samples of the blend
    # the first move: a collision-free joint-space route from the resting arm to the approach-start solution (on the reach
    # solution's branch), planned by RRT-Connect with the hand's vertices kept 1 cm off the object and out of the table slab
    from engine.hook_grasp import rrt_route
    p_first = ev[1][2][0].copy(); R_first = ev[1][2][1]; q_arm0 = d.qpos[arm_q].copy()
    def on_table(Pw): return route_on_table(Pw)          # the nominal top, or with WIDE_TABLE_TRUE=1 the tops this scene built
    org_now = d.xpos[ob] - com(o); dkv = mujoco.MjData(m); dkv.qpos[:] = d.qpos
    for n_, qa_ in zip(PP.FJ, fq): dkv.qpos[qa_] = vo[PP.FJ.index(n_)]
    # every other free body on the table is an obstacle to the first move too (night 2026-11-13: the route to a cube swept a second cube
    # off the table): boxes from the scene's extras, at their poses now, with a 1 cm margin
    extras_now = []
    for b in range(m.nbody):
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if bn.startswith("extra_"):
            gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b]
            if gs: extras_now.append((d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy(), np.asarray(m.geom_size[gs[0]])[:3] + 0.01))
    def in_extra(Pw_):
        for pe, Re, he in extras_now:
            loc = (Pw_ - pe) @ Re
            if (np.abs(loc) <= he).all(axis=1).any(): return True
        return False
    def valid(qv):
        dkv.qpos[arm_q] = qv; hand.d.qpos[:] = dkv.qpos; mujoco.mj_kinematics(m, hand.d); mujoco.mj_comPos(m, hand.d)
        Rh_ = hand.d.xmat[hb].reshape(3, 3); ph_ = hand.d.xpos[hb]
        for Vk in hand.verts_hand(stride=8).values():
            Pw_ = ph_ + Vk @ Rh_.T
            if (inside(o, Pw_ - org_now, 0.01) | on_table(Pw_)).any() or in_extra(Pw_): return False
        return True
    route = rrt_route(valid, q_arm0, q_end0, lo, hi, seed=seed, step=0.25, res=0.05, max_iter=3000, n_short=60)
    if route is None: route = [q_arm0, q_end0]; via_mode = "direct (no clear route found)"
    else: via_mode = f"rrt {len(route)} waypoints"
    seg = np.array([np.abs(route[i + 1] - route[i]).max() for i in range(len(route) - 1)]); cum = np.concatenate([[0.0], np.cumsum(seg)]); T_via = max(1.5, float(cum[-1])/0.8)
    def route_q(a_):
        x_ = a_*cum[-1]; i_ = min(int(np.searchsorted(cum, x_, side="right")) - 1, len(route) - 2); w_ = 0.0 if seg[i_] < 1e-9 else (x_ - cum[i_])/seg[i_]
        return route[i_] + w_*(route[i_ + 1] - route[i_])
    q_via = q_end0; ev[0] = ("via", (p_first, R_first), (p_first, R_first), ev[0][3], T_via, None); ev[1] = (ev[1][0], (p_first, R_first), ev[1][2], ev[1][3], 0.5, None)
    if verbose: print(f"via: {via_mode}, {T_via:.1f} s, approach end {1000*e_end[0]:.1f} mm", flush=True)
    pads = {CONTACT_LINK[f].replace(PP.HAND + "_", "") for f in (["thumb", "index"] + (["middle"] if gt == "tripod" else []))}
    og_set = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == ob}; tbl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    fl = S["floor"]; feet = S["foot_geoms"]; tb = bid(PP._G1H.attitude_body); wp = PP.ARM.index(PP.side("right_wrist_pitch_joint"))
    def touching(forces=False):
        hl = set(); on_tbl = False; fN = {}
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.geom1 in og_set or c.geom2 in og_set:
                oth = c.geom2 if c.geom1 in og_set else c.geom1
                if oth == tbl: on_tbl = True
                elif int(m.geom_bodyid[oth]) in hand_bodies:
                    lk = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])).replace(PP.HAND + "_", ""); hl.add(lk)
                    if forces: fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fN[lk] = round(fN.get(lk, 0.0) + float(fv[0]), 2)
        return (hl, on_tbl, fN) if forces else (hl, on_tbl)
    def touching_any():
        bs = set()
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.geom1 in og_set or c.geom2 in og_set: bs.add(int(m.geom_bodyid[c.geom2 if c.geom1 in og_set else c.geom1]))
        return bs
    smooth = lambda x: (lambda y: y*y*(3 - 2*y))(float(np.clip(x, 0, 1)))
    alpha = dt/(PP.LAG + dt); tgt_f = None; tg = np.array(d.ctrl); fz_prev = 1e3
    q_arm_t = q_via.copy(); qf_t = d.qpos[fq].copy(); qf0 = qf_t.copy()
    k = 0; tv = 0.0; wait = 0.0; t = 0.0; last_ik = -1.0; sag = np.zeros(3); trace = []; events = []; stats = dict(nonfoot=False, upright_min=1.0, obj_table_after_lift=False)
    ref_rel = None; rel0 = None; slip = 0.0; z0 = float(d.xpos[ob][2]); z_lift = None; obj0 = d.xpos[ob].copy(); hand0 = None; fail = None; rec = []; p_hold = None; hl_lift = set(); tbl_lift = False; tbl_after_lift_pre = False; lat_acc = np.zeros(3); cmd_f = None
    t_shake0 = None; ok_gate = True; s = 0
    while k < len(ev):
        nm, (pa, Ra), (pb, Rb), vf, T, gate = ev[k]
        hl, on_tbl = touching()
        # ---- the gate: the event advances only while its declared contact holds
        # the slide's gate is the object's progress (a 0.06 N push flickers in and out of contact): after 1 cm of hand travel the
        # object must have followed at least half of it, and at the end it must sit within 3 mm of the planned overhang
        if gate == "push":
            need = True
            if hand0 is not None:
                moved_h = float((d.xpos[hb] - hand0) @ tdir); moved_o = float((d.xpos[ob] - obj0) @ tdir)
                if moved_h > 0.01 and moved_o < 0.5*moved_h: fail = f"push lost the object: hand {1000*moved_h:.0f} mm, object {1000*moved_o:.0f} mm"; break
        elif gate == "pads": need = pads <= hl or tv < T          # the close may finish; it is complete only when both pads touch
        elif gate == "placed": need = True                          # the lowering ends the moment the object meets its support
        elif gate == "level":                                        # the descent ends when the pads reach their planned height on the object as it is
            need = True; hand.d.qpos[:] = d.qpos; mujoco.mj_kinematics(m, hand.d); mujoco.mj_comPos(m, hand.d)
            pm_ = 0.5*(hand.pad_world("thumb", node["e"])[0] + hand.pad_world("index", node["e"])[0]); level_now = float((pm_ - d.xpos[ob]) @ appr)
            # lateral alignment (2026-11-13): the pads' midpoint is steered onto the object's centre line as it is perceived, perpendicular to the
            # approach; the descent may stop at its level only once that offset is under 3 mm (the hand sat 6-8 mm off at the workspace edge)
            lat_v = (d.xpos[ob] - pm_); lat_v = lat_v - float(lat_v @ appr)*appr; lat_err = float(np.linalg.norm(lat_v))
            if LAT_ALIGN: lat_acc[:] = np.clip(lat_acc + 0.3*(dt/0.02)*lat_v, -0.015, 0.015)       # 0.3 of the error per 20 ms (the IK re-solve period)
            aligned = (not LAT_ALIGN) or lat_err < 0.003 or stats.get("lat_wait", 0.0) > GATE_MAX
            if tv > 0.3 and level_now >= planned_level and aligned:
                stats["lat_err_mm"] = round(1000*lat_err, 1); ev[k] = (nm, (pa, Ra), (d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ node["c_h"], Rb), vf, tv, gate)      # stop here: the close happens at this height (the IK adds the sag itself)
            elif tv >= T - dt and not aligned: tv = T - 2*dt; stats["lat_wait"] = stats.get("lat_wait", 0.0) + dt          # hold the descent open while the lateral error closes (bounded by GATE_MAX)
        elif gate == "arrived":                                      # the carry is complete when the hand reference has settled on its target in the plane
            c_now_ = d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ node["c_h"]; arr_err = float(np.linalg.norm((ev[k][2][0] - c_now_)[:2])); need = True
            if tv >= T + 2.0 and arr_err >= 0.005:                   # the hand cannot close the error here (reach): go on with what it has; the pass rule judges the result
                stats["carry_residual_mm"] = round(1000*arr_err, 1); arr_err = 0.0
                if verbose: print(f"  carry settled {stats['carry_residual_mm']} mm from its target after 2 s of waiting: lowering from here", flush=True)
        elif gate == "free": need = not hl or tv < T                # the open is complete only when no hand link touches the object
        else: need = True
        if nm == "slide" and hand0 is None: hand0 = d.xpos[hb].copy(); obj0 = d.xpos[ob].copy()
        if need: tv += dt; wait = 0.0
        else:
            wait += dt
            if wait > GATE_MAX: fail = f"gate failed at {nm}: declared {pads if gate == 'pads' else push['link']} touching {sorted(hl)}"; break
        done = tv >= T and (gate != "pads" or pads <= hl) and (gate != "free" or not hl) and (gate != "arrived" or arr_err < 0.005)
        if gate == "arrived" and done and "carry_end_mm" not in stats:      # record only: the hand's planar error when the carry ends (gave up: the residual)
            stats["carry_end_mm"] = stats.get("carry_residual_mm", round(1000*float(np.linalg.norm((ev[k][2][0] - c_now_)[:2])), 1))
        if gate == "level" and done and level_now < planned_level - 0.004: fail = f"descent ended {1000*(planned_level - level_now):.1f} mm above the planned pad height"; break
        if gate == "placed":
            placed_now = on_tbl or (touching_any() - hand_bodies)
            if placed_now and tv > 0.2: done = True
            elif tv >= T: fail = "lower: the object met no support"; break
        if done and gate == "push":
            short = push["travel"] - float((d.xpos[ob] - obj0) @ tdir)
            if short > 0.003: fail = f"push short by {1000*short:.0f} mm"; break
        if done:
            if nm == "descend": ref_rel = d.xpos[ob] - (d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ node["c_h"])     # object vs grasp reference before the close
            if nm == "descend":                     # the close, lift and the rest start from where the descent actually stopped (height), keeping their planned travel
                dz_ = ev[k][2][0] - c_g
                for i_ in range(k + 1, len(ev)):
                    n2, (pa2, Ra2), (pb2, Rb2), vf2, T2, g2 = ev[i_]
                    if n2 in ("close",): ev[i_] = (n2, (pa2 + dz_, Ra2), (pb2 + dz_, Rb2), vf2, T2, g2)
                    elif n2 == "lift": ev[i_] = (n2, (pa2 + dz_, Ra2), (pb2, Rb2), vf2, T2, g2)
            if nm == "push_up" and push is not None:
                # aim the grasp at the object as perceived after the push (it may have shifted when the pushing finger lifted off)
                shift = (d.xpos[ob] - com(o)) - np.asarray(plan["obj_origin"]); shift[2] = 0.0
                for i_ in range(k + 1, len(ev)):
                    n2, (pa2, Ra2), (pb2, Rb2), vf2, T2, g2 = ev[i_]; ev[i_] = (n2, (pa2 + (shift if n2 != "pre" else 0.0), Ra2), (pb2 + shift, Rb2), vf2, T2, g2)
                if verbose: print(f"  re-aimed the grasp at the perceived object: shift {np.round(1000*shift, 1).tolist()} mm", flush=True)
            events.append(dict(event=nm, t=round(t, 3), touching=sorted(hl), on_table=on_tbl, z_obj_mm=round(1000*(d.xpos[ob][2] - z0), 1)))
            if verbose:
                hand.d.qpos[:] = d.qpos; mujoco.mj_kinematics(m, hand.d); mujoco.mj_comPos(m, hand.d)
                pads_rel = {f: np.round(1000*(hand.pad_world(f, node["e"])[0] - d.xpos[ob]), 1).tolist() for f in ("thumb", "index")}
                cw_now = d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ node["c_h"]
                print(f"  {t:6.2f}s {nm:9s} done  touching {sorted(hl)} table {on_tbl} z {1000*(d.xpos[ob][2] - z0):.1f} mm  pads-obj mm {pads_rel}  c_h-target mm {np.round(1000*(cw_now - p_t), 1).tolist()}", flush=True)
            k += 1; tv = 0.0; wait = 0.0
            if nm == "lift": rel0 = d.xmat[hb].reshape(3, 3).T @ (d.xpos[ob] - d.xpos[hb]); z_lift = float(d.xpos[ob][2])
            if nm == "hold": t_shake0 = t
            if nm == "end":
                hl_lift, tbl_lift = touching(); tbl_after_lift_pre = stats["obj_table_after_lift"]; rel0 = None     # the hold is judged here; the place leg follows
                if place is not None and ref_rel is not None:
                    dlt = inhand_xy(ref_rel, d.xpos[ob], d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ node["c_h"]); place["inhand_xy"] = np.round(dlt, 4).tolist()
                    if os.environ.get("PLACE_INHAND") == "1": ev[:] = shift_place_events(ev, dlt); place["inhand_applied"] = True
                pass
            continue
        if isinstance(pa, str):                      # place legs: poses relative to where the lowering stopped (resolved once, when the event starts)
            p_hold = (d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ node["c_h"]) if nm == "open" else p_hold
            pa_ = p_hold.copy(); pb_ = (p_hold + pb[1]*up) if isinstance(pb, tuple) and isinstance(pb[0], str) else p_hold.copy()
            if nm == "settle": pa_ = pb_ = p_hold + LIFT*up
            ev[k] = (nm, (pa_, node["R"]), (pb_, node["R"]), vf, T, gate); pa, pb = pa_, pb_; Ra = Rb = node["R"]      # (one fan-out run re-solved the IK in this very step with Rb still None)
        a = smooth(tv/T) if nm not in ("close", "hold", "shake", "end", "open") else 1.0
        if callable(pa): p_t, R_t = pa(a)
        else: p_t = pa + a*(pb - pa); R_t = Rb
        if nm in ("descend", "close") and LAT_ALIGN: p_t = p_t + lat_acc
        if nm == "slide" and hand0 is not None:
            # steer the push: the hand follows the object's lateral drift (perpendicular to the push, in the table plane) with a
            # 1.2 gain, so the pushing vertex stays on the object's centreline and a point push on a round rim is stabilised
            lat = np.cross(tdir, up); drift = float((d.xpos[ob] - obj0) @ lat); p_t = p_t + 1.2*drift*lat
        if nm == "close": qf_goal = vo + smooth(tv/T)*(vc - vo)
        elif nm == "open": qf_goal = vc + smooth(tv/T)*(vo - vc)
        else: qf_goal = vf
        # ---- arm IK on the body as it stands, every 0.2 s (or every 20 ms during the slide and the descent)
        if nm == "via": pass                                                   # joint-space route to the approach-start solution
        elif t - last_ik >= (0.02 if nm in ("slide", "descend", "push_down", "lower") else 0.2):
            # aim against the arm as it actually hangs: the measured error of the hand reference (servo sag under gravity,
            # the body's lean) is integrated into the commanded target, capped at 2 cm, outside the contact-holding events
            c_loc_now = cp_h if (push is not None and nm in ("via", "approach", "push_down", "slide", "push_up")) else node["c_h"]
            if nm not in ("close", "hold", "shake", "end", "open", "lower") and t - last_ik >= 0.02:
                err_now = p_t - (d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ c_loc_now); sag += 0.15*err_now
                sag = np.clip(sag, -0.02, 0.02)
            dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
            dk.qpos[arm_q] = q_arm_t                                              # continuity: seed from the previous target
            for n_, qa_ in zip(PP.FJ, fq): dk.qpos[qa_] = qf_goal[PP.FJ.index(n_)]
            c_loc = cp_h if (push is not None and nm in ("via", "approach", "push_down", "slide", "push_up")) else node["c_h"]
            PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_loc, p_t + sag, R_t, iters=200); q_new = dk.qpos[arm_q].copy(); last_ik = t
            # continuity: a re-solve that jumps the arm (a branch flip near a joint limit) is refused and the previous target kept;
            # the hand then lags its reference instead of sweeping through what it just set down (night 2026-11-13: a placed cube
            # was flung 2 m by a 5 cm lateral jump of the hand during the retreat)
            if nm == "via" or float(np.abs(q_new - q_arm_t).max()) <= IK_JUMP_MAX or stats.get("ik_refused_run", 0) >= 5: q_arm_t = q_new; stats["ik_refused_run"] = 0
            else: stats["ik_jumps"] = stats.get("ik_jumps", 0) + 1; stats["ik_refused_run"] = stats.get("ik_refused_run", 0) + 1   # five refusals in a row (1 s): the flip is real, take it
        qa_cmd = route_q(smooth(tv/T)) if nm == "via" else q_arm_t.copy()
        if nm == "shake": qa_cmd[wp] += PP.SHAKE["amp"]*np.sin(2*np.pi*PP.SHAKE["f"]*tv)
        k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc:
            ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0)
        if CMD_W > 0:          # band-limit the arm command below the actuator's bandwidth: a critically damped second-order filter on the target
            if cmd_f is None: cmd_f = [qa_cmd.copy(), np.zeros_like(qa_cmd)]
            acc_ = CMD_W*CMD_W*(qa_cmd - cmd_f[0]) - 2.0*CMD_W*cmd_f[1]; cmd_f[1] = cmd_f[1] + dt*acc_; cmd_f[0] = cmd_f[0] + dt*cmd_f[1]; qa_cmd = cmd_f[0].copy()
        tg[arm_a] = qa_cmd; tg[fa] = qf0 + smooth(t/1.0)*(qf_goal - qf0) if t < 1.0 else qf_goal
        for (a_, dof, qad, tau, kp, kd) in S["held"]:
            if a_ not in fa: tg[a_] = S["q_settled"][qad]
        tgt_f = tg.copy() if tgt_f is None else tgt_f; tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        BI.backemf_brake(m, d, S); mujoco.mj_step(m, d); t += dt; s += 1
        if s % 5 == 0:
            fz = 0.0
            for ci in range(d.ncon):
                c = d.contact[ci]
                if fl in (c.geom1, c.geom2):
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fz += fv[0]; oth = c.geom2 if c.geom1 == fl else c.geom1
                    if oth not in feet and int(m.body_rootid[int(m.geom_bodyid[oth])]) == int(m.body_rootid[bid(PP._G1H.root_body)]): stats["nonfoot"] = True
            fz_prev = fz; stats["upright_min"] = min(stats["upright_min"], float(d.xmat[tb][8]))
            if rel0 is not None:
                rel = d.xmat[hb].reshape(3, 3).T @ (d.xpos[ob] - d.xpos[hb]); slip = max(slip, float(np.linalg.norm(rel - rel0)))
                if touching()[1]: stats["obj_table_after_lift"] = True
        if record is not None and s % 10 == 0: rec.append(d.qpos.copy())
        if TRACE and s % int(round(0.1/dt)) == 0:
            cw_now = d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ (cp_h if (push is not None and nm in ("via", "approach", "push_down", "slide", "push_up")) else node["c_h"])
            fN_ = touching(True)[2]; sat_ = {n_.replace(PP.HAND + "_", "").replace("_joint", ""): round(float(abs(d.actuator_force[a_])/m.actuator_forcerange[a_][1]), 2) for n_, a_ in zip(PP.FJ, fa) if abs(d.actuator_force[a_]) > 0.9*m.actuator_forcerange[a_][1]}
            hand.d.qpos[:] = d.qpos; hand.d.qpos[arm_q] = qa_cmd; mujoco.mj_kinematics(m, hand.d)       # where the COMMANDED arm would put the hand reference
            cw_cmd = hand.d.xpos[hb] + hand.d.xmat[hb].reshape(3, 3) @ node["c_h"]; arm_err = float(np.abs(d.qpos[arm_q] - qa_cmd).max())
            jw = int(np.argmax(np.abs(d.qpos[arm_q] - qa_cmd))); arm_b = {int(m.jnt_bodyid[jid(n_)]) for n_ in PP.ARM} | {b_ for b_ in range(m.nbody) if _under(m, b_, hb)}
            arm_c = sorted({mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g1 if int(m.geom_bodyid[g1]) in arm_b else g2])) + "~" + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g2 if int(m.geom_bodyid[g1]) in arm_b else g1])) or "world")
                            for g1, g2 in ((d.contact[i].geom1, d.contact[i].geom2) for i in range(d.ncon)) if int(m.geom_bodyid[g1]) in arm_b or int(m.geom_bodyid[g2]) in arm_b})
            print(f"    trace-arm t {t:5.2f} worst {PP.ARM[jw]} q {d.qpos[arm_q][jw]:.3f} cmd {qa_cmd[jw]:.3f} range {np.round(m.jnt_range[jid(PP.ARM[jw])], 3).tolist()} tau {d.actuator_force[arm_a[jw]]:.1f}/{m.actuator_forcerange[arm_a[jw]][1]:.1f} arm_contacts {arm_c}", flush=True)
            print(f"    trace t {t:5.2f} {nm:9s} obj {np.round(d.xpos[ob], 3).tolist()} hand_ref {np.round(cw_now, 3).tolist()} cmd_ref {np.round(cw_cmd, 3).tolist()} arm_err {arm_err:.3f} target {np.round(p_t, 3).tolist()} fN {fN_} saturated {sat_} fq {np.round(d.qpos[fq], 2).tolist()}", flush=True)
        if t > 60: fail = "timeout"; break
    hl, on_tbl = touching(); in_hand = bool(pads & hl) and not on_tbl; lift = (z_lift - z0) if z_lift is not None else 0.0
    balanced = (not stats["nonfoot"]) and stats["upright_min"] > 0.85
    if place is not None:
        in_hand = bool(pads & hl_lift) and not tbl_lift; stats["obj_table_after_lift"] = tbl_after_lift_pre
        err_xy = float(np.linalg.norm((d.xpos[ob] - com(o))[:2] - place["target_xy"])); up_obj = float(d.xmat[ob].reshape(3, 3)[2, 2])
        place.update(err_xy=round(err_xy, 4), upright=round(up_obj, 3), on_support=bool(on_tbl or (touching_any() - hand_bodies)), hand_free=not hl, target_xy=place["target_xy"].tolist(), dxy=place["dxy"].tolist(),
                     res_xy=np.round((d.xpos[ob] - com(o))[:2] - place["target_xy"], 4).tolist())                   # signed obj - destination (the aim bias is measured from this)
        placed_ok = fail is None and place["on_support"] and place["hand_free"] and err_xy < 0.02 and up_obj > 0.985
    ok = fail is None and in_hand and lift >= LIFT - 0.01 and slip < SLIP_MAX and balanced and not stats["obj_table_after_lift"] and (place is None or placed_ok)
    reasons = ([fail] if fail else []) + [r for r, bad in (("dropped", not in_hand), ("lift<9cm", lift < LIFT - 0.01), ("slip>=5mm", slip >= SLIP_MAX), ("balance", not balanced), ("on_table_after_lift", stats["obj_table_after_lift"])) if bad]
    if place is not None: reasons += [r for r, bad in (("not_on_support", not place["on_support"]), ("hand_not_free", not place["hand_free"]), ("place_err>=2cm", place["err_xy"] >= 0.02), ("tipped", place["upright"] <= 0.985)) if bad]
    world = {}
    for b in range(m.nbody):
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if bn == "obj" or bn.startswith("extra_"):
            Rb = d.xmat[b].reshape(3, 3)
            world[bn] = dict(pos=np.round(d.xpos[b], 4).tolist(), up=round(float(Rb[2, 2]), 3), yaw_deg=round(float(np.degrees(np.arctan2(Rb[1, 0], Rb[0, 0]))), 2))
    res = dict(ok=ok, reasons=reasons, lift=round(lift, 4), slip=round(slip, 4), t_end=round(t, 2), events=events, ik_jumps=stats.get("ik_jumps", 0), world=world, carry_residual_mm=stats.get("carry_residual_mm"), carry_end_mm=stats.get("carry_end_mm"), lat_err_mm=stats.get("lat_err_mm"), touching_end=sorted(hl), upright_min=round(stats["upright_min"], 3), node=dict(pair=node["pair"], sgn=node["sgn"], s=node["s"], yaw_turn_deg=round(float(np.degrees(node.get("yaw_turn", 0.0))), 1), **({"path_check": path_chk} if half else {})), reach=reach, dt=dt, seed=seed, place=place)
    if record is not None: np.savez_compressed(record, qpos=np.array(rec), dt=dt*10, name=name); mujoco.mj_saveModel(m, record[:-4] + ".mjb", None); res["record"] = record
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]; names = sys.argv[2:]
    if cmd == "plan":
        os.makedirs(OUT, exist_ok=True); res = {}
        for nm in names:
            print(nm, flush=True); P = Planner(nm).plan(); res[nm] = P
            print("  ->", "FEASIBLE" if P["feasible"] else "INFEASIBLE", {k: v for k, v in P.items() if k in ("grasp_type", "overhang_mm", "direct", "reason")})
            for ev in P.get("path", []): print("     ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev.items()})
        json.dump(res, open(f"{OUT}/object_path_plans.json", "w"), indent=1, default=float)
    elif cmd == "ik":             # ik <name>: reach check vs the in-loop seeded solve for the grasp node, on the settled body
        from engine import precision_pinch_edge as PE
        nm = names[0]; P = load_plan(nm); S = PP.plant(nm, 1e-3); m = S["m"]; jid, bid = PP._ids(m); hb = bid(PP.side("right_wrist_yaw_link"))
        arm_q = [int(m.jnt_qposadr[jid(n)]) for n in PP.ARM]; arm_d = [int(m.jnt_dofadr[jid(n)]) for n in PP.ARM]
        lo = np.array([m.jnt_range[jid(n)][0] + 0.01 for n in PP.ARM]); hi = np.array([m.jnt_range[jid(n)][1] - 0.01 for n in PP.ARM])
        for cnd in P["candidates"][:3]:
            R = np.asarray(cnd["R"]); c_w = np.asarray(cnd["c_w"]); c_h = np.asarray(cnd["c_h"])
            e_p, e_r, qa, _ = PE.ik_multi(S, R, c_h, cnd["q"], c_w, n=16, seed=0)
            dk = mujoco.MjData(m); dk.qpos[:] = S["q_settled"]; dk.qpos[arm_q] = qa
            for n_, v in cnd["q"].items(): dk.qpos[int(m.jnt_qposadr[jid(n_)])] = v
            e2 = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, c_w, R, iters=200)
            dk2 = mujoco.MjData(m); dk2.qpos[:] = S["q_settled"]; dk2.qpos[arm_q] = qa; mujoco.mj_kinematics(m, dk2)
            print(cnd["pair"], cnd["sgn"], "multi", round(1000*e_p, 1), round(e_r, 3), "| seeded 200 it", [round(1000*e2[0], 1), round(e2[1], 3)], "| q_arm", np.round(qa, 2).tolist(), "lo", np.round(lo, 2).tolist(), "hi", np.round(hi, 2).tolist(), flush=True)
    elif cmd == "run":            # run <name> <dt> [seed] [record.npz]: plan, then execute on a fresh plant
        nm, dt = names[0], float(names[1]); seed = int(names[2]) if len(names) > 2 else 0; rec = names[3] if len(names) > 3 else None
        P = load_plan(nm); print("plan:", {k: v for k, v in P.items() if k in ("feasible", "grasp_type", "overhang_mm", "direct", "reason")}, flush=True)
        if not P["feasible"]: sys.exit(1)
        for e in P["path"]: print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if k != "supports"}, flush=True)
        r = execute(nm, P, dt=dt, seed=seed, record=rec); print("OBJECT_PATH", json.dumps(r, default=float), flush=True)
