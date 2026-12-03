"""HOOK GRASP (2026-10-26): a contact class for objects with a closed loop (a handle), for the stock G1 + Dex3 right hand.

The pinch/tripod construction (precision_pinch, named construction pinch_v2) cannot take the held-out mug: no pinch fits
between handle and body, and the index strikes the body on the way down. This module adds a HOOK, derived from geometry:

  object parts + declared feature  ->  detect_loop: is there a free window between the feature (bar) and the body, bounded
  above by a member that spans the gap (something to hang on), and does the window take a finger cross-section measured
  from the hand's collision meshes?  ->  plan: the window finger is the lower of index/middle with its DISTAL phalanx
  through the window, perpendicular to the loop plane (the proximal phalanx is thicker than any window it could enter);
  its flexion direction faces the object's centre of mass, so the tipping moment of the hanging object presses the body
  into the finger's flexion (the side the finger servo can resist); the partner finger rides above the object top.
  ->  approach: above a retreat point behind the loop plane, vertical descent to the window height, straight-line
  insertion along the through-direction (Cartesian waypoints, arm IK re-solved on the body as it stands, as pinch_v2)
  ->  lift: the member above the window lands on the finger (normal-force load path, no friction needed for the weight)
  ->  curl: the window finger's proximal joint flexes toward the centre of mass at its declared rating once the object
  is off the table, pressing the body wall below the hang point (the anti-tipping couple) ->  hold, shake, same gates.

Nothing in here names an object. Frozen hardware: masses, ratings, contact constants and the pinch plan are untouched
(precision_pinch is imported, never modified). The insertion direction (+t / -t), which finger enters, and the partner
finger's posture are chosen per object from the full-hand clearance at the inserted pose and the arm IK residual.

usage: python -m engine.hook_grasp predict | smoke [cond] [dt] | dev [tag] | heldout | check"""
import sys, os, json, time, resource, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "hook_grasp")

# Construction constants (one set for every object; none is an object dimension).
C_MIN = 0.002        # least clearance per side between a hand link and the object at the planned pose (m)
C_AX = 0.004         # axial clearance between the proximal phalanx end and the loop's entrance face (m)
C_RET = 0.005        # retreat beyond the entrance face before insertion (m)
MIN_OVERHANG = 0.008  # distal phalanx that must stick out beyond the exit face to hang on (m)
PRESS = 0.004        # curl command beyond contact on the flexion side (m at the window), torque capped at the rating
HANG_EXTRA = 0.010   # hand lift beyond LIFT + the slack above the finger: allowance for the hang to settle (m)
C_SELF = 0.010       # least clearance between the arm/hand and the robot's own trunk/leg at the planned poses (m): the trunk sways
                     # with the balance controller and the arm servo tracks to a few mm (2 mm put the upper arm on the torso in a smoke run)
FINGERS = ("index", "middle")
TRACE = os.environ.get("HOOK_TRACE") == "1"      # diagnostics only (no effect on the controller)


# ------------------------------------------------------------------------------------------------ hand geometry
def hand_geometry(m=None):
    """Numbers (mm) measured from the stock Dex3 collision meshes, fingers straight (all finger joints 0), hand frame.
    The fingers point along hand +x, flex about hand z toward hand +y; index at hand z > 0, middle at z < 0."""
    from engine import precision_pinch as PP, world as W
    m = m or mujoco.MjModel.from_xml_path(W.BASE["G1H"])
    h = PP.Hand(m); h.set({n: 0.0 for n in PP.FJ}); V = {k: 1000*v for k, v in h.verts_hand(stride=1).items()}; jid, bid = PP._ids(m)   # mm
    def anchor(n):
        b = int(m.jnt_bodyid[jid(n)]); return 1000*h.to_hand(h.d.xpos[b] + h.d.xmat[b].reshape(3, 3) @ m.jnt_pos[jid(n)])
    out = dict(fingers={}, rating={n: float(m.jnt_actfrcrange[jid(n)][1]) for n in PP.FJ})
    for f in FINGERS:
        P0, P1 = V[f"right_hand_{f}_0_link"], V[f"right_hand_{f}_1_link"]
        out["fingers"][f] = dict(
            j0_x=float(anchor(f"right_hand_{f}_0_joint")[0]), j1_x=float(anchor(f"right_hand_{f}_1_joint")[0]),
            prox_end_x=float(P0[:, 0].max()), prox_thick=float(np.ptp(P0[:, 1])), prox_width=float(np.ptp(P0[:, 2])),
            tip_x=float(P1[:, 0].max()), z_c=float(0.5*(P1[:, 2].min() + P1[:, 2].max())),
            z_inner=float(P1[:, 2].min() if f == "index" else P1[:, 2].max()),        # the edge facing the other finger
            distal=P1.tolist())
    # every other hand body: extent toward the window finger's side, relative to the window finger centre (palm/thumb)
    others = {k: v for k, v in V.items() if not any(k.startswith(f"right_hand_{f}") for f in FINGERS)}
    out["others_zmax"] = float(max(v[:, 2].max() for v in others.values()))
    out["others_zmin"] = float(min(v[:, 2].min() for v in others.values()))
    # thumb reach along the finger axis over its joint ranges (can it brace on the loop?)
    best = -1.0; th = [n for n in PP.FJ if "thumb" in n]
    for a in np.linspace(*h.rng[th[0]], 5):
        for b in np.linspace(*h.rng[th[1]], 5):
            for c in np.linspace(*h.rng[th[2]], 5):
                h.set({th[0]: a, th[1]: b, th[2]: c}); Vt = h.verts_hand(stride=20)
                best = max(best, 1000*float(max(Vt[k][:, 0].max() for k in Vt if "thumb" in k)))
    h.set({n: 0.0 for n in PP.FJ}); out["thumb_reach_x"] = best
    return out


def _distal_slice(hg, f, x0, x1):
    P = np.asarray(hg["fingers"][f]["distal"]); s = P[(P[:, 0] >= x0) & (P[:, 0] <= x1)]
    if len(s) == 0: return None
    return dict(thick=float(np.ptp(s[:, 1])), width=float(np.ptp(s[:, 2])), y_c=float(0.5*(s[:, 1].min() + s[:, 1].max())),
                y0=float(s[:, 1].min()), y1=float(s[:, 1].max()), z0=float(s[:, 2].min()), z1=float(s[:, 2].max()))


# ------------------------------------------------------------------------------------------------ object geometry
def _half(pt):
    k, s = pt["kind"], pt["size"]
    if k == "box": return np.array(s[:3], float)
    if k == "cylinder": return np.array([s[0], s[0], s[1]], float)
    if k == "sphere": return np.array([s[0]]*3, float)
    if k == "capsule": return np.array([s[0], s[0], s[1] + s[0]], float)
    raise ValueError(f"unknown part kind {k}")


def _support(pt, n):
    """Extent of a part along the horizontal unit vector n (object frame), from the object origin."""
    c = np.asarray(pt.get("pos", (0, 0, 0)), float)
    if pt["kind"] in ("cylinder", "sphere", "capsule"): return float(c[:2] @ n) + float(pt["size"][0])
    h = _half(pt); return float(c[:2] @ n) + abs(n[0])*h[0] + abs(n[1])*h[1]


def _interval(pt, axis):
    c = np.asarray(pt.get("pos", (0, 0, 0)), float); h = _half(pt)
    r = abs(axis[0])*h[0] + abs(axis[1])*h[1]; s = float(c[:2] @ axis); return s - r, s + r


def detect_loop(obj, hand):
    """Is there a graspable loop?  obj: description with 'parts' (kind, size, pos in the object frame, mass) and 'feature'
    (xy, half, bottom, top above the table) and 'h' (height on the table). hand: hand_geometry() dict (or a precision_pinch
    Hand, measured on the fly). Returns supported, reason, and every margin in mm."""
    if not isinstance(hand, dict): hand = hand_geometry(hand.m)
    r = dict(supported=False, reason=None)
    parts, ft = obj.get("parts"), obj.get("feature")
    if not parts or not ft or len(parts) < 2:
        r["reason"] = "no loop: the object declares no parts/feature (a single primitive has no opening)"; return r
    hz0 = 0.5*float(obj["h"])                                       # object origin height above the table
    body = max(parts, key=lambda p: float(p.get("mass", 0.0)))
    fxy = np.array(ft["xy"], float); bxy = np.array(body.get("pos", (0, 0, 0))[:2], float); v = fxy - bxy
    if np.linalg.norm(v) < 1e-6:
        r["reason"] = "no loop: the feature sits on the body axis"; return r
    n = v/np.linalg.norm(v); t = np.array([-n[1], n[0]])           # n: body -> feature (horizontal), t: through the loop
    fh = np.array(ft["half"], float)
    h_n = abs(n[0])*fh[0] + abs(n[1])*fh[1]; h_t = abs(t[0])*fh[0] + abs(t[1])*fh[1]
    s_in = float(fxy @ n) - h_n; s_body = _support(body, n); gap = s_in - s_body
    t_c = float(fxy @ t); depth = 2*h_t
    r.update(n=n.tolist(), t=t.tolist(), gap_mm=round(1000*gap, 2), depth_mm=round(1000*depth, 2))
    if gap <= 0:
        r["reason"] = f"no loop: no opening between feature and body (gap {1000*gap:.1f} mm)"; return r
    # members crossing the column between body and feature (in n and t), as z intervals above the table
    occ = []
    for p in parts:
        if p is body: continue
        c = np.asarray(p.get("pos", (0, 0, 0)), float)
        if p["kind"] == "box" and np.allclose(c[:2], fxy, atol=1e-4) and np.allclose(p["size"][:2], fh[:2], atol=1e-4): continue  # the bar
        a0, a1 = _interval(p, n); b0, b1 = _interval(p, t)
        if min(a1, s_in) - max(a0, s_body) > 1e-6 and min(b1, t_c + h_t) - max(b0, t_c - h_t) > 1e-6:
            hz = _half(p)[2]; occ.append(dict(z0=c[2] + hz0 - hz, z1=c[2] + hz0 + hz, spans=bool(a0 <= s_body + 5e-4 and a1 >= s_in - 5e-4)))
    lo, hi = float(ft["bottom"]), float(ft["top"]); free = [[lo, hi]]
    for o_ in occ:
        nxt = []
        for a, b in free:
            if o_["z1"] <= a or o_["z0"] >= b: nxt.append([a, b]); continue
            if o_["z0"] > a: nxt.append([a, o_["z0"]])
            if o_["z1"] < b: nxt.append([o_["z1"], b])
        free = nxt
    if not free:
        r["reason"] = "no loop: the gap behind the feature is filled"; return r
    a, b = max(free, key=lambda ab: ab[1] - ab[0]); H = b - a
    top = [o_ for o_ in occ if abs(o_["z0"] - b) < 1e-4]; bot = [o_ for o_ in occ if abs(o_["z1"] - a) < 1e-4]
    r.update(opening_mm=[round(1000*a, 2), round(1000*b, 2)], opening_h_mm=round(1000*H, 2))
    if not top or not any(o_["spans"] for o_ in top):
        r["reason"] = "no loop: the opening has no member above it spanning feature to body (nothing for a hook to bear on)"; return r
    # finger: lower of index/middle, distal phalanx through the window just past the proximal end
    best = None
    for f in FINGERS:
        F = hand["fingers"][f]                                       # hand-frame lengths in mm
        x0 = F["prox_end_x"] + 1000*C_AX; x1 = x0 + 1000*depth
        sl = _distal_slice(hand, f, x0, x1)
        if sl is None: continue
        over = F["tip_x"] - x1
        if best is None or sl["thick"] < best[1]["thick"]: best = (f, sl, x0, x1, over)
    f, sl, x0, x1, over = best; F = hand["fingers"][f]
    thick, width = sl["thick"]/1000, sl["width"]/1000
    rad = 0.5*(gap - thick); r.update(finger_thick_mm=round(sl["thick"], 2), finger_width_mm=round(sl["width"], 2), radial_margin_mm=round(1000*rad, 2),
                                     prox_thick_mm=round(F["prox_thick"], 2), overhang_mm=round(over, 2))
    if rad < C_MIN:
        r["reason"] = f"opening narrower than the finger: gap {1000*gap:.1f} mm < distal phalanx {sl['thick']:.1f} mm + 2 x {1000*C_MIN:.0f} mm"; return r
    if H < width + 2*C_MIN:
        r["reason"] = f"opening shorter than the finger: {1000*H:.1f} mm < {sl['width']:.1f} mm + 2 x {1000*C_MIN:.0f} mm"; return r
    if over < 1000*MIN_OVERHANG:
        r["reason"] = f"loop too deep: distal phalanx overhang {over:.1f} mm < {1000*MIN_OVERHANG:.0f} mm"; return r
    # window-finger centre height z_f: clear the members below/above, the partner finger over the object top, the rest of
    # the hand over the table; the best z_f maximises the least of these clearances
    obj_top = max(float(np.asarray(p.get("pos", (0, 0, 0)))[2]) + hz0 + _half(p)[2] for p in parts)
    zc = abs(F["z_c"]); partner_off = abs(F["z_c"] - hand["fingers"][[g for g in FINGERS if g != f][0]]["z_inner"])/1000
    sgn = 1.0 if F["z_c"] > 0 else -1.0
    other_below = ((hand["others_zmax"] if sgn > 0 else -hand["others_zmin"]) - zc)/1000   # palm/thumb reach below the finger centre
    lo1 = a + width/2 + C_MIN; hi1 = b - width/2 - C_MIN; lo2 = obj_top + C_MIN - partner_off; lo3 = C_MIN + other_below
    L = max(lo1, lo2, lo3)
    r.update(obj_top_mm=round(1000*obj_top, 2), partner_off_mm=round(1000*partner_off, 2))
    if L > hi1:
        why = "the partner finger cannot clear the object top" if lo2 >= max(lo1, lo3) else ("the palm cannot clear the table" if lo3 >= lo1 else "opening")
        r["reason"] = f"no window-finger height: {why} ({1000*(L - hi1):.1f} mm short)"; return r
    z_f = 0.5*(L + hi1)
    margins = dict(below_mm=1000*(z_f - width/2 - a), above_mm=1000*(b - z_f - width/2), partner_over_top_mm=1000*(z_f + partner_off - obj_top),
                   hand_over_table_mm=1000*(z_f - other_below), radial_mm=1000*rad)
    r.update({k: round(v, 2) for k, v in margins.items()})
    bind = min(margins, key=margins.get); r["binding"] = bind; r["binding_mm"] = round(margins[bind], 2)
    # load path: the member above lands on the finger; tipping moment of the centre of mass about the hang line
    mt = sum(float(p.get("mass", 0.0)) for p in parts); com = sum(float(p.get("mass", 0.0))*np.asarray(p.get("pos", (0, 0, 0)), float) for p in parts)/max(mt, 1e-9)
    s_f = s_body + gap/2; d_com = s_f - float(com[:2] @ n)                     # >0: the centre of mass is on the body side
    flex_n = -np.sign(d_com) if abs(d_com) > 1e-6 else -1.0                   # flexion faces the centre of mass (along n)
    lever0 = (0.5*(x0 + x1) - F["j0_x"])/1000; cap = hand["rating"][f"right_hand_{f}_0_joint"]/lever0
    M = mt*9.80665*abs(d_com); Freq = M/(width/2)
    r.update(supported=True, reason="loop", finger=f, z_f_mm=round(1000*z_f, 2), z_f=z_f, s_f=s_f, t_c=t_c, x_win=0.5*(x0 + x1)/1000,
             y_c=sl["y_c"]/1000, z_c=F["z_c"]/1000, flex_n=float(flex_n), slack_above_mm=round(margins["above_mm"], 2),
             com_offset_mm=round(1000*d_com, 2), tip_moment_Nm=round(M, 4), press_req_N=round(Freq, 2), press_cap_N=round(cap, 2),
             press_lever_mm=round(1000*lever0, 2), retreat=(F["tip_x"]/1000 - 0.5*(x0 + x1)/1000) + depth/2 + C_RET,
             thumb_reach_mm=round(hand["thumb_reach_x"], 1), thumb_can_brace=bool(hand["thumb_reach_x"] >= x0),
             mass=mt, s_body=s_body, s_in=s_in, z_lo=a, z_hi=b, h_t=h_t, x0=x0/1000, x1=x1/1000, depth=depth, rad_margin=rad)
    return r


# ------------------------------------------------------------------------------------------------ plan in the world
Q0S = (0.0, 0.8, 1.571)        # window-finger knuckle postures tried (straight, half, right angle); the distal stays straight
N_SEEDS = 8                    # arm IK multi-start (deterministic seeds)


def window_segment(hand, hg, L, f, q0):
    """The distal-phalanx segment that crosses the opening, in the hand frame, with the window finger at (q0, 0):
    centre, 8 bounding corners, axis (along the phalanx), thickness direction (flexion side), and the joint anchors."""
    from engine import precision_pinch as PP
    q = {n: 0.0 for n in PP.FJ}; b = hand.prof[f]["b"]
    hand.set(q); Rh0 = hand.d.xmat[hand.hb].reshape(3, 3).copy(); R0 = hand.d.xmat[b].reshape(3, 3).copy(); p0 = hand.to_hand(hand.d.xpos[b].copy())
    sl = _distal_slice(hg, f, 1000*L["x0"], 1000*L["x1"])
    xs, ys, zs = (L["x0"], L["x1"]), (sl["y0"]/1000, sl["y1"]/1000), (sl["z0"]/1000, sl["z1"]/1000)
    C0 = np.array([[x, y, z] for x in xs for y in ys for z in zs]); c0 = np.array([0.5*(L["x0"] + L["x1"]), sl["y_c"]/1000, 0.5*(zs[0] + zs[1])])
    q[f"right_hand_{f}_0_joint"] = q0; hand.set(q); R1 = hand.d.xmat[b].reshape(3, 3); p1 = hand.to_hand(hand.d.xpos[b].copy())
    Rr = Rh0.T @ R1 @ R0.T @ Rh0                                      # the phalanx's rotation, hand coordinates
    tr = lambda v: p1 + Rr @ (v - p0)
    F = hg["fingers"][f]
    j0 = np.array([F["j0_x"], -0.0046*1000, F["z_c"]])/1000             # j0 sits on the palm (does not move with q0)
    j1 = tr(np.array([F["j1_x"]/1000, -0.0046, F["z_c"]/1000]))
    return dict(c=tr(c0), corners=np.array([tr(v) for v in C0]), axis=Rr @ np.array([1.0, 0, 0]), thick=Rr @ np.array([0, 1.0, 0]), j0=j0, j1=j1)


def _frame(m, d, ob, L):
    from engine import precision_pinch as PP
    Ro = d.xmat[ob].reshape(3, 3); n_w = Ro @ np.array(L["n"] + [0.0]); t_w = Ro @ np.array(L["t"] + [0.0])
    return dict(p=d.xpos[ob].copy(), n=n_w, t=t_w, TOP=PP.TOP)


def contain_ik(m, dk, arm_q, lo, hi, hb, seg, L, fr, st, sn, seeds, pairs=None):
    """Arm joints that put every corner of the window segment inside the opening (C_MIN from each wall), the segment centre
    on the loop's mid-plane, with the phalanx axis near st*t and its flexion side near sn*n (soft: the tilt the opening
    tolerates is free). With `pairs` (hand geom, obstacle geom), every pair is also held C_MIN apart (full-hand clearance:
    proximal phalanges, partner finger, palm, thumb against the object parts and the table). Least squares, deterministic
    multi-start; returns (q, worst wall violation m, centre error m, least pair distance m)."""
    from scipy.optimize import least_squares
    p, n_w, t_w = fr["p"], fr["n"], fr["t"]; s_mid = L["s_body"] + 0.5*(L["s_in"] - L["s_body"]); ft = np.zeros(6)
    def walls(q):
        dk.qpos[arm_q] = q; mujoco.mj_kinematics(m, dk); Rh = dk.xmat[hb].reshape(3, 3); ph = dk.xpos[hb]
        P = ph + seg["corners"] @ Rh.T; rel = P - p; s_n = rel @ n_w; z = P[:, 2] - fr["TOP"]
        c = ph + Rh @ seg["c"]; rc = c - p
        v = np.concatenate([np.maximum(0, L["s_body"] + C_MIN - s_n), np.maximum(0, s_n - (L["s_in"] - C_MIN)),
                            np.maximum(0, L["z_lo"] + C_MIN - z), np.maximum(0, z - (L["z_hi"] - C_MIN))])
        cen = np.array([rc @ t_w - L["t_c"], rc @ n_w - s_mid, c[2] - fr["TOP"] - L["z_f"]])
        dist = np.array([mujoco.mj_geomDistance(m, dk, g1, g2, 0.05, ft) for g1, g2 in pairs]) if pairs else np.zeros(0)
        return v, cen, Rh, dist
    def res(q):
        v, cen, Rh, dist = walls(q)
        return np.concatenate([100*v, [10*cen[0], cen[1], cen[2]], 0.2*(Rh @ seg["axis"] - st*t_w), 0.2*(Rh @ seg["thick"] - sn*n_w),
                               30*np.maximum(0, C_MIN - dist)])
    best = None
    for q_s in seeds:
        sol = least_squares(res, np.clip(q_s, lo + 1e-4, hi - 1e-4), bounds=(lo, hi), max_nfev=300)
        v, cen, _, dist = walls(sol.x); dmin = float(dist.min()) if len(dist) else 1.0
        key = (float(v.max()) + abs(float(cen[0])) + max(0.0, C_MIN - dmin), sol.cost)
        if best is None or key < best[0]: best = (key, sol.x.copy(), float(v.max()), float(abs(cen[0])), dmin)
    return best[1], best[2], best[3], best[4]


def finger_targets(f, q0, partner):
    from engine import precision_pinch as PP
    q = {n: 0.0 for n in PP.FJ}; p = "middle" if f == "index" else "index"
    q[f"right_hand_{f}_0_joint"] = q0
    if partner == "curled": q[f"right_hand_{p}_0_joint"], q[f"right_hand_{p}_1_joint"] = 1.5, 1.7
    elif partner == "with": q[f"right_hand_{p}_0_joint"] = q0
    return q


# ------------------------------------------------------------------------------------------------ rollout
LIFT_T = 1.5


def _smooth(x):
    x = float(np.clip(x, 0, 1)); return x*x*(3 - 2*x)


def _path_q(m, dk, arm_q, arm_d, lo, hi, hb, c_h, pts, R, q_seed):
    from engine import precision_pinch as PP
    qs, errs = [], []; dk.qpos[arm_q] = q_seed
    for p in pts:
        e = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, np.asarray(p, float), R); qs.append(dk.qpos[arm_q].copy()); errs.append(e)
    return qs, errs


def _ik_soft(m, dk, arm_q, arm_d, lo, hi, hb, c_local, p_star, R_star, wr=0.05, iters=400):
    """precision_pinch.arm_ik with a lighter orientation weight (the lift may re-orient the hand; the position is the target)."""
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
        R = dk.xmat[hb].reshape(3, 3); p = dk.xpos[hb] + R @ c_local; e_p = p_star - p; e_r = _vee(R_star, R)
        mujoco.mj_jac(m, dk, jp, jr, p, hb); Jm = np.vstack([jp[:, arm_d], wr*jr[:, arm_d]]); e = np.concatenate([e_p, wr*e_r])
        dk.qpos[arm_q] = np.clip(dk.qpos[arm_q] + 0.6*np.linalg.solve(Jm.T @ Jm + 1e-4*np.eye(len(arm_d)), Jm.T @ e), lo, hi)
        if np.linalg.norm(e_p) < 3e-4: break
    mujoco.mj_kinematics(m, dk); R = dk.xmat[hb].reshape(3, 3)
    return float(np.linalg.norm(p_star - dk.xpos[hb] - R @ c_local)), float(np.linalg.norm(_vee(R_star, R)))


ROUTE_MARGIN = 0.001   # least clearance along the approach route (m): the plan's own feasibility floor, 0.5 x C_MIN


def rrt_route(valid, q_start, q_goal, lo, hi, seed=0, step=0.25, res=0.04, max_iter=4000, n_short=80):
    """Deterministic RRT-Connect in arm joint space (valid(q) -> bool), then random shortcutting. Returns waypoints or None."""
    rng = np.random.default_rng(seed)
    def edge_ok(a, b):
        n = max(2, int(np.ceil(np.max(np.abs(b - a))/res)) + 1)
        return all(valid(a + s_*(b - a)) for s_ in np.linspace(0, 1, n)[1:])
    if not (valid(q_start) and valid(q_goal)): return None
    if edge_ok(q_start, q_goal): return [q_start, q_goal]
    A = [(q_start, -1)]; B = [(q_goal, -1)]
    def nearest(T, q): return int(np.argmin([np.linalg.norm(x[0] - q) for x in T]))
    def extend(T, q):
        k = nearest(T, q); qn = T[k][0]; dq = q - qn; dn = np.linalg.norm(dq)
        qnew = q if dn <= step else qn + dq*(step/dn)
        if edge_ok(qn, qnew): T.append((qnew, k)); return len(T) - 1
        return None
    def path(T, k):
        out = []
        while k >= 0: out.append(T[k][0]); k = T[k][1]
        return out
    for it in range(max_iter):
        q_r = rng.uniform(lo, hi) if rng.random() > 0.1 else B[0][0]
        ka = extend(A, q_r)
        if ka is not None:
            qa = A[ka][0]
            while True:     # connect B toward qa
                kb = extend(B, qa)
                if kb is None: break
                if np.linalg.norm(B[kb][0] - qa) < 1e-9:
                    pa, pb = path(A, ka), path(B, kb)        # node -> root of each tree
                    W = pa[::-1] + pb[1:] if A[0][0] is q_start else pb[::-1] + pa[1:]   # start -> node -> goal
                    assert np.allclose(W[0], q_start) and np.allclose(W[-1], q_goal)
                    for _ in range(n_short):    # shortcut
                        if len(W) < 3: break
                        i_, j_ = sorted(rng.choice(len(W), 2, replace=False))
                        if j_ - i_ > 1 and edge_ok(W[i_], W[j_]): W = W[:i_ + 1] + W[j_:]
                    return W
        A, B = B, A
    return None


def _interp(qs, s):
    """Piecewise-linear joint path through Cartesian waypoints, s in [0, 1]."""
    k = len(qs) - 1
    if k == 0: return qs[0]
    x = s*k; i = min(int(x), k - 1); return qs[i] + (x - i)*(qs[i + 1] - qs[i])


def _vee(Ra, Rb):
    E = Ra @ Rb.T; return 0.5*np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])


def solve_hook(m, dks, arm_q, lo, hi, hb, seg, L, fr, st, sn, seeds, pairs, H, n_env=None):
    """One least-squares problem over three arm poses that must belong to one plan:
      q_ins  : every corner of the window segment inside the opening (C_MIN from each wall), the segment centred on the
               loop's mid-plane (hard), phalanx axis near st*t and flexion side near sn*n (soft), full hand C_MIN clear;
      q_side : the same hand orientation, retreated along the phalanx axis until the tip is behind the entrance face
               (the insertion is a straight slide along the phalanx), full hand C_MIN clear;
      q_lift : the window centre H higher; horizontal drift and orientation are free but penalised, the phalanx tip may
               not dip more than 25 deg (the hanging member would slide off), close to q_ins in joint space.
    Deterministic multi-start. Returns the solution and its residual diagnostics (lengths in m)."""
    from scipy.optimize import least_squares
    p, n_w, t_w = fr["p"], fr["n"], fr["t"]; s_mid = L["s_body"] + 0.5*(L["s_in"] - L["s_body"]); ft = np.zeros(6)
    da, ds, dl = dks
    def fk(dk, q):
        dk.qpos[arm_q] = q; mujoco.mj_kinematics(m, dk); Rh = dk.xmat[hb].reshape(3, 3).copy(); return Rh, dk.xpos[hb] + Rh @ seg["c"]
    n_env = len(pairs) if n_env is None else n_env
    marg = np.r_[np.full(n_env, C_MIN), np.full(len(pairs) - n_env, C_SELF)]
    def dist(dk): return np.array([mujoco.mj_geomDistance(m, dk, g1, g2, 0.05, ft) for g1, g2 in pairs])
    def dist_self(dk, q):
        dk.qpos[arm_q] = q; mujoco.mj_kinematics(m, dk)
        return np.array([mujoco.mj_geomDistance(m, dk, g1, g2, 0.05, ft) for g1, g2 in pairs[n_env:]]) if len(pairs) > n_env else np.ones(1)
    def parts(x):
        qa, qs, ql = x[:7], x[7:14], x[14:]
        Ra, ca = fk(da, qa); P = da.xpos[hb] + seg["corners"] @ Ra.T; rel = P - p; s_n = rel @ n_w; z = P[:, 2] - fr["TOP"]; rc = ca - p
        v = np.concatenate([np.maximum(0, L["s_body"] + C_MIN - s_n), np.maximum(0, s_n - (L["s_in"] - C_MIN)),
                            np.maximum(0, L["z_lo"] + C_MIN - z), np.maximum(0, z - (L["z_hi"] - C_MIN))])
        cen = np.array([rc @ t_w - L["t_c"], rc @ n_w - s_mid, ca[2] - fr["TOP"] - L["z_f"]])
        dA = dist(da); ax = Ra @ seg["axis"]
        Rs, cs = fk(ds, qs); dS = dist(ds); side = cs - (ca - L["retreat"]*ax); rs = _vee(Rs, Ra)
        Rl, cl = fk(dl, ql); axl = Rl @ seg["axis"]
        return dict(v=v, cen=cen, dA=dA, ax=ax, Ra=Ra, side=side, rs=rs, dS=dS, lz=cl[2] - ca[2] - H, ldxy=(cl - ca)[:2], dip=-np.sin(np.radians(25)) - axl[2], dq=ql - qa)
    def res(x):
        r = parts(x)
        return np.concatenate([100*r["v"], [100*r["cen"][0], r["cen"][1], r["cen"][2]], 0.2*(r["ax"] - st*t_w), 0.2*(r["Ra"] @ seg["thick"] - sn*n_w),
                               30*np.maximum(0, marg - r["dA"]), 20*r["side"], 2*r["rs"], 30*np.maximum(0, marg - r["dS"]),
                               [5*r["lz"]], 0.05*r["ldxy"], [2*max(0.0, r["dip"])], 0.05*r["dq"], 30*np.maximum(0, C_SELF - dist_self(dl, x[14:]))])
    best = None
    for q_s in seeds:
        x0 = np.clip(np.concatenate([q_s]*3), np.r_[lo, lo, lo] + 1e-4, np.r_[hi, hi, hi] - 1e-4)
        sol = least_squares(res, x0, bounds=(np.r_[lo, lo, lo], np.r_[hi, hi, hi]), max_nfev=300)
        if best is None or sol.cost < best[0]: best = (sol.cost, sol.x.copy())
    r = parts(best[1])
    dl_ = dist(dl); r["dL"] = dl_
    diag = dict(viol=float(r["v"].max()), t_err=float(abs(r["cen"][0])), clear_ins=float(r["dA"][:n_env].min()), clear_side=float(r["dS"][:n_env].min()),
                self_ins=float(r["dA"][n_env:].min()) if len(pairs) > n_env else 1.0, self_side=float(r["dS"][n_env:].min()) if len(pairs) > n_env else 1.0,
                self_lift=float(dl_[n_env:].min()) if len(pairs) > n_env else 1.0,
                side_err=float(np.linalg.norm(r["side"])), side_rot=float(np.linalg.norm(r["rs"])), lift_err=float(abs(r["lz"])),
                lift_drift=float(np.linalg.norm(r["ldxy"])), dip=float(r["dip"]), cost=float(best[0]))
    diag["feasible"] = bool(diag["viol"] < 5e-4 and diag["t_err"] < 1e-3 and diag["clear_ins"] > 0.5*C_MIN and diag["clear_side"] > 0.5*C_MIN
                            and min(diag["self_ins"], diag["self_side"], diag["self_lift"]) > 0.6*C_SELF
                            and diag["side_err"] < 1e-3 and diag["side_rot"] < 0.02 and diag["lift_err"] < 2e-3 and diag["dip"] < 0.01)
    return best[1][:7], best[1][7:14], best[1][14:], diag


def rollout(S, name, seed=None, verbose=False, plan_only=False):
    from engine import precision_pinch as PP, core
    import branch_i as BI, balance as B_
    o = PP.OBJECTS[name]; hg = hand_geometry_cached()
    L = detect_loop(o, hg)
    if not L["supported"]:
        return dict(ok=False, reasons=["UNSUPPORTED"], unsupported=True, loop=_flat_loop(L))
    m = S["m"]; d = mujoco.MjData(m); dt = m.opt.timestep; BI.settle(S); BI._set_capacity_limits(m, S, None)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]
    if seed is not None: d.qpos[0] += 1e-9*(1 + int(seed))
    mujoco.mj_forward(m, d)
    jid, bid = PP._ids(m); hb = bid("right_wrist_yaw_link"); ob = bid("obj")
    J = S["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    arm_a = [aid_of[jid(n)] for n in PP.ARM]; arm_q = [int(m.jnt_qposadr[jid(n)]) for n in PP.ARM]; arm_d = [int(m.jnt_dofadr[jid(n)]) for n in PP.ARM]
    fa = [aid_of[jid(n)] for n in PP.FJ]; fq = [int(m.jnt_qposadr[jid(n)]) for n in PP.FJ]
    # --- balance controller and servos: identical to precision_pinch.rollout
    ctl = core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy(); ctl._kc = None
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    fp = B_.foot_points(S); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(B_.foot_xy(d_st, fp[0]) + B_.foot_xy(d_st, fp[1]))
    ieff = np.array([1.0/float(S["Minv_key"][dof, dof]) for dof in J["dof"]]); arm_set = set(arm_a)
    for i, a in enumerate(J["aid"]):
        om = PP.OMEGA_ARM if int(a) in arm_set else ctl.p["stiff"]; kp = om*om*ieff[i]; BI._as_servo(m, int(a), kp, 2.0*np.sqrt(kp*ieff[i]), float(J["tau"][i]))
    Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(PP.FJ, fa):        # fingers at their declared rating (pinch_v2 rule)
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); BI._as_servo(m, a, PP.FINGER_KP, 2*np.sqrt(PP.FINGER_KP*I), float(m.jnt_actfrcrange[j][1]))
    for (a_, dof, qad, tau, kp, kd) in S["held"]:
        if a_ not in fa: d.ctrl[a_] = S["q_settled"][qad]
    lo = np.array([m.jnt_range[jid(n)][0] + 0.01 for n in PP.ARM]); hi = np.array([m.jnt_range[jid(n)][1] - 0.01 for n in PP.ARM])
    # --- obstacles for the full-hand clearance: every object geom and the table
    hand_b = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand") or b == hb}
    hg_ = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hand_b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    og_set = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == ob}
    tbl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    tbl_set = {tbl} | {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("fixture_")}
    obs = sorted(og_set | tbl_set); ftmp = np.zeros(6)
    # self-collision: forearm/wrist/hand against the trunk and the right hip (the hook poses reach across the body)
    bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
    arm_b = {b for b in range(m.nbody) if bname(b) in ("right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link")} | hand_b
    mov_g = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in arm_b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    trunk_g = [g for g in range(m.ngeom) if bname(int(m.geom_bodyid[g])) in ("pelvis", "waist_yaw_link", "waist_roll_link", "torso_link",
               "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link") and (m.geom_contype[g] or m.geom_conaffinity[g])]
    up_g = [g for g in range(m.ngeom) if bname(int(m.geom_bodyid[g])) == "right_shoulder_yaw_link" and (m.geom_contype[g] or m.geom_conaffinity[g])]
    leg_g = [g for g in range(m.ngeom) if bname(int(m.geom_bodyid[g])) == "right_knee_link" and (m.geom_contype[g] or m.geom_conaffinity[g])]
    dr_ = mujoco.MjData(m); dr_.qpos[:] = d.qpos; mujoco.mj_kinematics(m, dr_)
    self_pairs = [(g1, g2) for g1 in mov_g + up_g for g2 in trunk_g + leg_g
                  if float(mujoco.mj_geomDistance(m, dr_, g1, g2, 0.05, ftmp)) > 0.005]       # pairs touching at rest: adjacency, excluded
    pairs = [(g1, g2) for g1 in hg_ for g2 in obs] + self_pairs
    def clearance(qa, qf):
        dc = mujoco.MjData(m); dc.qpos[:] = d.qpos; dc.qpos[arm_q] = qa
        for n_, a_ in zip(PP.FJ, fq): dc.qpos[a_] = qf[n_]
        mujoco.mj_forward(m, dc); best = (1.0, None)
        for g1, g2 in pairs[:len(hg_)*len(obs)]:
            dd = float(mujoco.mj_geomDistance(m, dc, g1, g2, 0.05, ftmp))
            if dd < best[0]: best = (dd, (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g1])) or "").replace("right_hand_", "") + "|" + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g2) or ""))
        return best
    def dk_new(qf):
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
        for n_, a_ in zip(PP.FJ, fq): dk.qpos[a_] = qf[n_]
        return dk
    # --- candidates: knuckle posture q0 x insertion sign x flexion side x partner posture
    t_plan = time.time(); hand = PP.Hand(m); fr = _frame(m, d, ob, L); rng = np.random.default_rng(0)
    seeds = [d.qpos[arm_q].copy()] + [rng.uniform(lo, hi) for _ in range(N_SEEDS - 1)]
    H = HANG_EXTRA + PP.LIFT + L["slack_above_mm"]/1000
    cands = []
    for q0 in Q0S:
        for st in (1.0, -1.0):
            for sn in (1.0, -1.0):
                zsgn = float(np.cross(st*fr["t"], sn*fr["n"])[2]); f = "index" if zsgn < 0 else "middle"    # the lower finger enters
                seg = window_segment(hand, hg, L, f, q0)
                pre = []
                for q_s in seeds:      # cheap pre-solve (window corners only) to rank the seeds
                    q1, v1, c1, _ = contain_ik(m, dk_new(finger_targets(f, q0, "straight")), arm_q, lo, hi, hb, seg, L, fr, st, sn, [q_s])
                    pre.append((v1 + c1, q1))
                pre.sort(key=lambda x: x[0])
                c = dict(q0=q0, st=st, sn=sn, finger=f, seg=seg, mode="active" if sn == L["flex_n"] else "passive", pre_mm=1000*pre[0][0], feasible=False)
                if pre[0][0] < 1e-3:   # the window segment fits from some seed: solve the full plan
                    for partner in ("straight", "with", "curled"):
                        qf = finger_targets(f, q0, partner)
                        qa, qs, ql, dg = solve_hook(m, (dk_new(qf), dk_new(qf), dk_new(qf)), arm_q, lo, hi, hb, seg, L, fr, st, sn, [q for _, q in pre[:2]], pairs, H, n_env=len(hg_)*len(obs))
                        if "diag" not in c or (dg["feasible"], min(dg["clear_ins"], dg["clear_side"])) > (c["diag"]["feasible"], min(c["diag"]["clear_ins"], c["diag"]["clear_side"])):
                            c.update(partner=partner, q_ins=qa, q_side=qs, q_lift=ql, diag=dg, feasible=dg["feasible"])
                        if dg["feasible"] and min(dg["clear_ins"], dg["clear_side"]) >= C_MIN: break
                cands.append(c)
    def summary_row(c):
        g = c.get("diag", {})
        return dict(q0=c["q0"], sign=c["st"], flex=c["sn"], finger=c["finger"], mode=c["mode"], feasible=c["feasible"], partner=c.get("partner"),
                    pre_mm=round(c["pre_mm"], 2), **{k + ("_mm" if k not in ("feasible", "side_rot", "dip", "cost") else ""): (round(1000*v, 2) if k not in ("feasible", "side_rot", "dip", "cost") else round(v, 4))
                                                   for k, v in g.items() if k != "feasible"})
    plan_rows = [summary_row(c) for c in cands]
    feas = [c for c in cands if c["feasible"]]
    if not feas:
        return dict(ok=False, reasons=["NO_REACHABLE_HOOK"], lift=0.0, slip=None, slip_hold=None, dt=dt, hook_candidates=plan_rows, loop=_flat_loop(L),
                    plan_s=round(time.time() - t_plan, 1))
    # choice: clearance up to 2 x C_MIN counts, then the active press (flexion faces the centre of mass), then less lift drift
    C = max(feas, key=lambda c: (min(c["diag"]["clear_ins"], c["diag"]["clear_side"], 2*C_MIN), c["mode"] == "active", -c["diag"]["lift_drift"]))
    seg, f, q0 = C["seg"], C["finger"], C["q0"]; c_h = seg["c"]
    qf_open = finger_targets(f, q0, C["partner"])
    dk = dk_new(qf_open); dk.qpos[arm_q] = C["q_ins"]; mujoco.mj_kinematics(m, dk); R_star = dk.xmat[hb].reshape(3, 3).copy()
    w = dk.xpos[hb] + R_star @ c_h; ax = R_star @ seg["axis"]; side = w - L["retreat"]*ax
    Pc = dk.xpos[hb] + seg["corners"] @ R_star.T; s_n = (Pc - fr["p"]) @ fr["n"]
    side_com = float((s_n - L["s_body"]).min()) if L["flex_n"] < 0 else float((L["s_in"] - s_n).min())   # free play on the loaded side
    slack_above = float((L["z_hi"] - (Pc[:, 2] - PP.TOP)).min())
    seat = np.zeros(3); qf_close = dict(qf_open); press_joint = None
    if C["mode"] == "active":     # curl toward the centre of mass: contact + PRESS at the window, torque capped at the rating
        disp = side_com + PRESS
        for jn, anc, cur in (("0", seg["j0"], q0), ("1", seg["j1"], 0.0)):
            lev = float(np.linalg.norm((c_h - anc)[:2])); dq = disp/max(lev, 1e-3); hi_j = float(m.jnt_range[jid(f"right_hand_{f}_{jn}_joint")][1]) - 0.01
            if cur + dq <= hi_j:
                qf_close[f"right_hand_{f}_{jn}_joint"] = cur + dq; press_joint = dict(joint=jn, dq=round(dq, 4), lever_mm=round(1000*lev, 1),
                                                                                    cap_N=round(hg["rating"][f"right_hand_{f}_{jn}_joint"]/lev, 1)); break
    else:                         # passive: seat the nail side 1 mm from the loaded wall; the joint's lower stop carries the moment
        seat = max(0.0, side_com - 0.001)*L["flex_n"]*fr["n"]
    w_seat = w + seat
    ins_pts = [side + s_*(w - side) for s_ in np.linspace(0, 1, 7)]
    def solve_paths(dk_, q_side_seed):
        qi, ei = _path_q(m, dk_, arm_q, arm_d, lo, hi, hb, c_h, ins_pts, R_star, q_side_seed)
        qst, es = _path_q(m, dk_, arm_q, arm_d, lo, hi, hb, c_h, [w_seat], R_star, qi[-1])
        q_up_ = qst[0] + 0.25*(q_lift - qst[0])           # the lift is the joint-space line to the jointly solved lift pose
        return qi, qst[0], q_up_, dict(ins=max(e[0] for e in ei), seat=es[0][0])
    q_lift = C["q_lift"]; qi, q_seat, q_up, path_err = solve_paths(dk_new(qf_open), C["q_side"])
    def wc(qa):
        dk_ = dk_new(qf_open); dk_.qpos[arm_q] = qa; mujoco.mj_kinematics(m, dk_); return dk_.xpos[hb] + dk_.xmat[hb].reshape(3, 3) @ c_h
    lift_dir = [np.round(1000*(wc(q_seat + s_*(q_lift - q_seat)) - wc(q_seat)), 1).tolist() for s_ in (0.05, 0.1, 0.25, 1.0)]
    # approach route: RRT-Connect in arm joint space; the forearm, wrist and hand stay ROUTE_MARGIN clear of the trunk, the
    # right leg, the table and every object part (fingers at rest; they open at the retreat pose, before the insertion)
    q_arm0 = d.qpos[arm_q].copy(); qf_rest = {n_: float(d.qpos[a_]) for n_, a_ in zip(PP.FJ, fq)}
    rp_all = [(g1, g2) for g1 in mov_g + up_g for g2 in trunk_g + leg_g + obs]
    dr_ = mujoco.MjData(m); dr_.qpos[:] = d.qpos
    for n_, a_ in zip(PP.FJ, fq): dr_.qpos[a_] = qf_rest[n_]
    dr_.qpos[arm_q] = q_arm0; mujoco.mj_kinematics(m, dr_)
    route_pairs = [(g1, g2) for g1, g2 in rp_all if float(mujoco.mj_geomDistance(m, dr_, g1, g2, 0.05, ftmp)) > 0.005]   # in contact at rest: adjacency
    n_checks = [0]
    def route_clear_at(qa):
        dr_.qpos[arm_q] = qa; mujoco.mj_kinematics(m, dr_); n_checks[0] += 1
        return min((float(mujoco.mj_geomDistance(m, dr_, g1, g2, 0.05, ftmp)), g1, g2) for g1, g2 in route_pairs)
    def set_f(qf_):
        for n_, a_ in zip(PP.FJ, fq): dr_.qpos[a_] = qf_[n_]
    valid = lambda qa: route_clear_at(qa)[0] >= ROUTE_MARGIN
    def why(qa):
        c_ = route_clear_at(qa); return [round(1000*c_[0], 1), bname(int(m.geom_bodyid[c_[1]])) + "|" + bname(int(m.geom_bodyid[c_[2]]))]
    def densify(W_):
        out = [W_[0]]
        for a_, b_ in zip(W_[:-1], W_[1:]):
            n_ = max(2, int(np.ceil(np.max(np.abs(b_ - a_))/0.04)) + 1); out += [a_ + s_*(b_ - a_) for s_ in np.linspace(0, 1, n_)[1:]]
        return out
    def sweep_ok(qa):         # fingers rest -> open at this arm pose, every intermediate posture clear
        for s_ in np.linspace(0, 1, 6):
            set_f({n_: qf_rest[n_] + s_*(qf_open[n_] - qf_rest[n_]) for n_ in PP.FJ})
            if not valid(qa): set_f(qf_rest); return False
        set_f(qf_rest); return True
    # stage 1 (fingers at rest): rest -> retreat pose; the fingers open at the first route point where the opening sweep is
    # clear; stage 2 (fingers open): that point -> retreat pose
    t_r = time.time(); set_f(qf_rest)
    W1 = rrt_route(valid, q_arm0, qi[0], lo, hi, seed=0) if valid(q_arm0) and valid(qi[0]) else None
    if W1 is None:
        return dict(ok=False, reasons=["NO_APPROACH_ROUTE"], lift=0.0, slip=None, slip_hold=None, dt=dt, loop=_flat_loop(L), plan_s=round(time.time() - t_plan, 1),
                    route_start_clear=why(q_arm0), route_goal_clear=why(qi[0]), hook=summary_row(C))
    D1 = densify(W1); ks = [k for k in range(1, len(D1)) if sweep_ok(D1[k])]
    W2 = None; k_open = None
    for k in (ks[::max(1, len(ks)//5)][:5] if ks else []):     # up to 5 opening points along the route, earliest first
        set_f(qf_open); W2 = rrt_route(valid, D1[k], qi[0], lo, hi, seed=1, max_iter=2500)
        if W2 is not None: k_open = k; break
    if W2 is None:
        set_f(qf_rest)
        return dict(ok=False, reasons=["NO_APPROACH_ROUTE"], lift=0.0, slip=None, slip_hold=None, dt=dt, loop=_flat_loop(L), plan_s=round(time.time() - t_plan, 1),
                    route_open_points_tried=len(ks[::max(1, len(ks)//5)][:5]) if ks else 0, hook=summary_row(C))
    route1 = D1[:k_open + 1]; route2 = W2
    set_f(qf_rest); w1 = min(route_clear_at(q_) for q_ in route1)
    set_f(qf_open); w2 = min(route_clear_at(q_) for q_ in densify(W2))
    worst = min(w1, w2); route = route1
    route_len = float(sum(np.linalg.norm(b_ - a_) for a_, b_ in zip(route1[:-1], route1[1:])))
    route2_len = float(sum(np.linalg.norm(b_ - a_) for a_, b_ in zip(W2[:-1], W2[1:])))
    appr = (worst[0], bname(int(m.geom_bodyid[worst[1]])) + "|" + bname(int(m.geom_bodyid[worst[2]])))
    appr_name = f"rrt: {route_len:.2f} rad with rest fingers, open at point {k_open}/{len(D1)}, then {len(W2)} waypoints {route2_len:.2f} rad; {n_checks[0]} checks, {time.time() - t_r:.1f} s"
    def table_clear(qa):      # once hooked the object moves with the hand: the lift is checked against the table only
        dc = mujoco.MjData(m); dc.qpos[:] = d.qpos; dc.qpos[arm_q] = qa
        for n_, a_ in zip(PP.FJ, fq): dc.qpos[a_] = qf_open[n_]
        mujoco.mj_forward(m, dc); return min(float(mujoco.mj_geomDistance(m, dc, g1, g2, 0.05, ftmp)) for g1 in hg_ for g2 in tbl_set)
    liftc = (min(min(table_clear(q_seat + s_*(q_lift - q_seat)) for s_ in np.linspace(0, 1, 6)), 0.05), "hand|table")
    plan_s = round(time.time() - t_plan, 1)
    plan_info = dict(hook=summary_row(C), hook_press=press_joint, hook_seat_mm=round(1000*float(np.linalg.norm(seat)), 2), hook_side_com_mm=round(1000*side_com, 2),
                     hook_slack_above_mm=round(1000*slack_above, 2), hook_path_ik_mm={k: round(1000*v, 2) for k, v in path_err.items()}, hook_lift_path_mm=lift_dir, hook_approach_clear_mm=round(1000*appr[0], 2),
                     hook_approach_pair=appr[1], hook_approach_route=appr_name, hook_lift_clear_mm=round(1000*liftc[0], 2), hook_lift_pair=liftc[1],
                     hook_tip_rise_deg=round(float(np.degrees(np.arcsin(np.clip(ax[2], -1, 1)))), 1), plan_s=plan_s, hook_candidates=plan_rows)
    if plan_only: return dict(plan_info, _q=dict(q_arm0=q_arm0, qi=qi, q_seat=q_seat, q_lift=q_lift, route1=route1, route2=route2, qf_open=qf_open, qf0=d.qpos[fq].copy(),
                                                side=side, ax=ax, R_star=R_star, c_h=c_h))
    qf0 = d.qpos[fq].copy()
    vo = np.array([qf_open[n] for n in PP.FJ]); vc = np.array([qf_close[n] for n in PP.FJ])
    # --- schedule (s)
    def path_fn(R_):
        if len(R_) < 2: R_ = [R_[0], R_[0]]
        sl_ = [float(np.linalg.norm(b_ - a_)) for a_, b_ in zip(R_[:-1], R_[1:])]; cum_ = np.r_[0.0, np.cumsum(sl_)]/max(sum(sl_), 1e-9)
        def at(x):
            k_ = min(int(np.searchsorted(cum_, x, side="right")) - 1, len(R_) - 2); f_ = (x - cum_[k_])/max(cum_[k_ + 1] - cum_[k_], 1e-9)
            return R_[k_] + float(np.clip(f_, 0, 1))*(R_[k_ + 1] - R_[k_])
        return at
    route_at, route2_at = path_fn(route1), path_fn(route2)
    T_app = max(1.0, route_len/1.5); T_app2 = max(0.6, route2_len/1.5)        # <= 1.5 rad/s along the route
    t_open = 0.3 + T_app; t_via = t_open + 0.4 + T_app2; t_side = t_via + 0.2; t_ins, t_seat, t_lift = t_side + 0.8, t_side + 1.1, t_side + 1.4
    t_up = t_lift + 0.3; t_lift_end = t_lift + LIFT_T; t_curl0, t_curl1 = t_lift + 0.3, t_lift + 0.7
    t_shake = t_lift_end + PP.HOLD; t_end = t_shake + PP.SHAKE["T"] + 0.5
    wp = PP.ARM.index("right_wrist_pitch_joint")
    fl = S["floor"]; feet = S["foot_geoms"]; robot_geoms = {g for g in range(m.ngeom) if int(m.body_rootid[int(m.geom_bodyid[g])]) == int(m.body_rootid[bid("pelvis")])}; tb = bid("torso_link")
    stats = dict(nonfoot=False, upright_min=1.0, obj_table_after_lift=False)
    tg = np.array(d.ctrl); tgt_f = None; fz_prev = 1e3; alpha = dt/(PP.LAG + dt); nsteps = int(t_end/dt)
    z_obj0 = float(d.xpos[ob][2]); z_lift = None; rel0 = None; q0rel = None; slip = slip_hold = 0.0; tilt_d = tilt_d_hold = 0.0
    trace = []; first_hit = None; contacts_lift = None; tilt_lift = None; body_ik = []; body_ik_res = None; fn_hang = 0.0; pre_ins_err = None
    names_ = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or str(g))
    def tilt_of():
        zb = d.xmat[ob].reshape(3, 3)[:, 2]; return float(np.degrees(np.arccos(np.clip(zb[2], -1, 1))))
    for s in range(nsteps):
        t = s*dt; k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc:
            ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0)
            # body-aware IK (pinch_v2 rule): re-solve the insertion, seat and first lift waypoints on the body as it stands, every 0.2 s
            if t_via - 0.4 <= t < t_seat and t >= t_via - 0.4 + 0.2*len(body_ik) and len(body_ik) < 9:
                qi2, q_seat2, q_up2, e_ = solve_paths(dk_new(qf_open), qi[0])
                if t < t_side: qi = qi2
                q_seat, q_up = q_seat2, q_up2; body_ik.append(round(t, 3)); body_ik_res = max(e_["ins"], e_["seat"])
            if t < t_open: qa_t = route_at(_smooth((t - 0.3)/T_app)); qf_t = qf0
            elif t < t_open + 0.4: qa_t = route1[-1]; qf_t = qf0 + _smooth((t - t_open)/0.4)*(vo - qf0)
            elif t < t_via: qa_t = route2_at(_smooth((t - t_open - 0.4)/T_app2)); qf_t = vo
            elif t < t_side: qa_t = qi[0]; qf_t = vo
            elif t < t_ins: qa_t = _interp(qi, _smooth((t - t_side)/(t_ins - t_side))); qf_t = vo
            elif t < t_seat: qa_t = qi[-1] + _smooth((t - t_ins)/(t_seat - t_ins))*(q_seat - qi[-1]); qf_t = vo
            elif t < t_lift: qa_t = q_seat; qf_t = vo
            else:
                qa_t = q_seat + _smooth((t - t_lift)/LIFT_T)*(q_lift - q_seat)
                qf_t = vo + _smooth((t - t_curl0)/(t_curl1 - t_curl0))*(vc - vo)
            qa_t = np.array(qa_t, float).copy()
            if t_shake <= t < t_shake + PP.SHAKE["T"]: qa_t[wp] += PP.SHAKE["amp"]*np.sin(2*np.pi*PP.SHAKE["f"]*(t - t_shake))
            tg[arm_a] = qa_t; tg[fa] = qf_t
            for (a_, dof, qad, tau, kp, kd) in S["held"]:
                if a_ not in fa: tg[a_] = S["q_settled"][qad]
            tgt_f = tg.copy() if tgt_f is None else tgt_f
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        BI.backemf_brake(m, d, S); mujoco.mj_step(m, d)
        if TRACE and s % int(round(0.05/dt)) == 0:   # diagnostics only: commanded vs actual window centre, arm/hand contacts
            sc_ = mujoco.MjData(m); sc_.qpos[:] = d.qpos; sc_.qpos[arm_q] = d.ctrl[arm_a]; mujoco.mj_kinematics(m, sc_)
            c_cmd = sc_.xpos[hb] + sc_.xmat[hb].reshape(3, 3) @ c_h; c_act = d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ c_h
            cons = sorted({(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[d.contact[i].geom1])) or "") + "|" + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[d.contact[i].geom2])) or "")
                           for i in range(d.ncon) if "right" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[d.contact[i].geom1])) or "") + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[d.contact[i].geom2])) or "")})
            trace.append(dict(t=round(t, 3), cmd=np.round(1000*c_cmd, 1).tolist(), act=np.round(1000*c_act, 1).tolist(), err=round(1000*float(np.linalg.norm(c_cmd - c_act)), 1),
                              obj=np.round(1000*d.xpos[ob], 1).tolist(), contacts=cons[:6]))
        if s % 5 == 0:
            if pre_ins_err is None and t >= t_side:   # measurement only: window-centre error at the start of the insertion
                Rh = d.xmat[hb].reshape(3, 3); pre_ins_err = (d.xpos[hb] + Rh @ c_h - ins_pts[0]).copy()
            fz = 0.0; obj_tbl = False; hl = {}
            for ci in range(d.ncon):
                c = d.contact[ci]; g1, g2 = int(c.geom1), int(c.geom2)
                if fl in (g1, g2):
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fz += fv[0]; oth = g2 if g1 == fl else g1
                    if oth not in feet and oth in robot_geoms: stats["nonfoot"] = True
                if g1 in og_set or g2 in og_set:
                    og, oth = (g1, g2) if g1 in og_set else (g2, g1)
                    if oth in og_set: continue
                    if oth in tbl_set: obj_tbl = True
                    elif int(m.geom_bodyid[oth]) in hand_b:
                        fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv)
                        key = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])) or "").replace("right_hand_", "") + "|" + names_(og)
                        hl[key] = hl.get(key, 0.0) + float(fv[0])
                        if first_hit is None and t >= t_via:
                            ph = "approach" if t < t_open else "open" if t < t_open + 0.4 else "approach2" if t < t_side else ("insert" if t < t_ins else ("seat" if t < t_lift else "lift"))
                            first_hit = dict(t=round(t, 4), phase=ph, link=key.split("|")[0], obj_geom=names_(og), fn=round(float(fv[0]), 2),
                                             normal=[round(float(c.frame[i]), 3) for i in range(3)])
            fz_prev = fz; stats["upright_min"] = min(stats["upright_min"], float(d.xmat[tb][8]))
            R = d.xmat[hb].reshape(3, 3); rel = R.T @ (d.xpos[ob] - d.xpos[hb]); Rrel = R.T @ d.xmat[ob].reshape(3, 3)
            if t >= t_lift_end and rel0 is None:
                rel0 = rel.copy(); q0rel = Rrel.copy(); z_lift = float(d.xpos[ob][2]); contacts_lift = {k: round(v, 2) for k, v in sorted(hl.items())}; tilt_lift = tilt_of()
            if rel0 is not None:
                sl = float(np.linalg.norm(rel - rel0)); slip = max(slip, sl)
                ang = float(np.degrees(np.arccos(np.clip(0.5*(np.trace(q0rel.T @ Rrel) - 1), -1, 1)))); tilt_d = max(tilt_d, ang)
                if t < t_shake: slip_hold = max(slip_hold, sl); tilt_d_hold = max(tilt_d_hold, ang)
                if obj_tbl: stats["obj_table_after_lift"] = True
                fn_hang = max(fn_hang, sum(hl.values()))
    z_end = float(d.xpos[ob][2]); lift = (z_lift - z_obj0) if z_lift is not None else 0.0
    in_hand_end = bool(z_end > PP.TOP + o["h"]/2 + 0.05)
    balanced = (not stats["nonfoot"]) and stats["upright_min"] > 0.85
    ok = bool(in_hand_end and lift >= PP.LIFT - 0.01 and slip < PP.SLIP_MAX and balanced and not stats["obj_table_after_lift"])
    reasons = [r for r, bad in (("dropped", not in_hand_end), ("lift<9cm", lift < PP.LIFT - 0.01), ("slip>=5mm", slip >= PP.SLIP_MAX),
                                ("balance", not balanced), ("on_table_after_lift", stats["obj_table_after_lift"])) if bad]
    res = dict(ok=ok, reasons=reasons, lift=round(lift, 4), slip=round(slip, 4), slip_hold=round(slip_hold, 4), z_end=round(z_end - PP.TOP, 4),
               balanced=balanced, upright_min=round(stats["upright_min"], 3), dt=dt,
               hook_pre_insert_err_mm=None if pre_ins_err is None else [round(1000*float(v), 2) for v in pre_ins_err],
               body_ik_pos_mm=None if body_ik_res is None else round(1000*body_ik_res, 2), first_contact=first_hit, contacts_lift=contacts_lift,
               tilt_lift_deg=None if tilt_lift is None else round(tilt_lift, 2), tilt_change_deg=round(tilt_d, 2), tilt_change_hold_deg=round(tilt_d_hold, 2),
               hang_fn_max=round(fn_hang, 2), loop=_flat_loop(L), **plan_info)
    if TRACE: res["trace"] = trace
    if verbose: print(json.dumps(res, default=str), flush=True)
    return res


def _flat_loop(L):
    keep = ("supported", "reason", "finger", "gap_mm", "depth_mm", "opening_h_mm", "finger_thick_mm", "finger_width_mm", "radial_margin_mm",
            "below_mm", "above_mm", "partner_over_top_mm", "hand_over_table_mm", "binding", "binding_mm", "z_f_mm", "com_offset_mm",
            "tip_moment_Nm", "press_req_N", "press_cap_N", "thumb_can_brace", "overhang_mm")
    return {k: L[k] for k in keep if k in L}


_HG = None


def hand_geometry_cached():
    global _HG
    if _HG is None: _HG = hand_geometry()
    return _HG


# ------------------------------------------------------------------------------------------------ runs
def run_one(name, dt, pert=None, seed=0):
    """Fresh plant at dt with the perturbation (pose in the scene, mass/friction on the model), the hook construction.
    Returns a flat dict like precision_pinch results (ok, reasons, lift, slip, slip_hold) plus hook diagnostics."""
    from engine import h5a_heldout  # noqa: F401  registers the held-out objects
    from engine import precision_pinch as PP
    PP.use_construction("pinch_v2")
    o = PP.OBJECTS[name]; L = detect_loop(o, hand_geometry_cached())
    if not L["supported"]:
        return dict(ok=False, reasons=["UNSUPPORTED"], unsupported=True, lift=0.0, slip=None, slip_hold=None, dt=dt, loop=_flat_loop(L))
    os.environ["H2_SEED"] = str(seed); os.environ["GRIP_REFLEX"] = "0"
    pert = pert or {}
    S = PP.plant(name, dt, {k: pert[k] for k in ("dx", "dy", "yaw") if k in pert}); PP.apply_object_perturbation(S["m"], name, pert)
    return rollout(S, name, seed=seed)


def _job(args):
    name, cond, dt, path = args
    from engine import precision_pinch as PP
    t0 = time.time()
    try:
        r = run_one(name, dt, None if cond == "nominal" else PP.PERTS[cond], seed=0)
    except Exception as ex:
        import traceback; r = dict(ok=False, reasons=[f"error {ex!r}"], tb=traceback.format_exc()[-2000:])
    r.update(obj=name, cond=cond, dt=dt, wall_s=round(time.time() - t0, 1), maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(r, open(path, "w"), indent=1, default=_cv)
    return r


def _cv(x):
    if isinstance(x, (np.floating, np.integer, np.bool_)): return x.item()
    if isinstance(x, np.ndarray): return x.tolist()
    return str(x)


def _pool(jobs, workers=4):
    from multiprocessing import Pool
    with Pool(min(workers, 4), maxtasksperchild=1) as p:
        out = []
        for r in p.imap_unordered(_job, jobs):
            print(json.dumps({k: r.get(k) for k in ("obj", "cond", "dt", "ok", "reasons", "lift", "slip", "slip_hold", "first_contact", "tilt_lift_deg", "wall_s", "maxrss_mb")}, default=str), flush=True)
            out.append(r)
    return out


def _table(rows):
    return [dict(cond=r["cond"], dt_ms=r["dt"]*1e3, ok=r["ok"], failing=r.get("reasons"), lift=r.get("lift"), slip=r.get("slip"), slip_hold=r.get("slip_hold"),
                 first_contact=r.get("first_contact"), contacts_lift=r.get("contacts_lift"), tilt_lift_deg=r.get("tilt_lift_deg"),
                 tilt_change_deg=r.get("tilt_change_deg"), wall_s=r.get("wall_s")) for r in sorted(rows, key=lambda r: (r["cond"], -r["dt"]))]


def predict():
    """Kinematic prediction for every held-out object, written once, before any rollout."""
    from engine import h5a_heldout
    from engine import precision_pinch as PP
    path = f"{OUT}/prediction.json"
    if os.path.exists(path): raise SystemExit(f"{path} exists; the prediction is written once")
    hg = hand_geometry_cached(); rows = {n: detect_loop(PP.OBJECTS[n], hg) for n in h5a_heldout.OBJ}
    a_sh = PP.SHAKE["amp"]*(2*np.pi*PP.SHAKE["f"])**2*0.17 + PP.SHAKE["amp"]**2*(2*np.pi*PP.SHAKE["f"])**2*0.17
    mug = rows["mug"]
    out = dict(written=datetime.datetime.now().isoformat(timespec="seconds"), note="kinematic only; no rollout has been run",
               constants=dict(C_MIN=C_MIN, C_AX=C_AX, C_RET=C_RET, MIN_OVERHANG=MIN_OVERHANG, PRESS=PRESS, HANG_EXTRA=HANG_EXTRA),
               a_shake=round(a_sh, 2), objects={k: _flat_loop(v) for k, v in rows.items()})
    out["mug_prediction"] = dict(
        feasible=bool(mug["supported"]), binding_margin=mug.get("binding"), binding_mm=mug.get("binding_mm"),
        press_req_shake_N=round(mug.get("press_req_N", 0)*(PP.G + a_sh)/PP.G, 2), press_cap_N=mug.get("press_cap_N"))
    return out, path


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    os.makedirs(OUT, exist_ok=True)
    if cmd == "check":
        from engine import h5a_heldout
        from engine import precision_pinch as PP
        for n in list(h5a_heldout.OBJ) + ["cube2", "pen"]: print(n, json.dumps(_flat_loop(detect_loop(PP.OBJECTS[n], hand_geometry_cached()))))
    elif cmd == "plan":       # kinematic plan on a settled plant (no grasp rollout)
        from engine import h5a_heldout  # noqa: F401
        from engine import precision_pinch as PP
        cond = sys.argv[2] if len(sys.argv) > 2 else "nominal"; pert = None if cond == "nominal" else PP.PERTS[cond]
        S = PP.plant("mug", 0.001, {k: pert[k] for k in ("dx", "dy", "yaw")} if pert else None)
        print(json.dumps(rollout(S, "mug", seed=0, plan_only=True), indent=1, default=_cv))
    elif cmd == "predict":
        out, path = predict(); print(json.dumps(out, indent=1, default=_cv))
        if len(sys.argv) > 2 and sys.argv[2] == "write": json.dump(out, open(path, "w"), indent=1, default=_cv)
    elif cmd == "smoke":
        cond = sys.argv[2] if len(sys.argv) > 2 else "nominal"; dt = float(sys.argv[3]) if len(sys.argv) > 3 else 0.001; tag = sys.argv[4] if len(sys.argv) > 4 else "smoke"
        r = _job(("mug", cond, dt, f"{OUT}/runs/{tag}/mug_{cond}_dt{dt*1e3:g}ms.json"))
        print(json.dumps({k: v for k, v in r.items() if k != "tb"}, indent=1, default=_cv)); print(r.get("tb", ""))
    elif cmd == "dev":
        tag = sys.argv[2] if len(sys.argv) > 2 else "v1"
        path = f"{OUT}/dev_{tag}.json"
        if os.path.exists(path): raise SystemExit(f"{path} exists; use a new tag")
        jobs = [("mug", c, dt, f"{OUT}/runs/dev_{tag}/mug_{c}_dt{dt*1e3:g}ms.json") for c in ("nominal", "P1", "P2") for dt in (0.001, 0.0005)]
        rows = _pool(jobs); out = dict(tag=tag, written=datetime.datetime.now().isoformat(timespec="seconds"), table=_table(rows),
                                       pass_both_dt={c: all(r["ok"] for r in rows if r["cond"] == c) for c in ("nominal", "P1", "P2")})
        json.dump(out, open(path, "w"), indent=1, default=_cv); print(json.dumps(out["pass_both_dt"]))
    elif cmd == "heldout":
        path = f"{OUT}/heldout.json"
        if os.path.exists(path): raise SystemExit(f"{path} exists: the held-out check runs once")
        from engine import h5a_heldout
        from engine import precision_pinch as PP
        json.dump(dict(started=datetime.datetime.now().isoformat(timespec="seconds"), status="running"), open(path, "w"))   # claim the one run
        others = {n: run_one(n, 0.001) for n in h5a_heldout.OBJ if n != "mug"}
        jobs = [("mug", c, dt, f"{OUT}/runs/heldout/mug_{c}_dt{dt*1e3:g}ms.json") for c in ("P3", "P4") for dt in (0.001, 0.0005)]
        rows = _pool(jobs)
        import hashlib
        out = dict(written=datetime.datetime.now().isoformat(timespec="seconds"), code_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                   table=_table(rows), pass_both_dt={c: all(r["ok"] for r in rows if r["cond"] == c) for c in ("P3", "P4")},
                   other_shapes={n: dict(unsupported=bool(r.get("unsupported")), reasons=r["reasons"], reason=r["loop"].get("reason")) for n, r in others.items()})
        json.dump(out, open(path, "w"), indent=1, default=_cv); print(json.dumps(out, indent=1, default=_cv))
