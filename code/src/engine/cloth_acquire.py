"""S2 CLOTH ACQUISITION at TABLE height (laundry program, docs/LAUNDRY_SPEC.md stage S2; 2026-10-27).

Capability: from a seeded crumpled garment lying on a table, the stock G1H (Dex3 right hand) gets a stable thumb-index
grasp, lifts the garment, carries it clear of the table, and holds it 3 s. Same rule on every garment; no per-garment
constants. Built on laundry_world (garment model, plant transplant) and precision_pinch (plant, servos, synth, arm_ik).

PERCEPTION IS PRIVILEGED (declared): the planner reads the garment's simulated vertex positions (MjData.flexvert_xpos) once,
at planning time. No camera, no noise. A ridge detector that works on a depth-camera point cloud is later work.

Strategy (robot-native, from geometry, not a human gesture):
  1. Heightfield. The cloth's upper envelope on a 4 mm grid: each cell holds the highest vertex top (z + flex radius) within
     15 mm horizontally; empty cells hold the table top. A pure function of the vertex positions.
  2. Pinch-fit operator. For a candidate pad centre p and opposition direction u (horizontal angle theta), the open hand's own
     collision geometry (the Dex3 at the open pinch aperture, posed as it would be at the grasp, for each thumb side and each
     approach tilt about u) is lowered vertically until any hand point is 2 mm above the heightfield. The engagement depth
     e = (highest cloth between the pads) - (lowest tip point) is how far the pads overlap the cloth they will squeeze.
     A RIDGE is a local maximum of e over centres (non-maximum suppression, 25 mm) with e >= 15 mm; its axis is the
     direction perpendicular to the best u, its height is the crest above the table, its width is the cross-section width at
     half engagement. Flat cloth gives e ~ 0 everywhere (the H1 failure: the tips land on the cloth): no ridge.
  3. Selection rule (frozen in results/cloth_acquire/prediction.json before any rollout): rank ridges by min(e, 30 mm)
     (ties within 2 mm by smaller approach tilt, then larger e); take the first whose grasp and pre-grasp hand poses (thumb on
     either side, approach tilt in {0, +-20, +-40} deg about u) the right arm reaches with IK position residual < 3 mm.
  4. Grasp: PP's pinch (pinch_v2 construction: rated finger torque, body_ik re-solve during the descent): via, pre-grasp
     10 cm above, vertical descent, close along PP.synth's aperture family with the lowest tip held at its planned height,
     squeeze 0.4 s.
  5. Lift 15 cm vertically (1.5 s), then carry (2 s) to the carry point: the highest reachable point of a fixed grid outside
     the table footprint (>= 7 cm horizontally from every table edge), so the hanging garment touches nothing; hold 3 s.

Gate per trial (both dt, fresh plant each): grasp-point (pinched vertices) rise >= 15 cm at lift end and through the hold;
garment off the table (no cloth-table contact and no cloth-floor contact during the hold); hand still holding at hold end;
mean grasp-point slip in the hand frame < 5 mm over the hold; robot: no non-foot floor contact, torso upright > 0.85,
each foot's horizontal path < 20 mm, pelvis drift < 50 mm (headcarry's support gates).

Cloth contract (LAUNDRY_SPEC, frozen): condim 3, CG 300 iterations, MuJoCo default solimp (0.9, 0.95); otherwise the rigid
contract (mu 0.8, solref 0.004). The crumple is generated in a cloth-only scene (same table, dt 1 ms, CG 300) and loaded
into the robot scene, so both dt start from the identical garment state.

usage (PYTHONPATH=src .venv/bin/python src/engine/cloth_acquire.py ...):
  predict                       write results/cloth_acquire/prediction.json (refuses to overwrite)
  one <seed> <dt> [tag] [json variant]   a single trial
  dev [workers]                 seeds 0-9 x dt {1, 0.5} ms
  sealed [workers]              the sealed set (seeds 100-119, adversarial garments + simulator randomization); runs ONCE
  summary                       regenerate results/cloth_acquire/summary.json + tables"""
import sys, os, json, time, hashlib, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "cloth_acquire")

# ------------------------------------------------------------------------------------------------ constants (declared once)
CONTACT_S2 = dict(condim=3, friction=(0.8, 0.003, 0.0001), solref=(0.004, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0), priority=2)
GARMENT_S2 = dict(L=0.40, W=0.30, areal_density=0.20)        # laundry_world "towel"; everything else = laundry_world.GARMENT
# S2 table (declared stance): the H2 table's height (0.64 m) and depth (0.40 m), its near edge 2 cm in front of the robot's toes
# (toe x = 0.141 m in the settled stance; the robot's nearest point at table height is x = 0.127 m), so the right arm's pinch
# workspace at table height (measured: x 0.16-0.36 m, y -0.40..0.10 m) lies over the table. 0.90 m wide, extending to +y only:
# the right (-y) edge stays at y = -0.45 m so the carry point beyond it is reachable. Built in the world, after the robot.
TABLE = dict(center=(0.36, 0.0), half=(0.20, 0.45), top=0.64)
# Crumple generator ("hang and lower", seeded): the garment starts flat 0.60 m above the table at a random yaw, is held by one
# random vertex (kinematic pin) and falls to hang from it (1.0 s), then the pin is lowered at 0.4 m/s along a straight path to
# a random release point over the right arm's pinch workspace while drifting 0.05-0.20 m sideways (the garment piles into
# folds), down to 10-40 mm above the table, released there, and left to settle until every vertex is slower than 1 cm/s (1.5-4 s after
# release). A landing with < 70 % of the vertices on the table top is redrawn (attempt + 1, deterministic).
# (A first generator, laundry_world's floor toss onto the table, gave nearly flat garments: 2 of 8 smoke seeds had a reachable
#  ridge and 1 of 8 left the table after 10 attempts. Replaced before any grasp rollout; see RESULTS.md.)
DROP_T = dict(x=(0.24, 0.32), y=(-0.25, -0.05), start_h=0.60, hang_T=1.0, v_lower=0.4, drift=(0.05, 0.20), release_h=(0.010, 0.040),
              T_min=1.5, T_max=4.0, v_settled=0.01, on_table_min=0.70, max_attempts=10)
RIDGE = dict(cell=0.002, margin=0.05, stride=0.005, n_theta=18, clr=0.002, e_min=0.015, e_cap=0.030, nms=0.025,
             h_min=0.010, tie=0.002, len_min=0.010)
TILTS_DEG = (0, 20, -20, 40, -40)
W_OPEN = 0.040                    # ridge detection aperture (laundry_world.PINCH, the configuration that held 14/14)
APERTURES = (0.040, 0.060, 0.080)  # open pinch apertures the plan chooses from (thumb-index opposition feasible to 0.10 m, PP.synth)
IK_OK = 0.003
# Named constructions (selected by CA_CONSTRUCTION; recorded in every result). v7: two-wall pad height, engagement measured
# from the tips (e >= 15 mm). v8: v7 + the cloth crest at least 20 mm above the PAD LINE (the bulge that anchors the pinch;
# H2's pre-formed fold stood ~35 mm above the pads and held 4/4 under this contact).
CONSTRUCTIONS = {"v7": dict(ABOVE_PADS=None), "v8": dict(ABOVE_PADS=0.020)}
CONSTRUCTION = os.environ.get("CA_CONSTRUCTION", "v7")
ABOVE_PADS = CONSTRUCTIONS[CONSTRUCTION]["ABOVE_PADS"]
PAD_HALF_W = 0.008     # half the Dex3 distal pad width used for the wall test (pad ~18 mm wide, measured from the hand mesh in the open pinch)
CLOTH_CLEAR = 0.015    # the open hand's swept path to the pre-grasp pose stays this far above the cloth heightfield
PRESS = float(os.environ.get("CA_PRESS", "0.0"))   # construction switch: the pad-centre descent target sits PRESS below the planned (2 mm clear) height
CLEAR_MIN = 0.005    # arm-to-body clearance (right shoulder-yaw ... hand vs every other robot geom) along every planned joint path
LIFT = 0.15; HOLD = 3.0
CARRY_GRID = dict(x=(0.10, 0.15, 0.20), y=(-0.52, -0.56, -0.60), z=(0.85, 0.90, 0.95, 1.00, 1.05), edge_clear=0.07, ik_ok=0.005, w_rot=0.03)
GATES = dict(lift=0.15, slip_mean=0.005, foot_path=0.02, pelvis_drift=0.05, upright=0.85)
SCHED = dict(T_SET=1.0, T_VIA=1.9, T_PRE=2.8, T_DESC=4.0, T_CLOSE=5.0, T_SQ=5.4, T_LIFT=6.9, T_CARRY=8.9)
SCHED["T_END"] = SCHED["T_CARRY"] + HOLD
FAIL_CODES = {0: "pass", 1: "no_ridge", 2: "no_reachable_ridge", 3: "not_captured", 4: "lost_in_lift", 5: "lost_in_carry",
              6: "lost_in_hold", 7: "touches_table_or_floor", 8: "slip", 9: "lift_short", 10: "robot_gate", 11: "nan", 12: "setup"}
DEV_SEEDS = list(range(10)); SEALED_SEEDS = list(range(100, 120)); SEALED_DRAW_SEED = 20261027
DTS = (0.001, 0.0005)


# ------------------------------------------------------------------------------------------------ ridge detection (pure)
def heightfield(X, table_z, r, faces=None, cell=RIDGE["cell"], margin=RIDGE["margin"]):
    """Upper envelope of the cloth surface: (H, lo), H[i, j] = highest point of the triangulated cloth surface + r over cell
    (lo + (i, j) * cell), at least table_z. Every triangle is sampled on a barycentric lattice finer than 0.7 cell; the result
    is dilated by one cell (the cloth's contact thickness r is of that order). faces: (F, 3) vertex indices (the flex mesh);
    None = Delaunay triangulation of the xy positions (single-valued test surfaces). Pure function of X (and the topology)."""
    X = np.asarray(X, float)
    if faces is None:
        from scipy.spatial import Delaunay
        faces = Delaunay(X[:, :2]).simplices
    faces = np.asarray(faces, int); lo = X[:, :2].min(0) - margin; hi = X[:, :2].max(0) + margin
    n = (np.ceil((hi - lo)/cell)).astype(int) + 1; H = np.full(n, float(table_z))
    T = X[faces]; emax = float(np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2))); k = max(1, int(np.ceil(emax/(0.7*cell))))
    W = np.array([(i, j, k - i - j) for i in range(k + 1) for j in range(k + 1 - i)], float)/k
    P = np.einsum("wk,fkd->fwd", W, T).reshape(-1, 3)
    I = np.round((P[:, :2] - lo)/cell).astype(int); zt = P[:, 2] + r
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            np.maximum.at(H, (np.clip(I[:, 0] + dx, 0, n[0] - 1), np.clip(I[:, 1] + dy, 0, n[1] - 1)), zt)
    return H, lo


def sample_h(H, lo, cell, P, base):
    """Bilinear heightfield sample at points P (..., 2); outside the grid = base."""
    f = (np.asarray(P) - lo)/cell; i = np.floor(f).astype(int); a = f - i; n0, n1 = H.shape
    inside = (i[..., 0] >= 0) & (i[..., 1] >= 0) & (i[..., 0] < n0 - 1) & (i[..., 1] < n1 - 1)
    i0 = np.clip(i[..., 0], 0, n0 - 2); i1 = np.clip(i[..., 1], 0, n1 - 2); a0 = a[..., 0]; a1 = a[..., 1]
    v = (H[i0, i1]*(1 - a0)*(1 - a1) + H[i0 + 1, i1]*a0*(1 - a1) + H[i0, i1 + 1]*(1 - a0)*a1 + H[i0 + 1, i1 + 1]*a0*a1)
    return np.where(inside, v, base)


def analytic_footprint(w_open=W_OPEN, tip_t=0.016, tip_w=0.018, tip_h=0.012, step=0.002):
    """A two-box stand-in for the open Dex3 tips (tests; the robot uses hand_footprints from the model). Points
    (s_u, s_t, s_d): s_u across the gap, s_t along the ridge, s_d depth below the pad centre (positive = lower)."""
    su = np.arange(w_open/2, w_open/2 + tip_t + 1e-9, step); st = np.arange(-tip_w/2, tip_w/2 + 1e-9, step); sd = (0.0, tip_h)
    P = np.array([[s*u_, t, d] for u_ in su for t in st for d in sd for s in (1, -1)])
    return P


def tip_depth(fp):
    """Depth of the lowest pad-tip point below the pad centre: column 4 flags tip points (absent = every point is a tip)."""
    fp = np.asarray(fp, float); return float(fp[fp[:, 3] > 0.5, 2].max() if fp.shape[1] > 3 else fp[:, 2].max())


def reduce_footprint(fp, res=0.003):
    """Only the lowest hand point of each (s_u, s_t) column constrains a vertical descent: keep one point per res x res column."""
    fp = np.asarray(fp, float)[:, :3]; key = np.round(fp[:, :2]/res).astype(int); order = np.lexsort((-fp[:, 2], key[:, 1], key[:, 0]))
    k = key[order]; first = np.ones(len(k), bool); first[1:] = np.any(k[1:] != k[:-1], axis=1)
    return fp[order[first]]


def gap_points(w_open=W_OPEN, tip_w=0.018, r=0.003, step=0.002):
    su = np.arange(-(w_open/2 - r), w_open/2 - r + 1e-9, step); st = np.arange(-tip_w/2, tip_w/2 + 1e-9, step)
    return np.array([[u_, t] for u_ in su for t in st])


def pinch_fit(H, lo, cell, table_z, C, thetas, foot, gap, clr=RIDGE["clr"], dtip=None):
    """For centres C (n, 2) and cross angles thetas (T,): (e, zc, crest), each (n, T). zc = lowest pad-centre height at which
    every footprint point is clr above the heightfield; e = crest between the pads - lowest TIP height (zc - dtip; dtip
    defaults to the footprint's own tip depth)."""
    dmax = tip_depth(foot) if dtip is None else float(dtip); foot = np.asarray(foot, float)[:, :3]; gap = np.asarray(gap, float)
    E = np.zeros((len(C), len(thetas))); ZC = np.zeros_like(E); CR = np.zeros_like(E)
    for k, th in enumerate(thetas):
        u = np.array([np.cos(th), np.sin(th)]); t = np.array([-np.sin(th), np.cos(th)])
        Pf = C[:, None, :] + foot[None, :, 0:1]*u + foot[None, :, 1:2]*t
        zc = np.max(sample_h(H, lo, cell, Pf, table_z) + clr + foot[None, :, 2], axis=1)
        Pg = C[:, None, :] + gap[None, :, 0:1]*u + gap[None, :, 1:2]*t
        crest = np.max(sample_h(H, lo, cell, Pg, table_z), axis=1)
        E[:, k] = crest - (zc - dmax); ZC[:, k] = zc; CR[:, k] = crest
    return E, ZC, CR


def _profile_extent(vals, s, thr):
    """Length of the contiguous run of vals > thr that contains the sample nearest s = 0."""
    i0 = int(np.argmin(np.abs(s)));
    if vals[i0] <= thr: return 0.0
    a = i0; b = i0
    while a > 0 and vals[a - 1] > thr: a -= 1
    while b < len(vals) - 1 and vals[b + 1] > thr: b += 1
    return float(s[b] - s[a])


def detect_ridges(X, table_z, r, footprints=None, gap=None, params=None, faces=None):
    """Ridges of a cloth from its vertex positions (pure, deterministic; faces = the fixed mesh topology, None = Delaunay).
    footprints: list of (M, 3) hand point sets (one per thumb side / approach tilt); default = the analytic two-tip footprint.
    Returns flat dicts sorted by the selection order (best first): x, y, theta (opposition direction, rad, [0, pi)), axis (ridge
    axis angle, [0, pi)), height (crest above the table), e (engagement depth), zc (pad-centre height), z_tip, width (cross
    width at half engagement), length (extent along the axis at half engagement), foot (footprint index), score.
    Order: min(e, e_cap) in 2 mm buckets, then length (<= 120 mm) in 4 mm buckets, then e; NMS 25 mm."""
    P = dict(RIDGE, **(params or {})); raw = footprints or [analytic_footprint()]; dtips = [tip_depth(f) for f in raw]
    footprints = [reduce_footprint(f) for f in raw]; gap = gap_points(r=r) if gap is None else gap
    H, lo = heightfield(X, table_z, r, faces, P["cell"], P["margin"]); cell = P["cell"]
    xs = np.arange(lo[0], lo[0] + (H.shape[0] - 1)*cell, P["stride"]); ys = np.arange(lo[1], lo[1] + (H.shape[1] - 1)*cell, P["stride"])
    C = np.array([(x, y) for x in xs for y in ys])
    if not len(C): return []
    C = C[sample_h(H, lo, cell, C, table_z) - table_z >= P["h_min"]]
    if not len(C): return []
    th = np.arange(P["n_theta"])*np.pi/P["n_theta"]; best = None
    for fi, fp in enumerate(footprints):
        E, ZC, CR = pinch_fit(H, lo, cell, table_z, C, th, fp, gap, P["clr"], dtips[fi])
        if best is None: best = [E, ZC, CR, np.zeros(E.shape, int)]
        else:
            m_ = E > best[0] + 1e-9
            for a_, b_ in zip(best[:3], (E, ZC, CR)): a_[m_] = b_[m_]
            best[3][m_] = fi
    E, ZC, CR, FI = best
    # direction: a thin fold is straddled over a fan of directions with the same e; take the doubled-angle circular mean of
    # the directions within `tie` of the best (the perpendicular for a symmetric fan), snapped to the grid
    near = E >= E.max(axis=1, keepdims=True) - P["tie"]
    ang = 0.5*np.arctan2((near*np.sin(2*th)).sum(1), (near*np.cos(2*th)).sum(1))
    dk_ = np.abs(((th[None, :] - ang[:, None]) + np.pi/2) % np.pi - np.pi/2); dk_[~near] = np.inf
    k = np.argmin(dk_, axis=1); e = E[np.arange(len(C)), k]; cand = np.where(e >= P["e_min"])[0]
    s = np.arange(-0.06, 0.06 + 1e-9, cell/2); gu = np.arange(-W_OPEN/2, W_OPEN/2 + 1e-9, cell/2); rows = []
    for i in cand:
        thk = float(th[k[i]]); u = np.array([np.cos(thk), np.sin(thk)]); t = np.array([-np.sin(thk), np.cos(thk)])
        z_tip = float(ZC[i, k[i]] - dtips[FI[i, k[i]]]); half = z_tip + 0.5*e[i]
        width = _profile_extent(sample_h(H, lo, cell, C[i] + s[:, None]*u, table_z), s, half)
        along = np.max(sample_h(H, lo, cell, C[i][None, None, :] + s[:, None, None]*t + gu[None, :, None]*u, table_z), axis=1)
        length = _profile_extent(along, s, half)
        if width <= 0.0 or length < P["len_min"]: continue        # the centre is not on the raised cloth (a cut end, a corner)
        key = (-round(min(e[i], P["e_cap"])/P["tie"]), -round(length/0.004), -e[i])
        rows.append((key, i, thk, z_tip, width, length))
    rows.sort(key=lambda q: q[0]); out = []
    for key, i, thk, z_tip, width, length in rows:
        if any(np.hypot(C[i, 0] - o["x"], C[i, 1] - o["y"]) < P["nms"] for o in out): continue
        out.append(dict(x=float(C[i, 0]), y=float(C[i, 1]), theta=thk, axis=float((thk + np.pi/2) % np.pi), height=float(CR[i, k[i]] - table_z),
                        e=float(e[i]), zc=float(ZC[i, k[i]]), z_tip=z_tip, width=float(width), length=float(length), foot=int(FI[i, k[i]]),
                        score=float(min(e[i], P["e_cap"]))))
    return out


def wall_crossings(X, faces, origins, u, half_ap, dedup=0.002):
    """Crossings of the triangulated cloth surface (vertices X, faces) with horizontal segments origin + s u, |s| <= half_ap
    (one segment per origin row). Returns, per segment, the sorted crossing parameters s (adjacent triangles hitting the same
    point are merged within `dedup`). Pure; used to tell cloth WALLS between the pads (a fold or the sides of a tent) from
    the air under a hollow tent, which the upper-envelope heightfield cannot."""
    X = np.asarray(X, float); F = np.asarray(faces, int); v0 = X[F[:, 0]]; e1 = X[F[:, 1]] - v0; e2 = X[F[:, 2]] - v0; d = np.array([u[0], u[1], 0.0])
    h = np.cross(d, e2); a = np.einsum("ij,ij->i", e1, h); ok = np.abs(a) > 1e-12; f = np.where(ok, 1.0/np.where(ok, a, 1.0), 0.0); out = []
    for o in np.atleast_2d(origins):
        sv = o - v0; uu = f*np.einsum("ij,ij->i", sv, h); q = np.cross(sv, e1); vv = f*(q @ d); tt = f*np.einsum("ij,ij->i", e2, q)
        hit = ok & (uu >= -1e-9) & (vv >= -1e-9) & (uu + vv <= 1 + 1e-9) & (np.abs(tt) <= half_ap)
        ts = np.sort(tt[hit]); keep = []
        for x in ts:
            if not keep or x - keep[-1] > dedup: keep.append(float(x))
        out.append(keep)
    return out


def wall_height(X, faces, c_xy, theta, z_lo, z_hi, half_ap, half_w, step=0.002):
    """Lowest pad-line height z in [z_lo, z_hi] at which each of three lines across the pad width (s_t = -half_w, 0, half_w)
    crosses the cloth surface at least twice inside the aperture (two walls for the pads to squeeze). None if no such z."""
    u = np.array([np.cos(theta), np.sin(theta)]); t = np.array([-np.sin(theta), np.cos(theta)])
    for z in np.arange(z_lo, z_hi + 1e-9, step):
        O = np.array([[c_xy[0] + st*t[0], c_xy[1] + st*t[1], z] for st in (-half_w, 0.0, half_w)])
        if all(len(cr) >= 2 for cr in wall_crossings(X, faces, O, u, half_ap)): return float(z)
    return None


def flatten(d, pre=""):
    """Nested dict -> flat dict of numbers (bools -> 0/1; None -> nan; strings and lists dropped unless numeric lists)."""
    out = {}
    for k, v in d.items():
        kk = f"{pre}{k}"
        if isinstance(v, dict): out.update(flatten(v, kk + "."))
        elif isinstance(v, (bool, np.bool_)): out[kk] = int(v)
        elif isinstance(v, (int, float, np.integer, np.floating)): out[kk] = float(v) if isinstance(v, (float, np.floating)) else int(v)
        elif v is None: out[kk] = float("nan")
        elif isinstance(v, (list, tuple)) and len(v) and all(isinstance(x, (int, float, np.integer, np.floating)) for x in v):
            for j, x in enumerate(v): out[f"{kk}.{j}"] = float(x)
    return out


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k/n; den = 1 + z*z/n; c = (p + z*z/(2*n))/den; h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/den
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


# ------------------------------------------------------------------------------------------------ garment variants
def resolve_variant(variant=None):
    """variant (dict, all optional): size (x L and W), areal_density, bend (x bend_B), doubled (bool), friction (cloth mu),
    solref (x timeconst), radius (x flex radius). Returns (garment dict, contact dict, doubled)."""
    from engine import laundry_world as L
    v = dict(variant or {}); g = dict(L.GARMENT, **GARMENT_S2); c = dict(CONTACT_S2)
    s = float(v.get("size", 1.0)); g["L"] = round(g["L"]*s/g["spacing"])*g["spacing"]; g["W"] = round(g["W"]*s/g["spacing"])*g["spacing"]
    if "areal_density" in v: g["areal_density"] = float(v["areal_density"])
    g["bend_B"] = g["bend_B"]*float(v.get("bend", 1.0)); g["radius"] = g["radius"]*float(v.get("radius", 1.0))
    c["friction"] = (float(v.get("friction", c["friction"][0])),) + tuple(c["friction"][1:])
    c["solref"] = (c["solref"][0]*float(v.get("solref", 1.0)), c["solref"][1])
    return g, c, bool(v.get("doubled", False))


def _fold_half(m, d, vadr, nvert):
    """Doubled over: the half of the garment beyond the middle vertex row across its longer side is rotated rigidly about
    that row by pi - 0.35 rad toward the upper side (edge lengths exact; the first rows end 7 mm = 2 r + 1 mm apart).
    Returns the folded vertex positions."""
    X0 = d.flexvert_xpos[vadr:vadr + nvert].copy(); c = X0.mean(0); nrm = np.linalg.svd(X0 - c)[2][2]
    a = X0[1] - X0[0]; a -= (a @ nrm)*nrm; a /= np.linalg.norm(a); b = np.cross(nrm, a)
    e1 = a if np.ptp((X0 - c) @ a) >= np.ptp((X0 - c) @ b) else b
    s1 = (X0 - c) @ e1; rows = np.unique(np.round(s1, 4)); sf = float(rows[np.argmin(np.abs(rows))]); p0 = c + sf*e1; sel = s1 > sf + 1e-6
    best = None
    for ax in (np.cross(e1, nrm), np.cross(nrm, e1)):
        q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, ax/np.linalg.norm(ax), np.pi - 0.35); R = np.zeros(9); mujoco.mju_quat2Mat(R, q)
        Xf = X0.copy(); Xf[sel] = p0 + (X0[sel] - p0) @ R.reshape(3, 3).T
        if best is None or Xf[sel, 2].mean() > best[sel, 2].mean(): best = Xf
    return best


def _set_vertices(m, d, vadr, nvert, Xf):
    X0 = d.flexvert_xpos[vadr:vadr + nvert].copy()
    for i in range(nvert):
        b = int(m.flex_vertbodyid[vadr + i]); j0 = int(m.body_jntadr[b]); nj = int(m.body_jntnum[b]); Rb = d.xmat[b].reshape(3, 3)
        A = np.stack([Rb @ m.jnt_axis[j0 + k] for k in range(nj)], 1); qv = np.linalg.lstsq(A, Xf[i] - X0[i], rcond=None)[0]
        for k in range(nj): d.qpos[int(m.jnt_qposadr[j0 + k])] += qv[k]
    mujoco.mj_forward(m, d)


def drop_spec(seed, attempt=0, nvert=None):
    rng = np.random.default_rng([int(seed), int(attempt), 7])
    rel = (float(rng.uniform(*DROP_T["x"])), float(rng.uniform(*DROP_T["y"])))
    ang = float(rng.uniform(-np.pi, np.pi)); dr = float(rng.uniform(*DROP_T["drift"]))
    return dict(release_xy=rel, drift=(dr*np.cos(ang), dr*np.sin(ang)), yaw=float(rng.uniform(-np.pi, np.pi)), pin=float(rng.uniform()),
                release_h=float(rng.uniform(*DROP_T["release_h"])))


def table_xml():
    from engine import laundry_world as L
    return L._table_spec_xml(TABLE["top"], half=(TABLE["half"][0], TABLE["half"][1], 0.02), center=TABLE["center"], name="table")


def drop_xml(g, c, pos, euler, dt=0.001):
    from engine import laundry_world as L
    return (f'<mujoco><compiler angle="radian"/>{L.EXT}<option timestep="{dt}" integrator="implicitfast"/><worldbody>'
            f'<geom name="floor" type="plane" size="2 2 0.1"/>{table_xml()}'
            f'{L.garment_xml("cloth", g, pos=pos, euler=euler, contact=c)}</worldbody></mujoco>')


def on_table_frac(X):
    lo = np.array(TABLE["center"]) - TABLE["half"]; hi = np.array(TABLE["center"]) + TABLE["half"]
    return float(np.mean(np.all((X[:, :2] >= lo) & (X[:, :2] <= hi), axis=1) & (X[:, 2] > TABLE["top"] - 0.005)))


def make_crumple(seed, variant=None, cache=True):
    """Seeded crumpled garment on the table (cloth-only scene with the same table, dt 1 ms, CG 300; DROP_T protocol above).
    Cached as npz by (seed, variant, DROP_T). Returns meta + qpos (garment slide joints) + X (vertex positions)."""
    from engine import laundry_world as L
    g, c, doubled = resolve_variant(variant); key = hashlib.sha1(json.dumps([seed, variant or {}, DROP_T], sort_keys=True).encode()).hexdigest()[:12]
    fn = os.path.join(RES, "crumples", f"seed{seed}_{key}.npz")
    if cache and os.path.exists(fn):
        z = np.load(fn, allow_pickle=True); return json.loads(str(z["meta"])) | dict(qpos=z["qpos"], X=z["X"])
    for att in range(DROP_T["max_attempts"]):
        sp = drop_spec(seed, att); pos = (sp["release_xy"][0] - sp["drift"][0], sp["release_xy"][1] - sp["drift"][1], TABLE["top"] + DROP_T["start_h"])
        euler = (0.0, 0.0, sp["yaw"]); m = L.compile_xml(drop_xml(g, c, pos, euler), pad_keys=False)
        m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS; d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        vadr = int(m.flex_vertadr[0]); nvert = int(m.flex_vertnum[0])
        if doubled: _set_vertices(m, d, vadr, nvert, _fold_half(m, d, vadr, nvert))
        X0 = d.flexvert_xpos[vadr:vadr + nvert].copy(); ip = int(min(nvert - 1, np.floor(sp["pin"]*nvert)))
        b_ = int(m.flex_vertbodyid[vadr + ip]); j0 = int(m.body_jntadr[b_]); qa = [int(m.jnt_qposadr[j0 + k]) for k in range(3)]; da = [int(m.jnt_dofadr[j0 + k]) for k in range(3)]
        Rb = d.xmat[b_].reshape(3, 3); A = np.stack([Rb @ m.jnt_axis[j0 + k] for k in range(3)], 1); q_pin0 = d.qpos[qa].copy(); p0 = X0[ip].copy()
        p_rel = np.array([sp["release_xy"][0], sp["release_xy"][1], 0.0]); dt = m.opt.timestep
        z_end = TABLE["top"] + sp["release_h"]      # the pin is lowered to just above the table: the hanging garment piles below it
        T_low = (p0[2] - z_end)/DROP_T["v_lower"]; n_pin = int(round((DROP_T["hang_T"] + T_low)/dt))
        def pin_target(t):
            if t < DROP_T["hang_T"]: return p0, np.zeros(3)
            f = min(1.0, (t - DROP_T["hang_T"])/T_low); tgt = p0 + f*(np.array([p_rel[0], p_rel[1], z_end]) - p0)
            return tgt, (np.array([p_rel[0], p_rel[1], z_end]) - p0)/T_low*(f < 1.0)
        n_max = n_pin + int(round(DROP_T["T_max"]/dt)); bad = False; s_ = 0; vmax = np.inf; t0 = time.time()
        for s_ in range(n_max):
            if s_ < n_pin:
                tgt, vel = pin_target(s_*dt); dq = np.linalg.solve(A, tgt - p0)
                d.qpos[qa] = q_pin0 + dq; d.qvel[da] = np.linalg.solve(A, vel)
            mujoco.mj_step(m, d)
            if s_ % 50 == 49:
                if L.blew_up(m, d, s_ + 1): bad = True; break
                if s_ >= n_pin:
                    vmax = float(np.abs(d.qvel).max())
                    if (s_ - n_pin + 1)*dt >= DROP_T["T_min"] and vmax < DROP_T["v_settled"]: break
        X = d.flexvert_xpos[vadr:vadr + nvert].copy(); frac = on_table_frac(X)
        meta = dict(seed=seed, variant=variant or {}, attempt=att, pos=pos, euler=euler, spec=sp, pin_vertex=ip, T=round((s_ + 1)*dt, 3),
                    vmax_end=vmax, unstable=bad, on_table=frac, nvert=nvert, wall=round(time.time() - t0, 1),
                    height_mm=round(1000*float(X[:, 2].max() - TABLE["top"]), 1))
        if not bad and frac >= DROP_T["on_table_min"]: break
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    np.savez(fn, qpos=d.qpos.copy(), X=X, meta=json.dumps(meta))
    return meta | dict(qpos=d.qpos.copy(), X=X)


# ------------------------------------------------------------------------------------------------ hand geometry for the plan
def arm_ik_w(m, d, qa, dofs, lo, hi, c_body, c_local, p_star, R_star, w_rot, iters=400):
    """precision_pinch.arm_ik with a chosen orientation weight (PP uses 0.3): w_rot 0.03 = position first, orientation pulled
    weakly toward R_star (the carry: the hanging garment does not need the grasp orientation kept)."""
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        R = d.xmat[c_body].reshape(3, 3); p = d.xpos[c_body] + R @ c_local
        e_p = p_star - p; Rerr = R_star @ R.T; e_r = 0.5*np.array([Rerr[2, 1] - Rerr[1, 2], Rerr[0, 2] - Rerr[2, 0], Rerr[1, 0] - Rerr[0, 1]])
        mujoco.mj_jac(m, d, jp, jr, p, c_body); Jm = np.vstack([jp[:, dofs], w_rot*jr[:, dofs]]); e = np.concatenate([e_p, w_rot*e_r])
        dq = np.linalg.solve(Jm.T @ Jm + 1e-4*np.eye(len(dofs)), Jm.T @ e)*0.6
        d.qpos[qa] = np.clip(d.qpos[qa] + dq, lo, hi)
        if np.linalg.norm(e_p) < 5e-4 and w_rot*np.linalg.norm(e_r) < 5e-4: break
    mujoco.mj_kinematics(m, d); R = d.xmat[c_body].reshape(3, 3)
    return float(np.linalg.norm(p_star - d.xpos[c_body] - R @ c_local)), float(np.linalg.norm(e_r))



def R_pinch(u_h, down_h, ux, tau):
    """World rotation of the hand frame: synth's opposition axis u_h -> horizontal ux, approach 'down' -> -z tilted by tau
    about ux."""
    ux = np.array(ux, float); ux /= np.linalg.norm(ux); dn = np.array([0, 0, -1.0]); tw = np.cross(dn, ux)
    dn2 = np.cos(tau)*dn + np.sin(tau)*tw; tw2 = np.cross(dn2, ux); third_h = np.cross(down_h, u_h)
    return np.stack([ux, dn2, tw2], 1) @ np.stack([u_h, down_h, third_h], 1).T


def hand_footprints(V_open, c_open, u_h, down_h, tip_flag):
    """Footprints (s_u, s_t, s_d, is_tip) of the open hand (collision vertices V_open, hand frame; pad centre c_open; tip_flag
    marks thumb / index distal-link vertices) for every thumb side x approach tilt. Returns (list of arrays, list of (sign, tau))."""
    fps, keys = [], []
    for sg in (1, -1):
        for td in TILTS_DEG:
            R = R_pinch(u_h, down_h, [sg, 0, 0], np.radians(td)); P = (V_open - c_open) @ R.T
            fps.append(np.stack([P[:, 0], P[:, 1], -P[:, 2], tip_flag.astype(float)], 1)); keys.append((sg, np.radians(td)))
    return fps, keys


def trial_setup(dt, garment_xml_str):
    """laundry_world._trial_setup with one change: the plant is built WITHOUT the H2 table (robot_plant(dt, with_table=False))
    and the S2 table + garment are appended after the robot (transplant, verified field by field). Same balance controller
    (stand mode, PP gains), arm servo (omega 120), Dex3 finger servo (kp 500, pinch_v2 rated torque), CG at 300 iterations."""
    import branch_i as BI, balance as B_
    from engine import core, laundry_world as L, precision_pinch as PP
    PP.use_construction("pinch_v2")
    S = L.robot_plant(dt, with_table=False); mr = S["m"]
    mc, Sc, rep = L.transplant(S, table_xml() + garment_xml_str, "", solver="CG"); assert rep["ok"], rep
    m = mc; d = mujoco.MjData(m); d.qpos[:] = Sc["q_settled"]; d.qvel[:] = Sc["v_settled"]; mujoco.mj_forward(m, d)
    jid, bid = PP._ids(m); J = Sc["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    C = dict(m=m, d=d, mr=mr, S=Sc, rep=rep, PP=PP, BI=BI, jid=jid, bid=bid, hb=bid("right_wrist_yaw_link"), nq_r=Sc["nq_robot"])
    C["arm_a"] = [aid_of[jid(n)] for n in PP.ARM]; C["arm_q"] = [int(m.jnt_qposadr[jid(n)]) for n in PP.ARM]; C["arm_d"] = [int(m.jnt_dofadr[jid(n)]) for n in PP.ARM]
    C["fa"] = [aid_of[jid(n)] for n in PP.FJ]; C["fq"] = [int(m.jnt_qposadr[jid(n)]) for n in PP.FJ]
    BI._set_capacity_limits(m, Sc, None)
    ctl = core.landing_controller(Sc, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(Sc["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy(); ctl._kc = None
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    fp = B_.foot_points(Sc); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(B_.foot_xy(d_st, fp[0]) + B_.foot_xy(d_st, fp[1]))
    ieff = np.array([1.0/float(Sc["Minv_key"][dof, dof]) for dof in J["dof"]]); arm_set = set(C["arm_a"])
    for i, a in enumerate(J["aid"]):
        om = PP.OMEGA_ARM if int(a) in arm_set else ctl.p["stiff"]; kp = om*om*ieff[i]; BI._as_servo(m, int(a), kp, 2.0*np.sqrt(kp*ieff[i]), float(J["tau"][i]))
    Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(PP.FJ, C["fa"]):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); tau = float(m.jnt_actfrcrange[j][1])
        BI._as_servo(m, a, PP.FINGER_KP, 2*np.sqrt(PP.FINGER_KP*I), tau*(PP.grip_frac(0.0) if n != "right_hand_thumb_0_joint" else 1.0))
    for (a_, dof, qad, tau, kp, kd) in Sc["held"]:
        if a_ not in C["fa"]: d.ctrl[a_] = Sc["q_settled"][qad]
    C["ctl"] = ctl
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand") or b == C["hb"]}
    C["hand_geoms"] = {gg for gg in range(m.ngeom) if int(m.geom_bodyid[gg]) in hand_bodies}
    C["tbl"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top"); assert C["tbl"] >= 0
    return C


# ------------------------------------------------------------------------------------------------ one trial
def run_one(seed, dt, variant=None, tag="", out_dir=None, verbose=True, record=False, plan_only=False):
    """One acquisition trial: crumple (seed, variant) on the table, fresh plant at dt, plan at T_SET from the vertex state,
    grasp, lift 15 cm, carry, hold 3 s. Returns a flat dict of numbers (FAIL_CODES legend for 'fail_code')."""
    from engine import laundry_world as L
    t_wall0 = time.time(); g, cc, doubled = resolve_variant(variant); cr = make_crumple(seed, variant)
    gx = L.garment_xml("cloth", g, pos=cr["pos"], euler=cr["euler"], contact=cc)
    C = trial_setup(dt, gx); m, d, mr, PP, BI = C["m"], C["d"], C["mr"], C["PP"], C["BI"]
    Sc = C["S"]; ctl = C["ctl"]; hb = C["hb"]; arm_q, arm_d, arm_a, fq, fa = C["arm_q"], C["arm_d"], C["arm_a"], C["fq"], C["fa"]; nq_r = C["nq_r"]
    jid, bid = C["jid"], C["bid"]; fid = 0; vadr = int(m.flex_vertadr[fid]); nvert = int(m.flex_vertnum[fid]); r = float(m.flex_radius[fid])
    assert nvert == cr["nvert"] and m.nq - nq_r == len(cr["qpos"]), (nvert, cr["nvert"], m.nq - nq_r, len(cr["qpos"]))
    d.qpos[nq_r:] = cr["qpos"]; d.qvel[Sc["nv_robot"]:] = 0.0; mujoco.mj_forward(m, d)
    tbl = C["tbl"]; fl = Sc["floor"]; tb = bid("torso_link"); robot_geoms = set(Sc["robot_geoms"]); feet = Sc["foot_geoms"]
    foot_b = [int(m.geom_bodyid[next(iter(Sc["feet"][i]))]) for i in (0, 1)]; pel = bid("pelvis")
    lo = np.array([mr.jnt_range[jid(n)][0] + 0.01 for n in PP.ARM]); hi = np.array([mr.jnt_range[jid(n)][1] - 0.01 for n in PP.ARM])
    # --- one aperture family per open aperture (PP.synth; pad depth by PP's scan order: first with exact opposition and PP's
    #     box-clearance score, else first with exact opposition; PP's box-clearance score is a rigid-box criterion, the cloth
    #     clearance is checked here with the hand's own geometry) and the open hand's footprints
    hand = PP.Hand(mr); h_c = 0.006; H_ = 0.006; FAMS = {}
    for a_open in APERTURES:
        cand_ = []
        for e_ in (0.0015, 0.003, 0.005, 0.008):
            q_o, fr_ = PP.synth(hand, "pinch", a_open, e_, h_c, H_); cand_.append((e_, fr_))
            if fr_["cost"] < 1e-3 and fr_["clear_score"] > -1e-4: break
        e_sel, fr_sel = next(((e_, f_) for e_, f_ in cand_ if f_["cost"] < 1e-3 and f_["clear_score"] > -1e-4), None) or next(((e_, f_) for e_, f_ in cand_ if f_["cost"] < 1e-3), cand_[0])
        uh_ = np.asarray(fr_sel["u"], float); dh_ = np.asarray(fr_sel["down"], float); fl_ = []; x_ = fr_sel["x"]
        for w in np.linspace(a_open, 0.0, 9):
            q_w, fw = PP.synth(hand, "pinch", float(w), e_sel, h_c, H_, x0=x_); x_ = fw["x"]; hand.set(q_w); V = hand.verts_hand(stride=1)
            tips = np.vstack([V["right_hand_thumb_2_link"], V["right_hand_index_1_link"]])
            fl_.append(dict(w=float(w), q=np.array([q_w[n] for n in PP.FJ]), c=np.asarray(fw["c"], float), tips=tips,
                            V=np.vstack(list(V.values())) if w == a_open else None,
                            flag=np.concatenate([np.full(len(v_), k_ in ("right_hand_thumb_2_link", "right_hand_index_1_link")) for k_, v_ in V.items()]) if w == a_open else None))
        fps_, fkeys_ = hand_footprints(fl_[0]["V"][::3], fl_[0]["c"], uh_, dh_, fl_[0]["flag"][::3])
        FAMS[a_open] = dict(fam=fl_, e_pad=e_sel, u_h=uh_, down_h=dh_, fps=fps_, fkeys=fkeys_, gap=gap_points(w_open=a_open, r=r), cost=float(fr_sel["cost"]))
    A0 = APERTURES[0]; fam = FAMS[A0]["fam"]; e_pad = FAMS[A0]["e_pad"]; u_h = FAMS[A0]["u_h"]; down_h = FAMS[A0]["down_h"]
    fps, fkeys, gap = FAMS[A0]["fps"], FAMS[A0]["fkeys"], FAMS[A0]["gap"]
    faces = m.flex_elem[m.flex_elemdataadr[fid]:m.flex_elemdataadr[fid] + 3*m.flex_elemnum[fid]].reshape(-1, 3).copy()
    def low_of(k, R):    # depth of the lowest tip point below the pad centre (world z) for family member k at rotation R
        return float(-(((fam[k]["tips"] - fam[k]["c"]) @ R.T)[:, 2]).min())
    def dk_new(qf, qa=None):
        dk = mujoco.MjData(mr); dk.qpos[:] = d.qpos[:nq_r]
        for qa_, v in zip(fq, qf): dk.qpos[qa_] = v
        if qa is not None: dk.qpos[arm_q] = qa
        return dk
    # --- controller loop state
    alpha = dt/(PP.LAG + dt); tg = np.array(d.ctrl); tgt_f = None; fz_prev = 1e3; every = max(1, int(round(0.005/dt)))
    S_ = SCHED; nsteps = int(round(S_["T_END"]/dt)); q_arm0 = d.qpos[arm_q].copy(); qf0 = d.qpos[fq].copy(); q_open = fam[0]["q"]
    plan = None; info = dict(fail_code=0); st = dict(nonfoot=False, upright_min=1.0, nan=False, table_hold=0, floor_hold=0, robot_cloth_hold=0)
    foot_path = [0.0, 0.0]; foot_prev = None; pel0 = d.xpos[pel][:2].copy(); pel_drift = 0.0; snaps = {}; trace = []
    P_set = None; P_rel0 = None; slip_mean = 0.0; slip_max = 0.0; z_grasp0 = None; rise_min_hold = np.inf; recent = []
    q_fam = None; body_ik_done = []; q_lift = q_carry = q_sq = None
    hand_geoms = C["hand_geoms"]; hgA = np.array(sorted(hand_geoms)); other_robot = np.array(sorted(robot_geoms - hand_geoms))
    names = {gg: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gg])) or "").replace("right_hand_", "") for gg in hand_geoms}
    pads = {fn_: (hand.prof[fn_]["b"],) + tuple(np.asarray(v, float) for v in hand.padf(fn_, e_pad)) for fn_ in ("thumb", "index")}
    def pad_gap():
        P_ = {fn_: (d.xpos[b] + d.xmat[b].reshape(3, 3) @ p_, d.xmat[b].reshape(3, 3) @ n_) for fn_, (b, p_, n_) in pads.items()}
        return float(np.linalg.norm(P_["thumb"][0] - P_["index"][0])), P_
    states = {}
    def smooth(x): x = float(np.clip(x, 0, 1)); return x*x*(3 - 2*x)

    def make_plan():
        nonlocal fam
        X = d.flexvert_xpos[vadr:vadr + nvert].copy()
        ridges = detect_ridges(X, TABLE["top"], r, footprints=fps, gap=gap, faces=faces)
        out = dict(n_ridges=len(ridges), ridges=ridges[:12], X_plan=X)
        if not ridges: out["fail"] = 1; return out
        tried = 0; n_coll = [0]; n_nowall = [0]; ik_log = out.setdefault("ik_log", []); Hh, lo_h = heightfield(X, TABLE["top"], r, faces)
        def cloth_clear(qa0, qa1, n=10):      # open hand's collision points along a joint-space path vs the cloth heightfield
            mn = np.inf
            for f_ in np.linspace(0, 1, n + 1):
                dk_ = dk_new(fam[0]["q"], qa0 + f_*(qa1 - qa0)); mujoco.mj_kinematics(mr, dk_)
                Pw = dk_.xpos[hb] + fam[0]["V"][::10] @ dk_.xmat[hb].reshape(3, 3).T
                hz = sample_h(Hh, lo_h, RIDGE["cell"], Pw[:, :2], TABLE["top"]); on = hz > TABLE["top"] + 0.001      # only where there is cloth
                if on.any(): mn = min(mn, float(np.min(Pw[on, 2] - hz[on])))
            return mn
        for ri, rd in enumerate(ridges[:12]):
            # every footprint (thumb side, tilt) recomputed at this ridge's centre and theta; feasible ones by the rule's order
            opts = []
            for a_open in APERTURES:
                FA = FAMS[a_open]
                for fi, fp in enumerate(FA["fps"]):
                    E, ZC, CR = pinch_fit(Hh, lo_h, RIDGE["cell"], TABLE["top"], np.array([[rd["x"], rd["y"]]]), np.array([rd["theta"]]), fp, FA["gap"], dtip=tip_depth(fp))
                    if E[0, 0] >= RIDGE["e_min"]: opts.append((round(min(E[0, 0], RIDGE["e_cap"])/RIDGE["tie"]), a_open, abs(FA["fkeys"][fi][1]), E[0, 0], fi, ZC[0, 0]))
            opts.sort(key=lambda o: (-o[0], o[1], o[2], -o[3]))
            for (_, a_open, _, e_, fi, zc) in opts:
                FA = FAMS[a_open]; fam = FA["fam"]; fp = FA["fps"][fi]
                sg, tau = FA["fkeys"][fi]; ux = sg*np.array([np.cos(rd["theta"]), np.sin(rd["theta"]), 0.0]); R = R_pinch(FA["u_h"], FA["down_h"], ux, tau)
                crest = zc - tip_depth(fp) + e_
                zw = wall_height(X, faces, (rd["x"], rd["y"]), rd["theta"], zc, min(crest - RIDGE["e_min"] + tip_depth(fp), np.inf if ABOVE_PADS is None else crest - ABOVE_PADS), a_open/2 - r, PAD_HALF_W)
                if zw is None: n_nowall[0] += 1; continue
                e_ = crest - (zw - tip_depth(fp)); zc = zw
                p_c = np.array([rd["x"], rd["y"], zc]); tried += 1
                dk = dk_new(fam[0]["q"]); e1 = PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, fam[0]["c"], p_c + [0, 0, 0.10], R); q_pre = dk.qpos[arm_q].copy()
                e2 = PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, fam[0]["c"], p_c, R)
                if len(ik_log) < 60: ik_log.append((round(1000*a_open), round(float(np.degrees(tau))), int(sg), round(1000*e1[0], 1), round(1000*e2[0], 1), round(1000*(zc - TABLE["top"]), 1), ri))
                if e1[0] < IK_OK and e2[0] < IK_OK:
                    q_gr = dk.qpos[arm_q].copy(); c_desc = path_clear(q_pre, q_gr)
                    if c_desc < CLEAR_MIN: n_coll[0] += 1; continue
                    q_via = "none"; c_app = None; cc_app = None
                    for vx, vz in ((0.12, 0.22), (0.12, 0.30), (p_c[0], 0.22), (p_c[0], 0.30)):     # first clear via, in this order
                        dk = dk_new(fam[0]["q"], q_pre); ev = PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, fam[0]["c"], np.array([vx, p_c[1], TABLE["top"] + vz]), R)
                        qv_ = dk.qpos[arm_q].copy()
                        if ev[0] > 0.005: continue
                        cb_ = min(path_clear(q_arm0, qv_), path_clear(qv_, q_pre)); cc_ = min(cloth_clear(q_arm0, qv_), cloth_clear(qv_, q_pre))
                        if cb_ >= CLEAR_MIN and cc_ >= CLOTH_CLEAR: q_via, c_app, cc_app = qv_, cb_, cc_; break
                    if isinstance(q_via, str):
                        cb_ = path_clear(q_arm0, q_pre, n=8); cc_ = cloth_clear(q_arm0, q_pre)
                        if cb_ < CLEAR_MIN or cc_ < CLOTH_CLEAR: n_coll[0] += 1; continue
                        q_via, c_app, cc_app = None, cb_, cc_
                    z_tip = zc - low_of(0, R)
                    out.update(ridge_index=ri, ridge=rd, e=float(e_), foot=fi, aperture=a_open, e_pad=FA["e_pad"], sign=sg, tilt_deg=float(np.degrees(tau)), R=R, p_c=p_c, z_tip=z_tip,
                               q_pre=q_pre, q_via=q_via, ik_pre_mm=1000*e1[0], ik_grasp_mm=1000*e2[0], n_ik_tried=tried, n_collide=n_coll[0],
                               clear_approach_mm=1000*c_app, clear_descent_mm=1000*c_desc, cloth_clear_approach_mm=1000*cc_app, n_nowall=n_nowall[0])
                    return out
        out["fail"] = 2; out["n_ik_tried"] = tried; out["n_collide"] = n_coll[0]; out["n_nowall"] = n_nowall[0]; return out

    def p_c_of(k):
        return np.array([plan["p_c"][0], plan["p_c"][1], plan["z_tip"] - PRESS + low_of(k, plan["R"])])

    def solve_family(q_seed):
        outq = []; res = []; dk = dk_new(fam[0]["q"], q_seed)
        for k in range(len(fam)):
            for qa_, v in zip(fq, fam[k]["q"]): dk.qpos[qa_] = v
            res.append(PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, fam[k]["c"], p_c_of(k), plan["R"])[0]); outq.append(dk.qpos[arm_q].copy())
        return outq, res

    bn_ = lambda g_: mujoco.mj_id2name(mr, mujoco.mjtObj.mjOBJ_BODY, int(mr.geom_bodyid[g_])) or ""
    coll_ = [g_ for g_ in range(mr.ngeom) if (mr.geom_contype[g_] or mr.geom_conaffinity[g_]) and g_ in Sc["robot_geoms"]]
    arm_cg = [g_ for g_ in coll_ if bn_(g_).startswith(("right_shoulder_yaw", "right_elbow", "right_wrist", "right_hand"))]
    body_cg = [g_ for g_ in coll_ if not bn_(g_).startswith(("right_shoulder", "right_elbow", "right_wrist", "right_hand"))]
    ft_ = np.zeros(6)
    def body_clear(qa, qf=None):
        dk = dk_new(fam[0]["q"] if qf is None else qf, qa); mujoco.mj_kinematics(mr, dk)
        return min(mujoco.mj_geomDistance(mr, dk, g1, g2, 0.05, ft_) for g1 in arm_cg for g2 in body_cg)
    def path_clear(qa0, qa1, qf=None, n=4):
        return min(body_clear(qa0 + f_*(qa1 - qa0), qf) for f_ in np.linspace(0, 1, n + 1))

    def fk_pad(qa):
        dk = dk_new(fam[0]["q"], qa); mujoco.mj_kinematics(mr, dk); return dk.xpos[hb] + dk.xmat[hb].reshape(3, 3) @ fam[0]["c"]

    def fam_at(sv):
        k = sv*(len(fam) - 1); i0 = int(min(np.floor(k), len(fam) - 2)); a_ = k - i0
        return (1 - a_)*fam[i0]["q"] + a_*fam[i0 + 1]["q"], (1 - a_)*q_fam[i0] + a_*q_fam[i0 + 1]

    def carry_target(q_from, R):
        """Highest reachable grid point >= edge_clear outside the table footprint (garment-independent rule)."""
        lo_t = np.array(TABLE["center"]) - TABLE["half"]; hi_t = np.array(TABLE["center"]) + TABLE["half"]; best = None
        for z in sorted(CARRY_GRID["z"], reverse=True):
            for x in CARRY_GRID["x"]:
                for y in CARRY_GRID["y"]:
                    dxy = np.maximum(np.maximum(lo_t - [x, y], [x, y] - hi_t), 0.0); clear = float(np.linalg.norm(dxy))
                    if clear < CARRY_GRID["edge_clear"]: continue
                    dk = dk_new(fam[-1]["q"], q_from); e_ = arm_ik_w(mr, dk, arm_q, arm_d, lo, hi, hb, fam[-1]["c"], np.array([x, y, z]), R, CARRY_GRID["w_rot"])
                    if e_[0] < CARRY_GRID["ik_ok"] and (best is None or clear > best[1]):
                        qc_ = dk.qpos[arm_q].copy(); cb_ = path_clear(q_from, qc_, qf=fam[-1]["q"])
                        if cb_ >= CLEAR_MIN: best = ((x, y, z), clear, qc_, e_, cb_)
            if best is not None: return best
        return None

    t_plan_wall = 0.0
    for s_ in range(nsteps):
        t = s_*dt; k_c = int(round(t/0.002, 6))
        if t >= S_["T_SET"] and plan is None:
            tw = time.time(); plan = make_plan(); t_plan_wall = time.time() - tw
            if "aperture" in plan:
                e_pad = plan["e_pad"]; q_open = fam[0]["q"]
                pads.update({fn_: (hand.prof[fn_]["b"],) + tuple(np.asarray(v, float) for v in hand.padf(fn_, e_pad)) for fn_ in ("thumb", "index")})
            if plan_only:
                return dict(ik_log=plan.get("ik_log"), n_ridges=plan["n_ridges"], fail=plan.get("fail", 0), aperture=plan.get("aperture"), n_nowall=plan.get("n_nowall"), pad_h=None if "p_c" not in plan else round(1000*(plan["p_c"][2] - TABLE["top"]), 1), ridge=plan.get("ridge"), e=plan.get("e"), tilt_deg=plan.get("tilt_deg"),
                            sign=plan.get("sign"), n_ik_tried=plan.get("n_ik_tried"), ik_grasp_mm=plan.get("ik_grasp_mm"), plan_wall_s=round(t_plan_wall, 1), n_collide=plan.get("n_collide"), via=plan.get("q_via") is not None, clear_app=plan.get("clear_approach_mm"), clear_desc=plan.get("clear_descent_mm"),
                            ridges=[(round(r_["x"], 3), round(r_["y"], 3), round(1000*r_["e"]), round(1000*r_["length"])) for r_ in plan["ridges"]])
            if "fail" in plan: info["fail_code"] = plan["fail"]; break
            q_fam, ik_res = solve_family(plan["q_pre"]); plan["family_ik_max_mm"] = 1000*max(ik_res)
            plan["fk_pre"] = fk_pad(plan["q_pre"]).round(4).tolist(); plan["fk_grasp"] = fk_pad(q_fam[0]).round(4).tolist(); plan["p_c_list"] = plan["p_c"].round(4).tolist()
            if verbose: print(tag, "PLAN", json.dumps({k: plan[k] for k in ("fk_pre", "fk_grasp", "p_c_list")}), flush=True)
            if verbose: print(tag, "PLAN", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in plan.items() if k in ("n_ridges", "ridge_index", "e", "tilt_deg", "sign", "ik_pre_mm", "ik_grasp_mm", "family_ik_max_mm", "z_tip")}), flush=True)
        if k_c != ctl._kc:
            ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0)
            if plan is None or t < S_["T_SET"]: qa_t = q_arm0; qf_t = qf0
            elif t < S_["T_PRE"] and plan["q_via"] is None:      # no clear via: one joint-space move rest -> pre-grasp
                x = smooth((t - S_["T_SET"])/(S_["T_PRE"] - S_["T_SET"])); qa_t = q_arm0 + x*(plan["q_pre"] - q_arm0); qf_t = qf0 + min(1.0, 2*x)*(q_open - qf0)
            elif t < S_["T_VIA"]: x = smooth((t - S_["T_SET"])/(S_["T_VIA"] - S_["T_SET"])); qa_t = q_arm0 + x*(plan["q_via"] - q_arm0); qf_t = qf0 + x*(q_open - qf0)
            elif t < S_["T_PRE"]: qa_t = plan["q_via"] + smooth((t - S_["T_VIA"])/(S_["T_PRE"] - S_["T_VIA"]))*(plan["q_pre"] - plan["q_via"]); qf_t = q_open
            elif t < S_["T_DESC"]:
                if t >= S_["T_PRE"] + 0.2*len(body_ik_done) and len(body_ik_done) < 6:      # pinch_v2 body_ik
                    q_fam, ik_res = solve_family(q_fam[0]); body_ik_done.append(round(t, 3)); plan.setdefault("body_ik", []).append((round(t, 3), round(1000*max(ik_res), 2), fk_pad(q_fam[0]).round(4).tolist()))
                qa_t = plan["q_pre"] + smooth((t - S_["T_PRE"])/(S_["T_DESC"] - S_["T_PRE"]))*(q_fam[0] - plan["q_pre"]); qf_t = q_open
            elif t < S_["T_CLOSE"]: qf_t, qa_t = fam_at(smooth((t - S_["T_DESC"])/(S_["T_CLOSE"] - S_["T_DESC"])))
            elif t < S_["T_SQ"]: qf_t, qa_t = fam_at(1.0)
            elif t < S_["T_LIFT"]:
                if q_lift is None:
                    q_sq = fam_at(1.0)[1]; dk = dk_new(fam[-1]["q"], q_sq); mujoco.mj_kinematics(mr, dk)
                    ph = dk.xpos[hb].copy(); Rh = dk.xmat[hb].reshape(3, 3).copy()
                    e_l = PP.arm_ik(mr, dk, arm_q, arm_d, lo, hi, hb, np.zeros(3), ph + [0, 0, LIFT], Rh); q_lift = dk.qpos[arm_q].copy(); plan["ik_lift_mm"] = 1000*e_l[0]
                    ct = carry_target(q_lift, Rh)
                    if ct is None: q_carry = q_lift.copy(); plan["carry"] = None
                    else: q_carry = ct[2]; plan["carry"] = dict(x=ct[0][0], y=ct[0][1], z=ct[0][2], clear=ct[1], ik_mm=1000*ct[3][0], ori_err=ct[3][1], body_clear_mm=1000*ct[4])
                    plan["lift_body_clear_mm"] = 1000*path_clear(q_sq, q_lift, qf=fam[-1]["q"])
                qf_t = fam_at(1.0)[0]; qa_t = q_sq + smooth((t - S_["T_SQ"])/(S_["T_LIFT"] - S_["T_SQ"]))*(q_lift - q_sq)
            else:
                qf_t = fam_at(1.0)[0]; qa_t = q_lift + smooth((t - S_["T_LIFT"])/(S_["T_CARRY"] - S_["T_LIFT"]))*(q_carry - q_lift)
            tg[arm_a] = qa_t; tg[fa] = qf_t
            for (a_, dof, qad, tau, kp, kd) in Sc["held"]:
                if a_ not in fa: tg[a_] = Sc["q_settled"][qad]
            tgt_f = tg.copy() if tgt_f is None else tgt_f
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        BI.backemf_brake(m, d, Sc); mujoco.mj_step(m, d)
        if s_ % every: continue
        if L.blew_up(m, d, s_ + 1): st["nan"] = True; break
        n = d.ncon; GE = d.contact.geom[:n]; FLX = d.contact.flex[:n]; rigid = (FLX[:, 0] < 0) & (FLX[:, 1] < 0); fz = 0.0
        for ci in np.where(rigid & ((GE[:, 0] == fl) | (GE[:, 1] == fl)))[0]:
            fv = np.zeros(6); mujoco.mj_contactForce(m, d, int(ci), fv); fz += fv[0]; oth = GE[ci, 1] if GE[ci, 0] == fl else GE[ci, 0]
            if oth not in feet and oth in robot_geoms: st["nonfoot"] = True
        fz_prev = fz; st["upright_min"] = min(st["upright_min"], float(d.xmat[tb][8]))
        if s_ % max(1, int(round(0.05/dt))) == 0:
            fxy = [d.xpos[b][:2].copy() for b in foot_b]
            if foot_prev is not None: foot_path = [foot_path[i] + float(np.linalg.norm(fxy[i] - foot_prev[i])) for i in (0, 1)]
            foot_prev = fxy; pel_drift = max(pel_drift, float(np.linalg.norm(d.xpos[pel][:2] - pel0)))
        hc, tc = L._flex_hand_contacts(m, d, fid, hand_geoms, {tbl})
        mine = (FLX[:, 0] == fid) | (FLX[:, 1] == fid); gk = np.where(FLX[:, 0] == fid, GE[:, 1], GE[:, 0])
        n_floor = int(np.sum(mine & (gk == fl))); n_tbl = len(tc); n_body = int(np.sum(mine & np.isin(gk, other_robot)))
        X = d.flexvert_xpos[vadr:vadr + nvert]; Rh_ = d.xmat[hb].reshape(3, 3); ph_ = d.xpos[hb]
        vin = sorted({v for c_ in hc for v in c_[1]})
        if S_["T_LIFT"] - 0.1 <= t < S_["T_LIFT"]: recent.extend(vin)
        if plan is not None and z_grasp0 is None and vin and t >= S_["T_SQ"] - 0.05: z_grasp0 = float(X[vin, 2].mean())
        if t >= S_["T_CARRY"] and P_set is None:
            P_set = sorted(set(vin));
            if P_set: P_rel0 = (X[P_set] - ph_) @ Rh_
        if P_set and t >= S_["T_CARRY"]:
            rel = (X[P_set] - ph_) @ Rh_; dv = np.linalg.norm(rel - P_rel0, axis=1); slip_mean = max(slip_mean, float(dv.mean())); slip_max = max(slip_max, float(dv.max()))
            if z_grasp0 is not None: rise_min_hold = min(rise_min_hold, float(X[P_set, 2].mean()) - z_grasp0)
        if t >= S_["T_CARRY"]:
            st["table_hold"] += n_tbl > 0; st["floor_hold"] += n_floor > 0; st["robot_cloth_hold"] += n_body > 0
        row = dict(t=round(t, 3), n_hand=len(hc), fn_hand=round(sum(c_[2] for c_ in hc), 3), n_vert_hand=len(vin), n_table=n_tbl, n_floor=n_floor, n_body=n_body,
                   zmin_mm=round(1000*float(X[:, 2].min() - TABLE["top"]), 1), zmax_mm=round(1000*float(X[:, 2].max() - TABLE["top"]), 1),
                   grasp_rise_mm=round(1000*(float(X[vin, 2].mean()) - z_grasp0), 1) if (vin and z_grasp0 is not None) else None,
                   aperture_mm=round(1000*float(np.linalg.norm(d.xpos[bid("right_hand_thumb_2_link")] - d.xpos[bid("right_hand_index_1_link")])), 1),
                   hand=[round(float(v), 3) for v in ph_], slip_mean_mm=round(1000*slip_mean, 2), links=sorted({names[c_[0]] for c_ in hc}),
                   pad_gap_mm=round(1000*pad_gap()[0], 1), pad_mid=[round(float(v), 4) for v in 0.5*(pad_gap()[1]["thumb"][0] + pad_gap()[1]["index"][0])])
        if s_ % max(1, int(round(0.1/dt))) == 0:
            trace.append(row)
            if verbose and s_ % max(1, int(round(0.5/dt))) == 0: print(tag, json.dumps(row), flush=True)
        if record:
            for nm_, tt_ in (("plan", S_["T_SET"] + 0.01), ("pre_close", S_["T_DESC"] - 0.01), ("mid_close", 0.5*(S_["T_DESC"] + S_["T_CLOSE"])), ("closed", S_["T_SQ"] - 0.01),
                             ("lift_mid", 0.5*(S_["T_SQ"] + S_["T_LIFT"])), ("lift_end", S_["T_LIFT"] - 0.01), ("carry_end", S_["T_CARRY"] - 0.01), ("hold_end", S_["T_END"] - 0.01)):
                if nm_ not in states and t >= tt_: states[nm_] = d.qpos.copy().round(6).tolist()
        for nm_, tt_ in (("pre_close", S_["T_DESC"] - 0.01), ("closed", S_["T_SQ"] - 0.01), ("lift_end", S_["T_LIFT"] - 0.01), ("carry_end", S_["T_CARRY"] - 0.01), ("hold_end", S_["T_END"] - 0.01)):
            if nm_ not in snaps and t >= tt_: snaps[nm_] = row
    # --- verdict
    held_end = snaps.get("hold_end", {}).get("n_hand", 0) > 0
    rise_lift = snaps.get("lift_end", {}).get("grasp_rise_mm")
    robot_ok = (not st["nonfoot"]) and st["upright_min"] > GATES["upright"] and max(foot_path) < GATES["foot_path"] and pel_drift < GATES["pelvis_drift"]
    off_table = st["table_hold"] == 0 and st["floor_hold"] == 0
    lift_ok = rise_lift is not None and rise_lift >= 1000*GATES["lift"] - 1e-6 and rise_min_hold >= GATES["lift"] - 1e-6
    slip_ok = bool(P_set) and slip_mean < GATES["slip_mean"]
    fc = info["fail_code"]
    if fc == 0:
        if st["nan"]: fc = 11
        elif snaps.get("closed", {}).get("n_hand", 0) == 0 or snaps.get("closed", {}).get("n_vert_hand", 0) == 0: fc = 3
        elif snaps.get("lift_end", {}).get("n_hand", 0) == 0: fc = 4
        elif snaps.get("carry_end", {}).get("n_hand", 0) == 0: fc = 5
        elif not held_end: fc = 6
        elif not lift_ok: fc = 9
        elif not off_table: fc = 7
        elif not slip_ok: fc = 8
        elif not robot_ok: fc = 10
    # an empty close is "not captured" even if the cloth was touched by the tips' outsides: check the zmax at lift end
    passed = fc == 0
    pl = plan or {}; rd = pl.get("ridge") or {}
    res = dict(seed=seed, dt=dt, construction=int(CONSTRUCTION[1:]), passed=passed, fail_code=fc, n_ridges=pl.get("n_ridges", 0), ridge_index=pl.get("ridge_index", -1),
               ridge=dict(x=rd.get("x"), y=rd.get("y"), axis_deg=None if not rd else float(np.degrees(rd["axis"])), height_mm=None if not rd else 1000*rd["height"],
                          width_mm=None if not rd else 1000*rd["width"], length_mm=None if not rd else 1000*rd["length"]),
               e_mm=None if "e" not in pl else 1000*pl["e"], aperture_mm=None if "aperture" not in pl else 1000*pl["aperture"], tilt_deg=pl.get("tilt_deg"), thumb_sign=pl.get("sign"), n_ik_tried=pl.get("n_ik_tried"),
               n_collide=pl.get("n_collide"), n_nowall=pl.get("n_nowall"), cloth_clear_approach_mm=pl.get("cloth_clear_approach_mm"), pad_height_mm=None if "p_c" not in pl else 1000*(pl["p_c"][2] - TABLE["top"]), clear_approach_mm=pl.get("clear_approach_mm"), clear_descent_mm=pl.get("clear_descent_mm"), via_used=None if not pl else pl.get("q_via") is not None,
               lift_body_clear_mm=pl.get("lift_body_clear_mm"),
               ik_grasp_mm=pl.get("ik_grasp_mm"), family_ik_max_mm=pl.get("family_ik_max_mm"), ik_lift_mm=pl.get("ik_lift_mm"),
               carry=pl.get("carry") or dict(x=None, y=None, z=None, clear=None, ik_mm=None, body_clear_mm=None),
               grasp_rise_lift_mm=rise_lift, grasp_rise_min_hold_mm=None if not np.isfinite(rise_min_hold) else 1000*rise_min_hold,
               slip_mean_mm=1000*slip_mean, slip_max_mm=1000*slip_max, n_pinched=len(P_set or []),
               hold_table_samples=st["table_hold"], hold_floor_samples=st["floor_hold"], hold_robot_body_samples=st["robot_cloth_hold"],
               closed_n_hand=snaps.get("closed", {}).get("n_hand"), closed_fn=snaps.get("closed", {}).get("fn_hand"), closed_aperture_mm=snaps.get("closed", {}).get("aperture_mm"),
               hold_end_n_hand=snaps.get("hold_end", {}).get("n_hand"), hold_end_zmin_mm=snaps.get("hold_end", {}).get("zmin_mm"),
               upright_min=st["upright_min"], nonfoot=st["nonfoot"], foot_path_max_mm=1000*max(foot_path), pelvis_drift_mm=1000*pel_drift, robot_ok=robot_ok,
               nan=st["nan"], nvert=nvert, crumple_height_mm=cr["height_mm"], crumple_attempt=cr["attempt"], crumple_on_table=cr["on_table"],
               wall_s=time.time() - t_wall0, plan_wall_s=t_plan_wall, sim_s=S_["T_END"], peak_rss_gb=L.peak_rss_gb())
    flat = flatten(res)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        full = dict(flat=flat, fail=FAIL_CODES[fc], variant=variant or {}, tag=tag, snaps=snaps, trace=trace,
                    ridges=[{k: float(v) for k, v in r_.items()} for r_ in pl.get("ridges", [])], crumple={k: v for k, v in cr.items() if k not in ("qpos", "X")})
        if record: full["states"] = states; full["garment_xml"] = gx; full["body_ik"] = pl.get("body_ik")
        if record: full["X_plan"] = np.asarray(pl.get("X_plan")).round(4).tolist() if pl.get("X_plan") is not None else None
        json.dump(full, open(os.path.join(out_dir, f"{tag or f's{seed}_dt{dt}'}.json"), "w"), indent=1, default=float)
    if verbose: print("RESULT", tag, FAIL_CODES[fc], json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in flat.items()}), flush=True)
    return flat


# ------------------------------------------------------------------------------------------------ sets
def code_hash():
    h = hashlib.sha256()
    for f in ("src/engine/cloth_acquire.py", "src/engine/laundry_world.py", "src/engine/precision_pinch.py"):
        h.update(open(os.path.join(ROOT, f), "rb").read())
    return h.hexdigest()[:16]


def sealed_draws():
    """Frozen draw (SEALED_DRAW_SEED): one variant per sealed seed, every adversarial garment class that applies at table
    height and every simulator randomization of LAUNDRY_SPEC, jointly. 'doubled' on a quarter of the draws."""
    rng = np.random.default_rng(SEALED_DRAW_SEED); out = []
    for s in SEALED_SEEDS:
        out.append(dict(seed=s, variant=dict(size=round(float(rng.uniform(0.7, 1.3)), 3), areal_density=round(float(rng.uniform(0.15, 0.40)), 3),
                                             bend=round(float(np.exp(rng.uniform(np.log(0.5), np.log(2.0)))), 3), doubled=bool(rng.uniform() < 0.25),
                                             friction=round(float(rng.uniform(0.6, 1.0)), 3), solref=round(float(rng.uniform(0.8, 1.25)), 3),
                                             radius=round(float(rng.uniform(0.75, 1.25)), 3))))
    return out


def _job(a):
    seed, dt, variant, tag, out_dir = a
    fn = os.path.join(out_dir, f"{tag}.json")
    if os.path.exists(fn): return json.load(open(fn))["flat"]
    try:
        return run_one(seed, dt, variant, tag=tag, out_dir=out_dir, verbose=False, record=True)
    except Exception as ex:      # a crash is a recorded failure, never a silent drop
        import traceback
        r = dict(seed=seed, dt=dt, passed=0, fail_code=12); os.makedirs(out_dir, exist_ok=True)
        json.dump(dict(flat=r, fail="setup", error=traceback.format_exc(), variant=variant or {}, tag=tag), open(fn, "w"), indent=1)
        return r


def run_set(jobs, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    out = []
    # crumples first, serially per seed (cheap, cached), so workers never race on the same cache file
    for (seed, dt, variant, tag, od) in jobs: make_crumple(seed, variant)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for j, r in zip(jobs, ex.map(_job, jobs)):
            out.append(r); print("DONE", j[3], FAIL_CODES[int(r["fail_code"])], f"wall {r.get('wall_s', 0):.0f}s", flush=True)
    return out


def summarize_set(name):
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, name, "*.json"))) if not f.endswith("manifest.json")]
    S = {}
    for dt in DTS:
        rr = [r for r in rows if abs(r["flat"]["dt"] - dt) < 1e-9]; k = sum(int(r["flat"]["passed"]) for r in rr)
        fails = {}
        for r in rr:
            if not r["flat"]["passed"]: fails[r["fail"]] = fails.get(r["fail"], 0) + 1
        S[f"dt{dt}"] = dict(n=len(rr), passed=k, rate=None if not rr else round(k/len(rr), 3), wilson95=wilson(k, len(rr)), fails=fails,
                           wall_mean_s=None if not rr else round(float(np.mean([r["flat"].get("wall_s", 0) for r in rr])), 1))
    both = {}
    for r in rows: both.setdefault(r["flat"]["seed"], []).append(int(r["flat"]["passed"]))
    kb = sum(all(v) and len(v) == len(DTS) for v in both.values()); S["both_dt"] = dict(n=len(both), passed=kb, wilson95=wilson(kb, len(both)))
    json.dump(S, open(os.path.join(RES, f"summary_{name}.json"), "w"), indent=1)
    return S


def set_table(name):
    """Markdown rows per trial of a set: variant, outcome per dt, planning counts, capture / lift numbers."""
    rows = {}
    for f in sorted(glob.glob(os.path.join(RES, name, "s*.json"))):
        R = json.load(open(f)); fl = R["flat"]; rows.setdefault(int(fl["seed"]), {})[fl["dt"]] = (R, fl)
    L_ = ["| seed | size | density | bend x | doubled | mu | solref x | radius x | dt 1 ms | dt 0.5 ms | ridges | wall-feasible poses rejected (no walls / collide) | aperture mm | pad height mm | squeeze N at close |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def g(fl, k, nd=0):
        v = fl.get(k); return "" if v is None or (isinstance(v, float) and v != v) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
    for sd in sorted(rows):
        by = rows[sd]; R1, f1 = by.get(0.001, (None, {})); R2, f2 = by.get(0.0005, (None, {})); v = (R1 or R2)["variant"] if (R1 or R2) else {}
        L_.append(f"| {sd} | {v.get('size', 1.0)} | {v.get('areal_density', 0.20)} | {v.get('bend', 1.0)} | {'yes' if v.get('doubled') else 'no'} | {v.get('friction', 0.8)} | {v.get('solref', 1.0)} | {v.get('radius', 1.0)} | "
                  f"{R1['fail'] if R1 else ''} | {R2['fail'] if R2 else ''} | {g(f1, 'n_ridges')} | {g(f1, 'n_nowall')} / {g(f1, 'n_collide')} | {g(f1, 'aperture_mm')} | {g(f1, 'pad_height_mm')} | {g(f1, 'closed_fn', 1)} / {g(f2, 'closed_fn', 1)} |")
    return "\n".join(L_)


PREDICTION = dict(
    rule=("Perception (privileged): garment vertex positions at t = 1.0 s. Heightfield = upper envelope of the triangulated cloth "
          "surface + flex radius (2 mm grid, one-cell dilation), table top elsewhere. Pinch fit: for every candidate pad centre "
          "(5 mm grid where the cloth is >= 10 mm above the table) and 18 opposition directions, the open Dex3 (its own collision "
          "vertices at the 40 mm pinch aperture; thumb on either side; approach tilt 0, +-20, +-40 deg about the opposition axis) "
          "is lowered vertically until any hand point is 2 mm above the heightfield; e = highest cloth between the pads - lowest "
          "tip. Ridge axis = perpendicular to the doubled-angle mean of the directions within 2 mm of the best e. Ridges = NMS "
          "(25 mm) of centres with e >= 15 mm, cross width > 0 and length >= 10 mm, ordered by min(e, 30 mm) in 2 mm buckets, then "
          "length in 4 mm buckets, then e. SELECTION: walk the first 12 ridges in that order; at each, hand poses with e >= 15 mm "
          "ordered by the same e bucket, then smaller tilt, then e; take the first whose 10 cm pre-grasp and grasp poses the right "
          "arm reaches with IK residual < 3 mm. Same rule, same constants on every garment."),
    grasp=("PP pinch, pinch_v2 construction: via, pre-grasp, vertical descent (body_ik re-solve every 0.2 s), close along PP.synth's "
           "40 mm -> 0 aperture family over 1 s with the lowest tip held at its planned height, squeeze 0.4 s, lift 15 cm (1.5 s), "
           "carry 2 s to the highest reachable point of a fixed grid >= 7 cm outside the table footprint (beyond its -y edge), hold 3 s."),
    world=("S2 table: top 0.64 m, 0.40 m deep, near edge 2 cm in front of the toes (x 0.16 m), y -0.45..0.45 m. Garment: "
           "laundry_world towel (0.40 x 0.30 m, 0.20 kg/m^2, 2 cm spacing), cloth contact condim 3, CG 300, default solimp. Crumple: "
           "hang-and-lower (DROP_T), cloth-only scene, dt 1 ms, loaded identically into both dt."),
    perception="privileged: simulated vertex positions at planning time (t = 1.0 s), no noise",
    expected=dict(dev_pass_rate_per_dt=0.5, dev_pass_rate_range=(0.3, 0.7), sealed_pass_rate_per_dt=0.4,
                  reasoning=("All 8 smoke crumples (seeds 50-57, plan-only, no grasp run) gave a reachable plan, so the loss is "
                             "expected after planning: (a) capture: a crumple ridge is softer and lower than the pre-formed 4 cm "
                             "fold that held 14/14, and the closing tips may push it aside or close over it (the H1 mechanism), "
                             "more so at the 40 deg tilt the rule often picks; (b) carry: the hanging towel may brush the table edge "
                             "or the robot's leg on the way off the table; (c) slip of a thin pinch under the 3 s hold. No "
                             "systematic dt effect expected (condim 3 held at both dt). Sealed lower: larger and heavier garments, "
                             "doubled layers and smaller vertex radius make capture and carry harder.")),
    gates=GATES, lift_m=LIFT, hold_s=HOLD, contact=CONTACT_S2, dev_seeds=DEV_SEEDS, sealed_seeds=SEALED_SEEDS, sealed_draw_seed=SEALED_DRAW_SEED,
    smoke_seeds="50-59 (construction checks; not reported as dev)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "predict":
        fn = os.path.join(RES, "prediction.json"); os.makedirs(RES, exist_ok=True)
        if os.path.exists(fn): sys.exit(f"{fn} exists; a prediction is written once")
        p = dict(PREDICTION, written=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_hash=code_hash()); json.dump(p, open(fn, "w"), indent=1, default=float); print(json.dumps(p, indent=1, default=float))
    elif a and a[0] == "one":
        v = json.loads(a[4]) if len(a) > 4 else None; tag = a[3] if len(a) > 3 else f"s{a[1]}_dt{a[2]}"
        run_one(int(a[1]), float(a[2]), v, tag=tag, out_dir=os.path.join(RES, "scratch"), record=True)
    elif a and a[0] == "dev":
        w = int(a[1]) if len(a) > 1 else 4; nm = f"dev_{CONSTRUCTION}"; od = os.path.join(RES, nm)
        jobs = [(s, dt, None, f"s{s}_dt{dt}", od) for s in DEV_SEEDS for dt in DTS]
        run_set(jobs, w); print(json.dumps(summarize_set(nm), indent=1))
    elif a and a[0] == "sealed":
        w = int(a[1]) if len(a) > 1 else 4; od = os.path.join(RES, "sealed"); man = os.path.join(od, "manifest.json")
        if os.path.exists(man): sys.exit(f"sealed set already run (manifest {man}); a sealed set is used once")
        os.makedirs(od, exist_ok=True); draws = sealed_draws()
        json.dump(dict(started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_hash=code_hash(), construction=CONSTRUCTION, draw_seed=SEALED_DRAW_SEED, draws=draws), open(man, "w"), indent=1)
        jobs = [(dr["seed"], dt, dr["variant"], f"s{dr['seed']}_dt{dt}", od) for dr in draws for dt in DTS]
        run_set(jobs, w); print(json.dumps(summarize_set("sealed"), indent=1))
    elif a and a[0] == "table":
        print(set_table(a[1]))
    elif a and a[0] == "summary":
        for nm in sorted(os.path.basename(x) for x in glob.glob(os.path.join(RES, "dev_*")) + glob.glob(os.path.join(RES, "sealed")) if os.path.isdir(x)):
            print(nm, json.dumps(summarize_set(nm), indent=1))
    else:
        print(__doc__)
