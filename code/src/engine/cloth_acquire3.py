"""S2 v3 CLOTH ACQUISITION (laundry program, docs/LAUNDRY_SPEC.md stage S2, table height; 2026-10-27).

Builds on S2 v2 (engine/cloth_acquire2.py) with the DECLARED CLOTH GRASP ATTACHMENT (engine/cloth_attach.py: Attachment, slot
pool, DECLARATION, FIX v2 planner clearance), all imported and unchanged. S2 v2 + attachment failed its sealed set 3/20 per dt
(results/cloth_attach/RESULTS.md); its measured failure mechanisms, and the one rule v3 adds for each (geometry / physics, no
per-garment constants):

  1. WEAK CAPTURE (8/20, 7/20: the pads closed on 0-0.13 N of cloth). RULE C, bounded regrasp: at the end of the squeeze the
     capture condition is read from simulator state (the attachment is engaged = cloth in the gap volume, both pads at
     >= N_req, gap closed). If it is not engaged, the hand opens, backs up its own (checked) descent to the pre-grasp posture,
     the gather is re-planned there from the CURRENT vertex state with every pose whose pad centre lies within the planner's
     own NMS radius (25 mm) of a failed attempt excluded, and executed again; at most N_ATTEMPTS = 3 attempts.
  2. FEET SLIDE (5/20 per dt: 29-148 mm during S1's lift to 0.9-1.2 m). Measured mechanism (S2 v2 sealed and smoke): every
     slide > 30 mm came with 330-630 samples of NON-HAND robot geoms pressing on the table (the left hand / wrist when S1
     leans the torso forward; S2 v2 checks only the right arm and hand against the table, and plans the lift with no table
     check at all). RULE B, support: (a) every approach, descent and lift path keeps the trunk, legs and left arm >= 30 mm
     from the table (and the right arm's S2 v2 clearances), 8 checks per segment; (b) the lift moves the body only if the arm
     alone cannot reach (arm-only IK lift first, then S1's whole-body lift); (c) the body runs S1b's whole-body balance layer
     (wholebody_balance.WholeBodyBalance: capture-point feedback in both axes through a CoM QP with both feet fixed, gravity
     + hand-wrench feed-forward with the hanging garment's weight as the hand load) instead of the stand controller; (d) contact
     admittance: when the hand presses the table with more than ~its own weight (10 N), its vertical target yields at S1b's
     admittance rate (smoke s54: the close pressed 25-69 N into the table and the 1.0 hand-table friction slid the feet 85 mm
     backward; the hand loop's integral had been driving the tips into the table). Stance
     change (S1c): not executed; a lift with no feasible clear plan >= the 15 cm rise is counted (needs_stance_change).
  3. LIFT TOO LOW (2/20 per dt: the garment hung 3-5 cm lower than the geodesic hanging length predicted; the same prediction
     also over-estimated by up to 24 cm). RULE L, lift to clear, closed loop, bounded by reach: the lift path is planned to
     (predicted height + LIFT_HEAD) or the highest clear height below it (5 cm steps; hand yaw free: the grasp's, then +-90 deg);
     during the lift the lowest cloth vertex is read every 5 ms and the lift decelerates to rest (0.3 s) as soon as it is
     >= GATE_CLR + STOP_MARGIN (3 + 3 cm) above the table top and the grasp has risen >= 16 cm. The grasp site is chosen so
     the bound is predicted to hold: sites whose required hand height (geodesic hanging length from the site + 6 cm) is under
     the measured reach cap Z_REACH (zreach.json, planner only: 0.95 m) come first; the rest follow in 5 cm buckets of
     required height; S2 v2's order is kept within each group.

Gate per trial (G3; both dt, fresh plants), from simulator state:
  lifted (grasp rise >= 15 cm at lift end and through the hold) with the garment's lowest vertex >= 3 cm above the table top
  throughout the 3 s hold and no cloth-table / cloth-floor contact; held to the end of the hold; mean grasp-point slip < 5 mm;
  no fall (no non-foot floor contact, torso tilt within 0.35 rad of the plan); support: foot displacement < 3 cm (no steps
  are taken, so the feet are loaded throughout), pelvis drift < 10 cm from the planned pelvis; actuator envelope: joint speed
  <= 1.10 x rated on every driven joint, and no non-finger actuator at >= 99 % of its force limit for >= 5 % of the hold (the
  Dex3 finger servos squeeze at their rated torque by design: reported, not gated); no_damage as amended 2026-10-27: an edge
  stretched > 10 % for >= 0.1 s fails, unless one of its vertices lies within 2 cm of a gripping fingertip (thumb / index distal
  link with cloth squeezed between the two pads, or the attachment engaged) at that sample.
The same grader is applied to the frozen S2 v2 + attachment (cloth_attach.run_trial, unchanged) on the same draws: paired.

usage: PYTHONPATH=src .venv/bin/python src/engine/cloth_acquire3.py one <seed> <dt> [arm v3|v2] [tag]
       ... smoke [workers] [name] | dev [workers] | sealed [workers] | predict | summary <set> | table <set> | zreach"""
import sys, os, json, time, glob, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "cloth_acquire3")

# ------------------------------------------------------------------------------------------------ declared constants
GATE = dict(lift=0.15, clear=0.03, slip_mean=0.005, foot=0.03, pelvis=0.10, tilt=0.35, overspeed=1.10, sat_frac=0.05,
            strain=0.10, strain_sustain=0.1, grasp_zone=0.02, sample=0.01)
V3 = dict(n_attempts=3,          # RULE C: gather attempts (1 + 2 regrasps)
          open_T=0.4,            # s, fingers reopen to the plan's open aperture (hold posture) after a failed capture
          retreat_dz=0.10,       # m, straight-up retreat after a failed capture (the plan's pre-grasp height)
          exclude_r=0.025,       # m, = the planner's NMS radius: failed sites are excluded from the re-plan
          lift_head=0.10,        # m, RULE L: the lift path runs to the predicted height + this (the loop stops it earlier)
          stop_margin=0.05,      # m, RULE L: stop when the lowest vertex is >= GATE['clear'] + this (hanging cloth settles and
                                 # swings: 13 mm in S2 v2's sealed s302; 27 mm after the stop in smoke s54, so 3 cm -> 5 cm)
          rise_margin=0.03,      # m, ... and the grasp (the gate's own metric: the hand-contact vertices) has risen >= GATE['lift'] +
                                 # this (smoke s54: 193 mm at the stop, 142 mm minimum in the hold as more cloth draped on the hand)
          decel_T=0.3,           # s, the stop: constant deceleration of the path parameter to zero speed
          z_reach=None,          # m, RULE L: measured reach cap of the hand (planner only; zreach.json, 0.95 m)
          lift_yaws=(0.0, np.pi/2, -np.pi/2),   # RULE L: lift hand yaw candidates (rad, about the vertical)
          lift_max_solves=12,    # RULE L: S1 lift solves per trial (bounded planning time)
          clear_trunk_table=0.030,   # m, RULE B: trunk / legs / left arm vs table on every planned path. 10 mm at first; smoke
                                     # (s50, s52) touched the table in execution with >= 10 mm planned: execution leans further
                                     # (S1b's CoM correction is capped at I_MAX = 3 cm); 30 mm = FIX v2's arm-body margin
          touch_N=10.0,          # N, RULE B (d): hand-table normal force above which the hand's vertical target yields (~ the hand's
                                 # weight: the tips touch the table, they do not push on it; smoke s54: 25-69 N during the close
                                 # slid the feet 85 mm backward through the 1.0 hand-table friction)
          k_adm=1e-3, adm_max=0.02,   # m/(N s), m: the yield rate and cap (S1b's admittance constants K_ADM, ADM_MAX)
          balance=True)          # RULE B: S1b whole-body balance layer on the body (False = S2 v2's stand controller)
Z_REACH_FILE = os.path.join(RES, "zreach.json")
DTS = (0.001, 0.0005)
SMOKE_SEEDS = list(range(50, 60)); DEV_SEEDS = list(range(10)); SEALED_SEEDS = list(range(400, 420)); SEALED_DRAW_SEED = 20261102
SOFTNESS = "default"
CODE_FILES = ("src/engine/cloth_acquire3.py", "src/engine/cloth_attach.py", "src/engine/wholebody_balance.py", "src/engine/stance.py")


def code_hashes():
    from engine import cloth_acquire2 as C2
    h = C2.code_hashes()
    for f in CODE_FILES: h[f] = hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()[:16]
    return h


def sealed_draws():
    """NEW frozen draw for seeds 400-419 (draw seed 20261102): the spec's garment classes that apply to one garment at table
    height (size x0.7-1.3, areal density 0.15-0.40, bending x0.5-2, doubled over on a quarter) and the spec's simulator
    randomization (cloth friction 0.6-1.0, solref x0.8-1.25, vertex radius x0.75-1.25, rigid friction x0.85-1.15)."""
    rng = np.random.default_rng(SEALED_DRAW_SEED); out = []
    for s in SEALED_SEEDS:
        out.append(dict(seed=s, variant=dict(size=round(float(rng.uniform(0.7, 1.3)), 3), areal_density=round(float(rng.uniform(0.15, 0.40)), 3),
                                             bend=round(float(np.exp(rng.uniform(np.log(0.5), np.log(2.0)))), 3), doubled=bool(rng.uniform() < 0.25),
                                             friction=round(float(rng.uniform(0.6, 1.0)), 3), solref=round(float(rng.uniform(0.8, 1.25)), 3),
                                             radius=round(float(rng.uniform(0.75, 1.25)), 3), rigid_friction=round(float(rng.uniform(0.85, 1.15)), 3))))
    return out


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k/n; den = 1 + z*z/n; c = (p + z*z/(2*n))/den; h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/den
    return (round(float(max(0.0, c - h)), 3), round(float(min(1.0, c + h)), 3))


# ------------------------------------------------------------------------------------------------ process set-up (both arms)
_SETUP = {}


def setup_process():
    """In this process only (nothing on disk is edited): the attachment's slot pool and FIX v2 (cloth_attach.install), crumple
    cache under results/cloth_acquire3/crumples, and build_trial wrapped to (a) apply the variant's rigid-friction factor to every
    rigid geom (robot, floor, table; not the cloth twins) and (b) keep the trial dict for the monitor."""
    from engine import cloth_attach as AT, cloth_acquire2 as C2
    AT.install(True)
    if "build" in _SETUP: return
    C2.RES = RES
    orig = C2.build_trial; _SETUP["build"] = orig
    def build_trial(seed, dt, softness, variant=None):
        T = orig(seed, dt, softness, variant); m = T["m"]; f = float((variant or {}).get("rigid_friction", 1.0))
        twins = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("table_cloth", C2.FLOOR_TWIN)}
        if f != 1.0:
            for g in range(m.ngeom):
                if g not in twins: m.geom_friction[g, 0] *= f
        T["rigid_friction"] = f; _SETUP["T"] = T; return T
    C2.build_trial = build_trial


def trunk_table(PL, mp, q, qf):
    """Smallest distance (m) from any robot collision geom outside the right arm (trunk, legs, left arm) to the table top at
    posture q, and that geom's body name."""
    dk = PL.dk; dk.qpos[:] = q; dk.qpos[PL.fq] = qf; mujoco.mj_kinematics(mp, dk); ft = np.zeros(6); best = (np.inf, None)
    for g_ in PL.body_cg:
        dd = mujoco.mj_geomDistance(mp, PL.dk, g_, PL.tbl, 0.05, ft)
        if dd < best[0]: best = (dd, mujoco.mj_id2name(mp, mujoco.mjtObj.mjOBJ_BODY, int(mp.geom_bodyid[g_])))
    return best


def planner_v3():
    """v3's planner: the current cloth_acquire2.Planner (with cloth_attach's FIX v2 installed) plus RULE B's trunk-table
    clearance: every approach and descent point (8 per segment) keeps the trunk, legs and left arm >= V3['clear_trunk_table']
    (30 mm) from the table. Used by the v3 arm only (S2 v2's frozen arm keeps its own planner)."""
    from engine import cloth_acquire2 as C2
    base = C2.Planner
    class PlannerV3(base):
        def _check(self, plan, fs, qf):
            res = base._check(self, plan, fs, qf)
            if not res: return None
            mn = (np.inf, None)
            for path, f_ in ((plan["approach"], fs), (plan["descent"], lambda s_: qf)):
                Pp, sv = C2._clean_path(path)
                pts = [(Pp[0], sv[0])] if len(Pp) == 1 else [(Pp[k] + f*(Pp[k + 1] - Pp[k]), sv[k] + f*(sv[k + 1] - sv[k])) for k in range(len(Pp) - 1) for f in np.linspace(0, 1, 9)]
                for q, sp in pts:
                    c_ = trunk_table(self, self.mp, q, f_(sp))
                    if c_[0] < mn[0]: mn = c_
            plan["clear_trunk_table_mm"] = round(1000*mn[0], 1) if np.isfinite(mn[0]) else None; plan["trunk_table_body"] = mn[1]
            if np.isfinite(mn[0]) and mn[0] < V3["clear_trunk_table"]:
                self.log.append(("trunk_table", plan["mode"], plan["clear_trunk_table_mm"], mn[1])); return None
            return res
    return PlannerV3


def seg_dist(P, A, B_):
    """Distance from each point P (k, 3) to each segment A[i]-B_[i] (n, 3): (n, k)."""
    AB = B_ - A; L2 = np.maximum((AB*AB).sum(1), 1e-18)
    u = np.clip(((P[None, :, :] - A[:, None, :])*AB[:, None, :]).sum(2)/L2[:, None], 0, 1)
    return np.linalg.norm(A[:, None, :] + u[..., None]*AB[:, None, :] - P[None, :, :], axis=2)


def grasp_zone(X, E, tips, zone=None):
    """Edges (rows of E) within `zone` (2 cm) of a gripping fingertip, as the decision states it ("cloth edges within 2 cm of a
    gripping fingertip"): the edge SEGMENT's distance to the tip's collision-mesh vertex set (an upper bound of the distance to
    the tip surface: conservative, never exempts more than the rule). tips = [(mesh vertices in world, tip centre)] of the
    gripping tips; empty when not gripping."""
    zone = GATE["grasp_zone"] if zone is None else zone; ex = np.zeros(len(E), bool)
    for W, c in tips:
        A = X[E[:, 0]]; B_ = X[E[:, 1]]; r_tip = float(np.max(np.linalg.norm(W - c, axis=1)))
        dA = np.linalg.norm(A - c, axis=1); dB = np.linalg.norm(B_ - c, axis=1); L_ = np.linalg.norm(B_ - A, axis=1)
        cand = np.where(np.minimum(dA, dB) - L_ < zone + r_tip)[0]          # a segment cannot come closer to c than this
        if len(cand): ex[cand[seg_dist(W, A[cand], B_[cand]).min(1) <= zone]] = True
    return ex


def strain_split(ev, ez):
    """(max stretch over non-exempt edges, max stretch over exempt edges) for edge stretch ev = l/l0 - 1 and the exempt mask ez."""
    return (float(ev[~ez].max()) if (~ez).any() else 0.0), (float(ev[ez].max()) if ez.any() else 0.0)


# ------------------------------------------------------------------------------------------------ monitor (both arms)
class Monitor:
    """Samples simulator state every GATE['sample'] s: feet / pelvis / torso, lowest cloth vertex and cloth-table / cloth-floor
    contacts, edge stretch inside and outside the 2 cm grasp zone of the GRIPPING fingertips, joint overspeed and non-finger
    actuator saturation. Arm-independent (needs only the trial dict and the attachment)."""
    def __init__(self, m, T, att):
        from engine import cloth_acquire as CA, cloth_acquire2 as C2
        self.m = m; self.att = att; self.fid = 0; self.vadr = int(m.flex_vertadr[0]); self.nvert = int(m.flex_vertnum[0])
        ea = int(m.flex_edgeadr[0]); self.E = m.flex_edge[ea:ea + int(m.flex_edgenum[0])].copy(); self.e0 = m.flexedge_length0[ea:ea + len(self.E)].copy()
        self.TOP = CA.TABLE["top"]; gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.tbl_twin = gid("table_cloth"); self.floor_twin = gid(C2.FLOOR_TWIN)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.feet = [bid("left_ankle_roll_link"), bid("right_ankle_roll_link")]; self.pel = bid("pelvis"); self.torso = bid("torso_link")
        self.wrist = bid("right_wrist_yaw_link")
        S = T["S"]; J = S["jarr"]; self.dof = np.asarray(J["dof"], int); self.om = np.asarray(J["om"] if len(J["om"]) == len(J["dof"]) else np.asarray(J["om"])[J["ti"]], float)
        fing = set(T["fing"]); self.sat_act = [a for a in range(m.nu) if m.actuator_forcelimited[a] and a not in fing]
        self.tipV = []
        from scipy.spatial import ConvexHull
        for g in att.pg:     # the convex hull's vertices: MuJoCo collides the hull; distances to them bound the surface distance from above
            mid = int(m.geom_dataid[g]); V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].copy()
            self.tipV.append(V[ConvexHull(V).vertices])
        self.tbl = gid("table_top"); hg = set(T["hand_geoms"]); self.body_g = np.array(sorted(set(S["robot_geoms"]) - hg)); self.hand_g = np.array(sorted(hg))
        self.rt_first = None; self.rt_bodies = {}
        self.next = 0.0; self.rows = []; self.feet0 = None; self.pel0 = None

    def gripping(self):
        a = self.att
        if a.engaged: return True
        L_ = a.last or {}
        return (L_.get("N_T") or 0) > 0.05 and (L_.get("N_I") or 0) > 0.05

    def sample(self, m, d):
        t = float(d.time)
        if t < self.next - 1e-9: return
        self.next = t + GATE["sample"]
        X = d.flexvert_xpos[self.vadr:self.vadr + self.nvert]
        ev = np.linalg.norm(X[self.E[:, 0]] - X[self.E[:, 1]], axis=1)/self.e0 - 1
        grip = self.gripping()
        tips = [(d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T, d.geom_xpos[g].copy()) for g, V in zip(self.att.pg, self.tipV)] if grip else []
        ez = grasp_zone(X, self.E, tips); out_max, in_max = strain_split(ev, ez); d_worst = -1.0
        if out_max > GATE["strain"] and (~ez).any():
            e_w = np.where(~ez)[0][int(np.argmax(ev[~ez]))]; Wall = [d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T for g, V in zip(self.att.pg, self.tipV)]
            d_worst = float(min(seg_dist(Wa, X[self.E[e_w, 0]][None], X[self.E[e_w, 1]][None]).min() for Wa in Wall))
        n = d.ncon; FL = d.contact.flex[:n]; GE = d.contact.geom[:n]; mine = (FL[:, 0] == 0) | (FL[:, 1] == 0); gk = np.where(FL[:, 0] == 0, GE[:, 1], GE[:, 0])
        n_tbl = int(np.sum(mine & (gk == self.tbl_twin))); n_fl = int(np.sum(mine & (gk == self.floor_twin)))
        rig = (FL[:, 0] < 0) & (FL[:, 1] < 0); rt = np.where(rig & (((GE[:, 0] == self.tbl) & np.isin(GE[:, 1], self.body_g)) | ((GE[:, 1] == self.tbl) & np.isin(GE[:, 0], self.body_g))))[0]
        for ci in rt:
            g = int(GE[ci, 1] if GE[ci, 0] == self.tbl else GE[ci, 0]); bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or str(g)
            self.rt_bodies[bn] = self.rt_bodies.get(bn, 0) + 1
            if self.rt_first is None: self.rt_first = (round(t, 3), bn)
        ht = np.where(rig & (((GE[:, 0] == self.tbl) & np.isin(GE[:, 1], self.hand_g)) | ((GE[:, 1] == self.tbl) & np.isin(GE[:, 0], self.hand_g))))[0]
        f6 = np.zeros(6); hand_tbl = 0.0
        for ci in ht: mujoco.mj_contactForce(m, d, int(ci), f6); hand_tbl += float(f6[0])
        fxy = [d.xpos[b][:2].copy() for b in self.feet]
        if self.feet0 is None: self.feet0 = fxy; self.pel0 = d.xpos[self.pel][:2].copy()
        dd = [fxy[i] - self.feet0[i] for i in (0, 1)]; ib = int(np.argmax([np.linalg.norm(x) for x in dd])); foot = float(np.linalg.norm(dd[ib]))
        osp = float(np.max(np.abs(d.qvel[self.dof])/self.om))
        sat = [a for a in self.sat_act if abs(d.actuator_force[a]) >= 0.99*m.actuator_forcerange[a, 1]]
        self.rows.append((round(t, 4), round(float(X[:, 2].min() - self.TOP), 5), n_tbl, n_fl, round(out_max, 5), round(in_max, 5), int(grip), int(ez.sum()),
                          round(foot, 5), round(float(np.linalg.norm(d.xpos[self.pel][:2] - self.pel0)), 5), round(float(d.xmat[self.torso][8]), 5),
                          round(float(d.xpos[self.wrist][2]), 4), round(osp, 4), sat, int(self.att.engaged), len(rt), round(hand_tbl, 2),
                          round(float(dd[ib][0]), 5), round(float(dd[ib][1]), 5), round(d_worst, 4)))

    COLS = ("t", "zmin", "n_tbl", "n_floor", "strain_out", "strain_in", "grip", "n_exempt", "foot", "pelvis_raw", "upright", "wrist_z", "overspeed", "sat", "engaged",
            "n_robot_table", "hand_table_N", "foot_dx", "foot_dy", "worst_out_tip_dist")

    def dump(self):
        return {c: [r[i] for r in self.rows] for i, c in enumerate(self.COLS)}


def longest_run(t, flag):
    """Longest continuous duration (s) of samples with flag true (uniform sampling GATE['sample'])."""
    best = cur = 0
    for f in flag:
        cur = cur + 1 if f else 0; best = max(best, cur)
    return best*GATE["sample"]


def grade(flat, ev, mon):
    """G3 verdict from run_one's flat numbers, its events (t_lift_end, t_carry_end = hold start, t_end) and the monitor series.
    Returns (passed, failures list, numbers dict). Order of the failure list = order of the checks below."""
    M = {k: np.asarray(v, dtype=object if k == "sat" else float) for k, v in mon.items()}; t = M["t"]; f = []
    num = dict(strain_out_peak=float(np.max(M["strain_out"])) if len(t) else None, strain_in_peak=float(np.max(M["strain_in"])) if len(t) else None,
               strain_out_sustained_s=longest_run(t, M["strain_out"] > GATE["strain"]), strain_in_sustained_s=longest_run(t, M["strain_in"] > GATE["strain"]),
               foot_disp_mm=1000*float(np.max(M["foot"])) if len(t) else None, overspeed=float(np.max(M["overspeed"])) if len(t) else None,
               robot_table_samples=int(np.sum(M["n_robot_table"] > 0)) if "n_robot_table" in M else None)
    hs, he = ev.get("t_carry_end"), ev.get("t_end")
    plan_ok = flat.get("fail_code") not in (1, 2, 11, 12, 13)
    if not plan_ok or hs is None or he is None: f.append({1: "no_gather", 2: "no_reachable_gather", 11: "nan", 13: "no_lift_plan"}.get(int(flat.get("fail_code", 12)), "setup_or_no_lift"))
    else:
        H = (t >= hs - 1e-9) & (t <= he - 2*GATE["sample"])
        num.update(hold_zmin_mm=1000*float(np.min(M["zmin"][H])) if H.any() else None, hold_table_samples=int(np.sum(M["n_tbl"][H] > 0)), hold_floor_samples=int(np.sum(M["n_floor"][H] > 0)))
        nsat = {}
        for s in M["sat"][H]:
            for a in s: nsat[a] = nsat.get(a, 0) + 1
        num["sat_frac_max"] = max(nsat.values(), default=0)/max(1, int(H.sum())); num["sat_act"] = max(nsat, key=nsat.get) if nsat else None
        held = (flat.get("hold_end_n_hand") or 0) > 0 and (flat.get("lift_end_n_hand") or 0) > 0
        rise_l = flat.get("grasp_rise_lift_mm"); rise_h = flat.get("grasp_rise_min_hold_mm")
        lift_ok = rise_l is not None and rise_l == rise_l and rise_l >= 1000*GATE["lift"] - 1e-6 and rise_h is not None and rise_h == rise_h and rise_h >= 1000*GATE["lift"] - 1e-6
        if not held: f.append("not_held")
        if held and not lift_ok: f.append("lift_short")
        if held and not (num["hold_zmin_mm"] is not None and num["hold_zmin_mm"] >= 1000*GATE["clear"] - 1e-6): f.append("clearance")
        if held and (num["hold_table_samples"] or num["hold_floor_samples"]): f.append("touches_table_or_floor")
        if held and not ((flat.get("n_pinched") or 0) > 0 and (flat.get("slip_mean_mm") or 1e9) < 1000*GATE["slip_mean"]): f.append("slip")
        if num["sat_frac_max"] >= GATE["sat_frac"]: f.append("actuator_saturation")
    if bool(flat.get("nonfoot")) or (flat.get("tilt_dev_rad") or 0) >= GATE["tilt"]: f.append("fall")
    if num["foot_disp_mm"] is not None and num["foot_disp_mm"] >= 1000*GATE["foot"]: f.append("foot_travel")
    if (flat.get("pelvis_drift_mm") or 0) >= 1000*GATE["pelvis"]: f.append("pelvis_drift")
    if num["overspeed"] is not None and num["overspeed"] > GATE["overspeed"]: f.append("overspeed")
    if num["strain_out_sustained_s"] >= GATE["strain_sustain"] - 1e-9: f.append("no_damage")
    return (not f), f, num


# ------------------------------------------------------------------------------------------------ arm v2: frozen S2 v2 + attachment
def run_v2(seed, dt, variant=None, tag="", out_dir=None, verbose=False):
    """cloth_attach.run_trial (S2 v2 + attachment + FIX v2, all unchanged) with the G3 monitor in its mj_step hook."""
    from engine import cloth_attach as AT
    setup_process(); box = {}
    base = AT._Hook
    class MonHook(base):
        def step(self, m, d):
            if self.att is None or self.att.m is not m:
                base.step(self, m, d); box["mon"] = Monitor(m, _SETUP["T"], self.att); box["mon"].sample(m, d); return
            base.step(self, m, d); box["mon"].sample(m, d)
    AT._Hook = MonHook
    try: flat, A = AT.run_trial(seed, dt, variant, tag, out_dir, verbose=verbose)
    finally: AT._Hook = base
    fn = os.path.join(out_dir, f"{tag}.json"); R = json.load(open(fn)); mon = box["mon"].dump() if "mon" in box else {c: [] for c in Monitor.COLS}
    ok, fails, num = grade(R["flat"], R.get("events") or {}, mon)
    mo = box.get("mon"); R.update(arm="v2", g3=dict(passed=ok, fails=fails, **num), rigid_friction=_SETUP["T"].get("rigid_friction"), v3_code=code_hashes(),
                                  robot_table=dict(first=mo.rt_first, bodies=mo.rt_bodies) if mo else None)
    json.dump(R, open(fn, "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(out_dir, f"{tag}_mon.npz"), **{k: np.asarray(v, dtype=object if k == "sat" else float) for k, v in mon.items()})
    return R


# ------------------------------------------------------------------------------------------------ arm v3
class Reference3:
    """cloth_acquire2.Reference plus a STOP: a path segment can be cut at time t* (path parameter s*, speed v* = ds/dt) and
    replaced by a constant deceleration of the path parameter to zero speed over V3['decel_T'] (no velocity step in the
    reference); every later segment is shifted to start when the stop ends."""
    def __init__(self, base):
        self.b = base

    def __getattr__(self, n): return getattr(self.b, n)

    def stop(self, seg, t_star):
        tau = float(np.clip((t_star - seg["t0"])/seg["T"], 0, 1)); s0 = tau**3*(10 - 15*tau + 6*tau*tau)
        v0 = (30*tau**2 - 60*tau**3 + 30*tau**4)/seg["T"]; Td = V3["decel_T"]; s1 = float(min(1.0, s0 + 0.5*v0*Td))
        seg["stop"] = dict(t=float(t_star), s0=float(s0), v0=float(v0), Td=Td, s1=s1, T0=float(seg["T"]))
        q_end = seg["fq"](s1); q_end[3:7] /= np.linalg.norm(q_end[3:7]); seg["q_end"] = q_end
        new_end = t_star + Td; old_end = seg["t0"] + seg["T"]; seg["T"] = new_end - seg["t0"]; shift = new_end - old_end
        i = self.b.segs.index(seg)
        for sg in self.b.segs[i + 1:]:
            sg["t0"] += shift
            if sg["kind"] == "path" and len(sg["P"]) == 1: sg["P"] = np.array([q_end]); sg["q_end"] = q_end; sg["I0"] = self.b._info(q_end)
            if sg["kind"] == "hold": sg["q_end"] = q_end; sg["I0"] = self.b._info(q_end)
        return seg["stop"]

    def at(self, t):
        q, I, s, seg, tl = self.b.at(t)
        if seg is not None and seg.get("stop") and seg["kind"] == "path" and "fq" in seg:
            st = seg["stop"]
            if t >= st["t"]:
                u = float(np.clip(t - st["t"], 0, st["Td"])); s = float(min(1.0, st["s0"] + st["v0"]*u - 0.5*st["v0"]/st["Td"]*u*u))
            else:
                tau = float(np.clip((t - seg["t0"])/st["T0"], 0, 1)); s = tau**3*(10 - 15*tau + 6*tau*tau)
            q = seg["fq"](s); q[3:7] /= np.linalg.norm(q[3:7]); I = seg["fi"](s)
            s = 1.0 if t >= st["t"] + st["Td"] - 1e-9 else min(s, 0.999)
        return q, I, s, seg, tl


def load_zreach():
    if V3["z_reach"] is None and os.path.exists(Z_REACH_FILE): V3["z_reach"] = float(json.load(open(Z_REACH_FILE))["z_reach"])
    return V3["z_reach"]


def site_seeds(X, x, y, r_xy=0.015):
    """Vertices a pinch at pad centre (x, y) will hold: within r_xy of it in the horizontal plane, else the nearest one."""
    dd = np.hypot(X[:, 0] - x, X[:, 1] - y); s = np.where(dd < r_xy)[0]
    return s if len(s) else np.array([int(np.argmin(dd))])


def run_one(seed, dt, variant=None, tag="", out_dir=None, verbose=False, P=None):
    """One S2 v3 trial (see module doc). The rollout is cloth_acquire2.run_one's (executor, hand loop, monitors, verdict
    fields), with rules C (bounded regrasp), L (closed-loop lift-to-clear bounded by reach, reach-aware site order) and B (S1b
    whole-body balance layer), the declared attachment (cloth_attach.Attachment, unchanged) and the G3 monitor."""
    import branch_i as BI, balance as B_
    from engine import cloth_acquire as CA, cloth_acquire2 as C2, cloth_attach as AT, laundry_world as L, precision_pinch as PP, wholebody as WB, wholebody_balance as WBB
    setup_process(); Pv = dict(V3, **(P or {})); B = C2.B; z_reach = load_zreach() if Pv["z_reach"] is None else Pv["z_reach"]
    tw0 = time.time(); T = C2.build_trial(seed, dt, SOFTNESS, variant); m, d, mp, kin, ctl, Sc = T["m"], T["d"], T["mp"], T["kin"], T["ctl"], T["S"]
    nq_r = T["nq_r"]; q_st = T["q_st"]; fa, fq, fing, hb = T["fa"], T["fq"], T["fing"], T["hb"]; arm_a = T["arm_a"]
    fid = 0; vadr = int(m.flex_vertadr[fid]); nvert = int(m.flex_vertnum[fid]); r = float(m.flex_radius[fid]); TOP = CA.TABLE["top"]
    faces = m.flex_elem[m.flex_elemdataadr[fid]:m.flex_elemdataadr[fid] + 3*m.flex_elemnum[fid]].reshape(-1, 3).copy()
    fams = C2.hand_families(T["mr"]); PL = planner_v3()(T); ids = T["ids"]
    ref = Reference3(C2.Reference(mp, kin, ctl.feet, q_st[:nq_r])); q_full = q_st.copy()
    att = AT.Attachment(m, 0, enabled=True); mon = Monitor(m, T, att); ev_every = max(1, int(round(AT.ATT["eval_dt"]/dt)))
    left_f = [a for a in fing if a not in fa]; qf_rest = d.qpos[fq].copy()
    arm_q = {s_: kin.arm_q[s_] for s_ in WB.SIDES}; arm_d = {s_: kin.arm_dof[s_] for s_ in WB.SIDES}
    lo_arm = np.array([kin.lo[i] for i in arm_d["right"]]); hi_arm = np.array([kin.hi[i] for i in arm_d["right"]])
    alpha = dt/(WB.LAG + dt); tgt_f = None; tg = None; k_last = None; fz_prev = 1e3; regain_t = -1.0
    qk = q_st[arm_q["right"]].copy(); qref_prev = qk.copy(); sag = np.zeros(7); corr = np.zeros(7)
    dk = mujoco.MjData(mp); dc = mujoco.MjData(mp); every = max(1, int(round(0.005/dt)))
    # ---- RULE B: S1b's whole-body balance layer (constructed on the cloth-free planning model; same robot ids / actuators)
    arm_all = set(arm_a["right"]) | set(arm_a["left"]); body_act = [a for a in range(m.nu) if a not in fing and a not in arm_all]
    mass = float(sum(mp.body_mass[b] for b in kin.robot_bodies)); M_g = float(att.M)*WB.G
    wbb = WBB.WholeBodyBalance(mp, kin, body_act, mass) if Pv["balance"] else None
    integ = np.zeros(2); e_f = None; ff_off = np.zeros(len(body_act)); dq_bal = np.zeros(len(body_act)); dq_cmd = np.zeros(len(body_act)); jcom = np.zeros((3, m.nv))
    bal = dict(n_qp=0, qp_fail=0, cp_err_max=np.zeros(2))
    plan = None; info = dict(fail_code=0); ev = {}; t_end = 60.0; lifted = False
    st = dict(nonfoot=False, upright_min=1.0, nan=False, table_hold=0, floor_hold=0, robot_cloth_hold=0, self_contact=None)
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link"); pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    foot_b = [int(m.geom_bodyid[next(iter(Sc["feet"][i]))]) for i in (0, 1)]; foot_path = [0.0, 0.0]; foot_prev = None; pel_drift = 0.0
    foot0 = [d.xpos[b][:2].copy() for b in foot_b]; foot_disp = 0.0; tilt_dev = 0.0
    hand_geoms = T["hand_geoms"]; robot_geoms = set(Sc["robot_geoms"]); other_robot = np.array(sorted(robot_geoms - hand_geoms)); feet = Sc["foot_geoms"]; fl = ids["floor"]
    arm_geoms_r = set(kin.arm_geoms["right"]); names = {gg: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gg])) or "").replace("right_hand_", "") for gg in hand_geoms}
    P_set = None; P_rel0 = None; slip_mean = slip_max = 0.0; z_grasp0 = None; rise_min_hold = np.inf; snaps = {}; trace = []
    aud = C2.ContactAudit(m, robot_geoms=robot_geoms, hand_geoms=hand_geoms, named=dict(floor="floor", table="table_top", floor_twin=C2.FLOOR_TWIN, table_twin="table_cloth"))
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    thumb_b, index_b = bid("right_hand_thumb_2_link"), bid("right_hand_index_1_link")
    pads = {}; hand_pp = PP.Hand(T["mr"])
    def pad_pts():
        P_ = {fn_: d.xpos[b] + d.xmat[b].reshape(3, 3) @ p_ for fn_, (b, p_) in pads.items()}; return P_["thumb"], P_["index"]
    t_nohand = None; early = None; t_plan_wall = 0.0; t_lift_wall = 0.0; fam = None
    attempts = []; excluded = []; replan_at = None; lift_seg = None; stop_info = None; lc = {}; needs_stance = False
    adm_z = 0.0; adm_peak = [0.0, 0.0]; tbl_g = ids["tbl"]; hand_arr = np.array(sorted(hand_geoms)); f6h = np.zeros(6)
    def hand_table_force():
        n_ = d.ncon; GE_ = d.contact.geom[:n_]; F_ = 0.0
        for ci in np.where(((GE_[:, 0] == tbl_g) & np.isin(GE_[:, 1], hand_arr)) | ((GE_[:, 1] == tbl_g) & np.isin(GE_[:, 0], hand_arr)))[0]:
            mujoco.mj_contactForce(m, d, int(ci), f6h); F_ += float(f6h[0])
        return F_

    def make_plan(q0, excl):
        X = d.flexvert_xpos[vadr:vadr + nvert].copy(); sites, (Hh, lo_h) = C2.gather_candidates(X, faces, r, TOP, fams)
        # RULE L (site order): predicted required hand height per site; sites that fit under the reach cap first
        for s_ in sites:
            Lh = C2.hang_length(m, fid, X, site_seeds(X, s_["x"], s_["y"])); s_["L_h"] = Lh; s_["z_req"] = TOP + GATE["clear"] + Pv["stop_margin"] + Lh
        fits = [s_ for s_ in sites if z_reach is None or s_["z_req"] <= z_reach]; rest = [s_ for s_ in sites if not (z_reach is None or s_["z_req"] <= z_reach)]
        rest = sorted(rest, key=lambda s_: int(np.floor(s_["z_req"]/0.05)))      # stable: S2 v2's order within each 5 cm bucket
        sites = fits + rest
        out = dict(n_sites=len(sites), n_fit=len(fits), sites=[{k: v for k, v in s_.items() if k != "poses"} for s_ in sites[:12]])
        if not sites: out["fail"] = 1; return out
        tried = 0
        for si, site in enumerate(sites[:B["n_walk"]]):
            for pose in site["poses"][:4]:
                if any(np.hypot(pose["x"] - ex[0], pose["y"] - ex[1]) < Pv["exclude_r"] for ex in excl): continue
                FA = fams[pose["aperture"]]; fm = FA["fam"]; th = pose["theta"]
                ux = pose["sign"]*np.array([np.cos(th), np.sin(th), 0.0]); R = CA.R_pinch(FA["u_h"], FA["down_h"], ux, np.radians(pose["tilt_deg"]))
                p_c = np.array([pose["x"], pose["y"], TOP + B["tip_z"] + C2._low_of(fm, 0, R)]); tried += 1
                rc = PL.reach(q0, fm, R, p_c)
                if rc:
                    out.update(site_index=si, pose=pose, R=R, p_c=p_c, aperture=pose["aperture"], e_pad=FA["e_pad"], reach=rc, n_tried=tried, n_s1=PL.n_s1,
                               site_fits=bool(site in fits), site_z_req=site["z_req"], site_L_h=site["L_h"])
                    return out
        out.update(fail=2, n_tried=tried, n_s1=PL.n_s1); return out

    def p_c_of(k):
        return np.array([plan["p_c"][0], plan["p_c"][1], TOP + B["tip_z"] + C2._low_of(fam, k, plan["R"])])

    def fam_at(sv):
        k = sv*(len(fam) - 1); i0 = int(min(np.floor(k), len(fam) - 2)); a_ = k - i0
        return (1 - a_)*fam[i0]["q"] + a_*fam[i0 + 1]["q"], (1 - a_)*fam[i0]["c"] + a_*fam[i0 + 1]["c"], (1 - a_)*p_c_of(i0) + a_*p_c_of(i0 + 1)

    def schedule_gather(t0, q0):
        """Plan (from posture q0, excluding failed sites) and append approach, descent, close, squeeze. False if no plan."""
        nonlocal plan, fam
        PL.n_s1 = 0                                  # S2 v2's budget is per plan (B['n_s1'] solves); the Planner instance outlives a plan
        tw = time.time(); pl_ = make_plan(q0, excluded); dtw = time.time() - tw
        attempts.append(dict(t_plan=round(t0, 3), plan_wall_s=round(dtw, 1), n_sites=pl_.get("n_sites"), n_fit=pl_.get("n_fit"), n_tried=pl_.get("n_tried"),
                             fail=pl_.get("fail"), pose={k: (round(v, 4) if isinstance(v, float) else v) for k, v in (pl_.get("pose") or {}).items()},
                             site_z_req=pl_.get("site_z_req"), site_L_h=pl_.get("site_L_h"), site_fits=pl_.get("site_fits")))
        if "fail" in pl_: return False, pl_, dtw
        plan = pl_; fam = fams[plan["aperture"]]["fam"]; rc = plan["reach"]; q_open = fam[0]["q"]; c_open = fam[0]["c"]
        for fn_ in ("thumb", "index"):
            b_ = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, mujoco.mj_id2name(T["mr"], mujoco.mjtObj.mjOBJ_BODY, hand_pp.prof[fn_]["b"]))
            pads[fn_] = (b_, np.asarray(hand_pp.padf(fn_, plan["e_pad"])[0], float))
        Ta = max(1.0, WB.plan_times(mp, kin, dict(path=rc["approach"])))
        qf_from = qf_rest if not ref.segs else ref.segs[-1]["fingers"](ref.segs[-1]["T"], 1.0)
        fs_app = C2.finger_schedule(qf_from, q_open)
        ref.add_path("approach", rc["approach"], Ta, c_open, lambda tl, sv: fs_app(sv), t0=t0)
        ref.add_path("descent", rc["descent"], max(B["T_DESC_MIN"], WB.plan_times(mp, kin, dict(path=rc["descent"]))), c_open, lambda tl, sv: q_open)
        q_g = rc["descent"][-1]; fam_l = fam; plan_l = plan
        def close_fn(tl):
            sv = 0.5 - 0.5*np.cos(np.pi*np.clip(tl/B["T_CLOSE"], 0, 1)); qf_, c_, p_ = fam_at(sv); return p_, plan_l["R"], c_
        ref.add_hold("close", q_g, B["T_CLOSE"], close_fn, lambda tl, sv: fam_at(0.5 - 0.5*np.cos(np.pi*np.clip(tl/B["T_CLOSE"], 0, 1)))[0])
        ref.add_hold("squeeze", q_g, B["T_SQ"], lambda tl: (p_c_of(len(fam_l) - 1), plan_l["R"], fam_l[-1]["c"]), lambda tl, sv: fam_l[-1]["q"])
        ev["t_close0"] = ref.segs[-2]["t0"]; ev["t_sq_end"] = ref.t_end(); attempts[-1].update(t_close0=round(ev["t_close0"], 3), t_sq_end=round(ev["t_sq_end"], 3), p_c=plan["p_c"].round(4).tolist())
        if verbose: print(tag, "PLAN", len(attempts), json.dumps(dict(mode=rc["mode"], pose=attempts[-1]["pose"], z_req=plan["site_z_req"], fits=plan["site_fits"], n_tried=plan["n_tried"], wall=round(dtw, 1))), flush=True)
        return True, pl_, dtw

    def schedule_regrasp(tnow):
        """RULE C: open (hold posture), back up the attempt's own checked descent to its pre-grasp posture (10 cm above), and
        re-plan from there (the v3 planner checks the new approach, including trunk / legs / left arm vs the table)."""
        rc = plan["reach"]; q_g = ref.segs[-1]["q_end"].copy(); fam_l = fam; c_open = fam_l[0]["c"]; q_open = fam_l[0]["q"]; q_cl = fam_l[-1]["q"]
        ref.add_hold("open", q_g, Pv["open_T"], None, lambda tl, sv: q_cl + float(np.clip(tl/Pv["open_T"], 0, 1))*(q_open - q_cl), point=c_open)
        up = [np.array(x) for x in rc["descent"]][::-1]
        ref.add_path("retreat", up, max(B["T_DESC_MIN"], WB.plan_times(mp, kin, dict(path=up))), c_open, lambda tl, sv: q_open)
        attempts[-1]["retreat_mode"] = "descent_reversed"
        return ref.t_end()

    trunk_cg = [g_ for g_ in PL.body_cg]       # every robot collision geom outside the right arm
    def lift_clear(path, qf_):
        """Lift-path clearances (8 points per segment, the FIX density): arm vs rest of the robot >= B['clear_body'], arm (no
        hand) vs table >= B['clear_table_arm'], trunk / legs / left arm vs table >= V3['clear_trunk_table']. (S2 v2 planned the
        lift without them: every sealed foot slide > 30 mm had 330-445 robot-table contacts.)"""
        Pp, sv_ = C2._clean_path(path); pts = [Pp[0]] if len(Pp) == 1 else [Pp[k] + f*(Pp[k + 1] - Pp[k]) for k in range(len(Pp) - 1) for f in np.linspace(0, 1, 9)]
        cb = ca = np.inf; ct = (np.inf, None)
        for q in pts:
            b_, a_, _ = PL.clear(q, qf_); cb = min(cb, b_); ca = min(ca, a_); c_ = trunk_table(PL, mp, q, qf_)
            if c_[0] < ct[0]: ct = c_
        return dict(ok=bool(cb >= B["clear_body"] and ca >= B["clear_table_arm"] and ct[0] >= Pv["clear_trunk_table"]), body_mm=round(1000*min(cb, 1.0), 1),
                    arm_table_mm=round(1000*min(ca, 1.0), 1), trunk_table_mm=round(1000*min(ct[0], 1.0), 1), trunk_table_body=ct[1])

    def plan_lift(tnow):
        """RULE L: predicted height from the geodesic hanging length of the WELDED vertices (the cloth hangs from them), the lift
        path to min(prediction + lift_head, the highest clear height in 5 cm steps, >= the 15 cm rise); at each height the arm-only
        IK lift first (the body stays still), then S1's whole-body lift; hand yaw the grasp's, then +-90 deg (the hanging garment
        does not constrain it); the closed loop stops it.
        Then a 2 s settle (as S2 v2's carry segment when no carry is needed) and the 3 s hold."""
        q_g = ref.at(tnow)[0].copy(); qf_c = fam[-1]["q"]; c_c = fam[-1]["c"]; out = {}; R = plan["R"]
        # the lift starts where the squeeze held the hand (closed pad centre at p_c_of(last): the lowest tip 2 mm above the table),
        # not at the descent posture's own hand pose (S2 v2 restarted from it: the closed tips dropped into the table; smoke s55)
        p_sq = p_c_of(len(fam) - 1); q_s, e_s = PL.ik(q_g, qf_c, c_c, p_sq, R); out["start_ik_mm"] = round(1000*e_s, 2)
        if e_s <= B["ik_ok"]: q_g = q_s
        dm = mujoco.MjData(mp); dm.qpos[:] = q_g; mujoco.mj_kinematics(mp, dm); p_now = WB.hand_pose(kin, dm, "right", c_c)[0]
        X = d.flexvert_xpos[vadr:vadr + nvert]; Pv_ = [v for _, v, _ in att.weld]
        if not Pv_:
            hc, _ = L._flex_hand_contacts(m, d, fid, hand_geoms); Pv_ = sorted({v for c_ in hc for v in c_[1]})
        L_h = C2.hang_length(m, fid, X, Pv_) if Pv_ else None; z_pin = float(X[Pv_, 2].mean()) if Pv_ else p_now[2]
        z_pred = None if L_h is None else TOP + GATE["clear"] + Pv["stop_margin"] + L_h + (p_now[2] - z_pin)
        z_min = p_now[2] + GATE["lift"] + Pv["rise_margin"]; z_top = max(z_min, (z_pred if z_pred is not None else z_min) + Pv["lift_head"])
        out.update(L_h_mm=None if L_h is None else round(1000*L_h, 1), z_pred=None if z_pred is None else round(z_pred, 4), n_hang_from=len(Pv_), z_top_wanted=round(z_top, 4))
        zs = [z_top] + list(np.arange(z_top - 0.05, z_min - 1e-9, -0.05)) + ([z_min] if z_top - z_min > 1e-6 else [])
        lift_path = None; n_try = 0; rej = []
        def yaw(a):
            c_, s__ = np.cos(a), np.sin(a); return np.array([[c_, -s__, 0], [s__, c_, 0], [0, 0, 1.0]]) @ R
        for z in zs:
            for ya in Pv["lift_yaws"]:             # arm only first (the body does not move): IK path, clearances
                path = [q_g]; e_ = 0.0
                for f in np.linspace(0, 1, 7)[1:]:
                    q_, e_ = PL.ik(path[-1], qf_c, c_c, np.array([p_now[0], p_now[1], p_now[2] + f*(z - p_now[2])]), yaw(f*ya)); path.append(q_)
                if e_ > B["ik_ok"]: rej.append((round(float(z), 3), round(float(ya), 2), "arm_ik", round(1000*e_, 1))); continue
                cl = lift_clear(path, qf_c)
                if cl["ok"]: lift_path = path; out.update(lift_mode="arm", lift_z=round(float(z), 4), lift_yaw=round(float(ya), 3), lift_clear=cl); break
                rej.append((round(float(z), 3), round(float(ya), 2), "arm", cl))
            if lift_path is not None: break
            for ya in Pv["lift_yaws"]:             # else S1 whole body (the hanging garment does not constrain the hand's yaw)
                if n_try >= Pv["lift_max_solves"]: break
                n_try += 1; sl = PL.s1(q_g, qf_c, c_c, np.array([p_now[0], p_now[1], z]), yaw(ya))
                if not sl["feasible"]: rej.append((round(float(z), 3), round(float(ya), 2), "s1_infeasible")); continue
                path = [np.array(x) for x in sl["path"]]; cl = lift_clear(path, qf_c)
                if cl["ok"]: lift_path = path; out.update(lift_mode="s1", lift_z=round(float(z), 4), lift_yaw=round(float(ya), 3), lift_clear=cl); break
                rej.append((round(float(z), 3), round(float(ya), 2), "s1", cl))
            if lift_path is not None: break
        out["rejected"] = rej[:16]
        if lift_path is None:
            path = [q_g]
            for f in np.linspace(0, 1, 6)[1:]:
                q_, e_ = PL.ik(path[-1], qf_c, c_c, p_now + np.array([0, 0, f*(z_min - p_now[2])]), R); path.append(q_)
            lift_path = path; out.update(lift_mode="arm_unchecked", lift_ik_mm=round(1000*e_, 2), lift_z=round(float(z_min), 4), lift_clear=lift_clear(path, qf_c))
            if e_ > B["ik_ok"]: out["needs_stance_change"] = True
        out["n_lift_solves"] = n_try; out["cap_binding"] = bool(out["lift_z"] < z_top - 1e-6)
        return lift_path, out

    t = 0.0; s_ = 0; sq_handled = 0
    while True:
        t = s_*dt
        if t >= t_end: break
        # ---------------- planning / phase logic
        if plan is None and not attempts and t >= B["T_PLAN"]:
            ok, pl_, t_plan_wall = schedule_gather(t, d.qpos[:nq_r].copy())
            if not ok: info["fail_code"] = pl_["fail"]; plan = pl_; break
            t_end = ev["t_sq_end"] + 40.0
        if replan_at is not None and t >= replan_at:
            replan_at = None; ok, pl_, dtw = schedule_gather(t, ref.segs[-1]["q_end"].copy()); t_plan_wall += dtw
            if not ok:     # no other reachable gather: lift whatever the last attempt holds (the verdict decides)
                attempts[-1]["note"] = "no_replan"; ev["t_sq_end"] = t; ev["no_replan"] = True
            t_end = ev["t_sq_end"] + 40.0
        if plan is not None and "fail" not in plan and not lifted and replan_at is None and "t_sq_end" in ev and t >= ev["t_sq_end"] and sq_handled < len(attempts):
            sq_handled = len(attempts); captured = bool(att.engaged); attempts[-1].update(captured=captured, n_met=att.n_met, N_T=(att.last or {}).get("N_T"), N_I=(att.last or {}).get("N_I"))
            if not captured and len(attempts) < Pv["n_attempts"] and not ev.get("no_replan"):
                excluded.append(tuple(plan["p_c"][:2])); replan_at = schedule_regrasp(t)
                for nm_ in ("pre_close", "closed"):
                    if nm_ in snaps: attempts[-1][nm_] = snaps.pop(nm_)
                z_grasp0 = None
                if verbose: print(tag, "REGRASP", len(attempts), json.dumps(attempts[-1], default=float), flush=True)
            else:
                tw = time.time(); lift_path, lc = plan_lift(t); t_lift_wall = time.time() - tw; lifted = True; plan["lift"] = lc
                needs_stance = bool(lc.get("needs_stance_change")); c_c = fam[-1]["c"]; q_c = fam[-1]["q"]
                lift_seg = ref.add_path("lift", lift_path, max(B["T_LIFT_MIN"], WB.plan_times(mp, kin, dict(path=lift_path))), c_c, lambda tl, sv: q_c, t0=t)
                ev["t_lift0"] = t; ev["t_lift_end"] = ref.t_end()
                ref.add_path("carry", [lift_path[-1]], B["T_CARRY_MIN"], c_c, lambda tl, sv: q_c)
                ev["t_carry_end"] = ref.t_end(); ref.add_hold("hold", ref.segs[-1]["q_end"], B["T_HOLD"], None, lambda tl, sv: q_c, point=c_c)
                t_end = ref.t_end(); ev["t_end"] = t_end
                if verbose: print(tag, "LIFT", json.dumps(lc, default=float), flush=True)
        # RULE L closed loop: stop the lift once the lowest vertex clears the table by GATE + margin and the rise is enough
        if lift_seg is not None and stop_info is None and t < lift_seg["t0"] + lift_seg["T"] and s_ % every == 0:
            Xs = d.flexvert_xpos[vadr:vadr + nvert]; zl = float(Xs[:, 2].min() - TOP)
            hc_s, _ = L._flex_hand_contacts(m, d, fid, hand_geoms); Wv = sorted({v for c_ in hc_s for v in c_[1]})
            rise = (float(Xs[Wv, 2].mean()) - z_grasp0) if (Wv and z_grasp0 is not None) else None
            if zl >= GATE["clear"] + Pv["stop_margin"] and rise is not None and rise >= GATE["lift"] + Pv["rise_margin"]:
                stop_info = ref.stop(lift_seg, t); stop_info.update(zmin=round(zl, 4), rise=round(rise, 4))
                ev["t_lift_end"] = lift_seg["t0"] + lift_seg["T"]; ev["t_carry_end"] = ref.segs[-2]["t0"] + ref.segs[-2]["T"]; t_end = ref.t_end(); ev["t_end"] = t_end
                if verbose: print(tag, "STOP", json.dumps(stop_info), flush=True)
        # ---------------- control (S2 v2's executor; body = S1b balance layer under RULE B)
        k_c = int(round(t/WB.CTRL_DT, 6))
        if k_c != k_last:
            k_last = k_c; tc = k_c*WB.CTRL_DT; q_ref, inf, sv, seg, tl = ref.at(tc)
            h_ = WB.CTRL_DT; vref = (ref.at(tc + h_)[1][:2] - ref.at(tc - h_)[1][:2])/(2*h_); w0_ = np.sqrt(WB.G/max(inf[4], 0.2))
            q_full[:nq_r] = q_ref
            if wbb is None:
                ctl.q_stand = q_full.copy(); ctl.cp_offset = inf[:2] + vref/w0_; ctl.tilt_ref = inf[2:4]
                if seg is not None and seg["kind"] == "path" and 0.0 < sv < 1.0 and tc - regain_t >= 0.1:
                    maps = B_.constrained_maps(mp, q_ref, ctl.feet)
                    ctl.g_ap = 1.0/sum(maps[j]["com"][0] for j in ctl.j["ap"]); ctl.g_ar = 1.0/sum(maps[j]["com"][1] for j in ctl.j["ar"])
                    ctl.g_hp = 1.0/sum(maps[j]["trunk"][0] for j in ctl.j["hp"]); ctl.g_hr = 1.0/sum(maps[j]["trunk"][1] for j in ctl.j["hr"]); regain_t = tc
                tg = ctl.targets(tc, d, fz_prev > 1.0)
                for a in T["held_body"]: tg[a] = q_ref[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])]
            else:
                tg = np.zeros(m.nu) if tg is None else tg
                pt_b = (seg["point"] if seg is not None and seg.get("point") is not None else (fam[-1]["c"] if fam is not None else np.zeros(3)))
                if k_c % WBB.BAL_EVERY == 0:
                    dk.qpos[:] = q_ref; mujoco.mj_kinematics(mp, dk); mujoco.mj_comPos(mp, dk)
                    Xc = d.flexvert_xpos[vadr:vadr + nvert]; frac_l = float(np.mean(Xc[:, 2] > TOP + 0.02)) if att.engaged else 0.0
                    ph_ = WB.hand_pose(kin, dk, "right", pt_b)[0]
                    _, tau_ff = wbb.feedforward(q_ref, [("right", ph_, np.array([0.0, 0.0, frac_l*M_g]))])
                    ff = np.array([tau_ff[dof]/m.actuator_gainprm[a][0] for a, dof in zip(body_act, wbb.act_dof)])     # the PLANT's servo gains (mp's are not)
                    ff_off = ff*float(np.clip(tc/WBB.FF_RAMP, 0, 1))*float(WBB.FF_ON)
                    com = d.subtree_com[kin.pelvis].copy(); mujoco.mj_jacSubtreeCom(m, d, jcom, kin.pelvis); vcom = jcom @ d.qvel
                    w0m = np.sqrt(WB.G/max(inf[4], 0.2)); cp = com[:2] + vcom[:2]/w0m; fcen = 0.5*(B_.foot_xy(d, ctl.feet[0]) + B_.foot_xy(d, ctl.feet[1]))
                    e_raw = cp - fcen - (inf[:2] + vref/w0_)
                    e_f = e_raw.copy() if e_f is None else e_f + min(1.0, WBB.BAL_EVERY*WB.CTRL_DT/WBB.TAU_E)*(e_raw - e_f)
                    bal["cp_err_max"] = np.maximum(bal["cp_err_max"], np.abs(e_f))
                    integ = integ + e_f*WBB.BAL_EVERY*WB.CTRL_DT; kcp = np.asarray(WBB.K_CP, float); ki = np.asarray(WBB.K_I, float)
                    integ = np.clip(integ, -WBB.I_MAX/np.maximum(ki, 1e-9), WBB.I_MAX/np.maximum(ki, 1e-9))
                    dcom = -(kcp*e_f + ki*integ)*np.asarray(WBB.AXES)
                    dq_bal = wbb.correction(q_ref, dcom, np.zeros(2), ff_off, hands=[("right", pt_b)]); bal["n_qp"] += 1; bal["qp_fail"] += (not wbb.last["ok"])
                dq_cmd += min(1.0, WB.CTRL_DT/WBB.TAU_DQ)*(dq_bal - dq_cmd)
                for i, a in enumerate(body_act):
                    tg[a] = np.clip(q_ref[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])] + ff_off[i] + dq_cmd[i], *m.actuator_ctrlrange[a])
            for a in left_f: tg[a] = q_st[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])]
            qf_t = qf_rest if seg is None else seg["fingers"](tl, sv)
            tg[fa] = qf_t
            if k_c % WB.LOOP_EVERY == 0 and seg is not None:      # S1's world-frame hand loop, right hand
                qa = arm_q["right"]; ad = arm_d["right"]
                if seg["kind"] == "hold" and seg["hand_fn"] is not None: pr, Rr, pt = seg["hand_fn"](tl)
                else:
                    pt = seg["point"]; dk.qpos[:] = q_ref; mujoco.mj_kinematics(mp, dk); pr, Rr = WB.hand_pose(kin, dk, "right", pt)
                # RULE B (d): contact admittance: hand-table force above touch_N lifts the hand's vertical target (S1b's rate and cap)
                f_ht = hand_table_force(); adm_z = float(np.clip(adm_z + Pv["k_adm"]*(f_ht - Pv["touch_N"])*WB.LOOP_EVERY*WB.CTRL_DT, 0.0, Pv["adm_max"]))
                adm_peak[0] = max(adm_peak[0], adm_z); adm_peak[1] = max(adm_peak[1], f_ht); pr = pr + np.array([0.0, 0.0, adm_z])
                qk = qk + (q_ref[qa] - qref_prev); qref_prev = q_ref[qa].copy(); dc.qpos[:] = d.qpos[:nq_r]
                for _ in range(2):
                    dc.qpos[qa] = qk; mujoco.mj_kinematics(mp, dc); mujoco.mj_comPos(mp, dc)
                    p, Rm = WB.hand_pose(kin, dc, "right", pt); ep = pr - p; er = WB.rotvec(Rr @ Rm.T)
                    jp = np.zeros((3, mp.nv)); jr = np.zeros((3, mp.nv)); mujoco.mj_jac(mp, dc, jp, jr, p, kin.hand_body["right"])
                    Ja = np.vstack([jp[:, ad], WB.W_ROT*jr[:, ad]]); e = np.concatenate([ep, WB.W_ROT*er])
                    dqk = np.linalg.solve(Ja.T @ Ja + WB.LOOP_DAMP**2*np.eye(7), Ja.T @ e + WB.LOOP_DAMP**2*(q_ref[qa] - qk)); qk = np.clip(qk + dqk, lo_arm, hi_arm)
                if sv >= 1.0:
                    dc.qpos[:] = d.qpos[:nq_r]; mujoco.mj_kinematics(mp, dc); mujoco.mj_comPos(mp, dc)
                    p, Rm = WB.hand_pose(kin, dc, "right", pt); ep = pr - p; er = WB.rotvec(Rr @ Rm.T)
                    jp = np.zeros((3, mp.nv)); jr = np.zeros((3, mp.nv)); mujoco.mj_jac(mp, dc, jp, jr, p, kin.hand_body["right"])
                    Ja = np.vstack([jp[:, ad], WB.W_ROT*jr[:, ad]]); e = np.concatenate([ep, WB.W_ROT*er])
                    sag = np.clip(sag + WB.K_I*(Ja.T @ np.linalg.solve(Ja @ Ja.T + WB.LOOP_DAMP**2*np.eye(6), e)), -WB.CORR_MAX, WB.CORR_MAX)
                corr = qk + sag - q_ref[qa]
            for sd in WB.SIDES:
                cmd = q_ref[arm_q[sd]] + (corr if (sd == "right" and seg is not None) else 0.0)
                tg[arm_a[sd]] = np.clip(cmd, m.actuator_ctrlrange[arm_a[sd], 0], m.actuator_ctrlrange[arm_a[sd], 1])
            tgt_f = tg.copy() if tgt_f is None else tgt_f
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        ff = d.qfrc_bias
        for sd in WB.SIDES:
            for a, dof in zip(arm_a[sd], arm_d[sd]): d.ctrl[a] = np.clip(tgt_f[a] + ff[dof]/m.actuator_gainprm[a][0], *m.actuator_ctrlrange[a])
        BI.backemf_brake(m, d, Sc)
        if s_ % ev_every == 0: att.update(m, d)
        att.record_strain(m, d); mujoco.mj_step(m, d); s_ += 1; mon.sample(m, d)
        if (s_ - 1) % every: continue
        if L.blew_up(m, d, s_): st["nan"] = True; break
        # ---------------- monitors (S2 v2's)
        n = d.ncon; GE = d.contact.geom[:n]; FLX = d.contact.flex[:n]; rigid = (FLX[:, 0] < 0) & (FLX[:, 1] < 0); fz = 0.0
        for ci in np.where(rigid & ((GE[:, 0] == fl) | (GE[:, 1] == fl)))[0]:
            fv = np.zeros(6); mujoco.mj_contactForce(m, d, int(ci), fv); fz += fv[0]; oth = GE[ci, 1] if GE[ci, 0] == fl else GE[ci, 0]
            if oth not in feet and oth in robot_geoms: st["nonfoot"] = True
        for ci in np.where(rigid)[0]:
            g1, g2 = int(GE[ci, 0]), int(GE[ci, 1])
            if g1 in robot_geoms and g2 in robot_geoms and (g1 in arm_geoms_r or g2 in arm_geoms_r) and st["self_contact"] is None:
                b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                if not (b1 in kin.arm_bodies["right"] and b2 in kin.arm_bodies["right"]): st["self_contact"] = (round(t, 3), kin.bname(b1), kin.bname(b2))
        fz_prev = fz; st["upright_min"] = min(st["upright_min"], float(d.xmat[tb][8]))
        if s_ % max(1, int(round(0.05/dt))) < every:
            fxy = [d.xpos[b][:2].copy() for b in foot_b]
            if foot_prev is not None: foot_path = [foot_path[i] + float(np.linalg.norm(fxy[i] - foot_prev[i])) for i in (0, 1)]
            foot_prev = fxy; qr_ = ref.at(t)[0]; dk.qpos[:] = qr_; mujoco.mj_kinematics(mp, dk)
            pel_drift = max(pel_drift, float(np.linalg.norm(d.xpos[pel][:2] - dk.xpos[pel][:2])))
            foot_disp = max(foot_disp, max(float(np.linalg.norm(fxy[i] - foot0[i])) for i in (0, 1)))
            tilt_dev = max(tilt_dev, float(np.arccos(np.clip(d.xmat[tb].reshape(3, 3)[:, 2] @ dk.xmat[tb].reshape(3, 3)[:, 2], -1, 1))))
        if s_ % max(1, int(round(0.02/dt))) < every: aud.update(m, d)
        hc, tc_ = L._flex_hand_contacts(m, d, fid, hand_geoms, {ids["tbl_twin"]})
        mine = (FLX[:, 0] == fid) | (FLX[:, 1] == fid); gk = np.where(FLX[:, 0] == fid, GE[:, 1], GE[:, 0])
        n_floor = int(np.sum(mine & (gk == ids["floor_twin"]))); n_tbl = len(tc_); n_body = int(np.sum(mine & np.isin(gk, other_robot)))
        X = d.flexvert_xpos[vadr:vadr + nvert]; Rh_ = d.xmat[hb].reshape(3, 3); ph_ = d.xpos[hb]; vin = sorted({v for c_ in hc for v in c_[1]})
        if plan is not None and "t_sq_end" in ev and replan_at is None and z_grasp0 is None and vin and t >= ev["t_sq_end"] - 0.05: z_grasp0 = float(X[vin, 2].mean())
        if "t_carry_end" in ev and t >= ev["t_carry_end"] and P_set is None:
            P_set = sorted(set(vin))
            if P_set: P_rel0 = (X[P_set] - ph_) @ Rh_
        if P_set and t >= ev["t_carry_end"]:
            rel = (X[P_set] - ph_) @ Rh_; dv = np.linalg.norm(rel - P_rel0, axis=1); slip_mean = max(slip_mean, float(dv.mean())); slip_max = max(slip_max, float(dv.max()))
            if z_grasp0 is not None: rise_min_hold = min(rise_min_hold, float(X[P_set, 2].mean()) - z_grasp0)
        if "t_carry_end" in ev and t >= ev["t_carry_end"]:
            st["table_hold"] += n_tbl > 0; st["floor_hold"] += n_floor > 0; st["robot_cloth_hold"] += n_body > 0
        pm = 0.5*(d.xpos[thumb_b] + d.xpos[index_b])
        near = np.linalg.norm(X[:, :2] - pm[:2], axis=1) < 0.03; pad_row = {}
        if pads:
            pt_, pi_ = pad_pts(); pmid = 0.5*(pt_ + pi_); nr = np.linalg.norm(X[:, :2] - pmid[:2], axis=1) < 0.025
            pad_row = dict(pad_gap_mm=round(1000*float(np.linalg.norm(pt_ - pi_)), 1), pad_z_mm=round(1000*float(pmid[2] - TOP), 1),
                           above_pads_mm=round(1000*float(X[nr, 2].max() - pmid[2]), 1) if nr.any() else None,
                           vin_below_pads=int(np.sum(X[vin, 2] < pmid[2])) if vin else 0)
        row = dict(t=round(t, 3), n_hand=len(hc), fn_hand=round(sum(c_[2] for c_ in hc), 3), n_vert_hand=len(vin), n_table=n_tbl, n_floor=n_floor, n_body=n_body,
                   zmin_mm=round(1000*float(X[:, 2].min() - TOP), 1), zmax_mm=round(1000*float(X[:, 2].max() - TOP), 1),
                   grasp_rise_mm=round(1000*(float(X[vin, 2].mean()) - z_grasp0), 1) if (vin and z_grasp0 is not None) else None,
                   aperture_mm=round(1000*float(np.linalg.norm(d.xpos[thumb_b] - d.xpos[index_b])), 1), hand=[round(float(v), 3) for v in ph_],
                   slip_mean_mm=round(1000*slip_mean, 2), links=sorted({names[c_[0]] for c_ in hc}), eng=int(att.engaged), foot_mm=round(1000*mon.rows[-1][8], 1) if mon.rows else None,
                   above_tips_mm=round(1000*float(X[near, 2].max() - min(d.xpos[thumb_b][2], d.xpos[index_b][2])), 1) if near.any() else None, **pad_row)
        if s_ % max(1, int(round(0.1/dt))) < every:
            trace.append(row)
            if verbose and s_ % max(1, int(round(0.5/dt))) < every: print(tag, json.dumps(row), flush=True)
        if lifted and "t_sq_end" in ev and t >= ev["t_lift0"]:     # early stop (declared, as S2 v2): nothing in the hand for early_s after the lift began
            if hc: t_nohand = None
            elif t_nohand is None: t_nohand = t
            if t_nohand is not None and t - t_nohand >= B["early_s"]: early = round(t, 3); break
        if plan is not None and "t_close0" in ev:
            tts = [("pre_close", ev["t_close0"] - 0.01), ("closed", ev["t_sq_end"] - 0.01)]
            if lifted: tts += [("lift_end", ev["t_lift_end"] - 0.01), ("carry_end", ev["t_carry_end"] - 0.01), ("hold_end", ev["t_end"] - 2*dt*every)]
            for nm_, tt_ in tts:
                if nm_ not in snaps and t >= tt_ and (nm_ not in ("pre_close", "closed") or replan_at is None): snaps[nm_] = row
    # ---------------- verdict (S2 v2's fields; G3 below)
    held_end = snaps.get("hold_end", {}).get("n_hand", 0) > 0; rise_lift = snaps.get("lift_end", {}).get("grasp_rise_mm")
    robot_ok = (not st["nonfoot"]) and tilt_dev < 0.35 and foot_disp < GATE["foot"] and pel_drift < GATE["pelvis"]
    off_table = st["table_hold"] == 0 and st["floor_hold"] == 0
    lift_ok = rise_lift is not None and rise_lift >= 1000*GATE["lift"] - 1e-6 and rise_min_hold >= GATE["lift"] - 1e-6
    slip_ok = bool(P_set) and slip_mean < GATE["slip_mean"]; fc = info["fail_code"]
    if fc == 0:
        if st["nan"]: fc = 11
        elif plan is None or "t_sq_end" not in ev: fc = 12
        elif not lifted: fc = 13
        elif snaps.get("closed", {}).get("n_hand", 0) == 0 or snaps.get("closed", {}).get("n_vert_hand", 0) == 0: fc = 3
        elif snaps.get("lift_end", {}).get("n_hand", 0) == 0: fc = 4
        elif snaps.get("carry_end", {}).get("n_hand", 0) == 0: fc = 5
        elif not held_end: fc = 6
        elif not lift_ok: fc = 9
        elif not off_table: fc = 7
        elif not slip_ok: fc = 8
        elif not robot_ok: fc = 10
    pl = plan or {}; pose = pl.get("pose") or {}; rc = pl.get("reach") or {}
    A = att.summary()
    res = dict(seed=seed, dt=dt, passed=fc == 0, fail_code=fc, n_attempts=len(attempts), captured_attempt=next((i + 1 for i, a in enumerate(attempts) if a.get("captured")), 0),
               captured_first=int(bool(attempts and attempts[0].get("captured"))), captured_any=int(any(a.get("captured") for a in attempts)),
               n_sites=pl.get("n_sites", 0), site_index=pl.get("site_index", -1), site_fits=pl.get("site_fits"), site_z_req=pl.get("site_z_req"),
               pose=dict(x=pose.get("x"), y=pose.get("y"), theta_deg=None if not pose else float(np.degrees(pose["theta"])), aperture_mm=None if not pose else 1000*pose["aperture"],
                         tilt_deg=pose.get("tilt_deg"), sign=pose.get("sign"), h_pred_mm=None if not pose else 1000*pose["h_pred"], crest_mm=None if not pose else 1000*pose["crest"]),
               reach_s1=None if not rc else int(rc["mode"] == "s1"), n_tried=pl.get("n_tried"), n_s1=PL.n_s1,
               clear_body_mm=rc.get("clear_body_mm"), clear_arm_table_mm=rc.get("clear_arm_table_mm"), clear_hand_table_grasp_mm=rc.get("clear_hand_table_grasp_mm"),
               lift_s1=None if not lc else int(lc.get("lift_mode") == "s1"), lift_z=lc.get("lift_z"), lift_z_pred=lc.get("z_pred"), hang_length_mm=lc.get("L_h_mm"),
               lift_cap_binding=lc.get("cap_binding"), needs_stance_change=needs_stance, lift_stopped=stop_info is not None,
               lift_stop_hand_z=None, closed_n_hand=snaps.get("closed", {}).get("n_hand"), closed_fn=snaps.get("closed", {}).get("fn_hand"),
               closed_aperture_mm=snaps.get("closed", {}).get("aperture_mm"), closed_above_tips_mm=snaps.get("closed", {}).get("above_tips_mm"),
               closed_above_pads_mm=snaps.get("closed", {}).get("above_pads_mm"), closed_pad_gap_mm=snaps.get("closed", {}).get("pad_gap_mm"),
               lift_end_n_hand=snaps.get("lift_end", {}).get("n_hand"), lift_end_fn=snaps.get("lift_end", {}).get("fn_hand"), lift_end_hand_z=(snaps.get("lift_end", {}).get("hand") or [None]*3)[2],
               grasp_rise_lift_mm=rise_lift, grasp_rise_min_hold_mm=None if not np.isfinite(rise_min_hold) else 1000*rise_min_hold,
               slip_mean_mm=1000*slip_mean, slip_max_mm=1000*slip_max, n_pinched=len(P_set or []), hold_end_n_hand=snaps.get("hold_end", {}).get("n_hand"),
               hold_end_fn=snaps.get("hold_end", {}).get("fn_hand"), hold_end_zmin_mm=snaps.get("hold_end", {}).get("zmin_mm"),
               hold_table_samples=st["table_hold"], hold_floor_samples=st["floor_hold"], hold_robot_body_samples=st["robot_cloth_hold"],
               upright_min=st["upright_min"], nonfoot=st["nonfoot"], foot_path_max_mm=1000*max(foot_path), foot_disp_max_mm=1000*foot_disp, tilt_dev_rad=tilt_dev, pelvis_drift_mm=1000*pel_drift, robot_ok=robot_ok,
               self_contact=st["self_contact"] is not None, nan=st["nan"], nvert=nvert, doubled=T["doubled"], crumple_height_mm=T["cr"]["height_mm"],
               adm_peak_mm=1000*adm_peak[0], hand_table_peak_N=adm_peak[1], bal_qp=bal["n_qp"], bal_qp_fail=bal["qp_fail"], bal_cp_err_max_mm=[round(1000*float(x), 1) for x in bal["cp_err_max"]],
               early_stop_t=early, wall_s=time.time() - tw0, plan_wall_s=t_plan_wall, lift_plan_wall_s=t_lift_wall, sim_s=t, peak_rss_gb=L.peak_rss_gb())
    flat = CA.flatten(res); mond = mon.dump(); ok, fails, num = grade(flat, ev, mond)
    full = dict(arm="v3", flat=flat, fail=C2.FAIL_B[fc], g3=dict(passed=ok, fails=fails, **num), variant=variant or {}, tag=tag, V3=Pv, GATE=GATE, B=B, ATT=AT.ATT,
                declaration=AT.DECLARATION, fix=dict(AT.FIX), code_hashes=code_hashes(), attempts=attempts, attach=A, attach_trace=att.trace,
                snaps=snaps, trace=trace, events=ev, lift=lc, stop=stop_info, audit=aud.summary(), plan_log=[list(map(str, x)) for x in PL.log[:80]], sites=pl.get("sites"),
                self_contact=st["self_contact"], robot_table=dict(first=mon.rt_first, bodies=mon.rt_bodies), rigid_friction=T.get("rigid_friction"), reach={k: v for k, v in rc.items() if k.startswith(("clear", "mode", "ik", "s1"))},
                crumple={k: v for k, v in T["cr"].items() if k not in ("qpos", "X")})
    if out_dir:
        os.makedirs(out_dir, exist_ok=True); json.dump(full, open(os.path.join(out_dir, f"{tag}.json"), "w"), indent=1, default=float)
        np.savez_compressed(os.path.join(out_dir, f"{tag}_mon.npz"), **{k: np.asarray(v, dtype=object if k == "sat" else float) for k, v in mond.items()})
    if verbose: print("RESULT", tag, full["fail"], "G3", ok, fails, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in num.items()}, default=float), flush=True)
    return full


# ------------------------------------------------------------------------------------------------ reach cap (planner only)
def measure_zreach(seed=50):
    """Z_REACH: the robot's reach cap for RULE L's site order, measured once by the planner (no rollout, no garment property),
    with RULE L's own lift procedure: for grasp points on a grid over the table's near half (x 0.28, 0.40; y -0.30, -0.10) and
    two opposition angles (0, 90 deg), the closed pinch (aperture 80 mm family, vertical approach) at table height + 2 cm is
    reached as the planner reaches it (arm-only IK on the standing body, else S1); from that posture, for z = 0.85 m upward in
    5 cm steps, the lift is the arm-only IK lift if it reaches (< B['ik_ok']) with the lift clearances, else S1's whole-body lift
    with the clearances; the last height that passes is that point's cap. Z_REACH = the median over all grid points (a point that
    cannot lift even to 0.85 m counts as 0.80)."""
    from engine import cloth_acquire as CA, cloth_acquire2 as C2, wholebody as WB
    setup_process(); T = C2.build_trial(seed, 0.001, SOFTNESS, None); mp, kin = T["mp"], T["kin"]; PL = planner_v3()(T); fams = C2.hand_families(T["mr"])
    fam = fams[0.08]["fam"]; FA = fams[0.08]; qf_c = fam[-1]["q"]; c_c = fam[-1]["c"]; TOP = CA.TABLE["top"]; q0 = T["d"].qpos[:T["nq_r"]].copy(); B = C2.B
    rows = []
    def clear_ok(path):
        Pp, _ = C2._clean_path(path); pts = [Pp[0]] if len(Pp) == 1 else [Pp[k] + f*(Pp[k + 1] - Pp[k]) for k in range(len(Pp) - 1) for f in np.linspace(0, 1, 9)]
        for q in pts:
            b_, a_, _ = PL.clear(q, qf_c)
            if b_ < B["clear_body"] or a_ < B["clear_table_arm"]: return False
            if trunk_table(PL, mp, q, qf_c)[0] < V3["clear_trunk_table"]: return False
        return True
    for x in (0.28, 0.40):
        for y in (-0.30, -0.10):
            for th in (0.0, np.pi/2):
                R = CA.R_pinch(FA["u_h"], FA["down_h"], np.array([np.cos(th), np.sin(th), 0.0]), 0.0); t0 = time.time(); p_g = np.array([x, y, TOP + 0.02])
                q_g, e_ = PL.ik(q0, qf_c, c_c, p_g, R); mode = "arm"
                if e_ > B["ik_ok"]:
                    g = PL.s1(q0, qf_c, c_c, p_g, R); mode = "s1"
                    if not g["feasible"]: rows.append(dict(x=x, y=y, th=round(float(th), 3), cap=0.80, why="grasp unreachable")); print(rows[-1], flush=True); continue
                    q_g = np.array(g["q"])
                cap = 0.80; how = None
                for z in np.arange(0.85, 1.401, 0.05):
                    path = [q_g]
                    for f in np.linspace(0, 1, 7)[1:]:
                        q_, e_ = PL.ik(path[-1], qf_c, c_c, np.array([x, y, p_g[2] + f*(z - p_g[2])]), R); path.append(q_)
                    if e_ <= B["ik_ok"] and clear_ok(path): cap = round(float(z), 3); how = "arm"; continue
                    sl = PL.s1(q_g, qf_c, c_c, np.array([x, y, z]), R)
                    if sl["feasible"] and clear_ok([np.array(p) for p in sl["path"]]): cap = round(float(z), 3); how = "s1"; continue
                    break
                rows.append(dict(x=x, y=y, th=round(float(th), 3), grasp=mode, cap=cap, lift=how, wall_s=round(time.time() - t0, 1))); print(rows[-1], flush=True)
    caps = [r_["cap"] for r_ in rows]
    out = dict(z_reach=float(np.median(caps)), n=len(rows), caps=rows, written=time.strftime("%Y-%m-%dT%H:%M:%S"), clear_trunk_table=V3["clear_trunk_table"],
               note="planner only; measured before any dev or sealed trial", code=code_hashes())
    os.makedirs(RES, exist_ok=True); json.dump(out, open(Z_REACH_FILE, "w"), indent=1); return out


# ------------------------------------------------------------------------------------------------ protocol
ARMS = ("v3", "v2")
PREDICTION_FILE = os.path.join(RES, "prediction.json")


def _job(a):
    arm, seed, dt, variant, tag, od = a; fn = os.path.join(od, f"{tag}.json")
    if os.path.exists(fn): return json.load(open(fn))
    try:
        R = run_one(seed, dt, variant, tag, od) if arm == "v3" else run_v2(seed, dt, variant, tag, od)
    except Exception:
        import traceback; os.makedirs(od, exist_ok=True)
        R = dict(arm=arm, flat=dict(seed=seed, dt=dt, passed=0, fail_code=12), fail="setup", error=traceback.format_exc(), variant=variant or {}, tag=tag,
                 g3=dict(passed=False, fails=["setup"]))
        json.dump(R, open(fn, "w"), indent=1)
    print("DONE", tag, R.get("fail"), "G3", R["g3"]["passed"], R["g3"]["fails"], round(R["flat"].get("wall_s", 0)), time.strftime("%H:%M:%S"), flush=True)
    return R


def set_jobs(name, seeds_variants, arms=ARMS, dts=DTS):
    od = os.path.join(RES, name)
    return [(arm, s, dt, v, f"{arm}_s{s}_dt{dt}", od) for s, v in seeds_variants for dt in dts for arm in arms]


def run_set(jobs, workers=4):
    from engine import cloth_acquire2 as C2
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    setup_process()
    for (arm, s, dt, v, tag, od) in jobs: C2.crumple(s, v)       # crumples first, serially (cached under results/cloth_acquire3/crumples)
    jobs = sorted(jobs, key=lambda j: (j[0] != "v3", j[2]))        # the long v3 trials first
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as ex: return list(ex.map(_job, jobs))


def mechanism(R):
    """One label per trial for the failure table (causal order); the gate verdict is R['g3']."""
    g = R.get("g3") or {}; f = g.get("fails", []); fl = R["flat"]; A = R.get("attach") or {}
    if g.get("passed"): return "pass"
    for k in ("setup", "no_gather", "no_reachable_gather", "nan", "no_lift_plan", "setup_or_no_lift"):
        if k in f: return k
    met = (A.get("n_engage") or 0) > 0
    if not met: return "fall_before_capture" if "fall" in f else "capture_condition_never_met"
    if "not_held" in f: return "engaged_then_released (" + ",".join(A.get("release_reasons") or []) + ")"
    if "fall" in f: return "fall"
    if "foot_travel" in f or "pelvis_drift" in f: return "support_gate (" + "+".join(x for x in f if x in ("foot_travel", "pelvis_drift")) + ")"
    if "lift_short" in f or "clearance" in f or "touches_table_or_floor" in f: return "lift_too_low (" + "+".join(x for x in f if x in ("lift_short", "clearance", "touches_table_or_floor")) + ")"
    if "slip" in f: return "slip"
    if "overspeed" in f or "actuator_saturation" in f: return "actuator_envelope"
    if "no_damage" in f: return "no_damage"
    return "+".join(f)


def load_set(name):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, name, "v*_s*_dt*.json")))]


def summarize(name):
    R = load_set(name); by = {}
    for r in R: by[(r["arm"], int(r["flat"]["seed"]), float(r["flat"]["dt"]))] = r
    seeds = sorted({k[1] for k in by}); arms = [a for a in ARMS if any(k[0] == a for k in by)]; rows = []
    for arm in arms:
        for dt in DTS:
            S = [by[(arm, s, dt)] for s in seeds if (arm, s, dt) in by]
            if not S: continue
            k = sum(bool(r["g3"]["passed"]) for r in S); n = len(S); mech = {}
            for r in S: mech[mechanism(r)] = mech.get(mechanism(r), 0) + 1
            met = [((r.get("attach") or {}).get("n_engage") or 0) > 0 for r in S]
            first = [bool(r["flat"].get("captured_first")) if arm == "v3" else m_ for r, m_ in zip(S, met)]
            fl = lambda key: [r["flat"].get(key) for r in S if r["flat"].get(key) is not None and r["flat"].get(key) == r["flat"].get(key)]
            g = lambda key: [r["g3"].get(key) for r in S if r["g3"].get(key) is not None]
            rows.append(dict(arm=arm, dt=dt, n=n, passes=k, wilson=wilson(k, n), cond_met=sum(met), cond_met_first=sum(first),
                             attempts=sum(int(r["flat"].get("n_attempts") or 1) for r in S),
                             lift_z=fl("lift_z"), lift_end_hand_z=fl("lift_end_hand_z"), foot_mm=g("foot_disp_mm"), hold_zmin_mm=g("hold_zmin_mm"),
                             strain_out_peak=g("strain_out_peak"), strain_in_peak=g("strain_in_peak"), strain_out_sus=g("strain_out_sustained_s"),
                             robot_table=sum(bool(r["g3"].get("robot_table_samples")) for r in S), wall_s=float(np.sum([r["flat"].get("wall_s", 0) for r in S])),
                             mechanisms=mech))
    paired = []
    for dt in DTS + ("both",):
        a3 = b2 = both = none = 0; n = 0
        for s in seeds:
            dts_ = DTS if dt == "both" else (dt,)
            if not all((a, s, d_) in by for a in ("v3", "v2") for d_ in dts_): continue
            p3 = all(by[("v3", s, d_)]["g3"]["passed"] for d_ in dts_); p2 = all(by[("v2", s, d_)]["g3"]["passed"] for d_ in dts_); n += 1
            a3 += p3 and not p2; b2 += p2 and not p3; both += p3 and p2; none += (not p3) and (not p2)
        if n: paired.append(dict(dt=dt, n=n, v3=a3 + both, v2=b2 + both, v3_only=a3, v2_only=b2, both=both, neither=none,
                                 v3_wilson=wilson(a3 + both, n), v2_wilson=wilson(b2 + both, n)))
    per = []
    for (arm, s, dt), r in sorted(by.items()):
        fl = r["flat"]; A = r.get("attach") or {}; g = r["g3"]
        per.append(dict(arm=arm, seed=s, dt=dt, g3=g["passed"], fails=g["fails"], mech=mechanism(r), s2_fail=r.get("fail"), n_attempts=fl.get("n_attempts"),
                        captured_attempt=fl.get("captured_attempt"), engaged=(A.get("n_engage") or 0) > 0, closed_fn=fl.get("closed_fn"), lift_z=fl.get("lift_z"),
                        lift_end_hand_z=fl.get("lift_end_hand_z"), stopped=fl.get("lift_stopped"), hold_zmin_mm=g.get("hold_zmin_mm"), rise_mm=fl.get("grasp_rise_lift_mm"),
                        slip_mm=fl.get("slip_mean_mm"), foot_mm=g.get("foot_disp_mm"), pelvis_mm=fl.get("pelvis_drift_mm"), robot_table=g.get("robot_table_samples"),
                        strain_out=g.get("strain_out_peak"), strain_out_sus=g.get("strain_out_sustained_s"), strain_in=g.get("strain_in_peak"), strain_in_sus=g.get("strain_in_sustained_s"),
                        overspeed=g.get("overspeed"), wall_s=fl.get("wall_s"), variant=r.get("variant")))
    out = dict(name=name, rows=rows, paired=paired, per_trial=per, n=len(R)); json.dump(out, open(os.path.join(RES, f"summary_{name}.json"), "w"), indent=1, default=float)
    return out


def _rng(v, k=1000.0, nd=0):
    v = [x for x in v if x is not None]
    return "" if not v else f"{round(k*min(v), nd):g}-{round(k*max(v), nd):g}"


def table_md(S):
    L_ = [f"### {S['name']} ({S['n']} trials)", "", "| arm | dt | G3 pass | Wilson 95% | capture condition met (any attempt) | met at first attempt | gather attempts | lift height m (planned) | hand z at lift end m | hold lowest vertex mm | foot travel mm | trials with robot-table contact | strain outside zone peak | sustained >10% outside, s | strain inside zone peak | trial wall h |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in S["rows"]:
        L_.append(f"| {x['arm']} | {x['dt']*1000:g} ms | {x['passes']}/{x['n']} | {x['wilson']} | {x['cond_met']}/{x['n']} | {x['cond_met_first']}/{x['n']} | {x['attempts']} | {_rng(x['lift_z'], 1, 3)} | {_rng(x['lift_end_hand_z'], 1, 3)} | "
                  f"{_rng(x['hold_zmin_mm'], 1, 0)} | {_rng(x['foot_mm'], 1, 0)} | {x['robot_table']} | {_rng(x['strain_out_peak'], 1, 3)} | {_rng(x['strain_out_sus'], 1, 2)} | {_rng(x['strain_in_peak'], 1, 3)} | {x['wall_s']/3600:.2f} |")
    L_ += ["", "Paired (same garment, same dt; 'both' = passes at both dt):", "", "| dt | garments | v3 | v2 | v3 only | v2 only | both | neither | v3 Wilson | v2 Wilson |", "|---|---|---|---|---|---|---|---|---|---|"]
    for p in S["paired"]:
        L_.append(f"| {p['dt'] if p['dt'] == 'both' else str(p['dt']*1000) + ' ms'} | {p['n']} | {p['v3']} | {p['v2']} | {p['v3_only']} | {p['v2_only']} | {p['both']} | {p['neither']} | {p['v3_wilson']} | {p['v2_wilson']} |")
    L_ += ["", "Failures by mechanism (one label per trial, causal order):", ""]
    for x in S["rows"]: L_.append(f"- {x['arm']} {x['dt']*1000:g} ms: " + ", ".join(f"{k} {v}" for k, v in sorted(x["mechanisms"].items())))
    L_ += ["", "| arm | seed | dt | G3 | mechanism | all G3 failures | S2 v2 verdict | attempts | captured at | squeeze N | planned lift z | hand z lift end | stopped | hold zmin mm | rise mm | slip mm | foot mm | pelvis mm | robot-table samples | strain out / sustained s | strain in / sustained s | wall s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f_ = lambda v, n=1: "" if v is None or (isinstance(v, float) and v != v) else (round(v, n) if isinstance(v, float) else v)
    for p in S["per_trial"]:
        L_.append(f"| {p['arm']} | {p['seed']} | {p['dt']*1000:g} | {'PASS' if p['g3'] else 'fail'} | {p['mech']} | {','.join(p['fails'])} | {p['s2_fail']} | {f_(p['n_attempts'])} | {f_(p['captured_attempt'])} | {f_(p['closed_fn'])} | "
                  f"{f_(p['lift_z'], 3)} | {f_(p['lift_end_hand_z'], 3)} | {f_(p['stopped'])} | {f_(p['hold_zmin_mm'], 0)} | {f_(p['rise_mm'], 0)} | {f_(p['slip_mm'], 2)} | {f_(p['foot_mm'], 0)} | {f_(p['pelvis_mm'], 0)} | {f_(p['robot_table'])} | "
                  f"{f_(p['strain_out'], 3)} / {f_(p['strain_out_sus'], 2)} | {f_(p['strain_in'], 3)} / {f_(p['strain_in_sus'], 2)} | {f_(p['wall_s'], 0)} |")
    return "\n".join(L_) + "\n"


def sealed_guard(man):
    """The sealed set is used once: refuse if its manifest exists."""
    if os.path.exists(man): raise SystemExit(f"REFUSED: the sealed set has already been run once ({man})")


def main(a):
    if not a: print(__doc__); return
    if a[0] == "one":
        s, dt = int(a[1]), float(a[2]); arm = a[3] if len(a) > 3 else "v3"; tag = a[4] if len(a) > 4 else f"{arm}_s{s}_dt{dt}"
        od = os.path.join(RES, "scratch"); R = run_one(s, dt, None, tag, od, verbose=True) if arm == "v3" else run_v2(s, dt, None, tag, od, verbose=True)
        print(json.dumps(R["g3"], default=float)); return
    if a[0] == "zreach": print(json.dumps(measure_zreach(), indent=1)); return
    if a[0] == "predict":
        if os.path.exists(PREDICTION_FILE): sys.exit(f"{PREDICTION_FILE} exists; a prediction is written once")
        body = json.load(open(a[1]))
        json.dump(dict(body, written=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_hashes=code_hashes(), V3=V3, GATE=GATE, z_reach=load_zreach()), open(PREDICTION_FILE, "w"), indent=1)
        print(open(PREDICTION_FILE).read()); return
    if a[0] == "smoke":       # smoke [workers] [name] [arms] [dts]: seeds 50-59 only (construction)
        w = int(a[1]) if len(a) > 1 else 4; nm = a[2] if len(a) > 2 else "smoke"; arms = tuple(a[3].split(",")) if len(a) > 3 else ARMS
        dts = tuple(float(x) for x in a[4].split(",")) if len(a) > 4 else DTS
        run_set(set_jobs(nm, [(s, None) for s in SMOKE_SEEDS], arms, dts), w); S = summarize(nm)
        open(os.path.join(RES, f"table_{nm}.md"), "w").write(table_md(S)); print(table_md(S)); return
    if a[0] == "dev":         # dev [workers] [name]: seeds 0-9 (seen before by S2 v2 and cloth_attach), both arms, both dt
        if not os.path.exists(PREDICTION_FILE): sys.exit("write prediction.json first")
        w = int(a[1]) if len(a) > 1 else 4; nm = a[2] if len(a) > 2 else "dev"
        run_set(set_jobs(nm, [(s, None) for s in DEV_SEEDS]), w); S = summarize(nm)
        open(os.path.join(RES, f"table_{nm}.md"), "w").write(table_md(S)); print(table_md(S)); return
    if a[0] == "sealed":
        if not os.path.exists(PREDICTION_FILE): sys.exit("write prediction.json first")
        w = int(a[1]) if len(a) > 1 else 4; od = os.path.join(RES, "sealed"); man = os.path.join(od, "manifest.json"); sealed_guard(man)
        os.makedirs(od, exist_ok=True); h0 = code_hashes()
        json.dump(dict(started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_hashes=h0, draw_seed=SEALED_DRAW_SEED, draws=sealed_draws(), arms=ARMS, V3=V3, GATE=GATE,
                       z_reach=load_zreach(), declaration=__import__("engine.cloth_attach", fromlist=["x"]).DECLARATION), open(man, "w"), indent=1, default=float)
        run_set(set_jobs("sealed", [(x["seed"], x["variant"]) for x in sealed_draws()]), w)
        h1 = code_hashes(); M = json.load(open(man)); M.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_hashes_end=h1, code_unchanged=h0 == h1)
        json.dump(M, open(man, "w"), indent=1, default=float); S = summarize("sealed")
        open(os.path.join(RES, "table_sealed.md"), "w").write(table_md(S)); print(table_md(S)); return
    if a[0] in ("summary", "table"):
        S = summarize(a[1]); open(os.path.join(RES, f"table_{a[1]}.md"), "w").write(table_md(S)); print(table_md(S)); return
    print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
