"""S2 v4 CLOTH ACQUISITION (laundry program, docs/LAUNDRY_SPEC.md stage S2; 2026-10-28).

Builds on S2 v3 (engine/cloth_acquire3.py: rules B support, L lift-to-clear, C bounded regrasp; imported, unchanged) and the
DECLARED CLOTH GRASP ATTACHMENT (engine/cloth_attach.py, ATT v2, unchanged; its DECLARATION is written into every result).
S2 v3's sealed set (8/20 per dt; results/cloth_acquire3/RESULTS.md) lost to two mechanisms; v4 adds one rule for each, plus the
2026-10-28 scoring decision:

  R. REACHABILITY (v3: no reachable gather 6/20, S2 v2 2/20). v3's rule-L site re-ordering (by required lift height, against a reach
     cap mis-measured at 0.825 m) spent S2 v2's per-plan budget of 24 S1 solves before the walk reached the site S2 v2 reaches
     first. RULE R: the site walk is S2 v2's own ranking (gather_candidates' order, 40 sites x 4 poses), and EACH SITE gets its own
     S1 budget of B['n_s1'] = 24 solves (S2 v2's per-plan budget), so no earlier site can starve a later one of the budget S2 v2
     gave its first site; the walk stops using S1 after V4['total_s1'] = 4 site budgets (planning time bound; the first four
     ranked sites always get a full budget). The reach cap is RE-MEASURED from real arm-only lifts (reach_cap.json): v3's executed
     arm-only lifts on disk plus the arm-only IK lift (rule L's own procedure) from the planned grasp posture of real crumples; it
     no longer orders sites and does not bound the lift (it varies 1.05-1.25 m with the grasp posture, below heights v3 reached and
     passed with, so a global bound would cut feasible lifts; rule L already finds each garment's highest clear lift). It is
     reported per trial (site_fits) as a prediction of which garments need more than the measured reach.
  P. LIFT START / PEEL (v3: no_damage 7 trials; edges 20-25 mm from the tips over 10 % for 0.13-0.38 s). Measured on disk: the
     sustained over-limit runs start 1.4-3.7 s into the lift, as the last cloth leaves the table, at hand speeds of 0.093-0.234
     m/s, with hand accelerations of -0.24..+0.28 m/s^2 at onset (the speed, not the acceleration, carries them). RULE P: the lift
     is executed with an online path-parameter profile: the hand's speed along the planned lift path is capped at V_PEEL and its
     acceleration at A_LIFT = V_PEEL / T_C (the speed ramps up and down over one measured period T_C of the stretch transient),
     so the lift starts smoothly; rule L's closed-loop stop decelerates at the same A_LIFT. V_PEEL = the lowest hand speed at the
     onset of any sustained (>= 0.1 s) over-limit run in the measured set; T_C = the median autocorrelation period of the
     outside-zone stretch during lifts (peel_limit.json, derive_peel; one number for every garment).
  Z. SCORING (decision 2026-10-28): while the attachment is welding, the 2 cm grasp-zone exemption is measured from the boundary
     of the welded patch (here: the edge segment's distance to the nearest welded vertex; for an edge outside the patch the nearest
     patch point lies on its boundary, and a vertex distance bounds the distance to the boundary from above: conservative), not
     from the fingertip. Without a weld (squeezing, not engaged) it is measured from the gripping fingertip as before. Monitor4
     records both rules; the gate (G4) uses the new one; every arm is scored by the same G4 grader.

Gate G4 = S2 v3's G3 with no_damage as amended 2026-10-28 (C3.grade on Monitor4's series): lift (grasp rise >= 15 cm at lift end
and through the hold; lowest cloth vertex >= 3 cm above the table through the 3 s hold, no cloth-table / cloth-floor contact),
held to the end, mean grasp-point slip < 5 mm, no fall, foot displacement < 3 cm, pelvis drift < 10 cm, joint speed <= 1.10 x
rated, no non-finger actuator at its limit for >= 5 % of the hold, no_damage (an edge stretched > 10 % for >= 0.1 s outside the
2 cm zone of the welded patch boundary while welding / of a gripping fingertip while squeezing without a weld).

Arms (paired, same garment and dt, fresh plants): v4 (this file), v3 (cloth_acquire3.run_one, frozen), v2 (S2 v2 + attachment +
FIX v2 = cloth_acquire3.run_v2, frozen). The v3 and v2 arms run their own frozen code; only the monitor class is swapped (in the
worker process) so that all three are scored by Monitor4 / G4.

usage: PYTHONPATH=src .venv/bin/python src/engine/cloth_acquire4.py one <seed> <dt> [arm v4|v3|v2] [surface table|floor]
       ... transient [workers] | derive | reachcap | predict <body.json> | smoke [workers] | dev [workers] | sealed [workers]
       ... floor_dev [workers] | summary <set>"""
import sys, os, json, time, glob, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import cloth_acquire3 as C3

ROOT = C3.ROOT
RES = os.path.join(ROOT, "results", "cloth_acquire4")
GATE = C3.GATE
V4 = dict(C3.V3)
V4.pop("z_reach", None)
V4.update(site_s1=None,          # RULE R: S1 solves per SITE (None = S2 v2's per-plan budget B['n_s1'] = 24)
          total_s1_sites=4,      # RULE R: S1 is used for at most this many sites' budgets per plan (bounded planning time)
          z_cap=None,            # m, RULE R: re-measured reach cap (reach_cap.json): top of the lift height search
          v_peel=None,           # m/s, RULE P: hand speed cap along the lift path (peel_limit.json)
          a_lift=None,           # m/s^2, RULE P: hand acceleration cap of the lift (and of rule L's stop) (peel_limit.json)
          cap_bounds_lift=False, # the re-measured cap is reported (site_fits), not used to bound the lift (PREREG amendment 2)
          lift_profile=True)     # RULE P on (False: v3's minimum-jerk lift and 0.3 s stop)
PEEL_FILE = os.path.join(RES, "peel_limit.json")
CAP_FILE = os.path.join(RES, "reach_cap.json")
DTS = (0.001, 0.0005)
SMOKE_SEEDS = list(range(50, 60)); DEV_SEEDS = list(range(10)); SEALED_SEEDS = list(range(500, 520)); SEALED_DRAW_SEED = 20261128
FLOOR_SEEDS = list(range(10))
SOFTNESS = "default"
CODE_FILES = ("src/engine/cloth_acquire4.py", "src/engine/cloth_acquire3.py", "src/engine/kneel_reach.py", "src/engine/reach_motion.py")
ARMS = ("v4", "v3", "v2")


PART2_MARK = "# ---" + "-"*93 + " PART 2: floor (development only)"


def code_hashes():
    """File hashes of everything the table arms import, plus 'cloth_acquire4.py#table': the hash of this file up to the PART 2
    marker (the table code; the floor development code below the marker does not change it)."""
    h = C3.code_hashes()
    for f in CODE_FILES: h[f] = hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()[:16]
    txt = open(os.path.join(ROOT, CODE_FILES[0])).read(); h["src/engine/cloth_acquire4.py#table"] = hashlib.sha256(txt.split(PART2_MARK)[0].encode()).hexdigest()[:16]
    return h


def sealed_draws():
    """NEW frozen draw for seeds 500-519 (draw seed 20261128), the same classes as S2 v3's sealed draw: the spec's garment classes
    that apply to one garment at table height (size x0.7-1.3, areal density 0.15-0.40 kg/m^2, bending x0.5-2, doubled over on a
    quarter) and the spec's simulator randomization (cloth friction 0.6-1.0, solref x0.8-1.25, vertex radius x0.75-1.25, rigid
    friction x0.85-1.15)."""
    rng = np.random.default_rng(SEALED_DRAW_SEED); out = []
    for s in SEALED_SEEDS:
        out.append(dict(seed=s, variant=dict(size=round(float(rng.uniform(0.7, 1.3)), 3), areal_density=round(float(rng.uniform(0.15, 0.40)), 3),
                                             bend=round(float(np.exp(rng.uniform(np.log(0.5), np.log(2.0)))), 3), doubled=bool(rng.uniform() < 0.25),
                                             friction=round(float(rng.uniform(0.6, 1.0)), 3), solref=round(float(rng.uniform(0.8, 1.25)), 3),
                                             radius=round(float(rng.uniform(0.75, 1.25)), 3), rigid_friction=round(float(rng.uniform(0.85, 1.15)), 3))))
    return out


wilson = C3.wilson


# ------------------------------------------------------------------------------------------------ process set-up (every arm)
def setup_process():
    """In this process only (nothing on disk is edited): S2 v3's set-up (attachment slot pool, FIX v2, rigid-friction variant),
    the crumple cache redirected to results/cloth_acquire4/crumples, and cloth_acquire3's Monitor replaced by Monitor4 so the
    frozen v3 and v2 arms are scored by the same G4 grader."""
    from engine import cloth_acquire2 as C2
    C3.setup_process(); C2.RES = RES
    C3.Monitor = Monitor4


# ------------------------------------------------------------------------------------------------ RULE Z: the amended grasp zone
def weld_zone(X, E, W, zone=None):
    """Edges (rows of E) within `zone` (2 cm) of the welded patch W (welded vertex positions, (k, 3)): the edge segment's distance
    to the nearest welded vertex. For an edge outside the patch the nearest patch point lies on the patch boundary; a vertex
    distance bounds the distance to the boundary from above, so this never exempts more than the rule. Edges with a welded end are
    inside the patch (distance 0)."""
    zone = GATE["grasp_zone"] if zone is None else zone; ex = np.zeros(len(E), bool)
    if not len(W): return ex
    A = X[E[:, 0]]; B_ = X[E[:, 1]]; c = W.mean(0); r_w = float(np.max(np.linalg.norm(W - c, axis=1)))
    dA = np.linalg.norm(A - c, axis=1); dB = np.linalg.norm(B_ - c, axis=1); L_ = np.linalg.norm(B_ - A, axis=1)
    cand = np.where(np.minimum(dA, dB) - L_ < zone + r_w)[0]
    if len(cand): ex[cand[C3.seg_dist(W, A[cand], B_[cand]).min(1) <= zone]] = True
    return ex


_MON3 = getattr(C3, "_Monitor_v3", None) or C3.Monitor      # S2 v3's own class (kept on C3: this file may be imported twice per process)
C3._Monitor_v3 = _MON3


class Monitor4(_MON3):
    """S2 v3's monitor with the 2026-10-28 grasp zone: strain_out / strain_in / n_exempt use the welded-patch zone while welding
    and the fingertip zone while squeezing without a weld; strain_out_v3 / strain_in_v3 keep S2 v3's rule (fingertip zone
    whenever gripping) for reference. Also the number of welded vertices and the worst outside edge's distance to the patch."""
    COLS = _MON3.COLS + ("strain_out_v3", "strain_in_v3", "n_weld", "worst_out_patch_dist")

    def sample(self, m, d):
        t = float(d.time)
        if t < self.next - 1e-9: return
        X = d.flexvert_xpos[self.vadr:self.vadr + self.nvert]
        ev = np.linalg.norm(X[self.E[:, 0]] - X[self.E[:, 1]], axis=1)/self.e0 - 1
        grip = self.gripping(); wv = [v for _, v, _ in self.att.weld] if self.att.engaged else []
        tips = [(d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T, d.geom_xpos[g].copy()) for g, V in zip(self.att.pg, self.tipV)] if grip else []
        ez_old = C3.grasp_zone(X, self.E, tips); o3, i3 = C3.strain_split(ev, ez_old)
        if wv: ez = weld_zone(X, self.E, X[wv])
        else: ez = ez_old
        out_max, in_max = C3.strain_split(ev, ez); d_patch = -1.0
        if wv and out_max > GATE["strain"] and (~ez).any():
            e_w = np.where(~ez)[0][int(np.argmax(ev[~ez]))]; d_patch = float(C3.seg_dist(X[wv], X[self.E[e_w, 0]][None], X[self.E[e_w, 1]][None]).min())
        n0 = len(self.rows); _MON3.sample(self, m, d)       # every other column exactly as S2 v3 (it recomputes its own zone)
        if len(self.rows) == n0: return
        r = list(self.rows[-1]); r[4] = round(out_max, 5); r[5] = round(in_max, 5); r[7] = int(ez.sum())
        self.rows[-1] = tuple(r) + (round(o3, 5), round(i3, 5), len(wv), round(d_patch, 4))


grade = C3.grade


def grade_both(flat, ev, mon):
    """(G4 verdict, G3 verdict with S2 v3's fingertip zone) from the same monitor series."""
    g4 = grade(flat, ev, mon)
    mon3 = dict(mon); mon3["strain_out"] = mon.get("strain_out_v3", mon["strain_out"]); mon3["strain_in"] = mon.get("strain_in_v3", mon["strain_in"])
    return g4, grade(flat, ev, mon3)


# ------------------------------------------------------------------------------------------------ RULE P: online lift profile
class Reference4(C3.Reference3):
    """Reference3 plus an ONLINE path segment (rule P): the hand's arc length l along the planned path (piecewise linear between the
    waypoints' hand points, mapped to the path parameter s) is integrated at the control rate with dl/dt <= v and |d2l/dt2| <= a;
    the profile brakes to rest at the path end; a requested stop (rule L) decelerates to rest at a; the segment ends at rest, and
    every later segment is shifted to start then."""
    def online(self, seg, knots, v, a):
        s_k, L_k = (np.asarray(x, float) for x in knots)
        seg["online"] = dict(l=0.0, ld=0.0, s=0.0, t=float(seg["t0"]), hist=[(float(seg["t0"]), 0.0)], s_k=s_k, L_k=L_k, L=float(L_k[-1]), v=float(v), a=float(a),
                             stopping=False, done=False, t_done=None, v_max=0.0, T_prov=float(seg["T"]))

    @staticmethod
    def _s_of(o, l): return float(np.interp(l, o["L_k"], o["s_k"]))

    def advance(self, seg, t):
        o = seg.get("online")
        if o is None or o["done"] or t <= o["t"] + 1e-12: return False
        h = t - o["t"]; a = o["a"]
        tgt = 0.0 if o["stopping"] else min(o["v"], float(np.sqrt(2*a*max(0.0, o["L"] - o["l"] - o["ld"]*h))))      # brake to rest at the end
        ld1 = float(max(0.0, o["ld"] + np.clip(tgt - o["ld"], -a*h, a*h)))
        o["l"] = float(min(o["L"], o["l"] + 0.5*(o["ld"] + ld1)*h)); o["ld"] = ld1; o["s"] = self._s_of(o, o["l"]); o["t"] = float(t)
        o["hist"].append((o["t"], o["l"])); o["v_max"] = max(o["v_max"], ld1)
        if t > seg["t0"] and ld1 <= 1e-9 and (o["stopping"] or o["l"] >= o["L"] - 1e-4):
            self.finish(seg, t); return True
        return False

    def finish(self, seg, t):
        o = seg["online"]; o["done"] = True; o["t_done"] = float(t)
        q_end = seg["fq"](o["s"]); q_end[3:7] /= np.linalg.norm(q_end[3:7]); seg["q_end"] = q_end
        old_end = seg["t0"] + seg["T"]; seg["T"] = float(t - seg["t0"]); shift = (seg["t0"] + seg["T"]) - old_end
        i = self.b.segs.index(seg)
        for sg in self.b.segs[i + 1:]:
            sg["t0"] += shift
            if sg["kind"] == "path" and len(sg["P"]) == 1: sg["P"] = np.array([q_end]); sg["q_end"] = q_end; sg["I0"] = self.b._info(q_end)
            if sg["kind"] == "hold": sg["q_end"] = q_end; sg["I0"] = self.b._info(q_end)

    def s_at(self, o, t):
        H = o["hist"]
        if t >= H[-1][0]: l = min(o["L"], H[-1][1] + (0.0 if o["done"] else o["ld"]*(t - H[-1][0])))
        else:
            Hs = H[-400:] if t >= H[-400:][0][0] else H
            l = float(np.interp(t, [x[0] for x in Hs], [x[1] for x in Hs]))
        return self._s_of(o, l)

    def at(self, t):
        q, I, s, seg, tl = C3.Reference3.at(self, t)
        if seg is not None and seg.get("online") is not None and seg["kind"] == "path" and "fq" in seg:
            o = seg["online"]; s = self.s_at(o, t)
            q = seg["fq"](s); q[3:7] /= np.linalg.norm(q[3:7]); I = seg["fi"](s)
            s = 1.0 if (o["done"] and t >= seg["t0"] + seg["T"] - 1e-9) else min(s, 0.999)
        return q, I, s, seg, tl


def load_json_const():
    """V_PEEL, A_LIFT (peel_limit.json) and the reach cap (reach_cap.json), measured before use."""
    if V4["v_peel"] is None and os.path.exists(PEEL_FILE):
        P = json.load(open(PEEL_FILE)); V4["v_peel"] = float(P["v_peel"]); V4["a_lift"] = float(P["a_lift"])
    if V4["z_cap"] is None and os.path.exists(CAP_FILE): V4["z_cap"] = float(json.load(open(CAP_FILE))["z_cap"])
    return V4


def run_table(seed, dt, variant=None, tag="", out_dir=None, verbose=False, P=None):
    """One S2 v4 trial at table height (see module doc). S2 v3's rollout (cloth_acquire3.run_one: executor, hand loop, rules B,
    C, L, monitors, verdict fields; copied, since its planner and lift are closures) with RULE R (S2 v2's site ranking with a per-site
    S1 budget; the re-measured reach cap bounds the lift height search), RULE P (online lift profile: speed <= V_PEEL, acceleration
    <= A_LIFT, the stop at A_LIFT) and Monitor4 (the 2026-10-28 grasp zone). Returns the full result dict (flat, g4, ...)."""
    import branch_i as BI, balance as B_
    from engine import cloth_acquire as CA, cloth_acquire2 as C2, cloth_attach as AT, laundry_world as L, precision_pinch as PP, wholebody as WB, wholebody_balance as WBB
    setup_process(); load_json_const(); Pv = dict(V4, **(P or {})); B = C2.B
    site_s1 = int(Pv["site_s1"] or B["n_s1"]); total_s1 = site_s1*int(Pv["total_s1_sites"]); z_cap = Pv["z_cap"]
    if Pv["lift_profile"]: assert Pv["v_peel"] and Pv["a_lift"], "RULE P needs peel_limit.json (derive)"
    tw0 = time.time(); T = C2.build_trial(seed, dt, SOFTNESS, variant); m, d, mp, kin, ctl, Sc = T["m"], T["d"], T["mp"], T["kin"], T["ctl"], T["S"]
    nq_r = T["nq_r"]; q_st = T["q_st"]; fa, fq, fing, hb = T["fa"], T["fq"], T["fing"], T["hb"]; arm_a = T["arm_a"]
    fid = 0; vadr = int(m.flex_vertadr[fid]); nvert = int(m.flex_vertnum[fid]); r = float(m.flex_radius[fid]); TOP = CA.TABLE["top"]
    faces = m.flex_elem[m.flex_elemdataadr[fid]:m.flex_elemdataadr[fid] + 3*m.flex_elemnum[fid]].reshape(-1, 3).copy()
    fams = C2.hand_families(T["mr"]); PL = C3.planner_v3()(T); ids = T["ids"]
    ref = Reference4(C2.Reference(mp, kin, ctl.feet, q_st[:nq_r])); q_full = q_st.copy()
    att = AT.Attachment(m, 0, enabled=True); mon = Monitor4(m, T, att); ev_every = max(1, int(round(AT.ATT["eval_dt"]/dt)))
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
        """RULE R: S2 v2's ranking (gather_candidates order; 40 sites x 4 poses), failed sites excluded (rule C), each site with its
        own budget of site_s1 S1 solves; S1 is used for at most total_s1 solves per plan (then arm-only). The required lift height
        (geodesic hanging length + clearance) is recorded per site and compared with the re-measured reach cap; it does not order."""
        X = d.flexvert_xpos[vadr:vadr + nvert].copy(); sites, (Hh, lo_h) = C2.gather_candidates(X, faces, r, TOP, fams)
        for s_ in sites[:B["n_walk"]]:
            Lh = C2.hang_length(m, fid, X, C3.site_seeds(X, s_["x"], s_["y"])); s_["L_h"] = Lh; s_["z_req"] = TOP + GATE["clear"] + Pv["stop_margin"] + Lh
        out = dict(n_sites=len(sites), sites=[{k: v for k, v in s_.items() if k != "poses"} for s_ in sites[:12]])
        if not sites: out["fail"] = 1; return out
        tried = 0; used = 0; per_site = []
        for si, site in enumerate(sites[:B["n_walk"]]):
            PL.n_s1 = B["n_s1"] - site_s1           # the planner refuses S1 once n_s1 >= B['n_s1']: this site gets site_s1 solves
            allow = used < total_s1; n_before = PL.n_s1
            for pose in site["poses"][:4]:
                if any(np.hypot(pose["x"] - ex[0], pose["y"] - ex[1]) < Pv["exclude_r"] for ex in excl): continue
                FA = fams[pose["aperture"]]; fm = FA["fam"]; th = pose["theta"]
                ux = pose["sign"]*np.array([np.cos(th), np.sin(th), 0.0]); R = CA.R_pinch(FA["u_h"], FA["down_h"], ux, np.radians(pose["tilt_deg"]))
                p_c = np.array([pose["x"], pose["y"], TOP + B["tip_z"] + C2._low_of(fm, 0, R)]); tried += 1
                rc = PL.reach(q0, fm, R, p_c, allow_s1=allow)
                if rc:
                    used += PL.n_s1 - n_before; per_site.append(PL.n_s1 - n_before)
                    out.update(site_index=si, pose=pose, R=R, p_c=p_c, aperture=pose["aperture"], e_pad=FA["e_pad"], reach=rc, n_tried=tried, n_s1=used,
                               site_fits=None if z_cap is None else bool(site.get("z_req", 0) <= z_cap), site_z_req=site.get("z_req"), site_L_h=site.get("L_h"),
                               s1_per_site=per_site)
                    return out
            used += PL.n_s1 - n_before; per_site.append(PL.n_s1 - n_before)
        out.update(fail=2, n_tried=tried, n_s1=used, s1_per_site=per_site); return out

    def p_c_of(k):
        return np.array([plan["p_c"][0], plan["p_c"][1], TOP + B["tip_z"] + C2._low_of(fam, k, plan["R"])])

    def fam_at(sv):
        k = sv*(len(fam) - 1); i0 = int(min(np.floor(k), len(fam) - 2)); a_ = k - i0
        return (1 - a_)*fam[i0]["q"] + a_*fam[i0 + 1]["q"], (1 - a_)*fam[i0]["c"] + a_*fam[i0 + 1]["c"], (1 - a_)*p_c_of(i0) + a_*p_c_of(i0 + 1)

    def schedule_gather(t0, q0):
        """Plan (from posture q0, excluding failed sites) and append approach, descent, close, squeeze. False if no plan."""
        nonlocal plan, fam
        tw = time.time(); pl_ = make_plan(q0, excluded); dtw = time.time() - tw
        attempts.append(dict(t_plan=round(t0, 3), plan_wall_s=round(dtw, 1), n_sites=pl_.get("n_sites"), site_index=pl_.get("site_index"), n_s1=pl_.get("n_s1"),
                             s1_per_site=pl_.get("s1_per_site"), n_tried=pl_.get("n_tried"),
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
            b_, a_, _ = PL.clear(q, qf_); cb = min(cb, b_); ca = min(ca, a_); c_ = C3.trunk_table(PL, mp, q, qf_)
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
        if z_cap is not None and Pv["cap_bounds_lift"]: out["z_top_uncapped"] = round(z_top, 4); z_top = max(z_min, min(z_top, z_cap))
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
                T_l = max(B["T_LIFT_MIN"], WB.plan_times(mp, kin, dict(path=lift_path))); dLds = None
                if Pv["lift_profile"]:      # RULE P: online profile; provisional duration = the capped profile's own (finish() fixes it)
                    Pk, sk = C2._clean_path(lift_path); hp = []
                    for q_ in Pk: dk.qpos[:] = q_; mujoco.mj_kinematics(mp, dk); hp.append(WB.hand_pose(kin, dk, "right", c_c)[0])
                    hp = np.array(hp); Lp = np.linalg.norm(np.diff(hp, axis=0), axis=1) if len(hp) > 1 else np.zeros(0)
                    dLds = (np.asarray(sk, float), np.concatenate([[0.0], np.cumsum(Lp)])) if len(hp) > 1 else (np.array([0.0, 1.0]), np.array([0.0, 1e-6]))
                    T_l = float(Lp.sum())/Pv["v_peel"] + 2*Pv["v_peel"]/Pv["a_lift"] + 1.0
                lift_seg = ref.add_path("lift", lift_path, T_l, c_c, lambda tl, sv: q_c, t0=t)
                if dLds is not None: ref.online(lift_seg, dLds, Pv["v_peel"], Pv["a_lift"]); lc["profile"] = dict(path_len_m=round(float(Lp.sum()), 4), T_prov=round(T_l, 3))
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
                if lift_seg.get("online") is not None:
                    lift_seg["online"]["stopping"] = True; stop_info = dict(t=round(t, 4), s0=round(lift_seg["online"]["s"], 4), online=True)
                else:
                    stop_info = ref.stop(lift_seg, t); ev["t_lift_end"] = lift_seg["t0"] + lift_seg["T"]; ev["t_carry_end"] = ref.segs[-2]["t0"] + ref.segs[-2]["T"]; t_end = ref.t_end(); ev["t_end"] = t_end
                stop_info.update(zmin=round(zl, 4), rise=round(rise, 4))
                if verbose: print(tag, "STOP", json.dumps(stop_info), flush=True)
        # ---------------- control (S2 v2's executor; body = S1b balance layer under RULE B)
        k_c = int(round(t/WB.CTRL_DT, 6))
        if k_c != k_last:
            k_last = k_c; tc = k_c*WB.CTRL_DT
            if lift_seg is not None and lift_seg.get("online") is not None and not lift_seg["online"]["done"]:
                if ref.advance(lift_seg, tc):        # RULE P: the online lift ended (at rest after the stop, or at the path end)
                    o_ = lift_seg["online"]; ev["t_lift_end"] = lift_seg["t0"] + lift_seg["T"]; ev["t_carry_end"] = ref.segs[-2]["t0"] + ref.segs[-2]["T"]
                    t_end = ref.t_end(); ev["t_end"] = t_end
                    if stop_info is not None: stop_info.update(s1=round(o_["s"], 4), t_rest=round(o_["t_done"], 4))
                    lc["profile"].update(v_max=round(o_["v_max"], 4), T=round(lift_seg["T"], 3), s_end=round(o_["s"], 4), l_end=round(o_["l"], 4))
            q_ref, inf, sv, seg, tl = ref.at(tc)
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
    flat = CA.flatten(res); mond = mon.dump(); (ok, fails, num), (ok3, fails3, num3) = grade_both(flat, ev, mond)
    full = dict(arm="v4", surface="table", flat=flat, fail=C2.FAIL_B[fc], g4=dict(passed=ok, fails=fails, **num), g3_oldzone=dict(passed=ok3, fails=fails3, **num3),
                variant=variant or {}, tag=tag, V4=Pv, GATE=GATE, B=B, ATT=AT.ATT,
                declaration=AT.DECLARATION, fix=dict(AT.FIX), code_hashes=code_hashes(), attempts=attempts, attach=A, attach_trace=att.trace,
                snaps=snaps, trace=trace, events=ev, lift=lc, stop=stop_info, audit=aud.summary(), plan_log=[list(map(str, x)) for x in PL.log[:80]], sites=pl.get("sites"),
                self_contact=st["self_contact"], robot_table=dict(first=mon.rt_first, bodies=mon.rt_bodies), rigid_friction=T.get("rigid_friction"), reach={k: v for k, v in rc.items() if k.startswith(("clear", "mode", "ik", "s1"))},
                crumple={k: v for k, v in T["cr"].items() if k not in ("qpos", "X")})
    if out_dir:
        os.makedirs(out_dir, exist_ok=True); json.dump(full, open(os.path.join(out_dir, f"{tag}.json"), "w"), indent=1, default=float)
        np.savez_compressed(os.path.join(out_dir, f"{tag}_mon.npz"), **{k: np.asarray(v, dtype=object if k == "sat" else float) for k, v in mond.items()})
    if verbose: print("RESULT", tag, full["fail"], "G4", ok, fails, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in num.items()}, default=float), flush=True)
    return full


# ------------------------------------------------------------------------------------------------ the frozen arms, scored by G4
def _regrade(R, out_dir, tag):
    """Re-score a frozen arm's trial file with G4 and S2 v3's G3 from its Monitor4 series (both written into the file)."""
    fn = os.path.join(out_dir, f"{tag}.json"); z = np.load(os.path.join(out_dir, f"{tag}_mon.npz"), allow_pickle=True)
    mon = {k: (list(z[k]) if k == "sat" else z[k].tolist()) for k in z.files}
    (ok, fails, num), (ok3, fails3, num3) = grade_both(R["flat"], R.get("events") or {}, mon)
    R.update(g4=dict(passed=ok, fails=fails, **num), g3_oldzone=dict(passed=ok3, fails=fails3, **num3), surface="table", v4_code=code_hashes(),
             note_g3="the g3 field was computed by cloth_acquire3.grade on Monitor4's series (the 2026-10-28 zone) and equals g4; g3_oldzone is S2 v3's zone")
    if "declaration" not in R or not R["declaration"]:
        from engine import cloth_attach as AT; R["declaration"] = AT.DECLARATION
    json.dump(R, open(fn, "w"), indent=1, default=float); return R


def run_v3(seed, dt, variant=None, tag="", out_dir=None, verbose=False):
    """Frozen S2 v3 (cloth_acquire3.run_one, unchanged; its own constants and zreach.json), scored by Monitor4 / G4."""
    setup_process(); R = C3.run_one(seed, dt, variant, tag, out_dir, verbose=verbose); return _regrade(R, out_dir, tag)


def run_v2(seed, dt, variant=None, tag="", out_dir=None, verbose=False):
    """Frozen S2 v2 + attachment + FIX v2 (cloth_acquire3.run_v2 -> cloth_attach.run_trial, unchanged), scored by Monitor4 / G4."""
    setup_process(); R = C3.run_v2(seed, dt, variant, tag, out_dir, verbose=verbose); return _regrade(R, out_dir, tag)


def run_one(seed, dt, surface="table", variant=None, tag="", out_dir=None, verbose=False, arm="v4", P=None):
    """One trial; returns FLAT outputs (the S2 numbers of the trial, plus g_pass / g_fails = the G4 verdict for the table, the floor
    feasibility verdict for the floor, arm, surface and the attachment declaration). The full record is written to out_dir/<tag>.json
    (+ <tag>_mon.npz)."""
    tag = tag or f"{arm}_{surface}_s{seed}_dt{dt}"; out_dir = out_dir or os.path.join(RES, "scratch")
    if surface == "floor":
        R = run_floor(seed, dt, variant, tag, out_dir, verbose=verbose, P=P); g = R["gf"]
    elif surface == "table":
        R = (run_table(seed, dt, variant, tag, out_dir, verbose=verbose, P=P) if arm == "v4" else run_v3(seed, dt, variant, tag, out_dir, verbose) if arm == "v3"
             else run_v2(seed, dt, variant, tag, out_dir, verbose))
        g = R["g4"]
    else: raise ValueError(surface)
    return dict(R["flat"], arm=arm, surface=surface, g_pass=bool(g["passed"]), g_fails=list(g["fails"]), declaration=R.get("declaration"))


# ------------------------------------------------------------------------------------------------ RULE P: deriving V_PEEL and A_LIFT
def speed_series(t, wz, w=7):
    """Hand (wrist) vertical speed and acceleration from the monitor's 10 ms wrist height: moving average over w samples, then
    central differences (the same smoothing for every trial)."""
    t = np.asarray(t, float); z = np.convolve(np.asarray(wz, float), np.ones(w)/w, "same"); v = np.gradient(z, t)
    a = np.gradient(np.convolve(v, np.ones(w)/w, "same"), t); return v, a


def onsets(t, x, lim, sustain, t0, t1):
    """Runs of x > lim inside [t0, t1]: (start index, duration s) for every run (uniform sampling GATE['sample'])."""
    out = []; k = 0; n = len(t); ex = (np.asarray(x) > lim) & (np.asarray(t) >= t0) & (np.asarray(t) <= t1)
    while k < n:
        if ex[k]:
            j = k
            while j < n and ex[j]: j += 1
            out.append((k, (j - k)*GATE["sample"])); k = j
        else: k += 1
    return out


def ac_period(x, max_lag=150):
    """First autocorrelation peak (in samples) of x after its first zero crossing (x detrended by a 0.5 s running median)."""
    from scipy.signal import medfilt
    x = np.asarray(x, float)
    if len(x) < 100: return None
    x = x - medfilt(x, 51); x = x - x.mean(); ac = np.correlate(x, x, "full")[len(x) - 1:]
    if ac[0] <= 0: return None
    ac = ac/ac[0]; z = int(np.argmax(ac < 0))
    if z == 0: return None
    return int(z + np.argmax(ac[z:z + max_lag]))


def derive_peel(write=True):
    """RULE P constants from the measured stretch transient (declared in PREREG before the measurement):
    V_PEEL = the lowest hand speed (|v| averaged over the 50 ms before onset) at the onset of any SUSTAINED (>= 0.1 s) run of
    outside-zone stretch > 10 % that starts during the lift motion with the hand moving (|v| >= 0.01 m/s; runs starting after the lift
    or with the hand at rest are reported, not used: no speed limit acts on them; PREREG amendment 3), pooled over (a) S2 v3's own lifts on disk (dev, sealed, smoke; S2 v3's
    zone, the only rule recorded there) and (b) the frozen S2 v3 arm re-run on smoke seeds 50-59 at both dt under Monitor4
    (results/cloth_acquire4/transient; the 2026-10-28 zone). T_C = the median first autocorrelation peak of the outside-zone stretch
    over the lift-and-hold window of every (b) lift; A_LIFT = V_PEEL / T_C (the speed ramps over one period of the transient)."""
    rows = []; periods = []; sources = []
    sets = [(f, "v3_disk") for pat in ("dev", "sealed", "smoke_r1", "smoke_r2") for f in sorted(glob.glob(os.path.join(C3.RES, pat, "v3_*.json")))]
    sets += [(f, "transient_g4") for f in sorted(glob.glob(os.path.join(RES, "transient", "v3_*.json")))]
    for f, src in sets:
        try: R = json.load(open(f))
        except Exception: continue
        e = R.get("events") or {}; mf = f.replace(".json", "_mon.npz")
        if e.get("t_lift0") is None or not os.path.exists(mf): continue
        M = np.load(mf, allow_pickle=True); t = M["t"]; so = M["strain_out"]; v, a = speed_series(t, M["wrist_z"])
        t0, t1 = e["t_lift0"], e.get("t_end") or t[-1]; t_le = e.get("t_lift_end") or t1; sources.append(src)
        for k, dur in onsets(t, so, GATE["strain"], GATE["strain_sustain"], t0, t1):
            rows.append(dict(src=src, phase="lift" if t[k] <= t_le else "after_lift",  trial=os.path.basename(f)[:-5], t_rel=round(float(t[k] - t0), 3), dur=round(dur, 3), sustained=bool(dur >= GATE["strain_sustain"] - 1e-9),
                             v=round(float(np.mean(v[max(0, k - 5):k + 1])), 4), a=round(float(np.mean(a[max(0, k - 5):k + 1])), 3), peak=round(float(so[k:k + max(1, int(round(dur/GATE["sample"])))].max()), 4)))
        if src == "transient_g4":
            W = (t >= t0) & (t <= t1); p = ac_period(so[W])
            if p: periods.append(p*GATE["sample"])
    sus = [r for r in rows if r["sustained"] and r["phase"] == "lift" and abs(r["v"]) >= 0.01]      # PREREG amendment 3
    static = [r for r in rows if r["sustained"] and not (r["phase"] == "lift" and abs(r["v"]) >= 0.01)]
    if not sus: raise SystemExit("no sustained over-limit run in the measured set: no speed limit can be derived")
    v_peel = float(min(abs(r["v"]) for r in sus)); T_c = float(np.median(periods)) if periods else None
    if T_c is None: raise SystemExit("no transient period measured (run the transient set first)")
    out = dict(v_peel=round(v_peel, 4), T_c=round(T_c, 3), a_lift=round(v_peel/T_c, 4), n_lifts={s: sources.count(s) for s in set(sources)},
               n_sustained={s: sum(1 for r in sus if r["src"] == s) for s in set(sources)}, sustained=sorted(sus, key=lambda r: abs(r["v"])),
               sustained_static_or_after_lift=static, short_spikes=dict(n=len(rows) - len(sus), v_pct=[round(float(x), 3) for x in np.percentile([r["v"] for r in rows if not r["sustained"]], [10, 50, 90])] if len(rows) > len(sus) else None),
               periods_s=[round(x, 3) for x in periods], rule=derive_peel.__doc__, written=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if write: os.makedirs(RES, exist_ok=True); json.dump(out, open(PEEL_FILE, "w"), indent=1)
    return out


# ------------------------------------------------------------------------------------------------ RULE R: re-measured reach cap
def measure_cap(seeds=SMOKE_SEEDS, write=True):
    """The reach cap from REAL arm-only lifts (PREREG): (a) on disk: the hand height reached at the end of every executed arm-only
    lift of S2 v3 (dev, sealed; lift_end_hand_z) and its planned lift height; (b) planner: for each smoke garment (seeds 50-59, the
    crumple as it lies), the v4 site walk's first reachable grasp, its closed grasp posture, and rule L's arm-only IK lift (hand
    straight up, yaw the grasp's then +-90 deg, lift clearances incl. trunk-table 30 mm) in 5 cm steps up to the first height that
    fails. Z_CAP = the median of (b)'s per-garment caps (a planner number checked against (a), never used to order sites)."""
    from engine import cloth_acquire as CA, cloth_acquire2 as C2, wholebody as WB
    setup_process(); B = C2.B; ex = []
    for f in sorted(glob.glob(os.path.join(C3.RES, "dev", "v3_*.json"))) + sorted(glob.glob(os.path.join(C3.RES, "sealed", "v3_*.json"))):
        R = json.load(open(f)); lc = R.get("lift") or {}
        if lc.get("lift_mode") == "arm" and R["flat"].get("lift_end_hand_z") == R["flat"].get("lift_end_hand_z"):
            ex.append(dict(trial=os.path.basename(f)[:-5], planned_z=lc.get("lift_z"), hand_z_end=R["flat"].get("lift_end_hand_z"), stopped=R["flat"].get("lift_stopped")))
    rows = []
    for s in seeds:
        T = C2.build_trial(s, 0.001, SOFTNESS, None); m, d, mp, kin = T["m"], T["d"], T["mp"], T["kin"]; PL = C3.planner_v3()(T); fams = C2.hand_families(T["mr"])
        fid = 0; vadr = int(m.flex_vertadr[fid]); nvert = int(m.flex_vertnum[fid]); r = float(m.flex_radius[fid]); TOP = CA.TABLE["top"]
        faces = m.flex_elem[m.flex_elemdataadr[fid]:m.flex_elemdataadr[fid] + 3*m.flex_elemnum[fid]].reshape(-1, 3).copy()
        X = d.flexvert_xpos[vadr:vadr + nvert].copy(); sites, _ = C2.gather_candidates(X, faces, r, TOP, fams); q0 = d.qpos[:T["nq_r"]].copy(); hit = None; tw = time.time()
        for site in sites[:B["n_walk"]]:
            PL.n_s1 = 0
            for pose in site["poses"][:4]:
                FA = fams[pose["aperture"]]; fm = FA["fam"]; th = pose["theta"]; ux = pose["sign"]*np.array([np.cos(th), np.sin(th), 0.0])
                R_ = CA.R_pinch(FA["u_h"], FA["down_h"], ux, np.radians(pose["tilt_deg"])); p_c = np.array([pose["x"], pose["y"], TOP + B["tip_z"] + C2._low_of(fm, 0, R_)])
                rc = PL.reach(q0, fm, R_, p_c)
                if rc: hit = (fm, R_, p_c, rc); break
            if hit: break
        if hit is None: rows.append(dict(seed=s, cap=None, why="no reachable gather")); print(rows[-1], flush=True); continue
        fm, R_, p_c, rc = hit; qf_c = fm[-1]["q"]; c_c = fm[-1]["c"]; p_sq = np.array([p_c[0], p_c[1], TOP + B["tip_z"] + C2._low_of(fm, len(fm) - 1, R_)])
        q_g, e_ = PL.ik(np.array(rc["descent"][-1]), qf_c, c_c, p_sq, R_)
        if e_ > B["ik_ok"]: q_g = np.array(rc["descent"][-1])
        dk = mujoco.MjData(mp); dk.qpos[:] = q_g; mujoco.mj_kinematics(mp, dk); p_now = WB.hand_pose(kin, dk, "right", c_c)[0]; cap = None; how = []
        def yaw(a_): c_, s_ = np.cos(a_), np.sin(a_); return np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.0]]) @ R_
        for z in np.arange(round(p_now[2] + 0.15, 2), 1.80, 0.05):
            ok = False
            for ya in V4["lift_yaws"]:
                path = [q_g]
                for f in np.linspace(0, 1, 7)[1:]:
                    q_, e_ = PL.ik(path[-1], qf_c, c_c, np.array([p_now[0], p_now[1], p_now[2] + f*(z - p_now[2])]), yaw(f*ya)); path.append(q_)
                if e_ > B["ik_ok"]: continue
                Pp, _ = C2._clean_path(path); pts = [Pp[0]] if len(Pp) == 1 else [Pp[k] + f*(Pp[k + 1] - Pp[k]) for k in range(len(Pp) - 1) for f in np.linspace(0, 1, 9)]
                good = True
                for q in pts:
                    b_, a_, _ = PL.clear(q, qf_c)
                    if b_ < B["clear_body"] or a_ < B["clear_table_arm"] or C3.trunk_table(PL, mp, q, qf_c)[0] < V4["clear_trunk_table"]: good = False; break
                if good: ok = True; how.append((round(float(z), 3), round(float(ya), 2))); break
            if not ok: break
            cap = round(float(z), 3)
        rows.append(dict(seed=s, grasp_z=round(float(p_now[2]), 4), cap=cap, mode=rc["mode"], last=how[-1:] if how else None, wall_s=round(time.time() - tw, 1))); print(rows[-1], flush=True)
    caps = [r_["cap"] for r_ in rows if r_["cap"] is not None]
    out = dict(z_cap=float(np.median(caps)) if caps else None, caps=rows, executed_v3_arm_lifts=dict(n=len(ex), hand_z_end=[min(x["hand_z_end"] for x in ex), max(x["hand_z_end"] for x in ex)] if ex else None,
               planned_z=[min(x["planned_z"] for x in ex), max(x["planned_z"] for x in ex)] if ex else None, rows=ex),
               v3_zreach_was=0.825, rule=measure_cap.__doc__, written=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code=code_hashes())
    if write: os.makedirs(RES, exist_ok=True); json.dump(out, open(CAP_FILE, "w"), indent=1, default=float)
    return out


# ------------------------------------------------------------------------------------------------ protocol
PREDICTION_FILE = os.path.join(RES, "prediction.json")


def _job(a):
    arm, surface, seed, dt, variant, tag, od = a; fn = os.path.join(od, f"{tag}.json")
    if os.path.exists(fn): R = json.load(open(fn))
    else:
        try:
            run_one(seed, dt, surface, variant, tag, od, arm=arm); R = json.load(open(fn))
        except Exception:
            import traceback; os.makedirs(od, exist_ok=True)
            R = dict(arm=arm, surface=surface, flat=dict(seed=seed, dt=dt, passed=0, fail_code=12), fail="setup", error=traceback.format_exc(), variant=variant or {}, tag=tag,
                     g4=dict(passed=False, fails=["setup"]), gf=dict(passed=False, fails=["setup"]))
            json.dump(R, open(fn, "w"), indent=1)
    g = R.get("gf" if surface == "floor" else "g4") or {}
    print("DONE", tag, R.get("fail"), "PASS" if g.get("passed") else "fail", g.get("fails"), round((R.get("flat") or {}).get("wall_s", 0)), time.strftime("%H:%M:%S"), flush=True)
    return tag


def set_jobs(name, seeds_variants, arms=ARMS, dts=DTS, surface="table"):
    od = os.path.join(RES, name)
    return [(arm, surface, s, dt, v, f"{arm}_s{s}_dt{dt}", od) for s, v in seeds_variants for dt in dts for arm in arms]


def run_set(jobs, workers=3):
    from engine import cloth_acquire2 as C2
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    setup_process()
    for (arm, surface, s, dt, v, tag, od) in jobs:
        if surface == "table": C2.crumple(s, v)      # crumples first, serially (cached under results/cloth_acquire4/crumples)
    jobs = sorted(jobs, key=lambda j: (ARMS.index(j[0]) if j[0] in ARMS else 0, j[3]))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as ex: return list(ex.map(_job, jobs))


def mechanism(R):
    """One label per trial (causal order) from the G4 verdict; S2 v3's labels."""
    R = dict(R); R["g3"] = R.get("g4") or R.get("g3"); return C3.mechanism(R)


def load_set(name):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, name, "v*_s*_dt*.json")))]


def summarize(name, key="g4"):
    R = load_set(name); by = {}
    for r in R: by[(r.get("arm"), int(r["flat"]["seed"]), float(r["flat"]["dt"]))] = r
    seeds = sorted({k[1] for k in by}); arms = [a for a in ARMS if any(k[0] == a for k in by)]; rows = []
    P = lambda r: bool((r.get(key) or {}).get("passed"))
    for arm in arms:
        for dt in DTS:
            S = [by[(arm, s, dt)] for s in seeds if (arm, s, dt) in by]
            if not S: continue
            k = sum(P(r) for r in S); n = len(S); mech = {}
            for r in S: mech[mechanism(r)] = mech.get(mechanism(r), 0) + 1
            met = [((r.get("attach") or {}).get("n_engage") or 0) > 0 for r in S]
            first = [bool(r["flat"].get("captured_first")) if arm in ("v4", "v3") else m_ for r, m_ in zip(S, met)]
            reach = [r["flat"].get("fail_code") not in (1, 2) for r in S]
            fl = lambda kk: [r["flat"].get(kk) for r in S if r["flat"].get(kk) is not None and r["flat"].get(kk) == r["flat"].get(kk)]
            g = lambda kk: [(r.get(key) or {}).get(kk) for r in S if (r.get(key) or {}).get(kk) is not None]
            rows.append(dict(arm=arm, dt=dt, n=n, passes=k, wilson=wilson(k, n), passes_g3_oldzone=sum(bool((r.get("g3_oldzone") or {}).get("passed")) for r in S),
                             reachable=sum(reach), cond_met=sum(met), cond_met_first=sum(first), attempts=sum(int(r["flat"].get("n_attempts") or 1) for r in S),
                             lift_end_hand_z=fl("lift_end_hand_z"), foot_mm=g("foot_disp_mm"), hold_zmin_mm=g("hold_zmin_mm"), strain_out_peak=g("strain_out_peak"),
                             strain_out_sus=g("strain_out_sustained_s"), strain_in_peak=g("strain_in_peak"), robot_table=sum(bool((r.get(key) or {}).get("robot_table_samples")) for r in S),
                             wall_s=float(np.sum([r["flat"].get("wall_s", 0) for r in S])), mechanisms=mech))
    paired = []
    for other in ("v3", "v2"):
        for dt in DTS + ("both",):
            a4 = b = both = none = 0; n = 0
            for s in seeds:
                dts_ = DTS if dt == "both" else (dt,)
                if not all((a, s, d_) in by for a in ("v4", other) for d_ in dts_): continue
                p4 = all(P(by[("v4", s, d_)]) for d_ in dts_); po = all(P(by[(other, s, d_)]) for d_ in dts_); n += 1
                a4 += p4 and not po; b += po and not p4; both += p4 and po; none += (not p4) and (not po)
            if n:
                from scipy.stats import binomtest
                pv = binomtest(a4, a4 + b, 0.5).pvalue if a4 + b else None
                paired.append(dict(vs=other, dt=dt, n=n, v4=a4 + both, other=b + both, v4_only=a4, other_only=b, both=both, neither=none,
                                   v4_wilson=wilson(a4 + both, n), other_wilson=wilson(b + both, n), sign_p=None if pv is None else round(float(pv), 3)))
    per = []
    for (arm, s, dt), r in sorted(by.items()):
        fl = r["flat"]; A = r.get("attach") or {}; g = r.get(key) or {}; lc = r.get("lift") or {}
        per.append(dict(arm=arm, seed=s, dt=dt, passed=g.get("passed"), fails=g.get("fails"), g3_oldzone=(r.get("g3_oldzone") or {}).get("passed"), mech=mechanism(r),
                        n_attempts=fl.get("n_attempts"), site_index=fl.get("site_index"), n_s1=fl.get("n_s1"), captured_attempt=fl.get("captured_attempt"), engaged=(A.get("n_engage") or 0) > 0,
                        lift_z=fl.get("lift_z"), lift_end_hand_z=fl.get("lift_end_hand_z"), v_max=(lc.get("profile") or {}).get("v_max"), stopped=fl.get("lift_stopped"),
                        hold_zmin_mm=g.get("hold_zmin_mm"), rise_mm=fl.get("grasp_rise_lift_mm"), slip_mm=fl.get("slip_mean_mm"), foot_mm=g.get("foot_disp_mm"),
                        strain_out=g.get("strain_out_peak"), strain_out_sus=g.get("strain_out_sustained_s"), strain_in=g.get("strain_in_peak"),
                        strain_out_v3zone_sus=(r.get("g3_oldzone") or {}).get("strain_out_sustained_s"), wall_s=fl.get("wall_s"), variant=r.get("variant")))
    out = dict(name=name, key=key, rows=rows, paired=paired, per_trial=per, n=len(R)); json.dump(out, open(os.path.join(RES, f"summary_{name}.json"), "w"), indent=1, default=float)
    return out


_rng = C3._rng


def table_md(S):
    L_ = [f"### {S['name']} ({S['n']} trials; gate {S['key'].upper()})", "",
          "| arm | dt | pass | Wilson 95% | pass under S2 v3's zone | reachable gather | capture met (any) | met first | attempts | hand z lift end m | hold lowest vertex mm | foot mm | robot-table trials | strain out peak | sustained >10% out, s | strain in peak | wall h |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in S["rows"]:
        L_.append(f"| {x['arm']} | {x['dt']*1000:g} ms | {x['passes']}/{x['n']} | {x['wilson']} | {x['passes_g3_oldzone']}/{x['n']} | {x['reachable']}/{x['n']} | {x['cond_met']}/{x['n']} | {x['cond_met_first']}/{x['n']} | {x['attempts']} | "
                  f"{_rng(x['lift_end_hand_z'], 1, 3)} | {_rng(x['hold_zmin_mm'], 1, 0)} | {_rng(x['foot_mm'], 1, 0)} | {x['robot_table']} | {_rng(x['strain_out_peak'], 1, 3)} | {_rng(x['strain_out_sus'], 1, 2)} | {_rng(x['strain_in_peak'], 1, 3)} | {x['wall_s']/3600:.2f} |")
    L_ += ["", "Paired (same garment, same dt; 'both' = passes at both dt; exact two-sided sign test on discordant pairs):", "",
           "| v4 vs | dt | garments | v4 | other | v4 only | other only | both | neither | v4 Wilson | other Wilson | sign p |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in S["paired"]:
        L_.append(f"| {p['vs']} | {p['dt'] if p['dt'] == 'both' else str(p['dt']*1000) + ' ms'} | {p['n']} | {p['v4']} | {p['other']} | {p['v4_only']} | {p['other_only']} | {p['both']} | {p['neither']} | {p['v4_wilson']} | {p['other_wilson']} | {p['sign_p']} |")
    L_ += ["", "Failures by mechanism (one label per trial, causal order):", ""]
    for x in S["rows"]: L_.append(f"- {x['arm']} {x['dt']*1000:g} ms: " + ", ".join(f"{k} {v}" for k, v in sorted(x["mechanisms"].items())))
    L_ += ["", "| arm | seed | dt | G4 | mechanism | all failures | S2 v3 zone | attempts | site | S1 solves | captured at | planned lift z | hand z lift end | lift v max | stopped | hold zmin mm | rise mm | slip mm | foot mm | strain out / sust s | (v3 zone sust s) | strain in | wall s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f_ = lambda v, n=1: "" if v is None or (isinstance(v, float) and v != v) else (round(v, n) if isinstance(v, float) else v)
    for p in S["per_trial"]:
        L_.append(f"| {p['arm']} | {p['seed']} | {p['dt']*1000:g} | {'PASS' if p['passed'] else 'fail'} | {p['mech']} | {','.join(p['fails'] or [])} | {'pass' if p['g3_oldzone'] else 'fail'} | {f_(p['n_attempts'])} | {f_(p['site_index'])} | {f_(p['n_s1'])} | {f_(p['captured_attempt'])} | "
                  f"{f_(p['lift_z'], 3)} | {f_(p['lift_end_hand_z'], 3)} | {f_(p['v_max'], 3)} | {f_(p['stopped'])} | {f_(p['hold_zmin_mm'], 0)} | {f_(p['rise_mm'], 0)} | {f_(p['slip_mm'], 2)} | {f_(p['foot_mm'], 0)} | "
                  f"{f_(p['strain_out'], 3)} / {f_(p['strain_out_sus'], 2)} | {f_(p['strain_out_v3zone_sus'], 2)} | {f_(p['strain_in'], 3)} | {f_(p['wall_s'], 0)} |")
    return "\n".join(L_) + "\n"


def write_table(name, key="g4"):
    S = summarize(name, key); txt = table_md(S); open(os.path.join(RES, f"table_{name}.md"), "w").write(txt); return txt


def main(a):
    if not a: print(__doc__); return
    w = lambda i, dflt=3: int(a[i]) if len(a) > i else dflt
    if a[0] == "one":
        s, dt = int(a[1]), float(a[2]); arm = a[3] if len(a) > 3 else "v4"; surf = a[4] if len(a) > 4 else "table"
        F = run_one(s, dt, surf, None, f"{arm}_{surf}_s{s}_dt{dt}", os.path.join(RES, "scratch"), verbose=True, arm=arm)
        print(json.dumps(dict(g_pass=F["g_pass"], g_fails=F["g_fails"]))); return
    if a[0] == "transient":   # the frozen S2 v3 arm on smoke seeds 50-59, both dt, scored by Monitor4: RULE P's measurement set
        run_set(set_jobs("transient", [(s, None) for s in SMOKE_SEEDS], ("v3",)), w(1)); print(write_table("transient")); return
    if a[0] == "derive": print(json.dumps({k: v for k, v in derive_peel().items() if k != "rule"}, indent=1)); return
    if a[0] == "reachcap": print(json.dumps({k: v for k, v in measure_cap().items() if k not in ("rule", "code")}, indent=1, default=float)); return
    if a[0] == "predict":
        if os.path.exists(PREDICTION_FILE): sys.exit(f"{PREDICTION_FILE} exists; a prediction is written once")
        body = json.load(open(a[1])); load_json_const()
        json.dump(dict(body, written=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_hashes=code_hashes(), V4=V4, GATE=GATE), open(PREDICTION_FILE, "w"), indent=1, default=float)
        print(open(PREDICTION_FILE).read()); return
    if a[0] == "smoke":       # smoke [workers] [name] [arms]: seeds 50-59 only (construction)
        nm = a[2] if len(a) > 2 else "smoke"; arms = tuple(a[3].split(",")) if len(a) > 3 else ("v4",); dts = tuple(float(x) for x in a[4].split(",")) if len(a) > 4 else DTS
        run_set(set_jobs(nm, [(s, None) for s in SMOKE_SEEDS], arms, dts), w(1)); print(write_table(nm)); return
    if a[0] == "dev":         # seeds 0-9, the towel (SEEN before: S2 v2, cloth_attach, S2 v3), all three arms, both dt
        if not os.path.exists(PREDICTION_FILE): sys.exit("write prediction.json first")
        nm = a[2] if len(a) > 2 else "dev"; run_set(set_jobs(nm, [(s, None) for s in DEV_SEEDS]), w(1)); print(write_table(nm)); return
    if a[0] == "sealed":
        if not os.path.exists(PREDICTION_FILE): sys.exit("write prediction.json first")
        od = os.path.join(RES, "sealed"); man = os.path.join(od, "manifest.json"); C3.sealed_guard(man)
        os.makedirs(od, exist_ok=True); h0 = code_hashes(); load_json_const()
        import shutil; os.makedirs(os.path.join(od, "code_snapshot"), exist_ok=True); shutil.copy(os.path.join(ROOT, "src/engine/cloth_acquire4.py"), os.path.join(od, "code_snapshot", "cloth_acquire4.py"))
        from engine import cloth_attach as AT
        json.dump(dict(started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_hashes=h0, draw_seed=SEALED_DRAW_SEED, draws=sealed_draws(), arms=ARMS, V4=V4, GATE=GATE,
                       declaration=AT.DECLARATION), open(man, "w"), indent=1, default=float)
        run_set(set_jobs("sealed", [(x["seed"], x["variant"]) for x in sealed_draws()]), w(1))
        h1 = code_hashes(); M = json.load(open(man)); M.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_hashes_end=h1, code_unchanged=h0 == h1,
                 table_code_unchanged=all(h0[k] == h1[k] for k in h0 if k != CODE_FILES[0]))
        json.dump(M, open(man, "w"), indent=1, default=float); print(write_table("sealed")); return
    if a[0] == "floor_dev":   # PART 2 (development only): floor garments, seeds 0-9, both dt
        nm = a[2] if len(a) > 2 else "floor_dev"
        jobs = [("v4", "floor", s, dt, None, f"v4_s{s}_dt{dt}", os.path.join(RES, nm)) for s in FLOOR_SEEDS for dt in DTS]
        run_set(jobs, w(1)); print(floor_table(nm)); return
    if a[0] in ("summary", "table"): print(write_table(a[1], a[2] if len(a) > 2 else "g4")); return
    print(__doc__)


# ------------------------------------------------------------------------------------------------ PART 2: floor (development only)
FLOOR = dict(
    center=(0.30, -0.30), jitter=0.03,   # m: drop centre in front of the right foot, inside S1e's floor workspace (palm x 0.10-0.28,
                                         # y -0.45..-0.22 at z 0.07-0.12; the pinch's pad centre sits ~5-8 cm in front of / below the palm)
    T_settle_max=4.0, v_settled=0.05,    # s, m/s: the drop settles until every cloth dof is slower than this (laundry_world: DROP T_settle 1.5)
    n_sites=3, n_poses=1,                # gather sites tried in S2 v2's ranking (best pose each), each planned by S1e (stance search incl.
                                         # kneels; ~6 min per refused target: the planning budget)
    tip_z=0.010,                         # m: lowest fingertip above the floor at the grasp = S1's hand-floor clearance CLEAR_FLOOR_HAND (8 mm)
                                         # + S2's 2 mm (S2's 2 mm alone is refused by S1: 'floor:right_hand_thumb_2_link', seed 0)
    pre_dz=0.10,                         # m: pre-grasp above the grasp (S2 v2's)
    T_open=0.5, T_close=1.0, T_sq=0.4,   # s: fingers open at the pre-grasp; close; squeeze (S2 v2's T_CLOSE, T_SQ)
    carry_clear=0.10,                    # m: carry height = the hanging garment's lowest point this far above the floor (predicted from
                                         # the geodesic hanging length of the welded vertices), at least the 15 cm rise
    carry_xy=(0.30, -0.25), carry_cap=1.30, T_hold=3.0, T_settle=1.0)


def floor_crumple(seed, variant=None):
    """One garment dropped on the FLOOR with laundry_world's floor-drop protocol (DROP: height 0.25-0.60 m, tilt +-1.2 rad about x
    and y, yaw uniform, seeded smooth initial velocity field of amplitude 1 m/s), centred at FLOOR['center'] +- jitter, in a
    cloth-only scene (floor, CG 300, dt 1 ms, S2's cloth contact), settled until every cloth dof is slower than 0.05 m/s (at most
    4 s). The S2 garment (towel 0.40 x 0.30 m) and variant classes. Cached under results/cloth_acquire4/floor_crumples."""
    import hashlib
    from engine import cloth_acquire as CA, laundry_world as L
    g, c, doubled = CA.resolve_variant(variant); key = hashlib.sha1(json.dumps([seed, variant or {}, {k: FLOOR[k] for k in ("center", "jitter", "T_settle_max", "v_settled")}, L.DROP], sort_keys=True, default=str).encode()).hexdigest()[:12]
    fn = os.path.join(RES, "floor_crumples", f"seed{seed}_{key}.npz")
    if os.path.exists(fn):
        z = np.load(fn, allow_pickle=True); return json.loads(str(z["meta"])) | dict(qpos=z["qpos"], X=z["X"])
    rng = np.random.default_rng(1000 + seed); x = FLOOR["center"][0] + rng.uniform(-1, 1)*FLOOR["jitter"]; y = FLOOR["center"][1] + rng.uniform(-1, 1)*FLOOR["jitter"]
    h = float(rng.uniform(*L.DROP["h"])); eul = [float(rng.uniform(-L.DROP["tilt"], L.DROP["tilt"])), float(rng.uniform(-L.DROP["tilt"], L.DROP["tilt"])), float(rng.uniform(-np.pi, np.pi))]
    vel = dict(k=rng.uniform(2.0, 8.0, size=(3, 2)).tolist(), ph=rng.uniform(0, 2*np.pi, size=(3, 2)).tolist(), amp=float(L.DROP["v_amp"]))
    pos = (float(x), float(y), h)
    xml = (f'<mujoco><compiler angle="radian"/>{L.EXT}<option timestep="0.001" integrator="implicitfast"/><worldbody>'
           f'<geom name="floor" type="plane" size="2 2 0.1"/>{L.garment_xml("cloth", g, pos=pos, euler=eul, contact=c)}</worldbody></mujoco>')
    m = L.compile_xml(xml, pad_keys=False); m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS; d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    L.init_garment_velocities(m, d, dict(garments=[dict(name="cloth", vel=vel)])); t0 = time.time(); bad = False; vmax = np.inf; s_ = 0
    for s_ in range(int(round((L.DROP["T_settle"] + FLOOR["T_settle_max"])/m.opt.timestep))):
        mujoco.mj_step(m, d)
        if s_ % 50 == 49:
            if L.blew_up(m, d, s_ + 1): bad = True; break
            vmax = float(np.abs(d.qvel).max())
            if (s_ + 1)*m.opt.timestep >= L.DROP["T_settle"] and vmax < FLOOR["v_settled"]: break
    vadr = int(m.flex_vertadr[0]); nvert = int(m.flex_vertnum[0]); X = d.flexvert_xpos[vadr:vadr + nvert].copy()
    meta = dict(seed=seed, variant=variant or {}, pos=pos, euler=eul, vel=vel, T=round((s_ + 1)*m.opt.timestep, 3), vmax_end=vmax, unstable=bad, nvert=nvert,
                height_mm=round(1000*float(X[:, 2].max()), 1), footprint=[np.round(X[:, :2].min(0), 3).tolist(), np.round(X[:, :2].max(0), 3).tolist()], wall=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(fn), exist_ok=True); np.savez(fn, qpos=d.qpos.copy(), X=X, meta=json.dumps(meta))
    return meta | dict(qpos=d.qpos.copy(), X=X)


def build_floor_trial(seed, dt, variant=None):
    """cloth_acquire2.build_trial's plant with no table: fresh robot plant at dt + the cloth-only floor twin + the floor-dropped
    garment (S2's default cloth contact); the Dex3 right fingers on precision_pinch's servo at the rated torque (as S2). The floor
    reach is executed by S1e's Runner on this plant; it plans on S1's planning model (robot only)."""
    import branch_i as BI
    from engine import cloth_acquire as CA, cloth_acquire2 as C2, cloth_attach as AT, laundry_world as L, precision_pinch as PP
    setup_process(); PP.use_construction("pinch_v2")
    g, cbase, doubled = CA.resolve_variant(variant); cr = floor_crumple(seed, variant); c = C2.cloth_contact(SOFTNESS, cbase)
    S = L.robot_plant(dt, with_table=False); mr = S["m"]
    wx = C2.floor_twin_xml(c, SOFTNESS) + C2.masked_garment_xml("cloth", g, cr["pos"], cr["euler"], c)
    mc, Sc, rep = L.transplant(S, wx, "", solver="CG"); assert rep["ok"], rep
    C2.mask_surfaces(mc, ["floor"]); m = mc; d = mujoco.MjData(m); nq_r = Sc["nq_robot"]; nv_r = Sc["nv_robot"]
    assert m.nq - nq_r == len(cr["qpos"]), (m.nq - nq_r, len(cr["qpos"]))
    d.qpos[:] = Sc["q_settled"]; d.qvel[:] = Sc["v_settled"]; d.qpos[nq_r:] = cr["qpos"]; d.qvel[nv_r:] = 0.0; mujoco.mj_forward(m, d)
    Sc["q_settled"] = d.qpos.copy(); Sc["v_settled"] = d.qvel.copy()
    jid, bid = PP._ids(m); aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    fa = [aid_of[jid(n)] for n in PP.FJ]; fq = [int(m.jnt_qposadr[jid(n)]) for n in PP.FJ]
    Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(PP.FJ, fa):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); tau = float(m.jnt_actfrcrange[j][1])
        BI._as_servo(m, a, PP.FINGER_KP, 2*np.sqrt(PP.FINGER_KP*I), tau*(PP.grip_frac(0.0)*C2.B["grip_frac"] if n != "right_hand_thumb_0_joint" else 1.0))
    del Mf
    fing = [a for a in range(m.nu) if "hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) or "")]
    hb = bid("right_wrist_yaw_link")
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand") or b == hb}
    hand_geoms = {gg for gg in range(m.ngeom) if int(m.geom_bodyid[gg]) in hand_bodies}
    return dict(m=m, d=d, mr=mr, S=Sc, fa=fa, fq=fq, fing=fing, hb=hb, hand_geoms=hand_geoms, nq_r=nq_r, nv_r=nv_r, cr=cr, g=g, c=c, doubled=doubled, rep=rep, dt=dt,
                floor_twin=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, C2.FLOOR_TWIN))


def _pad(q_r, q_full):
    q = np.array(q_full, float).copy(); q[:len(q_r)] = q_r; return q


def floor_sites(T, fams):
    """S2 v2's gather candidates on the floor (heightfield base z = 0), in S2 v2's ranking."""
    from engine import cloth_acquire2 as C2
    m, d = T["m"], T["d"]; vadr = int(m.flex_vertadr[0]); nvert = int(m.flex_vertnum[0]); r = float(m.flex_radius[0])
    faces = m.flex_elem[m.flex_elemdataadr[0]:m.flex_elemdataadr[0] + 3*m.flex_elemnum[0]].reshape(-1, 3).copy()
    X = d.flexvert_xpos[vadr:vadr + nvert].copy(); sites, _ = C2.gather_candidates(X, faces, r, 0.0, fams, dict(tip_z=FLOOR["tip_z"])); return sites, X


def plan_floor(T, fams, verbose=False):
    """For the gather sites in S2 v2's ranking (first FLOOR['n_sites'] sites, up to 4 poses each): the GRASP hand frame (the open pad
    centre at the pinch pose, S2's tip clearance above the floor) planned by S1e (kneel_reach.plan_reach over reach_motion.plan_reach:
    S1c's standing candidates incl. one step, then kneels): this chooses the stance. From that stance's planned grasp posture the
    pre-grasp (FLOOR['pre_dz'] above) is planned by S1d's checked motion planner (the approach then descends to the grasp). First
    pose with both executable wins. (Development record: planning the pre-grasp first and descending from its stance failed on
    every site of seed 0 with residuals of 23-78 mm, the trunk fold.)"""
    from engine import cloth_acquire as CA, cloth_acquire2 as C2, kneel_reach as KR, reach_motion as RM, stance as ST
    sites, X = floor_sites(T, fams); B = C2.B; rows = []; Pm = ST._planner_model(); mpl = Pm["m"]
    for si, site in enumerate(sites[:FLOOR["n_sites"]]):
        for pi, pose in enumerate(site["poses"][:FLOOR["n_poses"]]):
            FA = fams[pose["aperture"]]; fm = FA["fam"]; th = pose["theta"]
            ux = pose["sign"]*np.array([np.cos(th), np.sin(th), 0.0]); R = CA.R_pinch(FA["u_h"], FA["down_h"], ux, np.radians(pose["tilt_deg"]))
            p_c = np.array([pose["x"], pose["y"], FLOOR["tip_z"] + C2._low_of(fm, 0, R)]); c0 = fm[0]["c"]
            pre = dict(side="right", pos=(p_c + [0, 0, FLOOR["pre_dz"]]).tolist(), R=R.tolist(), point=c0.tolist())
            grasp = dict(side="right", pos=p_c.tolist(), R=R.tolist(), point=c0.tolist())
            tw = time.time(); s1d = RM.plan_reach([grasp]); pl = KR.plan_reach([grasp], s1d)
            row = dict(site=si, pose=pi, x=pose["x"], y=pose["y"], z_pad=round(float(p_c[2]), 4), tilt=pose["tilt_deg"], h_pred=pose["h_pred"], aperture=pose["aperture"],
                       grasp_refused=pl["refused"], plan_s=round(time.time() - tw, 1))
            if pl["refused"]:
                cl = s1d.get("closest") or {}; row.update(closest_res_mm=cl.get("res_pos_mm"), closest_binding=cl.get("binding"),
                                                         kneel_best_mm=min([k.get("res_pos_mm", 1e9) for k in pl.get("kneel_tried", [])] or [None]) if pl.get("kneel_tried") else None)
                rows.append(row)
                if verbose: print("FLOOR_PLAN", json.dumps(row, default=float), flush=True)
                continue
            ch = pl["choice"]; q_g = np.array(ch["planned"]["segments"][-1]["path"][-1])
            row.update(family=ch.get("family"), stance=ch.get("cand"), grasp_res_mm=ch.get("res_pos_mm"), grasp_feasible=ch.get("feasible"))
            if ch.get("family") == "kneel":       # the kneel support is only known once measured: the approach is planned at execution
                rows.append(row)
                return dict(site=si, pose=pose, R=R, p_c=p_c, fam=fm, FA=FA, pre=pre, grasp=grasp, plan=pl, rows=rows, n_sites=len(sites))
            ap = RM.plan_motion_checked(mpl, q_g, [pre])
            row.update(pre_executable=bool(ap["executable"]), pre_res_mm=round(1000*max(ap["residual_pos"]), 2), pre_binding=ap.get("binding"))
            rows.append(row)
            if verbose: print("FLOOR_PLAN", json.dumps(row, default=float), flush=True)
            if ap["executable"]:
                return dict(site=si, pose=pose, R=R, p_c=p_c, fam=fm, FA=FA, pre=pre, grasp=grasp, plan=pl, rows=rows, n_sites=len(sites))
    return dict(fail="no_reachable_floor_gather", rows=rows, n_sites=len(sites))


def plan_floor_cached(seed, T, fams, verbose=False):
    """plan_floor for the crumple of `seed` (planning only depends on the crumple and FLOOR; shared by both dt), cached as JSON under
    results/cloth_acquire4/floor_plans."""
    import hashlib
    key = hashlib.sha1(json.dumps([seed, FLOOR, T["cr"]["pos"]], sort_keys=True, default=str).encode()).hexdigest()[:10]
    fn = os.path.join(RES, "floor_plans", f"seed{seed}_{key}.json")
    if os.path.exists(fn):
        P = json.load(open(fn))
        if "fail" in P: return P
        FA = fams[P["aperture"]]; return dict(P, R=np.array(P["R"]), p_c=np.array(P["p_c"]), fam=FA["fam"], FA=FA)
    tw = time.time(); P = plan_floor(T, fams, verbose=verbose); P["plan_wall_s"] = round(time.time() - tw, 1)
    J = {k: v for k, v in P.items() if k not in ("fam", "FA")}
    if "fail" not in P: J.update(R=P["R"].tolist(), p_c=P["p_c"].tolist(), aperture=P["pose"]["aperture"])
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(J, open(fn, "w"), indent=1, default=float)
    return P if "fail" in P else dict(P, aperture=P["pose"]["aperture"])


class _StepHook:
    """Stands in for the mujoco module inside kneel_reach / stance during a floor trial: mj_step runs the declared attachment's update
    (every ATT eval_dt), its strain record and Monitor4's sample around the real mj_step (cloth_attach's own pattern)."""
    def __init__(self, att, mon, every):
        self.att, self.mon, self.every, self.k = att, mon, every, 0
    def __getattr__(self, n): return getattr(mujoco, n)
    def mj_step(self, m, d):
        if self.k % self.every == 0: self.att.update(m, d)
        self.att.record_strain(m, d); self.k += 1; mujoco.mj_step(m, d); self.mon.sample(m, d)


def _segref(KR, R, spec, segments, q_full, t0=0.0, stot_max=1.0, timing=None):
    segs = [dict(path=[_pad(np.asarray(q)[:R.m.nq] if len(q) == R.m.nq else np.asarray(q), q_full) for q in sg["path"]], s=list(sg["s"])) for sg in segments]
    if timing is None: timing = KR.time_plan(R.m, R.kin, R.C, spec, R.d, segs)
    if any(x["T"] is None for x in timing): return None, timing
    return KR.SegRef(R.m, R.C, spec, segs, [x["T"] for x in timing], [x["sigma"] for x in timing], t0=t0, stot_max=stot_max), timing


def run_floor(seed, dt, variant=None, tag="", out_dir=None, verbose=False, P=None):
    """PART 2 (development only, no sealed claim): acquire a garment crumpled on the FLOOR and lift it to a carry height. S1e's floor
    reach (kneel_reach.plan_reach: S1d's stance search, then kneels) to the pre-grasp; S1d's checked descent; S2's pinch close and
    squeeze with the declared attachment; the descent and the reach run backwards (S1e's return: the robot stands up with the
    garment); stand check; the carry raise planned by S1d to FLOOR['carry_xy'] at the carry height; 3 s hold. Executed by S1e's
    Runner (S1b's control law, the timing rule, kneel support) on the cloth plant. Gate 'gf' (feasibility, reported per predicate):
    captured, held to the end, lowest cloth vertex >= 3 cm above the floor through the hold with no cloth-floor contact, grasp rise
    >= 15 cm, slip < 5 mm, no fall, stood up, support travel < 3 cm in the reach, actuator envelope, no_damage (2026-10-28 zone)."""
    from engine import cloth_acquire as CA, cloth_acquire2 as C2, cloth_attach as AT, kneel_reach as KR, reach_motion as RM, stance as ST, wholebody as WB, laundry_world as L
    tw0 = time.time(); T = build_floor_trial(seed, dt, variant); m, d, S = T["m"], T["d"], T["S"]; nq_r = T["nq_r"]; fq = T["fq"]; B = C2.B
    fams = C2.hand_families(T["mr"]); att = AT.Attachment(m, 0, enabled=True)
    Tm = dict(S=S, fing=T["fing"], hand_geoms=T["hand_geoms"]); mon = Monitor4(m, Tm, att); mon.TOP = 0.0
    hook = _StepHook(att, mon, max(1, int(round(AT.ATT["eval_dt"]/dt)))); ev = {}; info = dict(stage="plan"); out = dict(seed=seed, dt=dt)
    tp = time.time(); plan = plan_floor_cached(seed, T, fams, verbose=verbose); t_plan = time.time() - tp
    res = dict(seed=seed, dt=dt, surface="floor", n_sites=plan.get("n_sites"), plan_rows=plan.get("rows"), plan_wall_s=round(t_plan, 1))
    old_mj = (KR.mujoco, ST.mujoco); KR.mujoco = hook; ST.mujoco = hook; runner = None
    try:
        if "fail" in plan:
            info.update(stage="plan", fail=plan["fail"]); R = KR.Runner(S, d); KR._hold_still(R, 1.0); runner = R
        else:
            ch = plan["plan"]["choice"]; fam = plan["fam"]; cand = [tuple(x) for x in ch["cand"]]; family = ch.get("family", "stand")
            res.update(site=plan["site"], family=family, stance=json.dumps(cand), aperture=plan["pose"]["aperture"], h_pred_mm=1000*plan["pose"]["h_pred"])
            if cand:          # S1c's step, frozen (the feet may land on cloth: measured)
                kin0 = WB.Kin(m, S["q_settled"]); feet = ST.Feet(m, kin0); ST._set_stance_com_off(m, feet, kin0, S["q_settled"])
                trep = ST.execute_transition(S, d, kin0, feet, cand); res["step"] = {k: v for k, v in trep.items() if k not in ("trace",)}
                if trep["fall"] is not None or trep["aborted"] or not trep["g_step_done"]: raise RuntimeError("step_failed")
                S["q_settled"], S["v_settled"] = d.qpos.copy(), d.qvel.copy()
            R = KR.Runner(S, d); runner = R; q_stand = d.qpos.copy(); spec = KR.STAND; desc = None; rep = {}
            R.q_fing = d.qpos.copy()
            if family == "kneel":
                ok, spec_k, desc = KR.execute_kneel(R, ch["leg"], "left" if ch["leg"] == "right" else "right", ch["knees"], q_stand, rep); res["kneel"] = rep.get("kneel")
                if not ok: raise RuntimeError("kneel_failed")
                spec = spec_k
            # ---- the planned descent: the pre-grasp was planned FROM the planned grasp posture; its reverse is the descent reference,
            # re-anchored at execution (floor_dev r1: a fresh descent plan from the measured pre-grasp posture was refused at 0.5 ms on
            # seeds 0 and 6, the trunk fold)
            pre = plan["pre"]; grasp = plan["grasp"]; mpl = ST._planner_model()["m"]
            q_gp = np.array(plan["plan"]["choice"]["planned"]["segments"][-1]["path"][-1])[:nq_r]; ap = RM.plan_motion_checked(mpl, q_gp, [pre])
            desc_planned = (dict(segments=KR.reverse_segments([dict(path=[np.asarray(q) for q in sg["path"]], s=sg["s"]) for sg in ap["segments"]]),
                                 seg_phase=list(ap["seg_phase"])[::-1]) if ap["executable"] else None)
            res["desc_planned_executable"] = bool(ap["executable"])
            # ---- reach to the pre-grasp (re-planned from the measured state, S1e's way), held 0.5 s while the fingers open
            info["stage"] = "reach"; q_meas = d.qpos.copy()
            with (KR.support_ctx(R.C, spec, d) if family == "kneel" else _null()):
                sol = RM.replan(ST._planner_model()["m"], q_meas[:nq_r], [pre], None)
            res["reach_replan"] = dict(executable=bool(sol["executable"]), res_mm=round(1000*max(sol["residual_pos"]), 2))
            if not sol["executable"]: raise RuntimeError("reach_replan_refused")
            ref, timing = _segref(KR, R, spec, sol["segments"], d.qpos, t0=WB.T_PRE)
            if ref is None or any(x["T"] > KR.T_SEG_CAP for x in timing): raise RuntimeError("reach_timing_refused")
            tasks = WB._norm_tasks([pre]); [t_.update(feasible=True) for t_ in tasks]; R.start_travel(spec)
            ok, _ = R.run(ref, ref.t0 + ref.T_move + WB.T_SETTLE, spec, tasks, hold_from=WB.T_PRE, kind="reach"); res["T_reach"] = round(ref.T_move, 2)
            if R.mon["fall"] is not None: raise RuntimeError("fall_in_reach")
            q_open = fam[0]["q"]; q_rest = d.qpos[fq].copy(); t_ph = R.t
            def fingers_to(qa, qb, Tf, t_start):
                def f(r_):
                    u = float(np.clip((r_.t - t_start)/Tf, 0, 1)); u = u*u*(3 - 2*u); r_.q_fing[fq] = qa + u*(qb - qa); return False
                return f
            hold_ref = KR.SegRef(m, R.C, spec, [dict(path=[d.qpos.copy()], s=[0.0])], [0.0], t0=0.0, stot_max=1.0)
            R.run(hold_ref, FLOOR["T_open"], spec, tasks, hold_from=0.0, kind="open", until=fingers_to(q_rest, q_open, FLOOR["T_open"], R.t))
            res["pre_err_mm"] = round(1000*float(np.linalg.norm(np.asarray(pre["pos"]) - WB.hand_pose(R.kin, d, "right", np.asarray(pre["point"]))[0])), 1)
            # ---- descent (S1d's checked motion planner from the measured posture)
            info["stage"] = "descent"
            with (KR.support_ctx(R.C, spec, d) if family == "kneel" else _null()):
                dsc = RM.replan(mpl, d.qpos[:nq_r].copy(), [grasp], desc_planned)
            res["desc_replan"] = dict(executable=bool(dsc["executable"]), res_mm=round(1000*max(dsc["residual_pos"]), 2), source=dsc.get("source"), alternatives=dsc.get("alternatives"))
            if not dsc["executable"]: raise RuntimeError("descent_refused")
            ref_d, timing_d = _segref(KR, R, spec, dsc["segments"], d.qpos, t0=0.0)
            if ref_d is None: raise RuntimeError("descent_timing_refused")
            tasks_g = WB._norm_tasks([grasp]); [t_.update(feasible=True) for t_ in tasks_g]
            R.run(ref_d, ref_d.t_end + 0.3, spec, tasks_g, hold_from=0.0, kind="descent")
            if R.mon["fall"] is not None: raise RuntimeError("fall_in_descent")
            Xd = d.flexvert_xpos[int(m.flex_vertadr[0]):int(m.flex_vertadr[0]) + int(m.flex_vertnum[0])]
            res["grasp_err_mm"] = round(1000*float(np.linalg.norm(np.asarray(grasp["pos"]) - WB.hand_pose(R.kin, d, "right", np.asarray(grasp["point"]))[0])), 1)
            # ---- close and squeeze (the hand held at the closed pad centre's target: the lowest tip 2 mm above the floor)
            info["stage"] = "close"; Rg = plan["R"]; p_sq = np.array([plan["p_c"][0], plan["p_c"][1], FLOOR["tip_z"] + C2._low_of(fam, len(fam) - 1, Rg)])
            sq_task = WB._norm_tasks([dict(side="right", pos=p_sq.tolist(), R=Rg.tolist(), point=fam[-1]["c"].tolist())]); sq_task[0]["feasible"] = True
            hold_g = KR.SegRef(m, R.C, spec, [dict(path=[d.qpos.copy()], s=[0.0])], [0.0], t0=0.0, stot_max=1.0)
            R.run(hold_g, FLOOR["T_close"] + FLOOR["T_sq"], spec, sq_task, hold_from=0.0, kind="close", until=fingers_to(q_open, fam[-1]["q"], FLOOR["T_close"], R.t))
            captured = bool(att.engaged); res.update(captured=captured, n_met=att.n_met, N_T=(att.last or {}).get("N_T"), N_I=(att.last or {}).get("N_I"))
            res["travel_reach_mm"] = round(1000*R.travel, 1)      # S1's support travel over the reach window (S1e: to the end of the hold; here to the squeeze end)
            ev["t_sq_end"] = d.time
            from engine import laundry_world as L_
            hc, _ = L_._flex_hand_contacts(m, d, 0, T["hand_geoms"]); vin = sorted({v for c_ in hc for v in c_[1]})
            vadr = int(m.flex_vertadr[0]); nvert = int(m.flex_vertnum[0]); X = d.flexvert_xpos[vadr:vadr + nvert]
            z_grasp0 = float(X[vin, 2].mean()) if vin else None; res["n_vert_hand_closed"] = len(vin)
            if R.mon["fall"] is not None: raise RuntimeError("fall_in_close")
            if not captured: raise RuntimeError("capture_condition_not_met")
            # ---- lift: the descent and the reach run backwards (S1e's return: the robot stands up with the garment)
            info["stage"] = "lift"; ev["t_lift0"] = d.time
            back = KR.reverse_segments(dsc["segments"]) + KR.reverse_segments(sol["segments"])
            back = [dict(path=[np.asarray(q)[:nq_r] for q in sg["path"]], s=sg["s"]) for sg in back]
            back[-1]["path"][-1] = q_meas[:nq_r].copy()
            ref_b, timing_b = _segref(KR, R, spec, back, d.qpos, t0=0.0, stot_max=0.999)
            if ref_b is None: raise RuntimeError("return_timing_refused")
            tasks_b = [dict(t_, sag_out=1.0, point=fam[-1]["c"]) for t_ in tasks]
            R.run(ref_b, ref_b.t_end + 0.5, spec, tasks_b, hold_from=0.0, kind="return")
            if R.mon["fall"] is not None: raise RuntimeError("fall_in_return")
            if family == "kneel":
                KR.execute_rise(R, ch["leg"], "left" if ch["leg"] == "right" else "right", ch["knees"], spec, desc, q_stand, rep); res["rise"] = rep.get("rise")
                if (rep.get("rise") or {}).get("result") != "up": raise RuntimeError("rise_failed")
            # ---- carry raise (standing): S1d's checked motion to the carry height, then the 3 s hold
            info["stage"] = "carry"; X = d.flexvert_xpos[vadr:vadr + nvert]; wv = [v for _, v, _ in att.weld] or vin
            L_h = C2.hang_length(m, 0, X, wv) if wv else 0.4; p_h = WB.hand_pose(R.kin, d, "right", fam[-1]["c"])[0]; z_pin = float(X[wv, 2].mean()) if wv else p_h[2]
            z_c = float(min(FLOOR["carry_cap"], max((z_grasp0 or 0.0) + GATE["lift"] + 0.03 + (p_h[2] - z_pin), FLOOR["carry_clear"] + GATE["clear"] + L_h + (p_h[2] - z_pin))))
            Rh = WB.hand_pose(R.kin, d, "right", fam[-1]["c"])[1]
            carry = dict(side="right", pos=[FLOOR["carry_xy"][0], FLOOR["carry_xy"][1], z_c], R=Rh.tolist(), point=fam[-1]["c"].tolist())
            res.update(carry_z=round(z_c, 3), hang_length_mm=round(1000*L_h, 1))
            csol = RM.replan(ST._planner_model()["m"], d.qpos[:nq_r].copy(), [carry], None); res["carry_replan"] = dict(executable=bool(csol["executable"]), res_mm=round(1000*max(csol["residual_pos"]), 2))
            if not csol["executable"]: raise RuntimeError("carry_refused")
            ref_c, timing_c = _segref(KR, R, KR.STAND, csol["segments"], d.qpos, t0=0.0)
            if ref_c is None: raise RuntimeError("carry_timing_refused")
            tasks_c = WB._norm_tasks([carry]); tasks_c[0]["feasible"] = True
            R.run(ref_c, ref_c.t_end + FLOOR["T_settle"], KR.STAND, tasks_c, hold_from=0.0, kind="carry")
            ev["t_hold0"] = d.time; P_set = sorted({v for c_ in L_._flex_hand_contacts(m, d, 0, T["hand_geoms"])[0] for v in c_[1]})
            hb = T["hb"]; P_rel0 = (X[P_set] - d.xpos[hb]) @ d.xmat[hb].reshape(3, 3) if P_set else None; slip = 0.0; rise_min = np.inf
            hold_c = KR.SegRef(m, R.C, KR.STAND, [dict(path=[d.qpos.copy()], s=[0.0])], [0.0], t0=0.0, stot_max=1.0)
            def hold_mon(r_):
                nonlocal slip, rise_min
                if P_set:
                    rel = (X[P_set] - d.xpos[hb]) @ d.xmat[hb].reshape(3, 3); slip = max(slip, float(np.linalg.norm(rel - P_rel0, axis=1).mean()))
                    if z_grasp0 is not None: rise_min = min(rise_min, float(X[P_set, 2].mean()) - z_grasp0)
                return False
            R.run(hold_c, FLOOR["T_hold"], KR.STAND, tasks_c, hold_from=0.0, kind="hold", until=hold_mon); ev["t_end"] = d.time
            hc, _ = L_._flex_hand_contacts(m, d, 0, T["hand_geoms"])
            res.update(held_end=bool(hc) and bool(att.engaged), slip_mean_mm=round(1000*slip, 2), grasp_rise_min_hold_mm=None if not np.isfinite(rise_min) else round(1000*rise_min, 1),
                       hand_z_end=round(float(WB.hand_pose(R.kin, d, "right", fam[-1]["c"])[0][2]), 3))
            info["stage"] = "done"
    except RuntimeError as e:
        info["fail"] = str(e)
    finally:
        KR.mujoco, ST.mujoco = old_mj
    R = runner
    sm = R.summary() if R is not None else {}
    mond = mon.dump(); M = {k: np.asarray(v, dtype=object if k == "sat" else float) for k, v in mond.items()}; tt = M["t"]
    hs, he = ev.get("t_hold0"), ev.get("t_end"); H = (tt >= hs - 1e-9) & (tt <= he - 2*GATE["sample"]) if hs is not None and he is not None else np.zeros(len(tt), bool)
    gf = []; num = dict(strain_out_peak=float(np.max(M["strain_out"])) if len(tt) else None, strain_out_sustained_s=C3.longest_run(tt, M["strain_out"] > GATE["strain"]) if len(tt) else 0.0,
                        strain_in_peak=float(np.max(M["strain_in"])) if len(tt) else None, hold_zmin_mm=1000*float(M["zmin"][H].min()) if H.any() else None,
                        hold_floor_samples=int(np.sum(M["n_floor"][H] > 0)) if H.any() else None, overspeed=sm.get("overspeed"), sat_frac_all_incl_fingers=sm.get("sat_frac"), travel_end_mm=round(1000*R.travel, 1) if R else None, travel_reach_mm=res.get("travel_reach_mm"))
    if info.get("fail"): gf.append(info["fail"])
    else:
        if not res.get("held_end"): gf.append("not_held")
        if num["hold_zmin_mm"] is None or num["hold_zmin_mm"] < 1000*GATE["clear"]: gf.append("clearance")
        if num["hold_floor_samples"]: gf.append("touches_floor")
        if (res.get("grasp_rise_min_hold_mm") or 0) < 1000*GATE["lift"]: gf.append("lift_short")
        if (res.get("slip_mean_mm") or 1e9) >= 1000*GATE["slip_mean"]: gf.append("slip")
    if sm.get("fall") is not None: gf.append("fall")
    # support (S1e's gates): travel of the support points over the reach window (to the squeeze end) < 3 cm, and no loaded sole sphere /
    # knee point slips >= S1c's 3 cm at any time (after the reach the support changes: the rise lifts the knee, the carry is standing)
    if res.get("travel_reach_mm") is not None and res["travel_reach_mm"] >= 1000*WB.GATE_FOOT: gf.append("support_travel")
    if (sm.get("slip_max_mm") or 0) >= 1000*ST.SLIP_MAX: gf.append("support_slip")
    if (sm.get("overspeed") or 0) > GATE["overspeed"]: gf.append("overspeed")
    nsat = {}
    for s_ in M["sat"][H]:
        for a_ in s_: nsat[a_] = nsat.get(a_, 0) + 1
    num["sat_frac_hold_nonfinger"] = max(nsat.values(), default=0)/max(1, int(H.sum())); num["sat_act"] = None if not nsat else mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, int(max(nsat, key=nsat.get)))
    if num["sat_frac_hold_nonfinger"] >= GATE["sat_frac"]: gf.append("actuator_saturation")
    if num["strain_out_sustained_s"] >= GATE["strain_sustain"] - 1e-9: gf.append("no_damage")
    gf = list(dict.fromkeys(gf))
    res.update(stage=info["stage"], fail_reason=info.get("fail"), fall=sm.get("fall"), self_contact=sm.get("self_contact"), hand_floor=sm.get("hand_floor"), slip_max_mm=sm.get("slip_max_mm"),
               knee=sm.get("knee"), sim_s=round(float(d.time), 2), wall_s=round(time.time() - tw0, 1), peak_rss_gb=L.peak_rss_gb(), attach=att.summary())
    flat = {k: v for k, v in res.items() if not isinstance(v, (dict, list))}
    full = dict(arm="v4", surface="floor", flat=flat, gf=dict(passed=not gf, fails=gf, **num), res=res, events=ev, FLOOR=FLOOR, GATE=GATE, declaration=AT.DECLARATION,
                runner=sm, crumple={k: v for k, v in T["cr"].items() if k not in ("qpos", "X")}, code_hashes=code_hashes(), attach_trace=att.trace)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True); json.dump(full, open(os.path.join(out_dir, f"{tag}.json"), "w"), indent=1, default=float)
        np.savez_compressed(os.path.join(out_dir, f"{tag}_mon.npz"), **M)
    if verbose: print("RESULT", tag, "PASS" if not gf else gf, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in num.items()}, default=float), flush=True)
    return full


class _null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def floor_table(name):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, name, "v4_s*_dt*.json")))]
    L_ = [f"### {name} ({len(R)} trials; floor feasibility gate 'gf'; development only)", "",
          "| seed | dt | gf | failures | stage reached | site | family / stance | captured | carry z m | hold lowest vertex mm | rise min mm | grasp slip mm | support travel in the reach mm | strain out / sust s | sim s | wall s |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f_ = lambda v, n=1: "" if v is None or (isinstance(v, float) and v != v) else (round(v, n) if isinstance(v, float) else v)
    for r in R:
        fl = r["flat"]; g = r["gf"]
        L_.append(f"| {fl['seed']} | {fl['dt']*1000:g} | {'PASS' if g['passed'] else 'fail'} | {','.join(g['fails'])} | {fl.get('stage')} | {f_(fl.get('site'))} | {f_(fl.get('family'))} {f_(fl.get('stance'))} | "
                  f"{f_(fl.get('captured'))} | {f_(fl.get('carry_z'), 3)} | {f_(g.get('hold_zmin_mm'), 0)} | {f_(fl.get('grasp_rise_min_hold_mm'), 0)} | {f_(fl.get('slip_mean_mm'), 2)} | {f_(g.get('travel_reach_mm', g.get('travel_mm')))} | "
                  f"{f_(g.get('strain_out_peak'), 3)} / {f_(g.get('strain_out_sustained_s'), 2)} | {f_(fl.get('sim_s'))} | {f_(fl.get('wall_s'), 0)} |")
    k = sum(r["gf"]["passed"] for r in R); L_ += ["", f"Feasibility pass: {k}/{len(R)} {wilson(k, len(R)) if R else ''}"]
    txt = "\n".join(L_) + "\n"; open(os.path.join(RES, f"table_{name}.md"), "w").write(txt); return txt


if __name__ == "__main__":
    main(sys.argv[1:])
