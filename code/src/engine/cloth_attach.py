"""DECLARED CLOTH GRASP ATTACHMENT (laundry program, docs/LAUNDRY_SPEC.md "Decisions recorded 2026-10-27"; 2026-10-27).

MuJoCo 3.2.7's flex cloth cannot be held by a fingertip squeeze once the whole garment hangs from it (results/cloth_substrate,
results/cloth_acquire2: captures are extruded through the pads during the lift). Rohit's decision: cloth vertices ENCLOSED by
the fingers are welded to the fingertips ONLY while a physical capture condition holds, and released when it fails or the
hand opens. It changes the cloth contract, not the robot, and is declared in every output (DECLARATION below).

Capture condition (evaluated every ATT['eval_dt'] of simulated time, from the contacts and constraint forces of the last step):
  gap      g  = signed distance between the two pad geoms (mj_geomDistance on the distal collision meshes, as MuJoCo
                collides them); axis n from the closest points (thumb -> index).
  enclosed    = cloth vertices whose distances to the two pad hulls satisfy s_T + s_I <= max(g, 0) + 2 r (the vertex lies
                in the gap volume between the two pad surfaces, inside their footprints: off the footprint the sum grows),
                with neither hull penetrated deeper than 2 r. r = flex radius (half the cloth thickness).
  layers      = clusters of the enclosed vertices' positions along n (split where consecutive projections differ by > r),
                1..ATT['max_layers'].
  squeeze     = total cloth normal contact force on each pad, N_T and N_I.
  N_req       = margin * M_garment * g0 / (2 mu): the normal force at which two friction faces (cloth on both pads,
                coefficient mu = the realised contact friction) carry the WHOLE garment's weight, times ATT['margin'].
  CONDITION   = >= 1 enclosed vertex AND N_T >= N_req AND N_I >= N_req AND g <= layers * 2 r + gap_tol AND N_req <= the
                pads' rated squeeze (ATT['F_rated'] = 18.6 N, H2's N_grip_max): a weld the fingers could not carry by
                friction at their rating never engages.
Weld: up to ATT['n_slots'] enclosed vertices (nearest the pad axis first) are each tied to the THUMB distal link by a MuJoCo
`connect` equality (pre-allocated inactive slots; body ids and anchors written at engagement; d.eq_active toggled); the set
grows while engaged. The squeeze axis n is the force-weighted pad contact normal (thumb -> index). While engaged the
condition is re-checked with the engagement's layer count (and at least half of the welded vertices still in the gap
volume), plus:
  overload    = net weld force tangential to n > 2 mu F_rated (the friction the fingers can transmit at their rating).
  strict      = the same load > mu (N_T + N_I) (the measured squeeze's friction): a reported diagnostic, not a release.
Release when (condition fails OR overload) persists for ATT['debounce'] (20 ms). The realised weld forces (efc_force of the
connect rows) are recorded every evaluation and reported against both capacities.

Step 0 (`hook_battery`): the pre-registered balanced-hook battery (results/cloth_attach/PREREG.md) on cloth_substrate's probe
(re-implemented here as probe2 with a strain time series, the clamp thumb, and the attachment for Step 1's tests).
Step 2 (`dev`, `sealed`): S2 v2's gather (cloth_acquire2.run_one, imported and run unchanged) with the attachment, injected
by (a) adding the slot pool to the trial model through laundry_world.transplant's top-level XML, and (b) a mujoco proxy in
cloth_acquire2's namespace whose mj_step runs the attachment update before the real step. Declared fix of the known S2 v2
defect (approach self-collision on close-in plans): FIX below.

usage: PYTHONPATH=src .venv/bin/python src/engine/cloth_attach.py hook_battery [workers]
       ... probe <grasp> <seed> <density> <dt> [attach 0/1]      one probe run (scratch/)
       ... attach_battery [workers]                                Step 1 evidence: pinch with/without the attachment
       ... plan_check <seed> [fix 0/1]                             S2 planner only (the FIX check)
       ... one <seed> <dt> [tag]                                    one Step 2 trial (scratch/)
       ... dev [workers] [name]   (dev = attachment v1, run first; dev_v2 = the frozen v2) | sealed [workers] | summary"""
import sys, os, json, time, glob, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "cloth_attach")
G0 = 9.81

ATT = dict(margin=2.0, F_rated=18.6, slack_r=2.0, deep_r=2.0, gap_tol=0.003, max_layers=4, n_slots=48, eval_dt=0.002,
           debounce=0.02, near=0.05, solref=(0.004, 1.0), solimp=(0.95, 0.99, 0.001, 0.5, 2.0), strain_dt=0.01, trace_dt=0.05, weld_pad=0, version=2)
ATT_V1 = dict(ATT, version=1)     # dev v1 (results/cloth_attach/dev): see PREREG amendment 'v1 -> v2'
STRAIN = dict(limit=0.10, sustain=0.1)
PREFIX = "att_"
EQ_CONNECT = int(mujoco.mjtEq.mjEQ_CONNECT)
CN_EQ = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)

DECLARATION = (
    "DECLARED CLOTH GRASP ATTACHMENT (cloth contract, not robot; decision 2026-10-27). MuJoCo 3.2.7's flex cloth does not hold "
    "under a fingertip squeeze when the whole garment is lifted, so in this result cloth vertices enclosed between the thumb and "
    "index distal pads are welded (MuJoCo connect equalities) to the thumb distal link ONLY while a physical capture condition "
    "holds: cloth lies in the gap volume between the two pad surfaces; each pad presses the cloth with at least "
    "2 x (garment weight) / (2 mu) of normal force (mu = the realised cloth-pad friction), and that requirement is within the "
    "pads' rated squeeze (18.6 N); the pad gap is at most (cloth layers x thickness) + 3 mm. The weld releases when that "
    "condition fails, or when the weld's load tangential to the squeeze exceeds the friction the fingers could transmit at their "
    "rated squeeze (2 mu x 18.6 N), for 20 ms, or when the hand opens. While the condition holds, holding is declared, not "
    "simulated. Washing and drying are likewise declared state changes.")


# ------------------------------------------------------------------------------------------------ slots, hulls
def slot_xml(n, body1, body2, prefix=PREFIX, P=None):
    """Inactive connect-equality pool (body ids and anchors are rewritten at engagement)."""
    P = dict(ATT, **(P or {})); sr = " ".join(f"{x:.6g}" for x in P["solref"]); si = " ".join(f"{x:.6g}" for x in P["solimp"])
    return "<equality>" + "".join(f'<connect name="{prefix}{i}" body1="{body1}" body2="{body2}" anchor="0 0 0" active="false" '
                                  f'solref="{sr}" solimp="{si}"/>' for i in range(n)) + "</equality>"


def hull_planes(m, g):
    """Outward face planes (k, 4: n . x + off <= 0 inside) of geom g's collision shape in its own frame (mesh: the convex hull
    MuJoCo collides; box: 6 faces)."""
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        from scipy.spatial import ConvexHull
        mid = int(m.geom_dataid[g]); V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        return np.asarray(ConvexHull(V).equations, float)
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        h = m.geom_size[g]; E = []
        for k in range(3):
            for s in (1, -1):
                n = np.zeros(3); n[k] = s; E.append(np.concatenate([n, [-h[k]]]))
        return np.array(E)
    raise ValueError("pad geom must be a mesh or a box")


def hull_sdist(planes, gpos, gmat, X):
    """Max-plane signed distance (exact inside; a lower bound of the Euclidean distance outside, exact off a face)."""
    Xl = (np.asarray(X) - gpos) @ np.asarray(gmat).reshape(3, 3)
    return (Xl @ planes[:, :3].T + planes[:, 3]).max(axis=1)


def layers_of(proj, r, cap):
    if len(proj) == 0: return 0
    p = np.sort(proj); return int(min(cap, 1 + int(np.sum(np.diff(p) > r))))


def sustained(series, limit=STRAIN["limit"], dt=ATT["strain_dt"]):
    """Longest continuous run (s) of samples above `limit` in a uniformly sampled series."""
    best = cur = 0
    for v in series:
        cur = cur + 1 if v > limit else 0; best = max(best, cur)
    return best*dt


# ------------------------------------------------------------------------------------------------ the attachment
class Attachment:
    """The capture condition and the weld. pads: (thumb body, index body) names; their collision geoms are the pads."""
    def __init__(self, m, fid=0, pads=("right_hand_thumb_2_link", "right_hand_index_1_link"), prefix=PREFIX, P=None, enabled=True):
        self.P = dict(ATT, **(P or {})); self.m = m; self.fid = fid; self.enabled = enabled
        self.pb = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in pads]; assert min(self.pb) >= 0, pads
        self.pg = []
        for b in self.pb:
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
            assert len(gs) == 1, (b, gs); self.pg.append(gs[0])
        self.planes = [hull_planes(m, g) for g in self.pg]
        self.slots = []
        while True:
            e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"{prefix}{len(self.slots)}")
            if e < 0: break
            assert m.eq_type[e] == EQ_CONNECT; self.slots.append(e)
        self.slots = self.slots[:self.P["n_slots"]]
        self.vadr = int(m.flex_vertadr[fid]); self.nvert = int(m.flex_vertnum[fid]); self.vbody = m.flex_vertbodyid[self.vadr:self.vadr + self.nvert].copy()
        self.r = float(m.flex_radius[fid]); self.M = float(m.body_mass[self.vbody].sum())
        ea = int(m.flex_edgeadr[fid]); self.e0 = m.flexedge_length0[ea:ea + int(m.flex_edgenum[fid])].copy()
        self.engaged = False; self.weld = []; self.bad_since = None; self.layers_eng = None; self.n_eval = 0; self.n_met = 0; self.n_eng_eval = 0
        self.t_first_met = None; self.events = []; self.trace = []; self.strain = []; self.next_strain = 0.0; self.next_trace = 0.0
        self.F_max = 0.0; self.Ft_max = 0.0; self.ratio_max = 0.0; self.Fslot_max = 0.0; self.N_min_eng = np.inf; self.engaged_time = 0.0; self.n_grown = 0
        self.comp_max = 0.0; self.strict_run = 0.0; self.strict_time = 0.0; self.strict_max_run = 0.0; self.rated_ratio_max = 0.0
        self.last = {}; self.t_last = None

    # ---- measurement
    def measure(self, m, d):
        P = self.P; r = self.r; fromto = np.zeros(6)
        g = float(mujoco.mj_geomDistance(m, d, self.pg[0], self.pg[1], 0.1, fromto))
        a, b = fromto[:3].copy(), fromto[3:].copy()
        if g > 5e-4 and np.linalg.norm(b - a) > 1e-9: n = (b - a)/np.linalg.norm(b - a)
        else:
            n = d.geom_xpos[self.pg[1]] - d.geom_xpos[self.pg[0]]; n = n/max(np.linalg.norm(n), 1e-9)
        mid = 0.5*(a + b)
        # pad normal forces and realised friction (cloth contacts with each pad geom)
        N = [0.0, 0.0]; mu = []; nc = d.ncon; nsum = np.zeros(3)
        if nc:
            FL = d.contact.flex[:nc]; GE = d.contact.geom[:nc]; mine = np.where((FL[:, 0] == self.fid) | (FL[:, 1] == self.fid))[0]
            f6 = np.zeros(6)
            for i in mine:
                other = int(GE[i, 1] if FL[i, 0] == self.fid else GE[i, 0])
                for k in (0, 1):
                    if other == self.pg[k]:
                        mujoco.mj_contactForce(m, d, int(i), f6); N[k] += float(f6[0]); mu.append(float(d.contact.friction[i][0]))
                        nh = d.contact.frame[i][:3]*(1.0 if FL[i, 1] == self.fid else -1.0)      # oriented pad -> cloth
                        nsum += (1.0 if k == 0 else -1.0)*float(f6[0])*nh
        if np.linalg.norm(nsum) > 1e-6: n = nsum/np.linalg.norm(nsum)      # squeeze axis from the pad contact normals (thumb -> index)
        X = d.flexvert_xpos[self.vadr:self.vadr + self.nvert]
        cand = np.where(np.linalg.norm(X - mid, axis=1) < P["near"])[0]
        enc = np.array([], int); sT = sI = np.array([])
        if len(cand):
            sT = hull_sdist(self.planes[0], d.geom_xpos[self.pg[0]], d.geom_xmat[self.pg[0]], X[cand])
            sI = hull_sdist(self.planes[1], d.geom_xpos[self.pg[1]], d.geom_xmat[self.pg[1]], X[cand])
            ok = (sT + sI <= max(g, 0.0) + P["slack_r"]*r) & (sT >= -P["deep_r"]*r) & (sI >= -P["deep_r"]*r)
            enc = cand[ok]; sT = sT[ok]; sI = sI[ok]
        lay = layers_of((X[enc] - a) @ n, r, P["max_layers"]) if len(enc) else 0
        mu_ = min(mu) if mu else None
        N_req = None if mu_ is None else P["margin"]*self.M*G0/(2*mu_)
        return dict(g=g, a=a, b=b, n=n, mid=mid, N=N, mu=mu_, N_req=N_req, enc=enc, sT=sT, sI=sI, layers=lay, X=X)

    def condition(self, me, layers=None):
        """(ok, reasons): the capture condition on a measurement (layers: the engagement's layer count while engaged)."""
        P = self.P; why = []
        lay = me["layers"] if layers is None else max(layers, me["layers"])
        if len(me["enc"]) < 1: why.append("no_cloth_between")
        if me["N_req"] is None: why.append("no_pad_contact")
        else:
            if me["N_req"] > P["F_rated"]: why.append("beyond_rating")
            if me["N"][0] < me["N_req"]: why.append("squeeze_thumb")
            if me["N"][1] < me["N_req"]: why.append("squeeze_index")
        if me["g"] > max(lay, 1)*2*self.r + P["gap_tol"]: why.append("gap")
        return (not why), why

    def weld_force(self, m, d, n):
        """Net weld force (world) over the active slots, its component tangential to n, and the largest per-slot force."""
        if not self.weld or d.nefc == 0: return np.zeros(3), 0.0, 0.0
        ids = [s for s, _, _ in self.weld]; T = d.efc_type[:d.nefc]; I = d.efc_id[:d.nefc]
        rows = np.where((T == CN_EQ) & np.isin(I, ids))[0]
        if len(rows) == 0: return np.zeros(3), 0.0, 0.0
        F = d.efc_force[rows].reshape(-1, 3); net = F.sum(0); ft = net - (net @ n)*n
        return net, float(np.linalg.norm(ft)), float(np.linalg.norm(F, axis=1).max())

    # ---- actions
    def _add(self, m, d, me, idx):
        """Weld enclosed vertices me['enc'][idx] (not yet welded) to the WELD pad (the thumb distal link), nearest the pad
        axis first, while free slots remain."""
        X = me["X"]; enc = me["enc"]; lat = X[enc] - me["mid"]; lat = np.linalg.norm(lat - np.outer(lat @ me["n"], me["n"]), axis=1)
        have = {v for _, v, _ in self.weld}; used = {s for s, _, _ in self.weld}; free = [s for s in self.slots if s not in used]; k = self.P["weld_pad"]
        b = self.pb[k]; added = 0
        for j in sorted(idx, key=lambda j: lat[j]):
            v = int(enc[j])
            if v in have or not free: continue
            s = free.pop(0); vb = int(self.vbody[v]); m.eq_obj1id[s] = b; m.eq_obj2id[s] = vb
            m.eq_data[s, 0:3] = (X[v] - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
            m.eq_data[s, 3:6] = (X[v] - d.xpos[vb]) @ d.xmat[vb].reshape(3, 3)
            d.eq_active[s] = 1; self.weld.append((s, v, k)); have.add(v); added += 1
        return added

    def engage(self, m, d, me, t):
        self.weld = []; self._add(m, d, me, range(len(me["enc"])))
        self.engaged = True; self.layers_eng = me["layers"]; self.bad_since = None
        self.events.append(dict(t=round(t, 4), ev="engage", n_weld=len(self.weld), n_enc=int(len(me["enc"])), N_T=round(me["N"][0], 3),
                                N_I=round(me["N"][1], 3), N_req=round(me["N_req"], 3), mu=round(me["mu"], 3), gap_mm=round(1000*me["g"], 2),
                                layers=me["layers"]))

    def release(self, d, t, why):
        for s, _, _ in self.weld: d.eq_active[s] = 0
        self.events.append(dict(t=round(t, 4), ev="release", why=why, n_weld=len(self.weld))); self.weld = []; self.engaged = False; self.bad_since = None

    def update(self, m, d):
        t = float(d.time); dt_ev = self.P["eval_dt"] if self.t_last is None else t - self.t_last; self.t_last = t; self.n_eval += 1
        me = self.measure(m, d); ok, why = self.condition(me)
        if ok: self.n_met += 1; self.t_first_met = t if self.t_first_met is None else self.t_first_met
        rec = dict(t=round(t, 3), eng=int(self.engaged), met=int(ok), n_enc=int(len(me["enc"])), N_T=round(me["N"][0], 2), N_I=round(me["N"][1], 2),
                   gap_mm=round(1000*me["g"], 2), lay=me["layers"])
        if self.engaged:
            self.n_eng_eval += 1; self.engaged_time += dt_ev
            net, ft, fs = self.weld_force(m, d, me["n"]); mu = me["mu"] if me["mu"] is not None else 0.0
            Fn = float(np.linalg.norm(net))     # reported; the overload test uses the tangential part ft
            if self.P["version"] >= 2:
                # v2: the thumb presses the cloth through the weld too (force on the cloth = -net, its component along the
                # squeeze axis), so the thumb's squeeze is its contact force plus that push; the welded set is fixed to the
                # thumb, so the hold test is the squeeze on both sides and the closed gap (no gap-volume test of welded cloth)
                push = max(0.0, float(-net @ me["n"])); me = dict(me, N=[me["N"][0] + push, me["N"][1]]); rec["push"] = round(push, 2)
                ok_h, why_h = self.condition(me, self.layers_eng); why_h = [w for w in why_h if w != "no_cloth_between"]
            else:
                ok_h, why_h = self.condition(me, self.layers_eng)
                Xw = me["X"][[v for _, v, _ in self.weld]]
                still = 0
                if len(Xw):
                    sT = hull_sdist(self.planes[0], d.geom_xpos[self.pg[0]], d.geom_xmat[self.pg[0]], Xw)
                    sI = hull_sdist(self.planes[1], d.geom_xpos[self.pg[1]], d.geom_xmat[self.pg[1]], Xw)
                    still = int(np.sum(sT + sI <= max(me["g"], 0.0) + self.P["slack_r"]*self.r))
                if still < 0.5*len(self.weld): why_h = [w for w in why_h if w != "no_cloth_between"] + ["welded_not_between"]
                elif "no_cloth_between" in why_h: why_h.remove("no_cloth_between")
            cap = mu*(me["N"][0] + me["N"][1])
            cap_r = 2*mu*self.P["F_rated"]; over = ft > cap_r          # rated bound (release rule)
            if ft > cap:                                                # measured-squeeze bound (diagnostic, strict)
                self.strict_run += dt_ev; self.strict_time += dt_ev; self.strict_max_run = max(self.strict_max_run, self.strict_run)
            else: self.strict_run = 0.0
            self.F_max = max(self.F_max, Fn); self.Ft_max = max(self.Ft_max, ft); self.Fslot_max = max(self.Fslot_max, fs)
            if cap > 0: self.ratio_max = max(self.ratio_max, ft/cap)
            if cap_r > 0: self.rated_ratio_max = max(self.rated_ratio_max, ft/cap_r)
            self.N_min_eng = min(self.N_min_eng, min(me["N"]))
            rec.update(F=round(Fn, 3), Ft=round(ft, 3), cap=round(cap, 3), n_weld=len(self.weld))
            bad = list(why_h) + (["overload"] if over else [])
            if bad:
                self.bad_since = t if self.bad_since is None else self.bad_since
                if t - self.bad_since >= self.P["debounce"] - 1e-9: self.release(d, t, bad)
            else:
                self.bad_since = None
                if ok and len(self.weld) < len(self.slots): self.n_grown += self._add(m, d, me, range(len(me["enc"])))
        elif ok and self.enabled: self.engage(m, d, me, t)
        self.last = rec
        if t >= self.next_trace - 1e-9: self.trace.append(rec); self.next_trace = t + self.P["trace_dt"]

    def record_strain(self, m, d):
        t = float(d.time)
        if t >= self.next_strain - 1e-9:
            from engine import laundry_world as L
            e_ = L._edge_lengths(m, d, self.fid)/self.e0 - 1; self.strain.append((round(t, 3), float(e_.max()))); self.comp_max = max(self.comp_max, float(-e_.min()))
            self.next_strain = t + self.P["strain_dt"]

    def summary(self, t_from=None):
        S = [s for t, s in self.strain if t_from is None or t >= t_from]; mu_cap = None
        eng = [e for e in self.events if e["ev"] == "engage"]; rel = [e for e in self.events if e["ev"] == "release"]
        return dict(enabled=self.enabled, garment_mass_kg=round(self.M, 4), n_slots=len(self.slots), n_eval=self.n_eval, n_cond_met=self.n_met,
                    t_first_met=self.t_first_met, n_engage=len(eng), n_release=len(rel), engaged_at_end=self.engaged, engaged_time_s=round(self.engaged_time, 3),
                    n_weld_first=eng[0]["n_weld"] if eng else None, n_weld_grown=self.n_grown, N_req=eng[0]["N_req"] if eng else None,
                    weld_F_max_N=round(self.F_max, 3), weld_Ft_max_N=round(self.Ft_max, 3), weld_slot_max_N=round(self.Fslot_max, 3),
                    weld_load_over_friction_cap_max=round(self.ratio_max, 3), weld_load_over_rated_cap_max=round(self.rated_ratio_max, 3),
                    strict_exceed_time_s=round(self.strict_time, 3), strict_exceed_longest_s=round(self.strict_max_run, 3),
                    strict_ok=self.strict_max_run < self.P["debounce"] - 1e-9, rated_cap_N=round(2*min([e["mu"] for e in eng], default=0.8)*self.P["F_rated"], 2),
                    N_pad_min_engaged=None if not np.isfinite(self.N_min_eng) else round(self.N_min_eng, 3),
                    release_reasons=sorted({w for e in rel for w in e["why"]}), events=self.events[:40],
                    strain_peak=round(max(S), 4) if S else None, compression_peak=round(self.comp_max, 4), strain_sustained_s=round(sustained(S), 3) if S else None,
                    strain_fail=bool(S) and sustained(S) >= STRAIN["sustain"] - 1e-9)


# ------------------------------------------------------------------------------------------------ cloth-only probe (Steps 0, 1)
PROBE_GRASPS = ("hook_mid", "hook_clamp", "pinch", "air", "one_pad", "open")


def probe2(grasp, seed, density, dt, attach=False, T_end=None, verbose=False, P_att=None):
    """cloth_substrate.probe's scene and timeline (imported constants and helpers), re-implemented with: the mid-line hook,
    the clamp thumb, a strain time series, and the attachment (pinch-type grasps). Test grasps: `air` (the pinch closed
    10 cm above the cloth), `one_pad` (only the index presses the fold; the thumb stays 30 mm off), `open` (pinch; the fingers
    open 1 s into the hold)."""
    from engine import cloth_substrate as CS, cloth_acquire as CA, cloth_acquire2 as C2, laundry_world as L
    assert grasp in PROBE_GRASPS
    P = CS.P; D = CS.draw(seed); TOP = P["top"]; cx, cy = P["center"]
    hook = grasp.startswith("hook"); pinchlike = grasp in ("pinch", "air", "one_pad", "open")
    if hook: D["fold_x"] = 0.15
    g = dict(L.GARMENT, **dict(CA.GARMENT_S2, spacing=0.02, areal_density=density)); c = C2.cloth_contact("default"); r = g["radius"]
    gx, _ = CS.garment_xml_for_version("cloth", g, (cx, cy, TOP + r + 0.0005), (0, 0, np.pi/2), c)
    half = (0.30, 0.40, 0.02); rg = C2.ROBOT_GEOM
    W = 0.30; xmin = cx - W/2; rows = xmin + 0.02*np.arange(int(round(W/0.02)) + 1)
    fold_h = P["hook_h"] if hook else P["fold_h"]
    x_c = float(rows[np.argmin(np.abs(rows - (xmin + D["fold_x"])))]); yaw = D["yaw"]
    u = np.array([np.cos(yaw), np.sin(yaw), 0.0]); cdir = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    pz = TOP + 2*r + D["clr"] + (CS.TIP_LEN - CS.TIP_PAD_LONG) + (0.10 if grasp == "air" else 0.0)
    p = np.array([x_c, cy + D["along"], pz]); body = ""; fingers = []
    Fp = min(CS.TIPS["thumb"]["F"], CS.TIPS["index"]["F"])
    if pinchlike:
        gT = P["gap0"] + (0.012 if grasp == "one_pad" else 0.0)
        travT = 0.0 if grasp == "one_pad" else P["gap0"] + P["past"]; travI = P["gap0"] + (0.0 if grasp == "one_pad" else P["past"])
        for fn, tip, sgn, gap0, trav in (("fT", "thumb", +1, gT, travT), ("fI", "index", -1, P["gap0"], travI)):
            uu = -sgn*u; R = CS._rot_finger(tip, uu); pl = np.zeros(3); pl[CS.TIPS[tip]["long"]] = CS.TIP_PAD_LONG; pl[CS.TIPS[tip]["palm"]] = CS.TIP_PAD_PALM
            origin = p + sgn*gap0*u - R @ pl; body += CS._finger_xml(fn, tip, R, origin, uu, rg); fingers.append((fn, trav, Fp))
    zc = TOP + 0.003 + CS.TIP_HALF_W
    if hook:
        R = CS._rot_hook(u, cdir); origin = np.array([x_c, cy + D["along"], zc]) - R @ np.array([CS.TIP_LEN/2 - 0.0035, 0.0, 0.0])
        body += CS._finger_xml("fI", "index", R, origin, u, rg, travel_axis=False); p = np.array([x_c, cy + D["along"], zc])
        if grasp == "hook_clamp":
            Ln = int(round(fold_h/0.02))*0.02; Ht = np.sqrt(Ln**2 - (P["hook_base"]/2)**2); crest = TOP + Ht + 2*r
            ez = np.array([0, 0, 1.0]); t = CS.TIPS["thumb"]; R = np.zeros((3, 3)); R[:, t["palm"]] = -ez; R[:, t["long"]] = cdir
            R[:, 2] = np.cross(R[:, 0], R[:, 1]); pl = np.zeros(3); pl[t["long"]] = 0.03; pl[t["palm"]] = CS.TIP_PAD_PALM
            start = np.array([x_c, cy + D["along"], crest + 0.010]); origin = start - R @ pl
            trav = (start[2] - (zc + CS.TIP_HALF_W)) + 0.020
            body += CS._finger_xml("fT", "thumb", R, origin, -ez, rg); fingers.append(("fT", trav, t["F"]))
    assets = "<asset>" + "".join(f'<mesh name="{CS.TIPS[k]["mesh"]}" file="{CS.MESHDIR}/{CS.TIPS[k]["mesh"]}.STL"/>' for k in CS.TIPS) + "</asset>"
    world = ('<geom name="floor" type="plane" size="0 0 0.05" contype="0" conaffinity="1"/>'
             f'<body name="tbl"><geom name="table_top" type="box" pos="{cx} {cy} {TOP - 0.02}" size="{half[0]} {half[1]} 0.02" contype="0" conaffinity="1"/></body>'
             + C2.floor_twin_xml(c, "default") + C2.box_twin_xml("table_cloth", (cx, cy), half, TOP, c, "default")
             + f'<body name="wrist" pos="0 0 0"><joint name="lift" type="slide" axis="0 0 1" damping="5"/>'
             f'<geom type="sphere" size="0.01" pos="{CS._f(p + [0, 0, 0.25])}" mass="1" contype="0" conaffinity="0"/>'
             f'<body name="hand" pos="0 0 0">{body}</body></body>' + gx)
    act = '<actuator><position name="a_lift" joint="lift" kp="20000" kv="400"/>'
    for fn, trav, F in fingers: act += f'<position name="a_{fn}" joint="j_{fn}" kp="3000" kv="20" forcerange="{-F} {F}" forcelimited="true"/>'
    act += "</actuator>"
    eq = slot_xml(ATT["n_slots"], "fI", "cloth_0", P=P_att) if pinchlike else ""
    xml = (f'<mujoco><compiler angle="radian"/>{CS.EXT_FOR_VERSION}{assets}<option timestep="{dt}" integrator="implicitfast" gravity="0 0 -9.81"/>'
           f'<worldbody>{world}</worldbody>{act}{eq}</mujoco>')
    m = L.compile_xml(xml, pad_keys=False); m.opt.solver = mujoco.mjtSolver.mjSOL_CG; m.opt.iterations = L.CG_ITERS; m.opt.noslip_iterations = 10
    m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD); m.opt.cone = 0
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    fid = 0; vadr = int(m.flex_vertadr[fid]); nv_ = int(m.flex_vertnum[fid])
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    fg = {gid("g_" + f[0]) for f in fingers} | ({gid("g_fI")} if hook else set()); twins = {gid("table_cloth"), gid(C2.FLOOR_TWIN)}
    jl = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "lift")]); bh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
    aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n); a_lift = aid("a_lift"); a_f = [(aid("a_" + fn), trav) for fn, trav, _ in fingers]
    att = Attachment(m, fid, pads=("fT", "fI"), P=P_att, enabled=attach) if pinchlike else None
    e0 = m.flexedge_length0[m.flex_edgeadr[fid]:m.flex_edgeadr[fid] + m.flex_edgenum[fid]].copy()
    T1 = P["T_settle"] + P["T_close"]; T2 = T1 + P["T_sq"]; T3 = T2 + P["T_lift"]; T4 = T3 + P["T_hold"]; T_end = T4 if T_end is None else min(T_end, T4)
    T_open = T3 + 1.0
    def mj(x): x = float(np.clip(x, 0, 1)); return x**3*(10 - 15*x + 6*x*x)
    n = int(round(T_end/dt)); every = max(1, int(round(P["sample"]/dt))); ev_every = max(1, int(round(ATT["eval_dt"]/dt)))
    out = dict(grasp=grasp, seed=seed, density=density, dt=dt, attach=bool(attach), draw=D, nvert=nv_, mujoco=mujoco.__version__,
               garment_mass_kg=round(float(m.body_mass[m.flex_vertbodyid[vadr:vadr + nv_]].sum()), 4), T=T_end)
    prefolded = False; bad = None; started = False; lost = False; ref_set = ref_loc = hold_set = hold_loc = None
    pens = []; strain = []; comp_max = 0.0; clear = True; zmin_hold = None; trace = []; t0w = time.time(); fn_sq = None; hc_end = 0
    def hand_local(X): return X - d.xpos[bh]           # the hand frame is a pure translation (slide lift)
    for k in range(n):
        t = k*dt
        if not prefolded and t >= 0.05:
            X0 = d.flexvert_xpos[vadr:vadr + nv_].copy()
            Xf, _ = (L.fin_positions(X0, x_c=x_c, h=fold_h, spacing=0.02, base=P["hook_base"], r=r) if hook else
                     L.fin_positions(X0, x_c=x_c, h=fold_h, spacing=0.02, r=r))
            C2._set_vertices_q(m, d, vadr, nv_, Xf); prefolded = True
        for a, trav in a_f:
            x = trav*min(1.0, max(0.0, (t - P["T_settle"])/P["T_close"]))
            if grasp == "open" and t >= T_open: x = -0.02
            d.ctrl[a] = x
        d.ctrl[a_lift] = P["lift"]*mj((t - T2)/P["T_lift"]) if t >= T2 else 0.0
        if att is not None and k % ev_every == 0 and t >= P["T_settle"]: att.update(m, d)
        mujoco.mj_step(m, d)
        if (k + 1) % every: continue
        t = (k + 1)*dt
        if L.blew_up(m, d, k + 1): bad = round(t, 4); break
        hc, tc = L._flex_hand_contacts(m, d, fid, fg, other=twins)
        X = d.flexvert_xpos[vadr:vadr + nv_]; rise = float(d.qpos[jl]); vin = sorted({v for c_ in hc for v in c_[1]}); fsum = sum(c_[2] for c_ in hc)
        pen = max([-c_[3] - r for c_ in hc], default=0.0); hc_end = len(hc)
        if t >= T2 - 1e-9 and fn_sq is None: fn_sq = round(fsum, 2)
        if (rise >= P["ref_rise"]) if hook else (t >= T2 - 1e-9): started = True
        if started and not hc: lost = True
        if ref_set is None and rise >= P["ref_rise"] and vin: ref_set = vin; ref_loc = hand_local(X[ref_set])
        if t >= T2 - 1e-9:
            e_ = L._edge_lengths(m, d, fid)/e0 - 1; strain.append(float(e_.max())); comp_max = max(comp_max, float(-e_.min()))
        if t >= T3 - 1e-9:
            if hold_set is None and vin: hold_set = vin; hold_loc = hand_local(X[hold_set])
            z = float(X[:, 2].min() - TOP); zmin_hold = z if zmin_hold is None else min(zmin_hold, z)
            if z < CS.RULE["clear_mm"]/1000 or any(c_[0] in twins for c_ in tc): clear = False
            pens.append(max(0.0, pen))
        if (k + 1) % (10*every) == 0:
            trace.append((round(t, 2), len(hc), round(fsum, 2), len(vin), round(1000*float(X[:, 2].min() - TOP), 1), round(1000*rise, 1), round(1000*pen, 2),
                          None if att is None else att.last.get("eng")))
            if verbose: print(trace[-1], att.last if att else "", flush=True)
    X = d.flexvert_xpos[vadr:vadr + nv_]; full = T_end >= T4 - 1e-9
    slip = None if hold_set is None or bad else float(np.linalg.norm(hand_local(X[hold_set]) - hold_loc, axis=1).mean())
    extr = None if ref_set is None or bad else float(np.linalg.norm(hand_local(X[ref_set]) - ref_loc, axis=1).mean())
    dropped = not (full and bad is None and clear and zmin_hold is not None and hc_end > 0)
    out.update(blowup_t=bad, dropped=dropped, held_contact=bool(full and started and not lost and bad is None), clear=bool(full and clear and bad is None),
               zmin_hold_mm=None if zmin_hold is None else round(1000*zmin_hold, 1), slip_hold_mm=None if slip is None else round(1000*slip, 2),
               extrusion_mm=None if extr is None else round(1000*extr, 2), pen_max_mm=round(1000*max(pens), 2) if pens else None,
               pen_p95_mm=round(1000*float(np.percentile(pens, 95)), 2) if pens else None, strain_peak=round(max(strain), 4) if strain else None, compression_peak=round(comp_max, 4),
               strain_sustained_s=round(sustained(strain, dt=P["sample"]), 3) if strain else None, fn_squeeze=fn_sq, hand_contacts_end=hc_end,
               wall_s=round(time.time() - t0w, 1), trace=trace)
    if att is not None: out["attach_summary"] = att.summary(); out["attach_trace"] = att.trace
    out["holds"], out["fail"] = hook_verdict(out)
    out["state_hash"] = hashlib.sha256(np.concatenate([d.qpos, d.qvel]).tobytes()).hexdigest()[:16]
    return out


def hook_verdict(r):
    """PREREG Step 0 rule (hook rule + sustained strain + penetration + no blow-up)."""
    f = []
    if r.get("blowup_t") is not None: f.append("blowup")
    if r.get("dropped"): f.append("dropped")
    if r.get("strain_sustained_s") is None or r["strain_sustained_s"] >= STRAIN["sustain"] - 1e-9: f.append("strain_sustained")
    if r.get("pen_p95_mm") is None or r["pen_p95_mm"] > 3.0: f.append("pen_p95")
    if r.get("pen_max_mm") is None or r["pen_max_mm"] > 6.0: f.append("pen_max")
    return (not f), f


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k/n; den = 1 + z*z/n; c = (p + z*z/(2*n))/den; h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/den
    return (round(float(max(0.0, c - h)), 3), round(float(min(1.0, c + h)), 3))


def pool_map(fn, jobs, workers=4):
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers, maxtasksperchild=1) as pool: return list(pool.imap_unordered(fn, jobs))


def _probe_job(a):
    sub, grasp, seed, rho, dt, attach = a; fn = os.path.join(RES, sub, f"{grasp}_att{int(attach)}_s{seed}_rho{rho:.2f}_dt{dt}.json")
    if os.path.exists(fn): return json.load(open(fn))
    try: r = probe2(grasp, seed, rho, dt, attach=attach)
    except Exception:
        import traceback; r = dict(grasp=grasp, seed=seed, density=rho, dt=dt, attach=attach, error=traceback.format_exc(), holds=False, fail=["error"])
    if attach: r["declaration"] = DECLARATION
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float)
    print(sub, grasp, seed, rho, dt, attach, "HOLDS" if r.get("holds") else r.get("fail"), r.get("wall_s"), flush=True); return r


def probe_summary(sub):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, sub, "*.json")))]; rows = []
    for key in sorted({(r["grasp"], r.get("attach", False)) for r in R}):
        for dt in (0.001, 0.0005):
            S = [r for r in R if (r["grasp"], r.get("attach", False)) == key and r["dt"] == dt]
            if not S: continue
            k = sum(bool(r.get("holds")) for r in S)
            rng = lambda q: (lambda v: (round(min(v), 3), round(max(v), 3)) if v else None)([r[q] for r in S if r.get(q) is not None])
            fails = {}
            for r in S:
                for f in r.get("fail", []): fails[f] = fails.get(f, 0) + 1
            row = dict(grasp=key[0], attach=key[1], dt=dt, n=len(S), holds=k, wilson=wilson(k, len(S)), aloft=sum(not r.get("dropped", True) for r in S),
                       contact_kept=sum(bool(r.get("held_contact")) for r in S), slip_hold_mm=rng("slip_hold_mm"), extrusion_mm=rng("extrusion_mm"),
                       zmin_hold_mm=rng("zmin_hold_mm"), pen_max_mm=rng("pen_max_mm"), strain_peak=rng("strain_peak"), strain_sustained_s=rng("strain_sustained_s"),
                       fn_squeeze=rng("fn_squeeze"), fails=fails)
            A = [r["attach_summary"] for r in S if r.get("attach_summary")]
            if A and key[1]:
                row.update(engaged=sum(a["n_engage"] > 0 for a in A), engaged_end=sum(a["engaged_at_end"] for a in A),
                           weld_F_max_N=max(a["weld_F_max_N"] for a in A), weld_Ft_max_N=max(a["weld_Ft_max_N"] for a in A),
                           load_over_cap_max=max(a["weld_load_over_friction_cap_max"] for a in A),
                           N_req=(min(a["N_req"] or 0 for a in A), max(a["N_req"] or 0 for a in A)), releases=sorted({w for a in A for w in a["release_reasons"]}))
            rows.append(row)
    return rows


def probe_table(rows, title):
    L_ = [f"### {title}", "", "| grasp | attach | dt | holds | Wilson 95% | aloft | contact kept | slip hold mm | extrusion mm | lowest vertex mm | pen max mm | strain peak | longest >10% run s | squeeze N | failures | attachment |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        at = "" if "engaged" not in x else f"engaged {x['engaged']}/{x['n']}, at end {x['engaged_end']}; weld |F| max {x['weld_F_max_N']} N, tangential {x['weld_Ft_max_N']} N, load/cap max {x['load_over_cap_max']}; N_req {x['N_req']}; releases {x['releases']}"
        L_.append(f"| {x['grasp']} | {int(x['attach'])} | {x['dt']*1000:g} ms | {x['holds']}/{x['n']} | {x['wilson']} | {x['aloft']} | {x['contact_kept']} | {x['slip_hold_mm']} | {x['extrusion_mm']} | "
                  f"{x['zmin_hold_mm']} | {x['pen_max_mm']} | {x['strain_peak']} | {x['strain_sustained_s']} | {x['fn_squeeze']} | {', '.join(f'{k} {v}' for k, v in sorted(x['fails'].items()))} | {at} |")
    return "\n".join(L_) + "\n"


# ------------------------------------------------------------------------------------------------ Step 2: S2 v2 gather + attachment
# FIX (declared before dev, PREREG Step 2): the S2 v2 defect "approach waypoint hits the shoulder on close-in whole-body plans".
# The plan-time arm-body clearance (5 mm, checked at 3 points per path segment) passed while execution put the thumb / middle
# finger / shoulder into the torso, hip or shoulder (dev self-contact in 9 of 20 default trials; all during the approach,
# t 5.4-10.5 s). v1 of the fix (30 mm everywhere) made every dev seed unreachable: the REST posture itself (arm hanging by
# the hip) is within 30 mm of the body (fix_check/plan_check_dev_fix_v1_30mm_everywhere.log, seeds 0-3). v2 (frozen): the
# original checks stay; in addition, once the hand has left the rest region (wrist at or above the lifted-rest via height
# minus 2 cm, the first approach waypoint above the table), every approach and descent point (8 per segment) must keep
# 30 mm arm-body clearance. Nothing else in the strategy changes.
FIX = dict(clear_body=0.030, path_n=8, leave_dz=0.02)
_PATCHED = {}


def install(fix=True, P_att=None):
    """Patch (in this process) laundry_world.transplant (adds the slot pool to models carrying a flexcomp) and, if fix,
    cloth_acquire2's planner clearance (FIX). Idempotent."""
    from engine import laundry_world as L, cloth_acquire2 as C2
    if "transplant" not in _PATCHED:
        orig = L.transplant; _PATCHED["transplant"] = orig
        def transplant(S, world_xml, top_xml="", solver=None):
            if "<flexcomp" in world_xml: top_xml = top_xml + slot_xml(ATT["n_slots"], "right_hand_index_1_link", "cloth_0", P=P_att)
            return orig(S, world_xml, top_xml, solver)
        L.transplant = transplant
    if fix and "planner" not in _PATCHED:
        _PATCHED["planner"] = C2.Planner; base = C2.Planner
        class PlannerFix(base):
            def _check(self, plan, fs, qf):
                res = base._check(self, plan, fs, qf)
                if not res: return None
                z_up = self.lift_rest(plan["approach"][0])[0][2] - FIX["leave_dz"]; mn = np.inf; left = False
                for path, f_ in ((plan["approach"], fs), (plan["descent"], lambda s_: qf)):
                    Pp, sv = C2._clean_path(path)
                    pts = [(Pp[0], sv[0])] if len(Pp) == 1 else [(Pp[k] + f*(Pp[k + 1] - Pp[k]), sv[k] + f*(sv[k + 1] - sv[k]))
                                                                 for k in range(len(Pp) - 1) for f in np.linspace(0, 1, FIX["path_n"] + 1)]
                    for q, sp in pts:
                        cb = self.clear(q, f_(sp))[0]
                        if not left and self.dk.xpos[self.hb][2] >= z_up: left = True
                        if left: mn = min(mn, cb)
                plan["clear_body_after_rest_mm"] = round(1000*mn, 1) if np.isfinite(mn) else None
                if np.isfinite(mn) and mn < FIX["clear_body"]:
                    self.log.append(("fix_clear", plan["mode"], plan["clear_body_after_rest_mm"])); return None
                return res
        C2.Planner = PlannerFix


class _Hook:
    def __init__(self, enabled=True, P_att=None):
        self.att = None; self.enabled = enabled; self.P_att = P_att; self.k = 0; self.every = None
    def step(self, m, d):
        if self.att is None or self.att.m is not m:
            self.att = Attachment(m, 0, P=self.P_att, enabled=self.enabled); self.k = 0; self.every = max(1, int(round(ATT["eval_dt"]/m.opt.timestep)))
        if self.k % self.every == 0: self.att.update(m, d)
        self.att.record_strain(m, d); self.k += 1; mujoco.mj_step(m, d)


class _MjProxy:
    """Stands in for the mujoco module inside cloth_acquire2 for one trial: every attribute is mujoco's, except mj_step, which
    runs the attachment update first."""
    def __init__(self, hook): self._hook = hook
    def __getattr__(self, n): return getattr(mujoco, n)
    def mj_step(self, m, d): self._hook.step(m, d)


DEV_SEEDS = list(range(10)); SEALED_SEEDS = list(range(300, 320)); SEALED_DRAW_SEED = 20261031; DTS = (0.001, 0.0005); SOFTNESS = "default"
CODE_FILES = ("src/engine/cloth_attach.py",)


def sealed_draws():
    """Frozen draw for seeds 300-319 (new draw seed), the same classes as cloth_acquire2.sealed_draws: size x0.7-1.3, areal
    density 0.15-0.40, bending x0.5-2, doubled over on a quarter, cloth friction 0.6-1.0, solref x0.8-1.25, radius x0.75-1.25."""
    rng = np.random.default_rng(SEALED_DRAW_SEED); out = []
    for s in SEALED_SEEDS:
        out.append(dict(seed=s, variant=dict(size=round(float(rng.uniform(0.7, 1.3)), 3), areal_density=round(float(rng.uniform(0.15, 0.40)), 3),
                                             bend=round(float(np.exp(rng.uniform(np.log(0.5), np.log(2.0)))), 3), doubled=bool(rng.uniform() < 0.25),
                                             friction=round(float(rng.uniform(0.6, 1.0)), 3), solref=round(float(rng.uniform(0.8, 1.25)), 3),
                                             radius=round(float(rng.uniform(0.75, 1.25)), 3))))
    return out


def code_hashes():
    from engine import cloth_acquire2 as C2
    h = C2.code_hashes()
    for f in CODE_FILES: h[f] = hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()[:16]
    return h


def run_trial(seed, dt, variant=None, tag="", out_dir=None, attach=True, fix=True, verbose=False, plan_only=False):
    """One S2 v2 gather trial (cloth_acquire2.run_one, unchanged, default softness) with the attachment. Writes run_one's
    JSON plus `attach` (summary), `attach_trace`, `declaration`, `fix`."""
    from engine import cloth_acquire2 as C2
    install(fix); hook = _Hook(enabled=attach); C2.mujoco = _MjProxy(hook)
    try: flat = C2.run_one(seed, dt, SOFTNESS, variant=variant, tag=tag, out_dir=out_dir, verbose=verbose, record=False, plan_only=plan_only)
    finally: C2.mujoco = mujoco
    A = hook.att.summary() if hook.att else None
    if out_dir:
        fn = os.path.join(out_dir, f"{tag}.json"); R = json.load(open(fn))
        R.update(attach=A, attach_trace=hook.att.trace if hook.att else None, declaration=DECLARATION if attach else None,
                 fix=dict(FIX) if fix else None, ATT=ATT, attach_code=code_hashes())
        json.dump(R, open(fn, "w"), indent=1, default=float)
    return flat, A


def _trial_job(a):
    seed, dt, variant, tag, od = a; fn = os.path.join(od, f"{tag}.json")
    if os.path.exists(fn): return json.load(open(fn))
    try: run_trial(seed, dt, variant, tag, od)
    except Exception:
        import traceback; os.makedirs(od, exist_ok=True)
        json.dump(dict(flat=dict(seed=seed, dt=dt, passed=0, fail_code=12), fail="setup", error=traceback.format_exc(), variant=variant or {}, tag=tag), open(fn, "w"), indent=1)
    R = json.load(open(fn)); print("DONE", tag, R.get("fail"), round(R["flat"].get("wall_s", 0)), time.strftime("%H:%M:%S"), flush=True); return R


def set_jobs(name, sv):
    od = os.path.join(RES, name); return [(s, dt, v, f"s{s}_dt{dt}", od) for s, v in sv for dt in DTS]


def run_set(jobs, workers):
    from engine import cloth_acquire2 as C2
    for (s, dt, v, tag, od) in jobs: C2.crumple(s, v)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex: return list(ex.map(_trial_job, jobs))


def mechanism(R):
    """Reporting label (the verdict is run_one's fail_code)."""
    fl = R["flat"]; f = R.get("fail", ""); A = R.get("attach") or {}
    if f in ("no_gather", "no_reachable_gather", "setup", "nan"): return f
    if f == "pass": return "pass"
    fell = (fl.get("tilt_dev_rad") or 0) > 0.35 or bool(fl.get("nonfoot"))
    strong = (fl.get("closed_fn") or 0) >= 1.0 and (fl.get("closed_n_hand") or 0) >= 10
    met = (A.get("n_engage") or 0) > 0
    if fell and not met: return "robot_fall_before_grasp"
    if not met: return "capture_condition_never_met" + ("" if not strong else " (strong capture)")
    if f in ("lost_in_lift", "lost_in_carry", "lost_in_hold"): return f"engaged_then_{f} (release: {','.join(A.get('release_reasons') or []) or 'none'})"
    return {"robot_gate": "engaged; robot gate failed", "slip": "engaged; slip >= 5 mm", "touches_table_or_floor": "engaged; garment touches table/floor",
            "lift_short": "engaged; lift short", "not_captured": "engaged; not captured at close"}.get(f, f"engaged; {f}")


def summarize(name):
    from engine import cloth_acquire2 as C2
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, name, "s*.json")))]; rows = []
    for dt in DTS:
        S = [r for r in R if abs(r["flat"]["dt"] - dt) < 1e-12]
        if not S: continue
        k = sum(r.get("fail") == "pass" for r in S); n = len(S)
        strong = [((r["flat"].get("closed_fn") or 0) >= 1.0 and (r["flat"].get("closed_n_hand") or 0) >= 10) for r in S]
        met = [((r.get("attach") or {}).get("n_engage") or 0) > 0 for r in S]
        mech = {}
        for r in S: mech[mechanism(r)] = mech.get(mechanism(r), 0) + 1
        A = [r["attach"] for r in S if r.get("attach") and r["attach"]["n_engage"]]
        rows.append(dict(dt=dt, n=n, passes=k, wilson=wilson(k, n), strong_capture=sum(strong), cond_met=sum(met),
                         strong_and_met=sum(a and b for a, b in zip(strong, met)), strong_not_met=sum(a and not b for a, b in zip(strong, met)),
                         met_not_strong=sum(b and not a for a, b in zip(strong, met)),
                         engaged_at_end=sum(bool((r.get("attach") or {}).get("engaged_at_end")) for r in S),
                         weld_F_max_N=max([a["weld_F_max_N"] for a in A], default=None), weld_Ft_max_N=max([a["weld_Ft_max_N"] for a in A], default=None),
                         load_over_cap_max=max([a["weld_load_over_friction_cap_max"] for a in A], default=None),
                         N_req_range=(min([a["N_req"] for a in A], default=None), max([a["N_req"] for a in A], default=None)),
                         strain_fail=sum(bool((r.get("attach") or {}).get("strain_fail")) for r in S),
                         self_contact=sum(bool(r["flat"].get("self_contact")) for r in S), robot_ok=sum(bool(r["flat"].get("robot_ok")) for r in S),
                         mechanisms=mech))
    per = []
    for r in R:
        fl = r["flat"]; A = r.get("attach") or {}
        per.append(dict(tag=r.get("tag"), fail=r.get("fail"), mech=mechanism(r), closed_fn=fl.get("closed_fn"), closed_n_hand=fl.get("closed_n_hand"),
                        n_engage=A.get("n_engage"), t_first_met=A.get("t_first_met"), engaged_end=A.get("engaged_at_end"), n_weld=A.get("n_weld_first"),
                        N_req=A.get("N_req"), weld_F_max=A.get("weld_F_max_N"), load_cap=A.get("weld_load_over_friction_cap_max"), releases=A.get("release_reasons"),
                        rise_mm=fl.get("grasp_rise_lift_mm"), slip_mm=fl.get("slip_mean_mm"), strain_peak=A.get("strain_peak"), strain_sus=A.get("strain_sustained_s"),
                        self_contact=fl.get("self_contact"), robot_ok=fl.get("robot_ok"), wall_s=fl.get("wall_s"), variant=r.get("variant")))
    S = dict(name=name, rows=rows, per_trial=per, n=len(R)); json.dump(S, open(os.path.join(RES, f"summary_{name}.json"), "w"), indent=1, default=float)
    return S


def set_md(S):
    L_ = [f"### {S['name']} ({S['n']} trials)", "", "| dt | passes | Wilson 95% | strong capture | condition met | strong & met | strong, never met | met, not strong | engaged at end | weld |F| max N | weld tangential max N | load / friction cap max | N_req N | sustained strain fails | self-contact | robot ok |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in S["rows"]:
        L_.append(f"| {x['dt']*1000:g} ms | {x['passes']}/{x['n']} | {x['wilson']} | {x['strong_capture']} | {x['cond_met']} | {x['strong_and_met']} | {x['strong_not_met']} | {x['met_not_strong']} | "
                  f"{x['engaged_at_end']} | {x['weld_F_max_N']} | {x['weld_Ft_max_N']} | {x['load_over_cap_max']} | {x['N_req_range']} | {x['strain_fail']} | {x['self_contact']} | {x['robot_ok']} |")
    L_ += ["", "Mechanisms per dt: " + "; ".join(f"{x['dt']*1000:g} ms: " + ", ".join(f"{k} {v}" for k, v in sorted(x["mechanisms"].items())) for x in S["rows"]), "",
           "| trial | verdict | mechanism | squeeze at close N | hand contacts | engagements | first met s | engaged at end | welded | N_req N | weld max N | load/cap | releases | rise at lift end mm | slip mm | strain peak | >10% run s | self-contact | robot ok | wall s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(S["per_trial"], key=lambda p: p["tag"] or ""):
        f = lambda v, n=2: "" if v is None else (round(v, n) if isinstance(v, float) else v)
        L_.append(f"| {p['tag']} | {p['fail']} | {p['mech']} | {f(p['closed_fn'])} | {p['closed_n_hand']} | {p['n_engage']} | {f(p['t_first_met'])} | {p['engaged_end']} | {p['n_weld']} | {f(p['N_req'])} | "
                  f"{f(p['weld_F_max'])} | {f(p['load_cap'])} | {','.join(p['releases'] or [])} | {f(p['rise_mm'], 0)} | {f(p['slip_mm'])} | {f(p['strain_peak'])} | {f(p['strain_sus'])} | {p['self_contact']} | {p['robot_ok']} | {f(p['wall_s'], 0)} |")
    return "\n".join(L_) + "\n"


def plan_check(seed, fix=True, variant=None):
    """Planner only (run_one with plan_only): the chosen plan's mode and clearances, with or without FIX."""
    from engine import cloth_acquire2 as C2
    if fix: install(True)
    od = os.path.join(RES, "fix_check", "plans"); tag = f"s{seed}_fix{int(fix)}"
    flat = C2.run_one(seed, 0.001, SOFTNESS, variant=variant, verbose=False, plan_only=True, out_dir=od, tag=tag)
    R = json.load(open(os.path.join(od, tag + ".json")))
    return dict({k: flat.get(k) for k in ("seed", "fail_code", "reach_s1", "n_tried", "n_s1", "clear_body_mm", "clear_arm_table_mm", "clear_hand_table_grasp_mm", "pose_x", "pose_y", "pose_aperture_mm", "site_index")},
                clear_body_after_rest_mm=R["reach"].get("clear_body_after_rest_mm"), plan_log_tail=R["plan_log"][-6:])


def main(a):
    if a[0] == "hook_battery":
        w = int(a[1]) if len(a) > 1 else 4
        jobs = [("step0", gr, s, rho, dt, False) for dt in (0.0005, 0.001) for gr in ("hook_mid", "hook_clamp") for rho in (0.20, 0.40) for s in (0, 1, 2, 3)]
        pool_map(_probe_job, jobs, w); rows = probe_summary("step0"); md = probe_table(rows, "Step 0: balanced hook battery (amended hook and strain rules)")
        passes = {gr: all(x["holds"] == x["n"] == 8 for x in rows if x["grasp"] == gr) and len([x for x in rows if x["grasp"] == gr]) == 2 for gr in ("hook_mid", "hook_clamp")}
        md += f"\ngrasp passes (8/8 at both dt): {passes}\n"; open(os.path.join(RES, "step0_summary.md"), "w").write(md); print(md)
        json.dump(dict(rows=rows, passes=passes), open(os.path.join(RES, "step0_summary.json"), "w"), indent=1, default=float)
    elif a[0] == "probe":
        gr, s, rho, dt = a[1], int(a[2]), float(a[3]), float(a[4]); at = bool(int(a[5])) if len(a) > 5 else False
        r = probe2(gr, s, rho, dt, attach=at, verbose=True); os.makedirs(os.path.join(RES, "scratch"), exist_ok=True)
        json.dump(r, open(os.path.join(RES, "scratch", f"probe_{gr}_att{int(at)}_s{s}_rho{rho:.2f}_dt{dt}.json"), "w"), indent=1, default=float)
        print({k: v for k, v in r.items() if k not in ("trace", "attach_trace")})
    elif a[0] == "attach_battery":
        w = int(a[1]) if len(a) > 1 else 4
        sub = a[2] if len(a) > 2 else "step1_v2"; ats = (True, False) if sub == "step1" else (True,)
        jobs = [(sub, "pinch", s, rho, dt, at) for dt in (0.0005, 0.001) for at in ats for rho in (0.20, 0.40) for s in (0, 1, 2, 3)]
        pool_map(_probe_job, jobs, w); rows = probe_summary(sub); md = probe_table(rows, f"Step 1 ({sub}): cloth-only pinch (trap geometry)")
        open(os.path.join(RES, f"{sub}_summary.md"), "w").write(md); print(md)
    elif a[0] == "plan_check":
        s = int(a[1]); fx = bool(int(a[2])) if len(a) > 2 else True; print(json.dumps(plan_check(s, fx)))
    elif a[0] == "one":
        s, dt = int(a[1]), float(a[2]); tag = a[3] if len(a) > 3 else f"s{s}_dt{dt}"
        flat, A = run_trial(s, dt, None, tag, os.path.join(RES, "scratch"), verbose=True); print(json.dumps({k: v for k, v in A.items() if k != "events"}, default=float))
    elif a[0] == "dev":
        w = int(a[1]) if len(a) > 1 else 4; nm = a[2] if len(a) > 2 else "dev_v2"
        run_set(set_jobs(nm, [(s, None) for s in DEV_SEEDS]), w); S = summarize(nm)
        open(os.path.join(RES, f"table_{nm}.md"), "w").write(set_md(S)); print(set_md(S))
    elif a[0] == "sealed":
        w = int(a[1]) if len(a) > 1 else 4; man = os.path.join(RES, "sealed", "manifest.json")
        if os.path.exists(man): print("REFUSED: the sealed set has already been run once:", man); return
        os.makedirs(os.path.dirname(man), exist_ok=True)
        json.dump(dict(started=time.strftime("%Y-%m-%dT%H:%M:%S"), draws=sealed_draws(), code=code_hashes(), FIX=FIX, ATT=ATT, declaration=DECLARATION), open(man, "w"), indent=1)
        run_set(set_jobs("sealed", [(x["seed"], x["variant"]) for x in sealed_draws()]), w); S = summarize("sealed")
        open(os.path.join(RES, "table_sealed.md"), "w").write(set_md(S)); print(set_md(S))
    elif a[0] == "summary":
        for nm in ("dev", "dev_v2", "sealed"):
            if glob.glob(os.path.join(RES, nm, "s*.json")):
                S = summarize(nm); open(os.path.join(RES, f"table_{nm}.md"), "w").write(set_md(S)); print(set_md(S))


if __name__ == "__main__":
    main(sys.argv[1:])
