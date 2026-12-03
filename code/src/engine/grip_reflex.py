"""GRIP-LOAD COUPLING REFLEX (H-B, 2026-10-21). One implementation shared by every Dex3 grasp task (H2 pinch/tripod, H2
disc edge pinch, H3 peg, H4 pen). Principle from human motor control (grip force rises in proportion to load force with a
safety margin, and steps up on incipient slip); NO human data: every constant below is derived from the robot/contact spec.

Sensing (tactile channel, every 2 ms control tick): MuJoCo contact forces at every hand-object contact (normal N, tangential
F_t, torsional moment tau for the condim-4 pad contract) and the slip speed (relative tangential velocity of the two
material points at the contact, from the body Jacobians).

Law (per tick):
  r_i      = sqrt((F_t,i / mu_est)^2 + (tau_i / mu_tors)^2) / N_i          friction-cone utilisation of contact i
  G_load   = K * G_now * max_i r_i                                          (= K |F_t| / mu_est for one opposing pair)
  G_base   = K * m_spec * g / (2 mu_spec)                                   static hold of the declared object mass
  micro-slip (any load-bearing contact slides faster than V_SLIP, 5 ms tactile filter):
             mu_est, mu_tors <- x min(1, r at the sliding contact)          (friction re-estimate: a sliding contact is on the cone)
             G_floor <- max(G_floor, K * G_now)                             (fast step-up, latched until release)
  G_cmd    = max(G_base, G_load, G_floor), sensed through the 5 ms tactile filter
  G_max    = grip force at the declared finger ratings through the pad Jacobians at the live contacts
             (per digit: min_j rating_j / |J_j . n|; finger side = sum over its digits; G_max = min(thumb side, finger side))
  torque   per finger joint j of a digit in contact: limit_j = min(rating_j, fl_j + |bias_j| + |J_j . n| G_digit)
             (J_j . n: pad Jacobian column along the contact normal; G_digit = G_cmd / digits on that side; fl_j = the
             stock joint frictionloss 0.3 N m that the closing motor must overcome; bias_j = gravity/Coriolis torque the
             joint holds). Joints of digits not in contact (and thumb_0 abduction) keep the task's own limit. Through the
             10 ms actuator lag. The stock position servo is driven past contact, so its torque saturates at that limit:
             the limit IS the grip command (current-limited squeeze). [smoke fix 2026-10-21: the first version mapped
             G_cmd to one scalar fraction of the ratings and ignored the 0.3 N m joint frictionloss, so at G_base the
             finger torque fell inside the friction band and the force map was meaningless. Smoke fix 2: the slip speed now
             passes the same 5 ms tactile filter as the force channel (per digit); unfiltered, a single-tick closing transient
             at engagement read as slip and set mu_est to the static F_t/N 0.15, latching the grip at rating. Smoke fix 3: the
             friction re-estimate uses the full condim-4 cone (sliding + torsion): at a sliding contact the utilisation r
             computed with the current estimates must be 1, so both coefficients scale by r; F_t/N alone read a
             torsion-dominated slip in H4 (r 0.96) as mu 0.14.]
Gains from the spec: T_LOOP = tick 2 ms + tactile filter 5 ms + actuator lag 10 ms = 17 ms; the load on the held object can
change at the arm servo bandwidth (OMEGA_ARM 120 rad/s), so the grip commanded one loop ago must still hold a load grown by
(1 + OMEGA_ARM T_LOOP): K = 3.04. V_SLIP = 0.1 mm tactile displacement resolution per loop delay = 5.9 mm/s.
mu_spec / mu_tors = the fingertip contract (precision_pinch.CONTACT). m_spec = the task's declared object mass (the
perturbed true mass is unknown to the controller).
Engagement: the task passes engaged=True once its closing trajectory is complete (fingers commanded closed) and False when it
opens the hand; before the first tick with load-bearing contact on BOTH sides the task's closing torque (its own frac) acts.
GRIP_LAW=v2 (F2, 2026-10-21): the creep-aware law in tick2() (see its docstring; constants from engine/creep_bench.py); GRIP_LAW=v1
(default): the H-B law below, unchanged (tick1).
GRIP_REFLEX=1: active (arm B). GRIP_REFLEX=0 (default): monitor only, the same sensing and diagnostics without actuating
(arm A = the body-derived construction unchanged; bit-identical physics: the monitor only reads d)."""
import os
import numpy as np, mujoco
from engine import precision_pinch as PP

MU_SPEC = float(PP.CONTACT["friction"][0]); MU_TORS = float(PP.CONTACT["friction"][1])
T_TICK = 0.002; T_SENSE = 0.005; LAG = PP.LAG
T_LOOP = T_TICK + T_SENSE + LAG
K_SAFETY = 1.0 + PP.OMEGA_ARM*T_LOOP
DX_RES = 1e-4
V_SLIP = DX_RES/T_LOOP
N_MIN = 0.02            # N: a contact counts as load-bearing above this normal force (tactile threshold)
T_LOSS = 0.02           # s: one side without load-bearing contact this long after engagement = grasp lost (pop-out)
# ---- F2 creep-aware law (GRIP_LAW=v2), constants from the contract + the creep bench (engine/creep_bench.py, results/hands/F2_creep_aware_slip)
LAW = os.environ.get("GRIP_LAW", "v1")
CONDIM = int(PP.CONTACT["condim"])
STICK = 1.0/(CONDIM - 1)  # stick limit of the pyramidal + noslip contract: F_t/N <= mu/(condim-1) (bench: onset 0.267-0.28 at mu 0.8,
                          # 0.213-0.22 at 0.64, 0.4 for condim 3; independent of N, object mass, dt). Above it: steady creep, no runaway.
V_CAP = 0.041             # m/s: largest steady creep speed on the bench (any N, mass, dt); above it the contact runs away (gross slip)
L_TORS = MU_TORS/MU_SPEC  # m: torsion-to-sliding length (cone units) for the internal/external decomposition


class GripReflex:
    def __init__(self, m, obj_bodies, mass, frac0, fa, fj, active=None):
        self.active = (os.environ.get("GRIP_REFLEX", "0") == "1") if active is None else bool(active)
        self.obj = set(int(b) for b in obj_bodies); self.frac0 = float(frac0)
        nm = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        from engine import precision_pinch as PP      # hand side (PINCH_SIDE)
        self.hand = {b for b in range(m.nbody) if nm(b).startswith(PP.HAND)}
        self.thumb = {b for b in self.hand if "thumb" in nm(b)}
        # per finger joint (except thumb_0 abduction): actuator, dof, declared rating, stock frictionloss, the task's own limit
        self.J = {}
        for n, a in zip(fj, fa):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n); dof = int(m.jnt_dofadr[j]); r = float(m.jnt_actfrcrange[j][1])
            if n != PP.side("right_hand_thumb_0_joint"):
                self.J[dof] = dict(a=int(a), r=r, fl=float(m.dof_frictionloss[dof]), base=float(m.actuator_forcerange[a][1]))
        for v in self.J.values(): v["cmd"] = v["base"]; v["f"] = v["base"]
        self.rating = {dof: v["r"] for dof, v in self.J.items()}
        self.chain = {}                                   # hand body -> finger dofs on its chain to the palm
        for b in self.hand:
            ch = []; bb = b
            while bb > 0 and bb in self.hand:
                for j in range(m.body_jntadr[bb], m.body_jntadr[bb] + m.body_jntnum[bb]):
                    if int(m.jnt_dofadr[j]) in self.J: ch.append(int(m.jnt_dofadr[j]))
                bb = int(m.body_parentid[bb])
            self.chain[b] = ch
        self.G_base = K_SAFETY*float(mass)*PP.G/(2*MU_SPEC); self.G_base_mass = float(mass)
        self.mu_est = MU_SPEC; self.G_floor = 0.0; self.Gf = None; self.G_max = None; self.frac_cmd = self.frac0
        self.engaged_once = False; self.on = False; self.alpha = T_TICK/(T_SENSE + T_TICK)
        self.jo = np.zeros((3, m.nv)); self.jh = np.zeros((3, m.nv)); self.fv = np.zeros(6)
        self.st = dict(ticks_on=0, G_sum=0.0, G_now_max=0.0, G_cmd_max=0.0, frac_sum=0.0, frac_max=0.0, frac_min=1.0, load_max=0.0, util_max=0.0,
                       slip_ticks=0, slip_events=0, v_slip_max=0.0, mu_est_min=MU_SPEC, at_rating_ticks=0, loss=None, t_on=None)
        self.win = []; self.side_gap = 0.0; self.prev_slip = False; self.trace = []; self.digits = {}; self.vs = {}

    def _sense(self, m, d):
        """Load-bearing hand-object contacts: list of (N, F_t, tau, slip speed, thumb?, body, normal, Jacobian columns)."""
        out = []; qv = d.qvel
        for ci in range(d.ncon):
            c = d.contact[ci]; b1 = int(m.geom_bodyid[c.geom1]); b2 = int(m.geom_bodyid[c.geom2])
            if b1 in self.obj and b2 in self.hand: ob, hb, sgn = b1, b2, -1.0
            elif b2 in self.obj and b1 in self.hand: ob, hb, sgn = b2, b1, 1.0
            else: continue
            mujoco.mj_contactForce(m, d, ci, self.fv); N = float(self.fv[0])
            if N < N_MIN: continue
            Ft = float(np.hypot(self.fv[1], self.fv[2])); tau = abs(float(self.fv[3])) if c.dim >= 4 else 0.0
            n = sgn*np.array(c.frame[:3])                 # contact normal pointing from the hand into the object
            mujoco.mj_jac(m, d, self.jo, None, c.pos, ob); mujoco.mj_jac(m, d, self.jh, None, c.pos, hb)
            vr = (self.jo - self.jh) @ qv; vt = vr - (vr @ n)*n
            cols = {dof: abs(float(self.jh[:, dof] @ n)) for dof in self.chain.get(hb, [])}
            out.append((N, Ft, tau, float(np.linalg.norm(vt)), hb in self.thumb, hb, n, cols))
        return out

    def _sense2(self, m, d):
        """v2 sensing: per load-bearing hand-object contact a dict with N, total cone ratio r (sliding-equivalent), slip velocity
        vector, friction-force vector, position, normal, torsion, body, side, Jacobian columns."""
        out = []; qv = d.qvel
        for ci in range(d.ncon):
            c = d.contact[ci]; b1 = int(m.geom_bodyid[c.geom1]); b2 = int(m.geom_bodyid[c.geom2])
            if b1 in self.obj and b2 in self.hand: ob, hb, sgn = b1, b2, -1.0
            elif b2 in self.obj and b1 in self.hand: ob, hb, sgn = b2, b1, 1.0
            else: continue
            mujoco.mj_contactForce(m, d, ci, self.fv); N = float(self.fv[0])
            if N < N_MIN: continue
            fr = np.array(c.frame).reshape(3, 3); n = sgn*fr[0]; F = sgn*(fr.T @ self.fv[:3]); Ftv = F - (F @ n)*n     # force ON the object
            tau = float(self.fv[3]) if c.dim >= 4 else 0.0
            mujoco.mj_jac(m, d, self.jo, None, c.pos, ob); mujoco.mj_jac(m, d, self.jh, None, c.pos, hb)
            vr = (self.jo - self.jh) @ qv; vt = vr - (vr @ n)*n
            cols = {dof: abs(float(self.jh[:, dof] @ n)) for dof in self.chain.get(hb, [])}
            r = float(np.hypot(np.linalg.norm(Ftv), tau/L_TORS))/N
            out.append(dict(N=N, F=F, Ft=Ftv, tau=tau, r=r, vt=vt, v=float(np.linalg.norm(vt)), p=np.array(c.pos), n=n, b=hb, T=hb in self.thumb, cols=cols))
        return out

    def _external(self, C, com):
        """Split each contact force into the part that carries the net hand->object wrench (normal-force-weighted min-norm grasp-map
        solution [smoke fix 2: the unweighted min-norm loaded near-zero-N contacts, external ratio up to 3.2 > the total 0.8], soft-finger
        contacts: 3 force + 1 torsion each, torsion in cone units L_TORS) and the internal (squeeze) remainder. Returns the external
        cone ratio per contact: |external tangential (+ torsion)| / N."""
        n_ = len(C); G = np.zeros((6, 4*n_)); x = np.zeros(4*n_)
        for i, c in enumerate(C):
            rr = c["p"] - com; G[:3, 4*i:4*i + 3] = np.eye(3)
            G[3:, 4*i:4*i + 3] = np.array([[0, -rr[2], rr[1]], [rr[2], 0, -rr[0]], [-rr[1], rr[0], 0]]); G[3:, 4*i + 3] = L_TORS*c["n"]
            x[4*i:4*i + 3] = c["F"]; x[4*i + 3] = c["tau"]/L_TORS
        sw = np.repeat(np.sqrt([c["N"] for c in C]), 4)                 # weighted min-norm: sum |x_i|^2 / N_i (load shared by normal force)
        xe = sw*(np.linalg.pinv(G*sw) @ (G @ x)); out = []
        for i, c in enumerate(C):
            fe = xe[4*i:4*i + 3]; fte = fe - (fe @ c["n"])*c["n"]
            out.append(float(np.hypot(np.linalg.norm(fte), xe[4*i + 3]))/c["N"])
        return out

    def tick(self, m, d, t, engaged):
        if LAW == "v2": return self.tick2(m, d, t, engaged)
        return self.tick1(m, d, t, engaged)

    def tick2(self, m, d, t, engaged):
        """F2 creep-aware law (every 2 ms tick). Differences from v1, all from the contract / bench:
        (1) load signal = EXTERNAL part of each contact force (grasp-map min-norm split; the squeeze's internal tangential load
            removed); (2) the grip keeps every contact inside the contract's STICK limit mu_est/(condim-1), the ratio up to which
            the pyramidal+noslip contact does not creep at all (bench), so G_load = K G_now max_i r_ext,i / (STICK mu_est) and
            G_base = K m g / (2 STICK mu_spec); (3) slip classification per digit (5 ms filtered speed v, its rate a):
              sliding  = v > V_SLIP and the friction force opposes the slip velocity (F_t . v_t <= 0; otherwise kinematic: rolling /
                         contact-point motion, not slip)
              gross    = sliding and (a > OMEGA_ARM v on 2 consecutive ticks [grows faster than any load change at the arm
                         bandwidth can drive creep] or v > V_CAP [above the bench's steady-creep ceiling] or r >= 1 x mu_est [on the cone])
              creep    = sliding and not gross: logged, no action (steady creep below the cone is the contact model, not loss of grip)
            only gross slip steps G_floor up (K G_now, latched) and revises friction: mu_est <- min(mu_est, (condim-1) max r over the
            last T_LOOP at that digit) (creep starts at r = mu/(condim-1), so this is an upper-side estimate that cannot collapse).
        (4) [smoke fix 2026-10-21, before the A/B; evidence results/hands/F2_creep_aware_slip/smoke_nofloor] the per-joint limit never
            falls below the task's own closing limit (frac x rating): v2 is add-only. Without the floor, removing the internal load
            from the signal left G_cmd at G_base after lift (external ratio 0.05-0.13 of the stick limit), the limits fell to the
            0.3 N m frictionloss band (frac 0.25 vs the task's 0.38-0.6) and the pen (nominal and P3, seed 0, 1 ms) left the tripod in
            the shake by normal separation (no slip seen: 0 creep / 0 gross ticks). The squeeze the grasp needs for closure is not a
            friction load; it is the construction's, so the construction sets it."""
        C = self._sense2(m, d)
        sideT = [c for c in C if c["T"]]; sideF = [c for c in C if not c["T"]]
        GT = sum(c["N"] for c in sideT); GF = sum(c["N"] for c in sideF); both = bool(sideT and sideF)
        G_now = 0.5*(GT + GF)
        if not engaged:
            if self.on: self.on = False
            for v in self.J.values(): v["cmd"] = v["base"]
            return
        if not hasattr(self, "v2"):
            self.v2 = dict(af={}, acc_n={}, rhist={}, creep_ticks=0, kin_ticks=0, gross_ticks=0, gross_events=0, gross_why={}, prev_gross=False, r_ext_max=0.0, r_tot_max=0.0)
            self.G_base = K_SAFETY*self.G_base_mass*PP.G/(2*STICK*MU_SPEC)
        X = self.v2
        if both and not self.on and not self.engaged_once:
            self.on = True; self.engaged_once = True; self.st["t_on"] = round(t, 3)
        if not self.on: return
        if both:
            dg = {}
            for c in C:
                cap = min([self.rating[dof]/v for dof, v in c["cols"].items() if v > 1e-6], default=np.inf)
                if c["b"] not in dg or cap < dg[c["b"]][1]: dg[c["b"]] = (c["T"], cap, c["cols"])
            self.digits = dg
            gm = min(sum(x[1] for x in dg.values() if x[0]), sum(x[1] for x in dg.values() if not x[0]))
            if np.isfinite(gm) and gm > 0: self.G_max = gm
        r_ext = self._external(C, d.xipos[next(iter(self.obj))]) if both else [c["r"] for c in C]
        util = max(r_ext, default=0.0)/(STICK*self.mu_est)                  # external load relative to the stick limit
        G_load = K_SAFETY*G_now*util
        # per-digit filtered slip speed and its rate; the fastest contact of each digit represents it
        vs_now = {}; rep = {}
        for c in C:
            if c["v"] >= vs_now.get(c["b"], -1.0): vs_now[c["b"]] = c["v"]; rep[c["b"]] = c
        gross_now = []; why = None
        for b in set(self.vs) | set(vs_now):
            v_old = self.vs.get(b, 0.0); v_new = v_old + self.alpha*(vs_now.get(b, 0.0) - v_old); self.vs[b] = v_new
            a = (v_new - v_old)/T_TICK; c = rep.get(b)
            h = X["rhist"].setdefault(b, []); h.append(c["r"] if c else 0.0); del h[:-int(round(T_LOOP/T_TICK))]
            if c is None or v_new <= V_SLIP: X["acc_n"][b] = 0; continue
            if float(c["Ft"] @ c["vt"]) > 0.0: X["kin_ticks"] += 1; X["acc_n"][b] = 0; continue       # friction not opposing: kinematic
            X["acc_n"][b] = X["acc_n"].get(b, 0) + 1 if a > PP.OMEGA_ARM*v_new else 0
            w = "accel" if X["acc_n"][b] >= 2 else "v_cap" if v_new > V_CAP else "cone" if c["r"] >= self.mu_est else None
            if w: gross_now.append((b, c)); why = w
            else: X["creep_ticks"] += 1
        if gross_now:
            X["gross_ticks"] += 1; X["gross_why"][why] = X["gross_why"].get(why, 0) + 1
            self.st["slip_ticks"] += 1; self.st["v_slip_max"] = max(self.st["v_slip_max"], max(self.vs[b] for b, _ in gross_now))
            if not X["prev_gross"]:
                X["gross_events"] += 1; self.st["slip_events"] += 1
                mu_hat = (CONDIM - 1)*max(max(X["rhist"].get(b, [0.0])) for b, _ in gross_now)
                if mu_hat > 0.05: self.mu_est = min(self.mu_est, mu_hat)
            self.G_floor = max(self.G_floor, K_SAFETY*G_now)
        X["prev_gross"] = bool(gross_now)
        X["r_ext_max"] = max(X["r_ext_max"], max(r_ext, default=0.0)); X["r_tot_max"] = max(X["r_tot_max"], max((c["r"] for c in C), default=0.0))
        G_cmd = max(self.G_base, G_load, self.G_floor)
        if self.G_max: G_cmd = min(G_cmd, self.G_max)
        self.Gf = G_cmd if self.Gf is None else self.Gf + self.alpha*(G_cmd - self.Gf)
        self._torques(d, floor=True)
        load = sum(float(np.linalg.norm(c["Ft"])) for c in C)
        self._diag(t, G_now, load, util, bool(gross_now), both)

    def _torques(self, d, floor=False):
        if self.digits:
            nT = sum(1 for x in self.digits.values() if x[0]); nF = sum(1 for x in self.digits.values() if not x[0])
            tq = {}
            for isT, cap, cols in self.digits.values():
                Gd = self.Gf/max(nT if isT else nF, 1)
                for dof, v in cols.items(): tq[dof] = max(tq.get(dof, 0.0), v*Gd)
            for dof, tj in tq.items():
                J = self.J[dof]; J["cmd"] = min(J["r"], J["fl"] + abs(float(d.qfrc_bias[dof])) + tj)
                if floor: J["cmd"] = max(J["cmd"], J["base"])
            self.frac_cmd = float(np.mean([self.J[dof]["cmd"]/self.J[dof]["r"] for dof in tq]))

    def _diag(self, t, G_now, load, util, slip, both):
        s = self.st; s["ticks_on"] += 1; s["G_sum"] += G_now; s["G_now_max"] = max(s["G_now_max"], G_now); s["G_cmd_max"] = max(s["G_cmd_max"], self.Gf)
        s["frac_sum"] += self.frac_cmd; s["frac_max"] = max(s["frac_max"], self.frac_cmd); s["frac_min"] = min(s["frac_min"], self.frac_cmd)
        s["load_max"] = max(s["load_max"], load); s["util_max"] = max(s["util_max"], util)
        s["mu_est_min"] = min(s["mu_est_min"], self.mu_est); s["at_rating_ticks"] += int(self.Gf >= 0.999*(self.G_max or np.inf))
        self.win.append((t, load, G_now, util)); self.win = self.win[-50:]
        self.side_gap = 0.0 if both else self.side_gap + T_TICK
        if s["loss"] is None and self.side_gap >= T_LOSS:
            w = [x for x in self.win if x[0] <= t - T_LOSS + 1e-9] or self.win
            s["loss"] = dict(t=round(t - T_LOSS, 3), load_max_100ms=round(max(x[1] for x in w), 3), grip_at_peak=round(max(w, key=lambda x: x[1])[2], 3),
                             grip_max_100ms=round(max(x[2] for x in w), 3), util_max_100ms=round(max(x[3] for x in w), 3), frac=round(self.frac_cmd, 3))
        if len(self.trace) < 20000 and int(round(t/T_TICK)) % 5 == 0:
            self.trace.append((round(t, 3), round(G_now, 3), round(load, 3), round(self.frac_cmd, 3), int(bool(slip)), round(util, 3), round(self.Gf, 3)))

    def tick1(self, m, d, t, engaged):
        """Every 2 ms control tick: sense, update the grip command and the per-joint torque-limit commands."""
        C = self._sense(m, d)
        sideT = [c for c in C if c[4]]; sideF = [c for c in C if not c[4]]
        GT = sum(c[0] for c in sideT); GF = sum(c[0] for c in sideF); both = bool(sideT and sideF)
        G_now = 0.5*(GT + GF)
        if not engaged:
            if self.on: self.on = False                    # release: the task's opening torque acts again
            for v in self.J.values(): v["cmd"] = v["base"]
            return
        if both and not self.on and not self.engaged_once:
            self.on = True; self.engaged_once = True; self.st["t_on"] = round(t, 3)
        if not self.on: return
        if both:      # digits in contact and their Jacobian columns (the most limiting contact per digit) -> G_max at the ratings
            dg = {}
            for c in C:
                k = max(c[7].values(), default=0.0)
                cap = min([self.rating[dof]/v for dof, v in c[7].items() if v > 1e-6], default=np.inf)
                if c[5] not in dg or cap < dg[c[5]][1]: dg[c[5]] = (c[4], cap, c[7])
            self.digits = dg
            gm = min(sum(x[1] for x in dg.values() if x[0]), sum(x[1] for x in dg.values() if not x[0]))
            if np.isfinite(gm) and gm > 0: self.G_max = gm
        ut = [np.sqrt((c[1]/self.mu_est)**2 + (c[2]/(MU_TORS*self.mu_est/MU_SPEC))**2)/c[0] for c in C]
        util = max(ut, default=0.0)
        G_load = K_SAFETY*G_now*util
        vs_now = {}
        for c in C: vs_now[c[5]] = max(vs_now.get(c[5], 0.0), c[3])
        for b in set(self.vs) | set(vs_now): self.vs[b] = self.vs.get(b, 0.0) + self.alpha*(vs_now.get(b, 0.0) - self.vs.get(b, 0.0))
        slip = [c for c in C if self.vs.get(c[5], 0.0) > V_SLIP]     # slip speed through the 5 ms tactile filter (per digit)
        if slip:
            self.st["slip_ticks"] += 1; self.st["v_slip_max"] = max(self.st["v_slip_max"], max(c[3] for c in slip))
            if not self.prev_slip: self.st["slip_events"] += 1
            r_slip = max(u_ for u_, c in zip(ut, C) if self.vs.get(c[5], 0.0) > V_SLIP)     # a sliding contact sits ON the true cone
            if r_slip > 0.05: self.mu_est = self.mu_est*min(1.0, r_slip)                  # one scale for sliding + torsional coefficients
            self.G_floor = max(self.G_floor, K_SAFETY*G_now)
        self.prev_slip = bool(slip)
        G_cmd = max(self.G_base, G_load, self.G_floor)
        if self.G_max: G_cmd = min(G_cmd, self.G_max)
        self.Gf = G_cmd if self.Gf is None else self.Gf + self.alpha*(G_cmd - self.Gf)
        # Jacobian-transpose torque limits for the joints of the digits in contact
        if self.digits:
            nT = sum(1 for x in self.digits.values() if x[0]); nF = sum(1 for x in self.digits.values() if not x[0])
            tq = {}
            for isT, cap, cols in self.digits.values():
                Gd = self.Gf/max(nT if isT else nF, 1)
                for dof, v in cols.items(): tq[dof] = max(tq.get(dof, 0.0), v*Gd)
            for dof, tj in tq.items():
                J = self.J[dof]; J["cmd"] = min(J["r"], J["fl"] + abs(float(d.qfrc_bias[dof])) + tj)
            self.frac_cmd = float(np.mean([self.J[dof]["cmd"]/self.J[dof]["r"] for dof in tq]))
        # diagnostics
        s = self.st; s["ticks_on"] += 1; s["G_sum"] += G_now; s["G_now_max"] = max(s["G_now_max"], G_now); s["G_cmd_max"] = max(s["G_cmd_max"], self.Gf)
        s["frac_sum"] += self.frac_cmd; s["frac_max"] = max(s["frac_max"], self.frac_cmd); s["frac_min"] = min(s["frac_min"], self.frac_cmd)
        load = sum(c[1] for c in C); s["load_max"] = max(s["load_max"], load); s["util_max"] = max(s["util_max"], util*self.mu_est/MU_SPEC if util else 0.0)
        s["mu_est_min"] = min(s["mu_est_min"], self.mu_est); s["at_rating_ticks"] += int(self.Gf >= 0.999*(self.G_max or np.inf))
        self.win.append((t, load, G_now, util)); self.win = self.win[-50:]          # last 100 ms
        self.side_gap = 0.0 if both else self.side_gap + T_TICK
        if s["loss"] is None and self.side_gap >= T_LOSS:
            w = [x for x in self.win if x[0] <= t - T_LOSS + 1e-9] or self.win
            s["loss"] = dict(t=round(t - T_LOSS, 3), load_max_100ms=round(max(x[1] for x in w), 3), grip_at_peak=round(max(w, key=lambda x: x[1])[2], 3),
                             grip_max_100ms=round(max(x[2] for x in w), 3), util_max_100ms=round(max(x[3] for x in w), 3), frac=round(self.frac_cmd, 3))
        if len(self.trace) < 20000 and int(round(t/T_TICK)) % 5 == 0:
            self.trace.append((round(t, 3), round(G_now, 3), round(load, 3), round(self.frac_cmd, 3), int(bool(slip)), round(util, 3), round(self.Gf, 3)))

    def step(self, m):
        """Every physics step: each torque-limit command passes the 10 ms actuator lag; written to the model only when active."""
        dt = m.opt.timestep; al = dt/(LAG + dt)
        for v in self.J.values():
            v["f"] += al*(v["cmd"] - v["f"])
            if self.active: m.actuator_forcerange[v["a"]][0] = -v["f"]; m.actuator_forcerange[v["a"]][1] = v["f"]

    def summary(self):
        s = self.st; n = max(s["ticks_on"], 1)
        return dict(active=self.active, K=round(K_SAFETY, 3), V_slip=round(V_SLIP, 4), G_base=round(self.G_base, 3), G_max=None if self.G_max is None else round(self.G_max, 2),
                    t_on=s["t_on"], G_mean=round(s["G_sum"]/n, 3), G_now_max=round(s["G_now_max"], 3), G_cmd_max=round(s["G_cmd_max"], 3),
                    frac_mean=round(s["frac_sum"]/n, 3), frac_max=round(s["frac_max"], 3), frac_min=round(s["frac_min"], 3) if s["ticks_on"] else None,
                    load_max=round(s["load_max"], 3), cone_util_max=round(s["util_max"], 3), slip_events=s["slip_events"], slip_ticks=s["slip_ticks"],
                    v_slip_max=round(s["v_slip_max"], 4), mu_est_min=round(s["mu_est_min"], 3), at_rating_frac=round(s["at_rating_ticks"]/n, 3), loss=s["loss"],
                    law=LAW, v2=None if not hasattr(self, "v2") else {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.v2.items() if k in ("creep_ticks", "kin_ticks", "gross_ticks", "gross_events", "gross_why", "r_ext_max", "r_tot_max")})
