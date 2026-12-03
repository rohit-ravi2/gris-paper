"""L3: get up from the rest state of a fall, as a search over a progress-indexed keyframe family with the standing
terminal (VIABILITY: a movement is an admissible trajectory to the standing set; here the start is lying).

Start: a rest snapshot (results/unified/fall/oracle_snap/R*.npz: RD* = rest after the k2 falls, RL* = rest after the L2
library fall under the controller of record, RSTAND = the settled stand = positive control).
Controller: NPH phases. Phase k holds whole-body keyframe K_k (joint PD, torques clipped to ratings, back-EMF rule).
  The LAST keyframe is fixed: the settled standing posture (a derived target, not searched). The switch from phase k
  to k+1 is indexed by PROGRESS, not time: when the COM height reaches the fraction h_k of the standing height (h_k
  searched, ordered), or after the phase timeout tau_k (searched) — the same idea as the fall's contact-indexed
  switching: the movement advances on what the body has achieved, so it is robust to how long each part takes.
  Left/right are near/far relative to the side the torso lies on at the start (torso y-axis vs gravity), so one
  solution serves mirror-image rest states. Stiffness: legs/trunk and arms, one scale each (kp = tau/(theta), kd = 0.05 kp).
Objective (ufall.oracle's, with the L3 pass rule): J = worst realised utilisation (ufall.capacity) + (10 + pen) if the
  body is not standing and quiet by the gb1 rule in the final quiet window (up ≥ 0.9, COM ≥ 0.75 h0, |v| < 0.2,
  |ω| < 0.6, no forbidden contact INSIDE the quiet window — hands and knees on the floor during the rise are allowed).
  pen = the continuous distances of those terms. A diverged simulation scores 1e3.
Positive control: from RSTAND with x = 0 (all keyframes = standing) the rule must pass.
Usage: PYTHONPATH=src python -m ufall.getup pc [dt]              positive control
       PYTHONPATH=src python -m ufall.getup opt <RID> [evals]    search (TRAJ_PROCS workers)
       PYTHONPATH=src python -m ufall.getup eval <RID> <opt.json> [dt]"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402
from ufall.traj import NK, SIDE, MID, _jid  # noqa: E402
from ufall.oracle import SNAP, load  # noqa: E402

OUTD = RESULTS / "unified" / "fall" / "getup"
NPH = int(os.environ.get("GETUP_NPH", "4"))      # searched keyframes = NPH - 1, the last is the stand
NX = (NPH - 1) * NK + (NPH - 1) + (NPH - 1) + 2  # keyframes, height fractions, timeouts, two stiffness scales
HORIZON = float(os.environ.get("GETUP_HORIZON", "4.0"))
GOAL = os.environ.get("GETUP_GOAL", "stand")     # stand (gb1 rule) | quad (all-fours: both knees + a hand down, chest down, COM >= 0.3 m, quiet)
                                                 # | halfkneel (one foot and the other knee down, torso up >= 0.7, quiet)
SEED = int(os.environ.get("GETUP_SEED", "1"))
SWITCH = os.environ.get("GETUP_SWITCH", "height")   # height: COM reaches h_k · h0 | contact: the floor-contact set changes (a part lifts or lands) after a 0.1 s dwell
KNEE_Z = 0.333    # standing knee height of the G1 (m), measured from the settled stance (2026-11-09)
# the kneel the body can HOLD (cycle3/l3_kneel_geom3.py): knees and toes on the floor (ankle at its plantar limit), knee
# 1.85 rad, hip 0.28, trunk up 0.88, COM 0.41 m over the knee–toe support → z/h0 0.62; h0 − KNEE_Z (0.50) was an overestimate
# of the kneel's lowness and is kept only for the record
KNEEL_Z_FRAC = 0.62
DUAL = os.environ.get("GETUP_DUAL", "0") == "1"     # score every candidate at 1 ms and 0.5 ms (own snapshots), keep the worse


class GetUp:
    def __init__(self, x, m, d, R, torso, q_stand, h0):
        self.m, self.R, self.h0 = m, R, h0
        x = np.asarray(x, float)
        Rt = d.xmat[torso].reshape(3, 3)
        self.s = 1.0 if float(Rt[:, 1][2]) <= 0 else -1.0      # left side down → near = left
        near, far = ("left", "right") if self.s > 0 else ("right", "left")
        qad = list(R["qad"])
        self.pos = {a: i for i, a in enumerate(qad)}
        nk = NPH - 1
        self.K = [self._targets(x[i * NK:(i + 1) * NK], near, far) for i in range(nk)] + [np.asarray(q_stand)[R["qad"]].copy()]
        if GOAL != "stand":     # the terminal posture is part of the search: a sub-goal has no derived q
            self.K[-1] = self._targets(x[(nk - 1) * NK:nk * NK], near, far)
        sig = lambda v: 0.5 + 0.5 * np.tanh(v)
        z0 = float(d.subtree_com[0][2]) / h0
        hf = np.sort(z0 + 0.02 + (0.95 - z0 - 0.02) * sig(x[nk * NK:nk * NK + nk]))   # ordered, above the start height
        self.hf = list(hf)
        self.tau = list(0.2 + 1.3 * sig(x[nk * NK + nk:nk * NK + 2 * nk]))   # phase timeouts 0.2–1.5 s
        th = np.exp(np.clip(x[nk * NK + 2 * nk:], -3, 3))
        arm = np.array([any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "")
                            for k in ("shoulder", "elbow", "wrist")) for j in self._jids(qad)])
        self.kp = np.where(arm, R["tau"] / (0.3 * th[1]), R["tau"] / (0.15 * th[0]))
        self.k, self.t_phase = 0, None
        self.switch_log = []
        self._floor = None; self._set0 = None

    def _jids(self, qad):
        m = self.m
        adr2j = {int(m.jnt_qposadr[j]): j for j in range(m.njnt)}
        return [adr2j[a] for a in qad]

    def _targets(self, xk, near, far):
        m = self.m
        q = np.zeros(len(self.pos))
        i = 0
        for side in (near, far):
            for nm in SIDE:
                mirror = (nm.endswith("roll") and side == "right")
                self._put(q, f"{side}_{nm}_joint", xk[i], mirror)
                i += 1
        self._put(q, "waist_pitch_joint", xk[i], False)
        self._put(q, "waist_roll_joint", xk[i + 1], self.s < 0)
        self._put(q, "waist_yaw_joint", xk[i + 2], self.s < 0)
        for side in ("left", "right"):
            self._put(q, f"{side}_ankle_pitch_joint", xk[i + 3], False)
        return q

    def _put(self, q, nm, val, mirror):
        m = self.m
        j = _jid(m, nm)
        if j < 0:
            return
        lo, hi = m.jnt_range[j]
        u = 0.5 + 0.5 * np.tanh(val)
        q[self.pos[int(m.jnt_qposadr[j])]] = lo + (hi - lo) * u if not mirror else hi - (hi - lo) * u

    def _contact_set(self, d):
        if self._floor is None:
            self._floor = {int(g) for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == 0}
        # support parts (side + part), not raw bodies: a wrist has several links and would flicker
        if not hasattr(self, "_grp"):
            self._grp = {}
            for b in range(self.m.nbody):
                nm = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
                side = "L" if nm.startswith("left") else "R" if nm.startswith("right") else ""
                part = next((k for k in ("knee", "wrist", "ankle", "elbow", "shoulder", "hip", "torso", "pelvis") if k in nm), None)
                self._grp[b] = (side + part) if part else None
        parts = set()
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
            rg = g2 if g1 in self._floor else (g1 if g2 in self._floor else None)
            if rg is not None and self._grp[int(self.m.geom_bodyid[rg])]:
                parts.add(self._grp[int(self.m.geom_bodyid[rg])])
        return frozenset(parts)

    def torque(self, d, t):
        if self.t_phase is None:
            self.t_phase = t
            if SWITCH == "contact":
                self._set0 = self._contact_set(d)
        z = float(d.subtree_com[0][2])
        if self.k < NPH - 1:
            if SWITCH == "contact":
                cs = self._contact_set(d) if t - self.t_phase >= 0.1 else self._set0
                fired = cs != self._set0
                why = "contact"
            else:
                fired = z >= self.hf[self.k] * self.h0
                why = "height"
            if fired or t - self.t_phase >= self.tau[self.k]:
                self.switch_log.append((self.k, round(t, 3), round(z / self.h0, 3), why if fired else "timeout"))
                self.k += 1
                self.t_phase = t
                if SWITCH == "contact":
                    self._set0 = self._contact_set(d)
        q, qd = d.qpos[self.R["qad"]], d.qvel[self.R["dof"]]
        return self.kp * (self.K[self.k] - q) - 0.05 * self.kp * qd


def simulate(L, x, horizon=HORIZON, record=False):
    from ufall.harness import head_geom
    from ufall.capacity import Scorer
    from wbc.run import _up, _bad_contact, TH
    from wbc.model import backemf_all
    S, facts, R, sn = L["S"], L["facts"], L["R"], L["snap"]
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = sn["qpos"]
    d.qvel[:] = sn["qvel"]
    d.time = 0.0
    mujoco.mj_forward(m, d)
    torso = facts["torso"]
    h0 = float(sn["h0"])
    ctl = GetUp(x, m, d, R, torso, S["q_settled"], h0)
    floor_like = {facts["floor"]} | {facts[k] for k in ("bar", "stair") if facts.get(k, -1) >= 0}
    sc = Scorer(m, R, floor_like, head_geom(m))
    dt = float(m.opt.timestep)
    n = int(round(horizon / dt))
    diverged = False
    bad_steps = win_steps = 0
    v_m = w_m = 0.0
    up_m, z_m = 1.0, 10.0
    Jc = np.zeros((3, m.nv))
    qs = []
    floor = floor_like
    knee_b = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{sd}_knee_link") for sd in ("left", "right")]
    hand_b = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{sd}_wrist_yaw_link") for sd in ("left", "right")]
    foot_b = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{sd}_ankle_roll_link") for sd in ("left", "right")]
    sup_min, chest_m = 9, 1.0
    for s in range(n):
        t = s * dt
        d.ctrl[R["aid"]] = np.clip(ctl.torque(d, t), -R["tau"], R["tau"])
        backemf_all(m, d, R)
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qacc).all() or not np.isfinite(d.qvel).all():
            diverged = True
            break
        sc.step(d, t)
        if record and s % int(round(1 / 30 / dt)) == 0:
            qs.append(d.qpos.copy())
        if t >= horizon - TH["quiet_s"]:
            win_steps += 1
            if _bad_contact(m, d, facts, TH["contact_n"]):
                bad_steps += 1
            mujoco.mj_jacSubtreeCom(m, d, Jc, 0)
            v_m = max(v_m, float(np.linalg.norm(Jc @ d.qvel)))
            w_m = max(w_m, float(np.linalg.norm(d.cvel[torso][:3])))
            up_m = min(up_m, float(_up(d, torso)))
            z_m = min(z_m, float(d.subtree_com[0][2]))
            if GOAL in ("quad", "halfkneel", "kneeltall"):
                bodies = set()
                for i in range(d.ncon):
                    c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
                    rg = g2 if g1 in floor else (g1 if g2 in floor else None)
                    if rg is not None:
                        bodies.add(int(m.geom_bodyid[rg]))
                if GOAL == "quad":
                    sup = sum(b in bodies for b in knee_b) + min(1, sum(b in bodies for b in hand_b))
                elif GOAL == "kneeltall":
                    sup = sum(b in bodies for b in knee_b)
                else:   # half-kneel: a foot down and the OTHER knee down (2 = both present)
                    sup = max(int(foot_b[i] in bodies) + int(knee_b[1 - i] in bodies) for i in (0, 1))
                sup_min = min(sup_min, sup)
                chest_m = min(chest_m, float(-d.xmat[torso].reshape(3, 3)[2, 0]))   # torso forward-axis pointing down → +1
    rec = sc.record()
    if diverged:
        rec.update(J=1e3, diverged=True, ok=False)
        return rec
    worst = max(rec["util_real"], rec["util_speed"])
    bad_frac = bad_steps / max(1, win_steps)
    if GOAL == "kneeltall":
        # both knees down, torso up, COM at the held kneel's height (KNEEL_Z_FRAC), quiet (hands free or not)
        z_kneel = KNEEL_Z_FRAC
        ok = (sup_min >= 2 and up_m >= 0.7 and z_m / h0 >= z_kneel and v_m < TH["v_max"] and w_m < TH["w_max"])
        pen = ((2 - min(2, sup_min)) * 0.5 + max(0.0, 0.7 - up_m) + max(0.0, z_kneel - z_m / h0)
               + max(0.0, v_m - TH["v_max"]) + max(0.0, w_m - TH["w_max"]))
    elif GOAL == "halfkneel":
        # half-kneel COM at least as high as the held kneel
        z_kneel = KNEEL_Z_FRAC
        ok = (sup_min >= 2 and up_m >= 0.7 and z_m / h0 >= z_kneel and v_m < TH["v_max"] and w_m < TH["w_max"])
        pen = ((2 - min(2, sup_min)) * 0.5 + max(0.0, 0.7 - up_m) + max(0.0, z_kneel - z_m / h0)
               + max(0.0, v_m - TH["v_max"]) + max(0.0, w_m - TH["w_max"]))
    elif GOAL == "quad":
        ok = (sup_min >= 3 and chest_m >= 0.5 and z_m >= 0.3 and v_m < TH["v_max"] and w_m < TH["w_max"])
        pen = ((3 - min(3, sup_min)) * 0.5 + max(0.0, 0.5 - chest_m) + max(0.0, 0.3 - z_m) / 0.3
               + max(0.0, v_m - TH["v_max"]) + max(0.0, w_m - TH["w_max"]))
    else:
        ok = (bad_steps == 0 and v_m < TH["v_max"] and w_m < TH["w_max"] and up_m >= TH["up_end"] and z_m >= TH["h_frac"] * h0)
        pen = ((1 - up_m) + max(0.0, v_m - TH["v_max"]) + max(0.0, w_m - TH["w_max"])
               + min(2.0, max(0.0, TH["h_frac"] - z_m / h0)) + bad_frac)
    J = worst + (0.0 if ok else 10.0 + pen)
    rec.update(J=round(J, 4), ok=bool(ok), worst_util=round(worst, 3), bad_frac=round(bad_frac, 3), v_end=round(v_m, 3),
               w_end=round(w_m, 3), up_end=round(up_m, 3), z_end_frac=round(z_m / h0, 3), side=ctl.s,
               phase_end=ctl.k, switches=ctl.switch_log, hf=[round(h, 3) for h in ctl.hf], tau=[round(t, 3) for t in ctl.tau],
               goal=GOAL, sup_min=int(sup_min) if GOAL != "stand" else None, chest=round(chest_m, 3) if GOAL != "stand" else None)
    if record:
        rec["q"] = qs
        rec["qpos_end"], rec["qvel_end"] = d.qpos.copy(), d.qvel.copy()
    return rec


_L = {}


def _eval(args):
    rid, dt, x = args
    try:
        dts = [dt] + ([5e-4] if DUAL and dt == 1e-3 and (rid, 5e-4) in _L else [])
        recs = [simulate(_L[(rid, h)], x) for h in dts]
        worst = max(recs, key=lambda r: r["J"])
        if len(recs) == 2:
            worst = dict(worst, J_1ms=recs[0]["J"], J_05ms=recs[1]["J"], ok_1ms=recs[0]["ok"], ok_05ms=recs[1]["ok"], dual=True)
        return worst
    except Exception as exc:
        return dict(J=1e3, error=str(exc))


def opt(rid, evals=2000, dt=1e-3, procs=6):
    import cma
    from multiprocessing import Pool
    OUTD.mkdir(parents=True, exist_ok=True)
    out = OUTD / (f"{rid}{'' if GOAL == 'stand' else '_' + GOAL}{'_dual' if DUAL else ''}{'_csw' if SWITCH == 'contact' else ''}_opt.json" if SEED == 1 else f"{rid}_s{SEED}_opt.json")
    es = cma.CMAEvolutionStrategy(np.zeros(NX), 0.6, {"maxfevals": evals, "seed": SEED, "verbose": -9, "popsize": 20})
    best, hist = None, []
    _L[(rid, dt)] = load(rid, dt)
    if DUAL and (SNAP / f"{rid}_0.0005.npz").exists():
        _L[(rid, 5e-4)] = load(rid, 5e-4)
    with Pool(procs) as pool:
        base = pool.map(_eval, [(rid, dt, np.zeros(NX))])[0]
        while not es.stop():
            X = es.ask()
            res = pool.map(_eval, [(rid, dt, x) for x in X])
            es.tell(X, [r["J"] for r in res])
            for x, r in zip(X, res):
                if best is None or r["J"] < best[1]["J"]:
                    best = (np.asarray(x).tolist(), r)
            hist.append(round(min(r["J"] for r in res), 3))
            b = best[1]
            print("GEN", rid, len(hist), hist[-1], "best", b["J"], "up", b.get("up_end"), "z", b.get("z_end_frac"),
                  "bad", b.get("bad_frac"), "phase", b.get("phase_end"), "OK" if b.get("ok") else "", flush=True)
            out.write_text(json.dumps(dict(id=rid, dt=dt, seed=SEED, nph=NPH, goal=GOAL, dual=DUAL, evals=es.countevals, base=base,
                                           best_x=best[0], best=best[1], hist=hist), indent=1, default=str))
    return best


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "pc":
        dt = float(a[1]) if len(a) > 1 else 1e-3
        r = simulate(load("RSTAND", dt), np.zeros(NX))
        print("GETUP positive control (RSTAND, x=0):", "PASS" if r["ok"] else "FAIL", json.dumps({k: r[k] for k in ("J", "up_end", "z_end_frac", "v_end", "w_end", "bad_frac", "phase_end", "switches")}, default=str))
    elif a[0] == "opt":
        opt(a[1], int(a[2]) if len(a) > 2 else 2000, procs=int(os.environ.get("TRAJ_PROCS", "6")))
    elif a[0] == "snap_end":
        # the rest state at the end of a found movement, as the start of the next stage: snap_end <RID> <opt.json> <NEWID> [dt]
        dt = float(a[4]) if len(a) > 4 else 1e-3
        L = load(a[1], dt)
        r = simulate(L, json.loads(open(a[2]).read())["best_x"], record=True)
        np.savez(SNAP / f"{a[3]}_{dt:g}.npz", qpos=r["qpos_end"], qvel=r["qvel_end"], time=0.0, push_end=0.0, after=0.0, h0=float(L["snap"]["h0"]))
        print("SNAP_END", a[3], "z", round(float(r["qpos_end"][2]), 3), "ok", r["ok"], "sup", r.get("sup_min"), "chest", r.get("chest"))
    elif a[0] == "eval":
        L = load(a[1], float(a[3]) if len(a) > 3 else 1e-3)
        x = json.loads(open(a[2]).read())["best_x"]
        r = simulate(L, x)
        r.pop("q", None)
        print(json.dumps(r, indent=1, default=str))
