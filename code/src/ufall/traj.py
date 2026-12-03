"""F2b: derive the fall as a trajectory, from the commit state, against one intrinsic objective.

Objective (no weights, no style): J = max over the whole fall of the realised utilisation (ufall.capacity): the torque
actually transmitted across each actuated joint (actuator + passive + hard-stop, from the simulator's own force
balance) against the vendor rating, and peak |q̇|/rated speed. The rigid-chain proxy τ_int and the per-link normal
peaks are recorded, not scored. Link strength is unrated (no vendor data): the head is the only declared link rule.
Head contact is the only declared input: any head contact adds 10 + its peak. The fall must be over at the end
(KE/(m g) ≤ 1 cm), else 5 + KE/(m g) is added. So head-free beats head-hit, and finished beats unfinished.

Controller (what the search may choose): two whole-body keyframes and the switch between them, and joint stiffness.
  K1 from the commit; K2 from (first non-foot contact + τ2). Joint targets per keyframe, 16 numbers, mapped by tanh into
  the stock joint ranges. Left/right are expressed as near/far relative to the lateral direction of the fall, so a
  solution transfers across mirror-image falls:
    near & far: hip_pitch, hip_roll, knee, shoulder_pitch, shoulder_roll, elbow (12)
    waist_pitch, waist_roll (signed toward the fall side), waist_yaw (signed), ankle_pitch (both) (4)
  Stiffness: kp = τ_rated / θ, with θ_air, θ_core and θ_arm (log-parameterised; the core and arm values apply from first
  contact), kd = 0.05 kp. Torques clipped to vendor ratings, back-EMF rule as in every trial.
Nothing about which part lands first, when the arms touch, or where the roll runs is specified.

Usage: PYTHONPATH=src python -m ufall.traj opt <id> [evals]     per-fall optimum (feasibility: is a sub-capacity fall
                                                                 reachable from this commit state at all?)
       PYTHONPATH=src python -m ufall.traj eval <id> <file.json>
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402

FALL = RESULTS / "unified" / "fall"
SNAP = FALL / "snap"
FAMILY = os.environ.get("FALL_FAMILY", "k2")      # k2: two keyframes, time-switched · c4: four, contact-indexed
OUTD = FALL / ("traj" if FAMILY == "k2" else f"traj_{FAMILY}")
FALL_T = float(os.environ.get("FALL_T", "2.5"))
GOAL = os.environ.get("FALL_GOAL", "")      # "stand": the fall must END STANDING (gb1 quiet-stance rule), K3 = the settled stand
SIDE = ["hip_pitch", "hip_roll", "knee", "shoulder_pitch", "shoulder_roll", "elbow"]
MID = ["waist_pitch", "waist_roll", "waist_yaw", "ankle_pitch"]
NK = 2 * len(SIDE) + len(MID)          # 16 per keyframe
NX = 2 * NK + 1 + 3                    # + τ2 + three stiffness scales


def capacities():
    return json.loads((FALL / "baseline_utilisation.json").read_text())["capacity_down_bw"]


def load(rid, dt=1e-3):
    import wbc.grid as Gm
    from wbc.bench_g1 import sample
    from wbc.run import make
    from ufall.control import by_id
    base = rid[:-3] if rid.endswith("_v6") else rid       # <id>_v6: commit state under the promoted controller (cycle3/snap_v6.py)
    from ufall.decide import row_of
    row = row_of(base)
    z = np.load(SNAP / f"{rid}_{dt:g}.npz")
    S, facts, R, ctl = make("G1", dt, Gm._situation(row))
    d0 = mujoco.MjData(S["m"]); d0.qpos[:] = S["q_settled"]; mujoco.mj_forward(S["m"], d0)
    return dict(row=row, S=S, facts=facts, R=R, snap={k: z[k] for k in z.files}, h0=float(d0.subtree_com[0][2]),
                q_stand=np.asarray(S["q_settled"], float)[R["qad"]].copy())


def _jid(m, nm):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)


class Traj:
    def __init__(self, x, m, d, R, torso):
        self.m, self.R = m, R
        x = np.asarray(x, float)
        # fall side: lateral COM velocity in the torso frame (+ = toward the robot's left)
        J = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, J, 0)
        v = J @ d.qvel
        Rt = d.xmat[torso].reshape(3, 3)
        lat = float(Rt[:, 1] @ v)
        self.s = 1.0 if lat >= 0 else -1.0
        near, far = ("left", "right") if self.s > 0 else ("right", "left")
        qad = list(R["qad"])
        self.q_commit = d.qpos[R["qad"]].copy()
        self.K = [self._targets(x[i * NK:(i + 1) * NK], near, far, qad) for i in range(2)]
        self.tau2 = 0.4 * (0.5 + 0.5 * np.tanh(x[2 * NK]))
        th = np.exp(np.clip(x[2 * NK + 1:], -3, 3))
        self.th_air, self.th_core, self.th_arm = 0.1 * th[0], 0.5 * th[1], 0.5 * th[2]
        arm = np.array([any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "")
                            for k in ("shoulder", "elbow", "wrist")) for j in self._jids(qad)])
        tau = R["tau"]
        self.kp_air = tau / self.th_air
        self.kp_cont = np.where(arm, tau / self.th_arm, tau / self.th_core)
        self.t_contact = None
        self.kp = self.kp_air

    def _jids(self, qad):
        m = self.m
        adr2j = {int(m.jnt_qposadr[j]): j for j in range(m.njnt)}
        return [adr2j[a] for a in qad]

    def _targets(self, xk, near, far, qad):
        m = self.m
        q = self.q_commit.copy()
        pos = {a: i for i, a in enumerate(qad)}

        i = 0
        for side in (near, far):
            for nm in SIDE:
                # roll joints: positive value = abduction on the near side; mirrored for the far side
                mirror = (nm.endswith("roll") and side == "right")
                self._put_sym(q, pos, f"{side}_{nm}_joint", xk[i], mirror)
                i += 1
        self._put_sym(q, pos, "waist_pitch_joint", xk[i], False)
        self._put_sym(q, pos, "waist_roll_joint", xk[i + 1], self.s < 0)
        self._put_sym(q, pos, "waist_yaw_joint", xk[i + 2], self.s < 0)
        for side in ("left", "right"):
            self._put_sym(q, pos, f"{side}_ankle_pitch_joint", xk[i + 3], False)
        return q

    def _put_sym(self, q, pos, nm, val, mirror):
        m = self.m
        j = _jid(m, nm)
        if j < 0:
            return
        lo, hi = m.jnt_range[j]
        u = 0.5 + 0.5 * np.tanh(val)
        v = lo + (hi - lo) * u if not mirror else hi - (hi - lo) * u
        q[pos[int(m.jnt_qposadr[j])]] = v

    def torque(self, d, t):
        q, qd = d.qpos[self.R["qad"]], d.qvel[self.R["dof"]]
        k = 1 if (self.t_contact is not None and t >= self.t_contact + self.tau2) else 0
        kp = self.kp
        return kp * (self.K[k] - q) - 0.05 * kp * qd

    def touched(self, t, nparts=1):
        if self.t_contact is None:
            self.t_contact = t
            self.kp = self.kp_cont


class TrajC(Traj):
    """Four keyframes switched by contact events (VIABILITY stage 5, contact-indexed switching):
    K0 in the air · K1 at the first non-foot contact · K2 when a second body part touches, or τ2 after the first
    contact, whichever comes first · K3 τ3 after that (the rest shape). Stiffness: one scale in the air, trunk/leg and
    arm scales through the contacts, trunk/leg and arm scales at rest. Same per-joint parameterisation as Traj."""
    NX = 4 * NK + 2 + 5

    def __init__(self, x, m, d, R, torso):
        self.m, self.R = m, R
        x = np.asarray(x, float)
        J = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, J, 0)
        lat = float(d.xmat[torso].reshape(3, 3)[:, 1] @ (J @ d.qvel))
        self.s = 1.0 if lat >= 0 else -1.0
        near, far = ("left", "right") if self.s > 0 else ("right", "left")
        qad = list(R["qad"])
        self.q_commit = d.qpos[R["qad"]].copy()
        self.K = [self._targets(x[i * NK:(i + 1) * NK], near, far, qad) for i in range(4)]
        sig = lambda v: 0.5 + 0.5 * np.tanh(v)
        self.tau2, self.tau3 = 0.4 * sig(x[4 * NK]), 0.4 * sig(x[4 * NK + 1])
        th = np.exp(np.clip(x[4 * NK + 2:4 * NK + 7], -3, 3))
        arm = np.array([any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "")
                            for k in ("shoulder", "elbow", "wrist")) for j in self._jids(qad)])
        tau = R["tau"]
        self.th_air = 0.1 * th[0]
        self.kp_air = tau / self.th_air
        self.kp_cont = np.where(arm, tau / (0.5 * th[2]), tau / (0.5 * th[1]))
        self.kp_rest = np.where(arm, tau / (0.5 * th[4]), tau / (0.5 * th[3]))
        self.t_contact = self.t_second = None
        self.kp = self.kp_air

    def _phase(self, t):
        if self.t_contact is None:
            return 0
        t2 = min(self.t_contact + self.tau2, self.t_second if self.t_second is not None else np.inf)
        if t < t2:
            return 1
        return 2 if t < t2 + self.tau3 else 3

    def torque(self, d, t):
        q, qd = d.qpos[self.R["qad"]], d.qvel[self.R["dof"]]
        k = self._phase(t)
        kp = self.kp_air if k == 0 else (self.kp_cont if k < 3 else self.kp_rest)
        return kp * (self.K[k] - q) - 0.05 * kp * qd

    def touched(self, t, nparts=1):
        if self.t_contact is None:
            self.t_contact = t
        if nparts >= 2 and self.t_second is None:
            self.t_second = t


FAMILIES = {"k2": Traj, "c4": TrajC}
Traj.NX = NX


def simulate(L, x, C=None, record=False):
    """Run the fall from the snapshot with controller x. Returns the metrics dict (J first).
    Scored live (ufall.capacity): full contact wrench, actual posture, the trial's own mass; speed against rating."""
    from ufall.harness import head_geom
    from ufall.capacity import Scorer
    from wbc.run import _up
    from wbc.model import backemf_all
    S, facts, R, sn, row = L["S"], L["facts"], L["R"], L["snap"], L["row"]
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = sn["qpos"]
    d.qvel[:] = sn["qvel"]
    d.time = float(sn["time"])
    mujoco.mj_forward(m, d)
    torso = facts["torso"]
    ctl = FAMILIES[FAMILY](x, m, d, R, torso)
    if GOAL == "stand" and len(getattr(ctl, "K", [])) == 4:
        ctl.K[3] = L["q_stand"].copy()           # the rest shape is the derived stand, not a searched posture
    from wbc.run import _bad_contact, TH
    win = dict(n=0, bad=0, v=0.0, w=0.0, up=1.0, z=10.0)
    Jc = np.zeros((3, m.nv))
    floor_like = {facts["floor"]} | {facts[k] for k in ("bar", "stair") if facts.get(k, -1) >= 0}
    hg = head_geom(m)
    BW = float(m.body_subtreemass[0]) * abs(m.opt.gravity[2])
    dt = float(m.opt.timestep)
    f_push, dur, direction = row["push"]
    fvec = float(f_push) * np.asarray(direction, float) / max(np.linalg.norm(direction), 1e-12)
    push_end = float(sn["push_end"])
    sc = Scorer(m, R, floor_like, hg)
    t0 = float(d.time)
    n = int(round(FALL_T / dt))
    diverged = False
    qs = []
    for s in range(n):
        t = t0 + s * dt
        d.ctrl[R["aid"]] = np.clip(ctl.torque(d, t), -R["tau"], R["tau"])
        backemf_all(m, d, R)
        d.xfrc_applied[:] = 0
        if t < push_end:
            d.xfrc_applied[torso, :3] = fvec
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qacc).all() or not np.isfinite(d.qvel).all():
            diverged = True
            break
        if sc.step(d, t - t0):
            ctl.touched(t, len(sc.first))
        if record and s % int(round(1 / 30 / dt)) == 0:
            qs.append(d.qpos.copy())
        if GOAL == "stand" and t - t0 >= FALL_T - TH["quiet_s"]:
            win["n"] += 1
            win["bad"] += int(_bad_contact(m, d, facts, TH["contact_n"]))
            mujoco.mj_jacSubtreeCom(m, d, Jc, 0)
            win["v"] = max(win["v"], float(np.linalg.norm(Jc @ d.qvel)))
            win["w"] = max(win["w"], float(np.linalg.norm(d.cvel[torso][:3])))
            win["up"] = min(win["up"], float(_up(d, torso)))
            win["z"] = min(win["z"], float(d.subtree_com[0][2]))
    rec = sc.record()
    if diverged:   # an unstable simulation is not a fall: it is scored out, never partially
        rec.update(J=1e3, diverged=True, head_hit=False, settled=False)
        return rec
    worst = max(rec["util_real"], rec["util_speed"])   # realised demand; the rigid proxy stays in the record
    head = rec["head_peak_bw"] > 0
    # the fall must be over: kinetic energy at the end, as a height equivalent (KE / m g), above 1 cm = still moving
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, M, d.qM)
    ke = 0.5 * float(d.qvel @ M @ d.qvel)
    moving = ke / BW > 0.01
    J = worst + (10.0 + rec["head_peak_bw"] if head else 0.0) + (5.0 + ke / BW if moving else 0.0)
    if GOAL == "stand":
        h0 = float(L["h0"])
        stand = (win["bad"] == 0 and win["v"] < TH["v_max"] and win["w"] < TH["w_max"] and win["up"] >= TH["up_end"]
                 and win["z"] >= TH["h_frac"] * h0)
        pen = ((1.0 - win["up"]) + max(0.0, win["v"] - TH["v_max"]) + max(0.0, win["w"] - TH["w_max"])
               + min(2.0, max(0.0, TH["h_frac"] - win["z"] / h0)) + win["bad"] / max(1, win["n"]))
        J += 0.0 if stand else 10.0 + pen
        rec.update(stand=bool(stand), up_min=round(win["up"], 3), z_min_frac=round(win["z"] / h0, 3), bad_frac=round(win["bad"] / max(1, win["n"]), 3))
    rec.update(J=round(J, 4), worst_util=round(worst, 3),
               binding="speed" if rec["util_speed"] > rec["util_real"] else "force",
               head_hit=bool(head), ke_end_m=round(ke / BW, 4), settled=not moving, side=ctl.s,
               up_end=round(float(_up(d, torso)), 3), com_z_end=round(float(d.subtree_com[0][2]), 3))
    if record:
        rec["q"] = qs
    return rec

_L = {}


DUAL = os.environ.get("FALL_DUAL", "0") == "1"     # score every candidate at 1 ms and 0.5 ms, keep the worse


def _eval(args):
    rid, dt, x = args
    dts = [dt] + ([5e-4] if DUAL and dt == 1e-3 and (SNAP / f"{rid}_0.0005.npz").exists() else [])
    try:
        recs = []
        for h in dts:
            if (rid, h) not in _L:
                _L[(rid, h)] = load(rid, h)
            recs.append(simulate(_L[(rid, h)], x))
        worst = max(recs, key=lambda r: r["J"])
        if len(recs) == 2:
            worst = dict(worst, J_1ms=recs[0]["J"], J_05ms=recs[1]["J"], dual=True)
        return worst
    except Exception as exc:
        return dict(J=1e3, error=str(exc))


def opt(rid, evals=480, dt=1e-3, procs=8):
    import cma
    from multiprocessing import Pool
    OUTD.mkdir(parents=True, exist_ok=True)
    out = OUTD / f"{rid}_opt.json"
    nx = FAMILIES[FAMILY].NX
    es = cma.CMAEvolutionStrategy(np.zeros(nx), 0.6, {"maxfevals": evals, "seed": 1, "verbose": -9,
                                                       "popsize": 16 if FAMILY == "k2" else 20})
    best, hist = None, []
    # load once here, before the fork: workers inherit the scene instead of each rebuilding (and racing on) the scene file
    _L[(rid, dt)] = load(rid, dt)
    if DUAL and (SNAP / f"{rid}_0.0005.npz").exists():
        _L[(rid, 5e-4)] = load(rid, 5e-4)
    with Pool(procs) as pool:
        base = pool.map(_eval, [(rid, dt, np.zeros(nx))])[0]
        while not es.stop():
            X = es.ask()
            res = pool.map(_eval, [(rid, dt, x) for x in X])
            es.tell(X, [r["J"] for r in res])
            for x, r in zip(X, res):
                if best is None or r["J"] < best[1]["J"]:
                    best = (np.asarray(x).tolist(), r)
            hist.append(round(min(r["J"] for r in res), 3))
            print("GEN", rid, len(hist), hist[-1], "best", best[1]["J"], best[1].get("worst_part"),
                  best[1].get("binding"), "head" if best[1].get("head_hit") else "", flush=True)
            out.write_text(json.dumps(dict(id=rid, dt=dt, family=FAMILY, dual=DUAL, goal=GOAL, fall_t=FALL_T, evals=es.countevals, base=base,
                                           best_x=best[0], best=best[1], hist=hist), indent=1))
    return best


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "opt":
        opt(a[1], int(a[2]) if len(a) > 2 else 480)
    elif a[0] == "all":
        # per-fall feasibility on every snapshotted dev fall (1 ms), skipping finished ones
        ev = int(a[1]) if len(a) > 1 else 3000
        for p in sorted(SNAP.glob("*_0.001.npz")):
            rid = p.name.split("_")[0]
            o = OUTD / f"{rid}_opt.json"
            if o.exists() and json.loads(o.read_text()).get("evals", 0) >= ev:
                continue
            opt(rid, ev, procs=int(os.environ.get("TRAJ_PROCS", "6")))
    elif a[0] == "eval":
        L = load(a[1], float(a[3]) if len(a) > 3 else 1e-3)
        x = json.loads(open(a[2]).read())["best_x"]
        print(json.dumps(simulate(L, x), indent=1))
    elif a[0] == "verify_same":
        # numerical sensitivity alone: the SAME 1 ms commit state, integrated at 0.5 ms (the 0.5 ms snapshot is a
        # different state, generated by the pipeline at that step; `verify` tests that)
        dt = float(a[1]) if len(a) > 1 else 5e-4
        for o in sorted(OUTD.glob("D*_opt.json")):
            rid = o.name.split("_")[0]
            if (OUTD / f"{rid}_opt_same_dt{dt:g}.json").exists():
                continue
            L = load(rid, 1e-3)                      # the 1 ms state ...
            import wbc.grid as Gm
            from wbc.run import make
            S, facts, R, _ = make("G1", dt, Gm._situation(L["row"]))   # ... in the model integrated at dt
            L.update(S=S, facts=facts, R=R)
            r = simulate(L, json.loads(o.read_text())["best_x"])
            (OUTD / f"{rid}_opt_same_dt{dt:g}.json").write_text(json.dumps(dict(id=rid, dt=dt, state_dt=1e-3, source=o.name, rec=r), indent=1))
            print("SAME", rid, dt, r["J"], r.get("binding"), r.get("limit_joint"), "settled" if r.get("settled") else "UNSETTLED",
                  "HEAD" if r.get("head_hit") else "", flush=True)
    elif a[0] == "verify":
        # pipeline sensitivity: replay every 1 ms best movement from the 0.5 ms snapshot of the same fall
        dt = float(a[1]) if len(a) > 1 else 5e-4
        for o in sorted(OUTD.glob("D*_opt.json")):
            rid = o.name.split("_")[0]
            if not (SNAP / f"{rid}_{dt:g}.npz").exists():
                print("VERIFY", rid, "no snapshot at", dt, flush=True)
                continue
            r = simulate(load(rid, dt), json.loads(o.read_text())["best_x"])
            (OUTD / f"{rid}_opt_dt{dt:g}.json").write_text(json.dumps(dict(id=rid, dt=dt, source=o.name, rec=r), indent=1))
            print("VERIFY", rid, dt, r["J"], r.get("binding"), r.get("limit_joint"), "settled" if r.get("settled") else "UNSETTLED",
                  "HEAD" if r.get("head_hit") else "", flush=True)
