"""The balance oracle (docs/DERIVED_MOVEMENTS.md, item 14): from the state at the end of the push, can any movement in
the keyframe family keep the body up, within every component's capacity?

Snapshot: the v5.1 margin policy runs through the push (it reacts inside it), the state at push end is saved.
Search: three whole-body keyframes (the fall arc's near/far parameterisation) at absolute times 0, t1, t2 after the
push, leg and arm stiffness; CMA-ES. Objective: J = max utilisation (ufall.capacity: the full contact wrench against the
joint ratings in the actual posture, joint speed against rating) + 10 if the gb1 pass rule fails at the horizon (upright, high, quiet, no forbidden contact).
J < 1 means a recovery exists that the body can afford; the row's failure under v5.1 is then the executor's.
J ≥ 10 for every searched movement means no recovery in this family: the row belongs to the fall arc.

Shaping (v2). The first pass penalised a failed horizon by torso tilt and excess speed only; every one of its 25
bests was a kneel or sit with the torso upright and the hands or hips on the floor, which scored the same 11.0 as a
near-miss stand. Height, angular rate and forbidden-contact time are now continuous terms of the failure penalty, so
the search is pushed toward the standing terminal set rather than the nearest quiet rest. On narrow-strip rows the
floor beside the bar is disabled by the benchmark scene (pair margin -100): a body off the bar falls without end,
and the record carries strip=True.

Versions: results/unified/fall/oracle_v1_pushend/ (first pass, push-end states, kneel attractor); oracle_v2/ (v2
shaping, keyframes centred on the joint-range midpoint: x = 0 is a deep squat, 16/100 done, 0 recovered, the
positive control could not even hold a 6 N·s push); oracle_v3/ (this: keyframes are offsets from the push-end
posture, so x = 0 is a stiff hold of the posture the body has, and the search explores deviations from it).
Seeds: ORACLE_SEED (default 1) selects the CMA-ES seed; seeds other than 1 write <id>_s<seed>_opt.json.

Usage: PYTHONPATH=src python -m ufall.oracle snap [dt]           states at push end, all gb1 dev failures (v5.1)
       PYTHONPATH=src python -m ufall.oracle all [evals]         search, every snapshot
       PYTHONPATH=src python -m ufall.oracle opt <id> [evals]
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402
from ufall.traj import Traj, NK, _jid  # noqa: E402

SNAP = RESULTS / "unified" / "fall" / "oracle_snap"
OUTD = RESULTS / "unified" / "fall" / "oracle_v3"
SEED = int(os.environ.get("ORACLE_SEED", "1"))
NKEY = 3
NX = NKEY * NK + 2 + 2          # keyframes, two switch times, two stiffness scales


def fail_ids(split="dev", dt=1e-3):
    from ufall.baseline import V51
    out = []
    for p in sorted((V51 / split).glob(f"*_{dt:g}.json")):
        r = json.loads(p.read_text())
        if not r["ok"]:
            out.append(r["id"])
    return out


def snap_row(row, dt, P, after=0.0):
    """State under v5.1 at push end + `after` seconds (the policy keeps acting until then)."""
    import wbc.grid as Gm
    from wbc.run import make, CTRL_DT
    from wbc.model import backemf_all
    from ubal.margin_policy import MarginPolicy
    sit = Gm._situation(row)
    S, facts, R, ctl = make("G1", dt, sit)
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]
    d.qvel[:] = S["v_settled"]
    mujoco.mj_forward(m, d)
    stp = MarginPolicy(ctl, S, facts, sit)
    torso = facts["torso"]
    dt_s = float(m.opt.timestep)
    every = max(1, int(round(CTRL_DT / dt_s)))
    t_push = P["t_push_s"]
    force, dur, direction = row["push"]
    fvec = float(force) * np.asarray(direction, float) / max(np.linalg.norm(direction), 1e-12)
    push_end = t_push + float(dur)
    n = int(round((push_end + after) / dt_s))
    for s in range(n):
        t = s * dt_s
        if s % every == 0:
            mujoco.mj_forward(m, d)
            stp.update(d, t)
            ctl.tick(d, t)
        backemf_all(m, d, R)
        d.xfrc_applied[:] = 0
        if t_push <= t < push_end:
            d.xfrc_applied[torso, :3] = fvec
        mujoco.mj_step(m, d)
    return dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), time=float(d.time), push_end=push_end, after=after,
                h0=float(S["h0"]) if "h0" in S else _h0(S))


def _h0(S):
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]
    mujoco.mj_forward(m, d)
    return float(d.subtree_com[0][2])


def _snap_one(args):
    row, dt, P, after = args
    p = SNAP / (f"{row['id']}_{dt:g}.npz" if after == 0 else f"{row['id']}+{after:g}_{dt:g}.npz")
    if p.exists():
        return
    try:
        box = snap_row(row, dt, P, after)
        np.savez(p, **box)
        print("SNAP", row["id"], row["kind"], round(box["push_end"], 3), flush=True)
    except Exception as exc:
        print("SNAP", row["id"], "ERROR", exc, flush=True)


def snap(dt=1e-3):
    import wbc.grid as Gm
    from wbc.bench_g1 import sample
    from multiprocessing import Pool
    SNAP.mkdir(parents=True, exist_ok=True)
    P = json.loads(Gm.PREREG.read_text())
    ids = set(fail_ids("dev", dt))
    rows = [r for r in sample("dev") if r["id"] in ids]
    afters = [float(a) for a in os.environ.get("ORACLE_AFTER", "0").split(",")]
    with Pool(int(os.environ.get("SNAP_PROCS", "8"))) as pool:
        list(pool.imap_unordered(_snap_one, [(r, dt, P, a) for r in rows for a in afters]))


def load(rid, dt=1e-3):
    import wbc.grid as Gm
    from wbc.bench_g1 import sample
    from wbc.run import make
    from ufall.control import by_id
    base = rid.split("+")[0]
    if base.startswith("R"):          # rest-state snapshot of a fall (L3 get-up): the fall row's situation
        # RD<row> = rest after the k2 fall, RL<row> = rest after the L2 library fall, RSTAND = the settled stand
        # R<stage letters><row>: RD011, RLH104, RQH073, RSITH073, RKNEEL (no row → the flat D013 scene)
        import re
        mt = re.search(r"([DH]\d{3})$", base)
        base = mt.group(1) if mt else "D013"
    row = by_id(base) or next(r for s in ("dev", "held") for r in sample(s) if r["id"] == base)
    z = np.load(SNAP / f"{rid}_{dt:g}.npz")
    S, facts, R, ctl = make("G1", dt, Gm._situation(row))
    return dict(row=row, S=S, facts=facts, R=R, snap={k: z[k] for k in z.files})


class BalTraj(Traj):
    """Three keyframes at absolute times after the push; one stiffness for the legs and trunk, one for the arms."""

    def __init__(self, x, m, d, R, torso):
        self.m, self.R = m, R
        x = np.asarray(x, float)
        J = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, J, 0)
        v = J @ d.qvel
        Rt = d.xmat[torso].reshape(3, 3)
        self.s = 1.0 if float(Rt[:, 1] @ v) >= 0 else -1.0
        near, far = ("left", "right") if self.s > 0 else ("right", "left")
        qad = list(R["qad"])
        self.q_commit = d.qpos[R["qad"]].copy()
        self.K = [self._targets(x[i * NK:(i + 1) * NK], near, far, qad) for i in range(NKEY)]
        tt = 0.8 * (0.5 + 0.5 * np.tanh(x[NKEY * NK:NKEY * NK + 2]))
        self.t1, self.t2 = float(min(tt)), float(max(tt))
        th = np.exp(np.clip(x[NKEY * NK + 2:], -3, 3))
        arm = np.array([any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "")
                            for k in ("shoulder", "elbow", "wrist")) for j in self._jids(qad)])
        self.kp = np.where(arm, R["tau"] / (0.5 * th[1]), R["tau"] / (0.1 * th[0]))
        self.t0 = float(d.time)

    def _put_sym(self, q, pos, nm, val, mirror):
        # offset from the push-end posture: ±a quarter of the joint range at |x| → ∞, zero at x = 0, clipped
        m = self.m
        j = _jid(m, nm)
        if j < 0:
            return
        lo, hi = m.jnt_range[j]
        i = pos[int(m.jnt_qposadr[j])]
        dq = 0.25 * (hi - lo) * np.tanh(val) * (-1.0 if mirror else 1.0)
        q[i] = float(np.clip(self.q_commit[i] + dq, lo, hi))

    def torque(self, d, t):
        q, qd = d.qpos[self.R["qad"]], d.qvel[self.R["dof"]]
        dt_ = t - self.t0
        k = 2 if dt_ >= self.t2 else 1 if dt_ >= self.t1 else 0
        return self.kp * (self.K[k] - q) - 0.05 * self.kp * qd


def simulate(L, x, C=None, horizon=float(os.environ.get("ORACLE_HORIZON", "2.5"))):
    from ufall.harness import head_geom
    from ufall.capacity import Scorer
    from wbc.run import _up, _bad_contact, TH
    from wbc.model import backemf_all
    S, facts, R, sn, row = L["S"], L["facts"], L["R"], L["snap"], L["row"]
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = sn["qpos"]
    d.qvel[:] = sn["qvel"]
    d.time = float(sn["time"])
    mujoco.mj_forward(m, d)
    torso = facts["torso"]
    ctl = BalTraj(x, m, d, R, torso)
    floor_like = {facts["floor"]} | {facts[k] for k in ("bar", "stair") if facts.get(k, -1) >= 0}
    hg = head_geom(m)
    dt = float(m.opt.timestep)
    h0 = float(sn["h0"])
    sc = Scorer(m, R, floor_like, hg)
    bad = diverged = False
    bad_steps = 0
    v_m = w_m = 0.0
    up_m, z_m = 1.0, 10.0
    t0 = float(d.time)
    Jc = np.zeros((3, m.nv))
    n = int(round((horizon - t0) / dt))
    for s in range(n):
        t = t0 + s * dt
        d.ctrl[R["aid"]] = np.clip(ctl.torque(d, t), -R["tau"], R["tau"])
        backemf_all(m, d, R)
        d.xfrc_applied[:] = 0
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qacc).all() or not np.isfinite(d.qvel).all():
            diverged = True
            break
        sc.step(d, t - t0)
        if _bad_contact(m, d, facts, TH["contact_n"]):
            bad = True
            bad_steps += 1
        if t >= horizon - TH["quiet_s"]:
            mujoco.mj_jacSubtreeCom(m, d, Jc, 0)
            v_m = max(v_m, float(np.linalg.norm(Jc @ d.qvel)))
            w_m = max(w_m, float(np.linalg.norm(d.cvel[torso][:3])))
            up_m = min(up_m, float(_up(d, torso)))
            z_m = min(z_m, float(d.subtree_com[0][2]))
    rec = sc.record()
    if diverged:
        rec.update(J=1e3, diverged=True, ok=False)
        return rec
    worst = max(rec["util_real"], rec["util_speed"])
    ok = (not bad and v_m < TH["v_max"] and w_m < TH["w_max"] and up_m >= TH["up_end"] and z_m >= TH["h_frac"] * h0)
    bad_frac = bad_steps / max(1, n)
    # failure penalty: every pass-rule term as a continuous distance, so a kneel (low, hands down) is not a stand
    pen = ((1 - up_m) + max(0.0, v_m - TH["v_max"]) + max(0.0, w_m - TH["w_max"])
           + min(2.0, max(0.0, TH["h_frac"] - z_m / h0)) + bad_frac)
    J = worst + (0.0 if ok else 10.0 + pen)
    rec.update(J=round(J, 4), ok=bool(ok), worst_util=round(worst, 3),
               binding="speed" if rec["util_speed"] > rec["util_real"] else "force", bad_contact=bool(bad),
               bad_frac=round(bad_frac, 3), v_end=round(v_m, 3), w_end=round(w_m, 3), up_end=round(up_m, 3),
               z_end_frac=round(z_m / h0, 3), strip=bool(facts.get("bar", -1) >= 0),
               side=ctl.s, t1=round(ctl.t1, 3), t2=round(ctl.t2, 3))
    return rec

_L = {}


def _eval(args):
    rid, dt, x = args
    try:
        return simulate(_L[(rid, dt)], x)
    except Exception as exc:
        return dict(J=1e3, error=str(exc))


def opt(rid, evals=3000, dt=1e-3, procs=8):
    import cma
    from multiprocessing import Pool
    OUTD.mkdir(parents=True, exist_ok=True)
    out = OUTD / (f"{rid}_opt.json" if SEED == 1 else f"{rid}_s{SEED}_opt.json")
    # σ 0.4 on offsets of a quarter range: the first population deviates ~10% of range per joint from the hold;
    # the stiff hold itself (x = 0) is injected into the first generation so it is never worse than that
    es = cma.CMAEvolutionStrategy(np.zeros(NX), 0.4, {"maxfevals": evals, "seed": SEED, "verbose": -9, "popsize": 16})
    best, hist = None, []
    _L[(rid, dt)] = load(rid, dt)      # before the fork: workers inherit the scene
    with Pool(procs) as pool:
        base = pool.map(_eval, [(rid, dt, np.zeros(NX))])[0]
        es.inject([np.zeros(NX)])
        while not es.stop():
            X = es.ask()
            res = pool.map(_eval, [(rid, dt, x) for x in X])
            es.tell(X, [r["J"] for r in res])
            for x, r in zip(X, res):
                if best is None or r["J"] < best[1]["J"]:
                    best = (np.asarray(x).tolist(), r)
            hist.append(round(min(r["J"] for r in res), 3))
            print("GEN", rid, len(hist), hist[-1], "best", best[1]["J"], best[1].get("worst_part"),
                  "OK" if best[1].get("ok") else "", flush=True)
            out.write_text(json.dumps(dict(id=rid, dt=dt, seed=SEED, evals=es.countevals, base=base, best_x=best[0],
                                           best=best[1], hist=hist), indent=1))
    return best


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "snap":
        snap(float(a[1]) if len(a) > 1 else 1e-3)
    elif a[0] == "opt":
        opt(a[1], int(a[2]) if len(a) > 2 else 3000, procs=int(os.environ.get("TRAJ_PROCS", "8")))
    elif a[0] == "all":
        ev = int(a[1]) if len(a) > 1 else 3000
        # time-slices as blocks: every push-end state first, then +0.1, +0.2, +0.3
        rids = [p.name[:-len("_0.001.npz")] for p in SNAP.glob("*_0.001.npz")]      # D012 or D012+0.2
        for rid in sorted(rids, key=lambda r: (float(r.split("+")[1]) if "+" in r else 0.0, r)):
            o = OUTD / (f"{rid}_opt.json" if SEED == 1 else f"{rid}_s{SEED}_opt.json")
            if o.exists() and json.loads(o.read_text()).get("evals", 0) >= ev:
                continue
            opt(rid, ev, procs=int(os.environ.get("TRAJ_PROCS", "8")))
