"""The decision oracle (campaign Program B): search over the executor's own decisions, with the whole-body controller
underneath, instead of a bare keyframe family.

v5.1 (ubal.margin_policy.MarginPolicy) decides when to step, with which foot, where, and for how long, from a margin
model. The oracle keeps the controller and overrides one decision: a forced step at t_trig with a chosen swing foot,
a target offset (dx, dy) in the pelvis frame from the policy's own best foothold, and a swing-duration scale; the hip
"borrow" strategy can be switched on. Everything after the forced step is the policy's. Each evaluation is a full
gb1 trial (push at 0.5 s, 2.5 s horizon, the frozen pass rule), ~8 s at 1 ms.

Search: a structured grid first (interpretable, ~150 evaluations), then CMA-ES over the continuous variables from the
best grid point when the grid finds nothing. "Not found" means no recovery under this family and budget; it is never
a statement of physical impossibility.

Usage: PYTHONPATH=src python -m ufall.decide grid <id> [procs]      id = ladder rung (Pfwd160) or gb1 row (D009)
       PYTHONPATH=src python -m ufall.decide ladder [procs]
       PYTHONPATH=src python -m ufall.decide replay <id> [dt]       the found plan at another timestep (pipeline test)
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")

import numpy as np  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402

OUTD = RESULTS / "unified" / "fall" / "decide"
T_PUSH = 0.5


def row_of(rid):
    from ufall.control import by_id
    from wbc.bench_g1 import sample
    return by_id(rid) or _rung(rid) or next(r for s in ("dev", "held") for r in sample(s) if r["id"] == rid)


def _rung(rid):
    """A ladder-style flat push beyond the defined rungs: P<fwd|back|left|right><N> = N newtons for 0.15 s."""
    import re
    mt = re.fullmatch(r"P(fwd|back|left|right)(\d+)", rid)
    if not mt:
        return None
    u = {"fwd": [1.0, 0.0, 0.0], "back": [-1.0, 0.0, 0.0], "left": [0.0, 1.0, 0.0], "right": [0.0, -1.0, 0.0]}[mt.group(1)]
    return dict(id=rid, robot="G1", push=[float(mt.group(2)), 0.15, u], kind="flat", set="control")


def make_policy(plan):
    import ubal.margin_policy as MP
    from ubal.stepper import _rot, _yaw

    class DecisionPolicy(MP.MarginPolicy):
        def __init__(self, ctl, S, facts, situation, **kw):
            super().__init__(ctl, S, facts, situation, **kw)
            self.plan = plan
            self._forced = False
            self.forced_event = None

        def update(self, d, t):
            p = self.plan
            if p.get("t_trig") is not None and not self._forced and t < p["t_trig"]:
                # hold (ankle/hip only) until the forced step: the forced step is the FIRST step, not the policy's
                saved, self.max_steps = self.max_steps, 0
                try:
                    return super().update(d, t)
                finally:
                    self.max_steps = saved
            if (p.get("t_trig") is not None and not self._forced and self.step is None
                    and t >= p["t_trig"] and len(self.ctl.stance) == 2):
                self._forced = True
                stance = list(self.ctl.stance)
                feet = {f["side"]: f["body"] for f in self.facts["feet"]}
                swing = feet[p["swing"]]
                if swing not in stance:
                    return super().update(d, t)
                m, tgt, T = self.margin_of(d, t, stance, swing=swing)
                Rp = _rot(_yaw(d.xmat[self.pelvis].reshape(3, 3)))
                if tgt is None:      # no admissible foothold in the policy's reach set: step from the home position
                    tgt = d.xpos[self.pelvis][:2] + Rp @ self.home[swing]
                tgt = np.asarray(tgt)[:2] + Rp @ np.array([p.get("dx", 0.0), p.get("dy", 0.0)])
                T = float(np.clip(T * p.get("T_scale", 1.0), 0.15, 0.9))
                self.forced_event = dict(t=round(float(t), 4), swing=p["swing"], target=[round(float(x), 4) for x in tgt],
                                         T=round(T, 3), m_policy=None if m is None else round(float(m), 4))
                self.events.append(dict(ev="forced_step", **self.forced_event))
                self._start_step(d, t, swing, tgt, T, 0.05)
                self.t_next = t + MP.DECIDE
                return
            return super().update(d, t)

    return DecisionPolicy


def simulate(row, plan, dt=1e-3):
    """One gb1 trial under the plan. Returns the graded record (ok, reason, decision events)."""
    import ubal.margin_policy as MP
    import wbc.grid as Gm
    from wbc.run import rollout
    P = json.loads(Gm.PREREG.read_text())
    sit = Gm._situation(row)
    MP.BORROW = bool(plan.get("borrow", False))
    Pol = make_policy(plan)
    t0 = time.time()
    try:
        r = rollout("G1", dt=dt, T=P["horizon_s"], push=row["push"], t_push=P["t_push_s"], cond=sit,
                    stepper=lambda ctl, S, facts: Pol(ctl, S, facts, sit))
    except Exception as exc:
        return dict(ok=False, reason=f"ERROR {type(exc).__name__}: {exc}", plan=plan, wall_s=round(time.time() - t0, 1))
    ev = [e for e in r.get("events", []) if e.get("ev") == "forced_step"]
    return dict(ok=bool(r["ok"]), reason=r["reason"], n_steps=r.get("n_steps"), decision=r.get("decision"),
                forced=ev[0] if ev else None, plan=plan, dt=dt, wall_s=round(time.time() - t0, 1))


def verify(row, plan, dt=1e-3):
    """The trial under the plan with the constraint families recorded (ufall.capacity) and the frozen pass rule
    evaluated here step by step, at any timestep: the promotion record."""
    import mujoco
    import ubal.margin_policy as MP
    import wbc.grid as Gm
    from wbc.run import make, CTRL_DT, _up, _bad_contact, TH
    from wbc.model import backemf_all
    from ufall.capacity import Scorer
    from ufall.harness import head_geom
    P = json.loads(Gm.PREREG.read_text())
    sit = Gm._situation(row)
    MP.BORROW = bool(plan.get("borrow", False))
    Pol = make_policy(plan)
    S, facts, R, ctl = make("G1", dt, sit)
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]
    mujoco.mj_forward(m, d)
    h0 = float(d.subtree_com[0][2])
    stp = Pol(ctl, S, facts, sit)
    torso = facts["torso"]
    dt_s = float(m.opt.timestep)
    every = max(1, int(round(CTRL_DT / dt_s)))
    t_push, horizon = P["t_push_s"], P["horizon_s"]
    force, dur, direction = row["push"]
    fvec = float(force) * np.asarray(direction, float) / max(np.linalg.norm(direction), 1e-12)
    push_end = t_push + float(dur)
    floor_like = {facts["floor"]} | {facts[k] for k in ("bar", "stair") if facts.get(k, -1) >= 0}
    sc = Scorer(m, R, floor_like, head_geom(m))
    reason = None
    window = []                       # the frozen rule averages (v, w, up, z) over the quiet window (wbc.run.rollout)
    Jc = np.zeros((3, m.nv))
    n = int(round(horizon / dt_s))
    for s in range(n):
        t = s * dt_s
        if s % every == 0:
            mujoco.mj_forward(m, d); stp.update(d, t); ctl.tick(d, t)
        backemf_all(m, d, R)
        d.xfrc_applied[:] = 0
        if t_push <= t < push_end:
            d.xfrc_applied[torso, :3] = fvec
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qacc).all():
            reason = "DIVERGED"; break
        sc.step(d, t)
        z, up = float(d.subtree_com[0][2]), float(_up(d, torso))
        if reason is None and _bad_contact(m, d, facts, TH["contact_n"]): reason = "FORBIDDEN_CONTACT"
        if reason is None and z < TH["h_fall"] * h0: reason = "COLLAPSED"
        if reason is None and up < 0.5: reason = "TIPPED"
        if reason: break
        if t >= horizon - TH["quiet_s"]:
            mujoco.mj_jacSubtreeCom(m, d, Jc, 0)
            window.append((float(np.linalg.norm(Jc @ d.qvel)), float(np.linalg.norm(d.cvel[torso][:3])), up, z))
    v_m, w_m, up_m, z_m = (float(np.mean([w[i] for w in window])) for i in range(4)) if window else (9.0, 9.0, 0.0, 0.0)
    if reason is None and (v_m >= TH["v_max"] or w_m >= TH["w_max"] or up_m < TH["up_end"] or z_m < TH["h_frac"] * h0):
        reason = "NOT_QUIET"
    rec = sc.record()
    rec.update(ok=reason is None, reason=reason, dt=dt_s, plan=plan, v_end=round(v_m, 3), w_end=round(w_m, 3), up_end=round(up_m, 3),
               z_end_frac=round(z_m / h0, 3), n_steps=stp.n_steps, forced=stp.forced_event, settled=reason is None,
               head_hit=rec["head_peak_bw"] > 0)
    return rec


def _eval(args):
    rid, plan, dt = args
    return simulate(row_of(rid), plan, dt)


def grid_plans(row):
    push_end = T_PUSH + float(row["push"][1])
    plans = [dict(), dict(borrow=True)]                     # the unmodified policy first, then with the hip strategy on
    for trig in (-0.1, -0.05, 0.0, 0.05, 0.1, 0.15):        # relative to push end (the push lasts 0.15–0.2 s)
        for swing in ("left", "right"):
            for dx in (-0.08, 0.0, 0.08):
                for dy in (-0.08, 0.0, 0.08):
                    for Ts in (1.0, 1.3):
                        plans.append(dict(t_trig=round(push_end + trig, 3), swing=swing, dx=dx, dy=dy, T_scale=Ts, borrow=False))
    return plans


def grid(rid, procs=8, dt=1e-3):
    from multiprocessing import Pool
    OUTD.mkdir(parents=True, exist_ok=True)
    out = OUTD / f"{rid}_grid.json"
    row = row_of(rid)
    plans = grid_plans(row)
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(_eval, [(rid, p, dt) for p in plans], chunksize=1)
    base = res[0]
    oks = [r for r in res[1:] if r["ok"]]
    if base["ok"]:
        print("GRID", rid, "note: the unmodified policy already recovers this case", flush=True)
    rec = dict(id=rid, row=row, dt=dt, n_plans=len(plans), base=base, n_ok=len(oks),
               found=oks[:20], all=[dict(ok=r["ok"], reason=r["reason"], plan=r["plan"]) for r in res],
               wall_min=round((time.time() - t0) / 60, 1))
    out.write_text(json.dumps(rec, indent=1))
    print("GRID", rid, "base", base["ok"], base["reason"], "| plans", len(plans), "recovered", len(oks),
          "| wall", rec["wall_min"], "min", flush=True)
    return rec


def cma(rid, evals=160, procs=8, dt=1e-3, seed=1):
    """Solver comparison at equal budget: CMA-ES over (t_trig offset, dx, dy, T_scale) for each swing foot, started
    from the policy's default decision; 80 evaluations per foot by default (the grid used 218)."""
    import cma as cmalib
    from multiprocessing import Pool
    OUTD.mkdir(parents=True, exist_ok=True)
    row = row_of(rid)
    push_end = T_PUSH + float(row["push"][1])
    def plan_of(x, swing):
        # trigger from the push start (push_end − dur) to +0.15 s after push end; the grid showed the earliest trigger
        # is the only one that comes close, so the continuous search can go earlier than the grid did
        dur = float(row["push"][1])
        return dict(t_trig=round(push_end + (-dur + (dur + 0.15) * 0.5 * (1 + float(np.tanh(x[0])))), 3), swing=swing,
                    dx=round(0.12 * float(np.tanh(x[1])), 3), dy=round(0.12 * float(np.tanh(x[2])), 3),
                    T_scale=round(float(np.exp(0.4 * np.tanh(x[3]))), 3), borrow=False)
    rec = dict(id=rid, row=row, evals_per_foot=evals // 2, seed=seed, found=[], hist={})
    t0 = time.time()
    with Pool(procs) as pool:
        for swing in ("left", "right"):
            es = cmalib.CMAEvolutionStrategy(np.zeros(4), 0.7, {"maxfevals": evals // 2, "seed": seed, "verbose": -9, "popsize": 8})
            hist = []
            while not es.stop():
                X = es.ask()
                res = pool.map(_eval, [(rid, plan_of(x, swing), dt) for x in X])
                # objective: recovered → 0; else distance to the pass rule is unavailable here, so 1 + a tie-break on the
                # number of steps the policy needed afterwards (fewer = closer to a clean recovery)
                J = [0.0 if r["ok"] else 1.0 + 0.1 * (r.get("n_steps") or 3) for r in res]
                es.tell(X, J)
                hist.append(min(J))
                rec["found"] += [r for r in res if r["ok"]]
            rec["hist"][swing] = hist
    rec["wall_min"] = round((time.time() - t0) / 60, 1)
    (OUTD / f"{rid}_cma.json").write_text(json.dumps(rec, indent=1))
    print("CMA", rid, "recovered", len(rec["found"]), "of", evals, "| wall", rec["wall_min"], "min", flush=True)
    return rec


def ladder(procs=8):
    from ufall.control import rows
    first = ["Pfwd160", "Pback160", "Pleft120"]           # the targets v5.1 fails, then the rest
    for r in sorted(rows(), key=lambda r: (r["id"] not in first, r["id"])):
        if (OUTD / f"{r['id']}_grid.json").exists():
            continue
        grid(r["id"], procs)


def failures(procs=8):
    """The gb1 dev failures of v5.1 that have a floor (strip rows excluded: the bar is a beam over a void)."""
    from ufall.oracle import fail_ids
    for rid in fail_ids("dev", 1e-3):
        row = row_of(rid)
        if row.get("kind") == "narrow_x" or (OUTD / f"{rid}_grid.json").exists():
            continue
        grid(rid, procs)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "cma":
        cma(a[1], int(a[2]) if len(a) > 2 else 160, int(a[3]) if len(a) > 3 else 8)
    elif a[0] == "failures":
        failures(int(a[1]) if len(a) > 1 else 8)
    elif a[0] == "grid":
        grid(a[1], int(a[2]) if len(a) > 2 else 8)
    elif a[0] == "ladder":
        ladder(int(a[1]) if len(a) > 1 else 8)
    elif a[0] == "replay":
        rid, dt = a[1], float(a[2]) if len(a) > 2 else 5e-4
        g = json.loads((OUTD / f"{rid}_grid.json").read_text())
        for f in g["found"][:3]:
            r = simulate(row_of(rid), f["plan"], dt)
            print("REPLAY", rid, dt, r["ok"], r["reason"], r["plan"], flush=True)
