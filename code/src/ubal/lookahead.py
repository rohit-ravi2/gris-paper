"""Post-contact recoverability lookahead (experiment of 2026-11-03 night).

Hypothesis: MarginV6's remaining regressions come from ranking steps by an instantaneous capture margin instead of
by their predicted post-contact consequence. Test, offline: at a decision tick, branch the (deterministic) trial —
hold, or step with a candidate (foot, target offset, swing time) — execute each branch in the real model under the
same policy afterwards, and score the state a fixed time after touchdown: COM speed, centroidal angular momentum,
the policy's own hold margin, support geometry, and the eventual verdict. Compare with the margin ranking.

Usage: PYTHONPATH=src python -m ubal.lookahead case <id> <flags> <t_dec> [procs]
       PYTHONPATH=src python -m ubal.lookahead suite [procs]         the cases of the night
Results: results/unified/fall/lookahead/<id>_<t>.json
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")

import numpy as np

from movement_law.paths import RESULTS
from ubal.margin_v6 import MarginV6, DECIDE
from ubal.stepper import _rot, _yaw

OUT = RESULTS / "unified" / "fall" / "lookahead"
POST = 0.4          # s after touchdown at which the post-contact state is scored


class Probe(MarginV6):
    """MarginV6 with one overridden decision at t_dec: 'hold' (no step for hold_s) or a step (swing side, offset
    dx/dy in the pelvis frame from the policy's own best foothold for that foot, swing time T). Records the policy's
    own view at t_dec (hold margin, best candidate per foot) whatever the override."""

    def __init__(self, ctl, S, facts, situation, flags="fast,anchor,gate", override=None, **kw):
        super().__init__(ctl, S, facts, situation, flags=flags, **kw)
        self.ov = override
        self.ov_done = False
        self.view = None
        self.fixed_step = False          # re-aim disabled for the overridden step (fixed touchdown target)

    def _reaim(self, d, t):
        if self.fixed_step:
            return
        return super()._reaim(d, t)

    def _adjust_swing(self, d, t):
        if self.fixed_step:
            return
        return super()._adjust_swing(d, t)

    def _land(self, d, t, why):
        self.fixed_step = False
        return super()._land(d, t, why)

    def update(self, d, t):
        ov = self.ov
        if ov is not None and not self.ov_done and t >= ov["t"] - 1e-9:
            if self.step is not None or len(self.ctl.stance) < 2:
                return super().update(d, t)
            self.ov_done = True
            stance = list(self.ctl.stance)
            m_hold, _ = self.margin_of(d, t, stance)
            feet = {f["side"]: f["body"] for f in self.facts["feet"]}
            per = {}
            for side, b in feet.items():
                m, tgt, T = self.margin_of(d, t, stance, swing=b)
                per[side] = dict(m=None if m is None or not np.isfinite(m) else float(m), tgt=None if tgt is None else [float(x) for x in tgt[:2]], T=float(T))
            self.view = dict(t=float(t), m_hold=float(m_hold), per_foot=per, qpos=d.qpos.copy().tolist(), qvel=d.qvel.copy().tolist())
            self.events.append(dict(ev="ov_view", **self.view))
            if ov["action"] == "hold":
                self.t_next = t + ov.get("hold_s", 0.1)
                self.events.append(dict(t=round(float(t), 4), ev="ov_hold"))
                return
            swing = feet[ov["swing"]]
            Rp = _rot(_yaw(d.xmat[self.pelvis].reshape(3, 3)))
            base = per[ov["swing"]]["tgt"]
            if base is None:
                base = (d.xpos[self.pelvis][:2] + Rp @ self.home[swing]).tolist()
            tgt = np.asarray(base) + Rp @ np.array([ov.get("dx", 0.0), ov.get("dy", 0.0)])
            T = float(np.clip(ov.get("T", per[ov["swing"]]["T"]), 0.25, 0.7))
            self.events.append(dict(t=round(float(t), 4), ev="ov_step", swing=ov["swing"], target=[round(float(x), 3) for x in tgt], T=T,
                                    reaim=bool(ov.get("reaim", True)), stance=[self.facts["feet"][i]["side"] for i in range(2) if self.facts["feet"][i]["body"] in stance]))
            self.fixed_step = not ov.get("reaim", True)
            self._start_step(d, t, swing, tgt, T, 0.05)
            self.t_next = t + DECIDE
            return
        return super().update(d, t)


def candidates(t_dec):
    c = [dict(t=t_dec, action="hold", hold_s=0.1), dict(t=t_dec, action="hold", hold_s=0.3)]
    for side in ("left", "right"):
        for dx, dy in ((0.0, 0.0), (-0.1, 0.0), (0.1, 0.0), (0.0, -0.1), (0.0, 0.1)):
            for T in (0.25, 0.4):
                c.append(dict(t=t_dec, action="step", swing=side, dx=dx, dy=dy, T=T))
    return c


def _branch(args):
    rid, flags, ov = args
    dt = ov.get("dt", 1e-3)
    from ufall.forensic import record
    rec = record(rid, v6=None, dt=dt, stepper=lambda ctl, S, facts, sit: Probe(ctl, S, facts, sit, flags=flags, override=ov), save=False)
    rows = rec["rows"]
    stp = rec["stepper_obj"]
    ev = {e["ev"]: e for e in stp.events if e.get("ev", "").startswith("ov_")}
    view = ev.get("ov_view")
    state0 = None if view is None else dict(qpos=view["qpos"], qvel=view["qvel"])
    # touchdown after the decision (for a step) or the decision time itself (hold)
    t_dec = ov["t"]
    tds = [e["t"] for e in stp.events if e.get("ev") == "touchdown" and e["t"] > t_dec]
    t_td = tds[0] if (ov["action"] == "step" and tds) else t_dec
    t_eval = t_td + POST
    row = next((r for r in rows if r["t"] >= t_eval), rows[-1])
    row0 = next((r for r in rows if r["t"] >= t_dec), rows[-1])
    rtd = next((r for r in rows if r["t"] >= t_td), rows[-1])
    achieved = None
    if ov["action"] == "step":
        achieved = dict(t=rtd["t"], foot=[round(x, 3) for x in rtd["foot"][ov["swing"]][:2]], v=round(float(np.linalg.norm(rtd["comv"][:2])), 3),
                        xi=[round(x, 3) for x in rtd["xi"]], landed=bool(tds))
    def metrics(r):
        return dict(t=r["t"], v=round(float(np.linalg.norm(r["comv"][:2])), 3), L=round(float(np.linalg.norm(r["L"])), 3),
                    m_hold=r["m_hold"], up=round(r["up"], 3), pz=round(r["pelvis_z"], 3), stance=r["stance"], n_steps=r["n_steps"])
    adjusts = [e for e in stp.events if e.get("ev") == "adjust" and t_dec <= e["t"] <= (t_td if t_td else t_dec)]
    executed = None if ov["action"] != "step" else dict(final_target=(adjusts[-1]["target"] if adjusts else (ev.get("ov_step") or {}).get("target")),
                                                        n_reaims=len(adjusts), T_requested=(ev.get("ov_step") or {}).get("T"),
                                                        swing_actual=None if not tds else round(t_td - t_dec, 3))
    return dict(override=ov, continuation=flags, dt=dt, ok=rec["reason"] is None, reason=rec["reason"], t_end=rec["t_end"], n_steps=rec["n_steps"],
                executed=executed, stance_at_touchdown=None if ov["action"] != "step" else rtd["stance"],
                view=view and {k: view[k] for k in ("t", "m_hold", "per_foot")}, state0=state0, applied=ev.get("ov_step") or ev.get("ov_hold"),
                t_touchdown=t_td if ov["action"] == "step" else None, achieved=achieved, at_decision=metrics(row0), post=metrics(row),
                families=dict(stops=rec["families"]["joint"]["stop_peak_nm"], stop_over_rating=rec["families"]["joint"]["stop_over_rating"],
                              foot_n=rec["families"]["contact"]["peak_n"].get("foot")))


def candidates_small(t_dec):
    # foot × swing time only: target offsets are erased by the policy's own mid-swing re-aim (Pback120@1.11 showed
    # byte-identical outcomes for all five offsets), so they are not a variable the continuation policy preserves
    c = [dict(t=t_dec, action="hold", hold_s=0.1)]
    for side in ("left", "right"):
        for T in (0.25, 0.32, 0.4):
            c.append(dict(t=t_dec, action="step", swing=side, dx=0.0, dy=0.0, T=T))
    return c


def case(rid, flags, t_dec, procs=4, small=False, cands=None, tag=None):
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    cands = cands or (candidates_small(t_dec) if small else candidates(t_dec))
    name = f"{rid}_{t_dec:g}" + (f"_{tag}" if tag else "")
    if (OUT / f"{name}.json").exists():
        return json.loads((OUT / f"{name}.json").read_text())
    import wbc.grid as Gm
    from wbc.run import make
    from ufall.decide import row_of
    make("G1", 1e-3, Gm._situation(row_of(rid)))      # build the scene once in the parent: workers must not race on it
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(_branch, [(rid, flags, c) for c in cands], chunksize=1)
    rec = dict(id=rid, flags=flags, t_dec=t_dec, post_s=POST, branches=res, wall_min=round((time.time() - t0) / 60, 1))
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float))
    report(rec)
    return rec


def report(rec):
    v = next((b["view"] for b in rec["branches"] if b["view"]), None)
    print(f"== {rec['id']} @ {rec['t_dec']} s [{rec['flags']}] policy view: hold {v and round(v['m_hold'], 3)} "
          f"per-foot {v and {k: (round(p['m'], 3) if p['m'] is not None else None, p['T']) for k, p in v['per_foot'].items()}} ({rec['wall_min']} min)")
    print("   candidate                         verdict     steps | post: v     L     m_hold  up   | stop/rating")
    for b in sorted(rec["branches"], key=lambda b: (not b["ok"], b["post"]["v"])):
        o = b["override"]
        name = "hold %.1f" % o["hold_s"] if o["action"] == "hold" else f"step {o['swing'][0]} dx{o['dx']:+.1f} dy{o['dy']:+.1f} T{o['T']}"
        p = b["post"]
        print(f"   {name:32s} {str(b['ok']):5s} {str(b['reason']):10s} {b['n_steps']}     | {p['v']:5.2f} {p['L']:5.2f} {('%+.3f' % p['m_hold']) if p['m_hold'] is not None else '  n/a '} {p['up']:4.2f} | {b['families']['stop_over_rating']:.2f}")


SUITE = [("Pback120", "fast,anchor,gate", 1.11), ("Pback120", "fast,anchor,gate", 0.545), ("Pback160", "fast,anchor,gate", 1.495),
         ("Pback160", "fast,anchor,gate", 0.545), ("Pleft120", "fast,anchor,gate", 0.606), ("Pleft120", "fast,anchor,gate", 1.013)]


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "case":
        case(a[1], a[2], float(a[3]), int(a[4]) if len(a) > 4 else 4)
    elif a[0] == "fixed":
        # Priority 2: fixed touchdown targets (re-aim off) vs the policy's re-aimed step, commanded vs achieved
        rid, flags, t = a[1], a[2], float(a[3])
        c = [dict(t=t, action="hold", hold_s=0.1)]
        for side in ("left", "right"):
            for dx in (-0.1, 0.0, 0.1):
                for dy in (-0.1, 0.0, 0.1):
                    c.append(dict(t=t, action="step", swing=side, dx=dx, dy=dy, T=0.32, reaim=False))
            c.append(dict(t=t, action="step", swing=side, dx=0.0, dy=0.0, T=0.32, reaim=True))
        case(rid, flags, t, int(a[4]) if len(a) > 4 else 6, cands=c, tag="fixed")
    elif a[0] == "dataset":
        # Priority 4: branches at the continuation policy's own trigger states (from its evaluation files) and at
        # sampled times on the four rungs; small candidate set; file tag = continuation
        flags = a[1]; procs = int(a[2]) if len(a) > 2 else 8
        tag = flags.replace(",", "+")
        d = RESULTS / "unified" / "fall" / "v6" / tag
        states = []
        for split in ("ladder", "dev"):
            for r in json.loads((d / f"{split}_0.001.json").read_text())["rows"]:
                trig = [e[1] for e in r.get("events", []) if e[0] == "trigger"][:2]
                states += [(r["id"], t) for t in trig if t > 0.0]
        for rid in ("Pback120", "Pback160", "Pfwd160", "Pleft120"):
            states += [(rid, t) for t in (0.52, 0.56, 0.6, 0.64, 0.68, 0.72)]
        print("dataset:", len(states), "states", flush=True)
        for rid, t in states:
            case(rid, flags, t, procs, small=True, tag=tag)
    elif a[0] == "times":
        # sampled decision times around the push (before the controller's own trigger and where it declines to step)
        rid, flags = a[1], a[2]
        for t in [float(x) for x in a[3].split(",")]:
            case(rid, flags, t, int(a[4]) if len(a) > 4 else 4, small=True)
    elif a[0] == "suite":
        for rid, flags, t in SUITE:
            if not (OUT / f"{rid}_{t:g}.json").exists():
                case(rid, flags, t, int(a[1]) if len(a) > 1 else 4)
