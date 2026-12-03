"""Forensic recorder: one gb1 trial under v5.1 (or a decide plan), with the physical and decision state recorded at
every control tick (20 ms): COM, COM velocity, centroidal angular momentum, capture point, pelvis height, foot
positions and normal forces, the policy's hold margin and best step candidate, the active step target and the swing
foot's actual position, actuator torque/speed utilisation, hard-stop reaction, the trial verdict.

Usage: PYTHONPATH=src python -m ufall.forensic <id> [plan.json]   → results/unified/fall/forensic/<id>[_plan].npz + .json
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")

import numpy as np
import mujoco

from movement_law.paths import RESULTS

OUT = RESULTS / "unified" / "fall" / "forensic"


def record(rid, plan=None, dt=1e-3, horizon=None, v6=None, stepper=None, name=None, save=True):
    """v6: a MarginV6 flag string (closed loop, no plan) instead of v5.1 + plan. stepper: a factory
    (ctl, S, facts, sit) -> policy, overriding both. name: output stem."""
    import ubal.margin_policy as MP
    import wbc.grid as Gm
    from wbc.run import make, CTRL_DT, _up, _bad_contact, TH
    from wbc.model import backemf_all
    from ufall.decide import row_of, make_policy
    from ufall.capacity import Scorer
    from ufall.harness import head_geom
    row = row_of(rid)
    P = json.loads(Gm.PREREG.read_text())
    sit = Gm._situation(row)
    plan = plan or {}
    MP.BORROW = bool(plan.get("borrow", False))
    if stepper is not None:
        Pol = stepper
    elif v6 is not None:
        from ubal.margin_v6 import MarginV6
        Pol = lambda ctl, S, facts, sit: MarginV6(ctl, S, facts, sit, flags=v6)  # noqa: E731
    else:
        Pol = make_policy(plan)
    S, facts, R, ctl = make("G1", dt, sit)
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]
    mujoco.mj_forward(m, d)
    h0 = float(d.subtree_com[0][2])
    stp = Pol(ctl, S, facts, sit)
    torso = facts["torso"]; pelvis = 1
    feet = {f["side"]: f["body"] for f in facts["feet"]}
    foot_geoms = {f["side"]: set(f["geoms"]) for f in facts["feet"]}
    dt_s = float(m.opt.timestep)
    every = max(1, int(round(CTRL_DT / dt_s)))
    t_push, T = P["t_push_s"], horizon or P["horizon_s"]
    force, dur, direction = row["push"]
    fvec = float(force) * np.asarray(direction, float) / max(np.linalg.norm(direction), 1e-12)
    push_end = t_push + float(dur)
    floor_like = {facts["floor"]} | {facts[k] for k in ("bar", "stair") if facts.get(k, -1) >= 0}
    sc = Scorer(m, R, floor_like, head_geom(m))
    Jc = np.zeros((3, m.nv)); f6 = np.zeros(6)
    rows = []
    reason = None
    n = int(round(T / dt_s))
    for s in range(n):
        t = s * dt_s
        if s % every == 0:
            mujoco.mj_forward(m, d)
            stp.update(d, t)
            ctl.tick(d, t)
            # --- record
            mujoco.mj_subtreeVel(m, d)
            mujoco.mj_jacSubtreeCom(m, d, Jc, 0)
            com = d.subtree_com[0].copy(); comv = Jc @ d.qvel
            L = d.subtree_angmom[0].copy()
            fz = {k: 0.0 for k in feet}
            for i in range(d.ncon):
                c = d.contact[i]
                for k, gs in foot_geoms.items():
                    if c.geom1 in gs or c.geom2 in gs:
                        mujoco.mj_contactForce(m, d, i, f6); fz[k] += abs(f6[0])
            fp = {k: d.xpos[b].copy() for k, b in feet.items()}
            z_st = min(p[2] for p in fp.values())
            h = max(com[2] - z_st, 0.2); w = np.sqrt(9.81 / h)
            xi = com[:2] + comv[:2] / w
            tgt = None if stp.step is None else getattr(stp, "cur_target", None)
            swing = None if stp.step is None else stp.step.get("body") if isinstance(stp.step, dict) else getattr(stp.step, "body", None)
            rows.append(dict(t=round(t, 3), com=com.tolist(), comv=comv.tolist(), L=L.tolist(), xi=xi.tolist(),
                             pelvis_z=float(d.xpos[pelvis][2]), up=float(_up(d, torso)),
                             foot={k: v.tolist() for k, v in fp.items()}, fz=fz, stance=[k for k, b in feet.items() if b in ctl.stance],
                             m_hold=None if not stp.margins else stp.margins[-1][1], best_margin=stp.best_margin,
                             stepping=stp.step is not None, swing=str(swing) if swing is not None else None,
                             target=None if tgt is None else np.asarray(tgt).tolist(), n_steps=stp.n_steps,
                             util_real=sc.real_peak, util_speed=sc.qd_peak, util_limit=sc.limit_peak, limit_joint=sc.limit_joint,
                             tau=np.abs(d.qfrc_actuator[R["dof"]] / R["tau"]).max() if len(rows) else 0.0))
        backemf_all(m, d, R)
        d.xfrc_applied[:] = 0
        if t_push <= t < push_end:
            d.xfrc_applied[torso, :3] = fvec
        mujoco.mj_step(m, d)
        sc.step(d, t)
        z, up = float(d.subtree_com[0][2]), float(_up(d, torso))
        if reason is None and _bad_contact(m, d, facts, TH["contact_n"]): reason = "FORBIDDEN_CONTACT"
        if reason is None and z < TH["h_fall"] * h0: reason = "COLLAPSED"
        if reason is None and up < 0.5: reason = "TIPPED"
        if reason: break
    ev = [e for e in stp.events if e.get("ev") in ("trigger", "forced_step", "touchdown", "land", "no_ground", "plan_check")]
    rec = dict(id=rid, plan=plan, v6=v6, dt=dt, reason=reason, t_end=round(t, 3), push_end=push_end, h0=h0, n_steps=stp.n_steps,
               events=ev, kinds=stp.kinds, families=sc.families(), rows=rows)
    rec["stepper_obj"] = stp
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        name = name or (rid + ("_plan" if plan else "") + (f"_v6_{v6.replace(',', '+')}" if v6 is not None else ""))
        (OUT / f"{name}.json").write_text(json.dumps({k: v for k, v in rec.items() if k != "stepper_obj"}, default=float))
    return rec


def summary(rec):
    rows = rec["rows"]; pe = rec["push_end"]
    print(f"== {rec['id']} plan={rec['plan'] or 'v5.1'}  reason {rec['reason']} at {rec['t_end']} s, steps {rec['n_steps']}, kinds {rec['kinds']}")
    print("   events:", [(e.get("ev"), e.get("t"), e.get("target"), e.get("m_step")) for e in rec["events"]][:10])
    for r in rows:
        if r["t"] < 0.45 or r["t"] > rec["t_end"] + 0.01: continue
        if abs((r["t"] * 100) % 10) > 1e-6 and r["t"] > pe + 0.3: continue   # every 0.1 s after the push
        print(f"   t {r['t']:.2f} com ({r['com'][0]:+.3f},{r['com'][1]:+.3f},{r['com'][2]:.3f}) v ({r['comv'][0]:+.2f},{r['comv'][1]:+.2f}) "
              f"xi ({r['xi'][0]:+.3f},{r['xi'][1]:+.3f}) L ({r['L'][0]:+.2f},{r['L'][1]:+.2f},{r['L'][2]:+.2f}) pz {r['pelvis_z']:.3f} up {r['up']:.2f} "
              f"m_hold {r['m_hold'] if r['m_hold'] is None else round(r['m_hold'],3)} best {None if r['best_margin'] is None else round(r['best_margin'],3)} "
              f"stance {r['stance']} fz L{r['fz']['left']:.0f}/R{r['fz']['right']:.0f} "
              f"{'STEP ' + str(r['swing']) + ' tgt ' + str([round(x,3) for x in r['target']]) if r['stepping'] and r['target'] else ''} "
              f"footL ({r['foot']['left'][0]:+.3f},{r['foot']['left'][1]:+.3f},{r['foot']['left'][2]:.3f}) footR ({r['foot']['right'][0]:+.3f},{r['foot']['right'][1]:+.3f},{r['foot']['right'][2]:.3f}) "
              f"| util real {r['util_real']:.2f} spd {r['util_speed']:.2f} lim {r['util_limit']:.2f}")
    print("   families:", json.dumps(rec["families"]["joint"]["stop_peak_nm"]), rec["families"]["contact"]["peak_n"])


if __name__ == "__main__":
    a = sys.argv[1:]
    plan = json.loads(open(a[1]).read()) if len(a) > 1 else None
    summary(record(a[0], plan))
