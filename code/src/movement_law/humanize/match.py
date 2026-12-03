"""human-demo-goal/v0 -> ordered attempts on a body. Ladder: (1) the exact effect (full goal); (2) an alternative strategy or a PARTIAL decomposition.
A partial run is reported separately and never counted as completing the demo's goal. Nothing here reads the demo's actuation."""
import numpy as np


def plan_attempts(goal, legged=False):
    """[(label, skill, params, full)] for a goal dict. Poses are in the demo's own task frame (the skills place the layout rigidly in the body's workspace).
    legged=True uses the <skill>_legged wrappers (a balancing legged base, e.g. the G1). Substitutions are stated in the label."""
    fam = goal["effect"].get("family")
    if fam is not None:
        att = _attempts_family(goal, fam)
        if legged:                                   # infeasibility -> alternative: the palm-down cage first (the body's rated grasp), then the pinch
            cage = {"lift_hold": "cage_lift_hold", "pick_place": "cage_pick_place"}
            att = [(f"{lab} [palm-down cage]", cage[sk], pr, full) for lab, sk, pr, full in att if sk in cage] + att
        return [(lab, sk + ("_legged" if legged else ""), pr, full) for lab, sk, pr, full in att]
    return [(lab, sk + ("_legged" if legged else ""), pr, full) for lab, sk, pr, full in _attempts_push(goal)]


def _attempts_push(goal):
    o = goal["objects"][0]; s = o["start_pose_m_rad"]; t = goal["target_pose_m_rad"]; e = goal["effect"]; tol = goal.get("tolerance", {})
    out = [("push_to_pose", "push_to_pose", dict(start=s, target=t, tol_xy=tol.get("pos_m", 0.02), tol_yaw=tol.get("rot_rad", 0.2)), True)]
    if abs(e["rotation_rad"]) <= tol.get("rot_rad", 0.2):           # no in-plane rotation needed: a straight push is a complete alternative strategy
        out.append(("push_object(translation)", "push_object", dict(start=s[:2], target=t[:2]), True))
    else:
        out.append(("push_object(translation only)", "push_object", dict(start=s[:2], target=t[:2]), False))
    return out


def _attempts_family(goal, fam):
    """robomimic-style 3-D effects. Object model: a 4 cm cube stand-in (the demo object's shape is not modelled; stated)."""
    o = goal["objects"][0]; s, t = o["start_pose_m_rad"], goal["target_pose_m_rad"]; e = goal["effect"]
    if fam == "lift":
        return [("lift_hold(demo lift, cube stand-in)", "lift_hold", dict(lift=max(0.03, round(e["lift_peak_m"] * 0.9, 3))), True)]
    if fam == "relocate":
        return [("pick_place(demo displacement, cube stand-in, bin not modelled)", "pick_place", dict(start=s[:2], target=t[:2]), True)]
    if fam == "assemble":
        return [("ring_over_peg(demo nut start -> peg)", "ring_over_peg", dict(start=s[:2], target=t[:2]), True),
                ("pick_place(nut relocation only)", "pick_place", dict(start=s[:2], target=t[:2]), False)]
    if fam == "transport":                                       # bimanual handover: the object's displacement, done by one arm (handover not modelled)
        return [("pick_place(object displacement only; the two-arm handover is not modelled)", "pick_place", dict(start=s[:2], target=t[:2]), False)]
    if fam == "hang":                                            # insert the frame + hang the tool: the frame insertion as a ring-over-peg, the hang not modelled
        return [("ring_over_peg(frame insertion only; hanging the tool not modelled)", "ring_over_peg", dict(start=s[:2], target=t[:2]), False)]
    return []


def run_goal(body, goal, dt=1e-3, seed=0, nulls=False, legged=False):
    """Walk the ladder: stop at the first FULL attempt that passes. Returns a result dict (status FULL_PASS | FULL_FAIL | PARTIAL_ONLY | UNSUPPORTED)."""
    from movement_law.runner import run_episode
    attempts = plan_attempts(goal, legged=legged); log = []; status = "UNSUPPORTED"
    for label, skill, params, full in attempts:
        r = run_episode(body, skill, params=params, dt=dt, seed=seed)
        log.append(dict(label=label, skill=skill, full=full, ok=r["ok"], reasons=r["reasons"][:2], metrics=r["metrics"], wall_s=r["wall_s"], construction_error=bool(r.get("construction_error"))))
        if r["ok"] and full: status = "FULL_PASS"; break
        if r["ok"] and not full and status != "FULL_FAIL": status = "PARTIAL_ONLY"
        if not r["ok"] and full and status == "UNSUPPORTED": status = "FULL_FAIL"
    res = dict(episode=goal["source"]["episode"], body=body if isinstance(body, str) else body.name, dt=dt, seed=seed, status=status, attempts=log)
    if nulls and log:                                               # do-nothing controllers on the SAME scene must fail the same goal
        from movement_law.certify.vacuity import FACTORIES
        lab = log[-1]["label"]; a = next(x for x in attempts if x[0] == lab); res["nulls"] = {}
        for n, fac in FACTORIES.items():
            rn = run_episode(body, a[1], params=a[2], dt=dt, seed=seed, controller_factory=fac); res["nulls"][n] = bool(rn["ok"])
        res["non_vacuous"] = not any(res["nulls"].values())
    return res
