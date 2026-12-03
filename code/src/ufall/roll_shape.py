"""Derive the roll shape: search the posture (within joint ranges, stock model) whose rolling profile best satisfies,
in strict priority order (all from intrinsic properties, no style input):
  0. no self-penetration (self-contact pairs deeper than 1 cm)
  1. the head never supports the body (head_arc = 0; the only declared input: sensor payload)
  2. no weak part supports it (weak_arc = 0; links with derived capacity < 1 BW)
  3. the sharpest corner is as small as possible (an exterior angle φ turns rolling into an impact ~ ω r sin φ)
Lexicographic score = 1e3·pen + 1e2·head_arc + 1e1·weak_arc + max_corner/90. Search: CMA-ES from standing.
Sagittal-symmetric parameterisation for the forward/back roll (axis y): hip pitch, knee, ankle pitch, waist pitch,
shoulder pitch, shoulder roll (mirrored), elbow, wrist pitch.
Usage: PYTHONPATH=src python -m ufall.roll_shape [evals]
"""
import json
import sys

import numpy as np
import mujoco
import cma

from movement_law.paths import RESULTS
import os

from ufall.rollability import profile, vuln_map

PARAMS = [("hip_pitch", True), ("knee", True), ("ankle_pitch", True), ("waist_pitch", False),
          ("shoulder_pitch", True), ("shoulder_roll", "mirror"), ("elbow", True), ("wrist_pitch", True)]


def joint_ids(m):
    out = []
    for nm, sym in PARAMS:
        if sym is False:
            out.append([(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_joint"), 1.0)])
        else:
            sgn = -1.0 if sym == "mirror" else 1.0
            out.append([(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"left_{nm}_joint"), 1.0),
                        (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"right_{nm}_joint"), sgn)])
    return out


def make_q(m, q0, J, x):
    q = q0.copy()
    for (pairs, xi) in zip(J, x):
        lo, hi = m.jnt_range[pairs[0][0]]
        v = lo + (hi - lo) * (0.5 + 0.5 * np.tanh(xi))   # unbounded -> joint range of the left/primary joint
        for jid, sgn in pairs:
            lo2, hi2 = m.jnt_range[jid]
            q[m.jnt_qposadr[jid]] = np.clip(sgn * v if sgn < 0 else v, lo2, hi2)
    return q


def self_pen(m, q):
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    pen = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if m.geom_bodyid[c.geom1] != 0 and m.geom_bodyid[c.geom2] != 0 and c.dist < -0.01:
            pen += -c.dist
    return pen


def main(evals=600):
    from wbc.model import build
    S, f, R = build("G1", 1e-3)
    m = S["m"]
    I = json.loads((RESULTS / "unified" / "fall" / "intrinsic.json").read_text())[0]["links"]
    cap_down = vuln_map(I) if os.environ.get("ROLL_WEAK", "vuln") == "vuln" else \
        {l["body"]: l["capacity_bw"]["down(-z)"] or 99 for l in I}
    q0 = S["q_settled"].copy()
    q0[:3] = [0, 0, 1.0]          # float the body: shape only, not contact with the floor
    q0[3:7] = [1, 0, 0, 0]
    J = joint_ids(m)
    axis = [0, 1, 0]

    v3 = os.environ.get("ROLL_V3") == "1"
    AXES = {"y": [0, 1, 0], "x": [1, 0, 0], "xy": [1, 1, 0], "x-y": [1, -1, 0]}
    from ufall.harness import reach_time_q
    qs = S["q_settled"]

    def score(x):
        q = make_q(m, q0, J, x)
        pen = self_pen(m, q)
        if not v3:
            r = profile(S, q, axis, cap_down)
            return 1e3 * pen + 1e2 * r["head_arc"] + 1e1 * r["weak_arc"] + r["max_corner"] / 90.0, r
        # v3: exposure judged in 3-D (worst over four rolling planes) and reachability measured, in priority order:
        # self-penetration > head > vulnerable parts > reach time > sharpest corner
        prof = {k: profile(S, q, a, cap_down) for k, a in AXES.items()}
        head = max(p_["head_arc"] for p_ in prof.values())
        weak = max(p_["weak_arc"] for p_ in prof.values())
        corner = max(p_["max_corner"] for p_ in prof.values())
        qa = qs.copy()
        qa[7:] = q[7:]
        tr = reach_time_q(S, R, qa[R["qad"]]) if pen < 1e-9 and head == 0 and weak == 0 else 1.0
        r = dict(head_arc=head, weak_arc=weak, max_corner=corner, t_reach=round(tr, 3),
                 per_axis={k: dict(arc=v["arc_by_link"], corner=v["max_corner"]) for k, v in prof.items()})
        return 1e4 * pen + 1e3 * head + 1e2 * weak + 10 * tr + corner / 90.0, r

    # start from the standing angles mapped back through tanh
    x0 = np.zeros(len(J))
    es = cma.CMAEvolutionStrategy(x0, 0.8, {"maxfevals": evals, "seed": 1, "verbose": -9})
    best = (np.inf, None, None)
    while not es.stop():
        X = es.ask()
        F = []
        for x in X:
            s, r = score(x)
            F.append(s)
            if s < best[0]:
                best = (s, x.copy(), r)
        es.tell(X, F)
    s, x, r = best
    q = make_q(m, q0, J, x)
    ang = {nm: round(float(q[m.jnt_qposadr[J[i][0][0]]]), 3) for i, (nm, _) in enumerate(PARAMS)}
    stand = profile(S, q0, axis, cap_down)
    res = dict(axis="y (forward/back roll)", score=round(float(s), 3), posture_rad=ang, profile=r,
               standing_profile=stand, self_penetration_m=round(self_pen(m, q), 4), evals=evals)
    out = RESULTS / "unified" / "fall" / os.environ.get("ROLL_OUT", "roll_shape_pitch.json")
    out.write_text(json.dumps(dict(res, q=q.tolist()), indent=1))
    print("RESULT", json.dumps(res, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 600)
