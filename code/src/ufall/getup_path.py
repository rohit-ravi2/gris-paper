"""L3 get-up: the DERIVED support-transition path executed on the whole-body QP.

The plan comes from the October platform (movement_discovery rise prior, priors/rise.support_path): a path of statically
certified poses over EVOLVING support sets, contacts released only when the certificate holds without them, limbs freed
and placed, an arm acquired as auxiliary support when the polygon vanishes. Nothing in it is authored. The executor is the
QP of November (wbc.qp.WBC: contact forces inside friction cones on what is touching, torque envelope, point holds).

Translation, node by node (no stage logic):
  stance   = the bodies of the node's active groups that are actually touching;
  COM      = the node's COM (height a weak preference, w_com_z);  trunk = the node's torso orientation;  posture = the node's q;
  a support body the node wants on the floor but which is not touching, or a freed limb on its way to be placed, gets a
  Cartesian task to its pose on the path;
  the clock advances only while every declared group is touching (a pause of at most GATE_MAX per node), as in
  movement_discovery.construction.rise (contact-indexed execution of a contact-indexed plan).
Usage: PYTHONPATH=src python -m ufall.getup_path <program> [dt] [tscale]      REC_NPZ=<path> records a clip (30 fps)."""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from wbc.qp import WBC  # noqa: E402
from wbc.model import build, backemf_all, contact_points, mu_floor, _support_contacts  # noqa: E402
from wbc.run import _up, CTRL_DT  # noqa: E402
from ufall.getup_wbc import local_points, slerp, KP_ORI, KP_COM  # noqa: E402

GATE_MAX = float(os.environ.get("GATE_MAX", "1.0"))     # s: longest pause at one node waiting for a declared contact
Z_STAND, Z_TOL = 0.72, 0.06                               # the program's standing rule (P27: pelvis within 6 cm of 0.72 m, tilt < 15 deg)
W_SWING = float(os.environ.get("GETUP_W_SWING", "300"))


def derive(pid, seed=0):
    """The certified support path for the program (platform plant), its contact groups (geom ids: the same model as the QP plant)."""
    from movement_discovery import runner
    from movement_discovery.construction.priors import rise as PR
    from engine import core
    asm = runner.assemble(pid, seed, "G1", "torque_knots+rise_prior"); st = asm["steps"][0]; rep, demand = st["rep"], st["demand"]
    S = rep.plant(demand, core.DT_OPT); r = rep.ref(S, demand)
    if not r.get("ok"):
        raise RuntimeError(f"no path: {r.get('reason')}")
    return r, PR.contact_groups(S)


def execute(pid, dt=1e-3, tscale=1.0, record=None, seed=0, verbose=True):
    r, gr = derive(pid, seed)
    S, facts, R = build("G1", dt, None); m = S["m"]; torso = facts["torso"]
    Q, A, tn, com = np.asarray(r["Q"]), [set(a) for a in r["active"]], np.asarray(r["t"]) * tscale, np.asarray(r["com"])
    nn = len(Q)
    g_bodies = {k: sorted({int(m.geom_bodyid[g]) for g in gs}) for k, gs in gr.items()}
    groups_all = sorted({k for a in A for k in a}); bodies_all = sorted({b for k in groups_all for b in g_bodies[k]})
    body_group = {b: k for k in groups_all for b in g_bodies[k]}
    nm = lambda b: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").replace("_link", "").replace("left_", "L").replace("right_", "R")
    # node kinematics on the QP plant (same model)
    dq = mujoco.MjData(m); quats = np.zeros((nn, 4)); bpos = np.zeros((nn, m.nbody, 3)); bquat = np.zeros((nn, m.nbody, 4))
    for i, q in enumerate(Q):
        dq.qpos[:] = q; mujoco.mj_forward(m, dq); quats[i] = dq.xquat[torso]; bpos[i] = dq.xpos; bquat[i] = dq.xquat
    # the point of each support body that touches first (its lowest collision geom), on the path and now: the en-route task drives
    # THAT point to where the path put it, so an orientation error cannot leave the fingertips hovering above the floor
    pair = set(int(x) for x in m.pair_geom1) | set(int(x) for x in m.pair_geom2)
    geoms_of = {b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g] or g in pair)] for b in bodies_all}
    def lowest(dd, b):
        gs = geoms_of[b]
        if not gs:
            return dd.xpos[b].copy()
        g = min(gs, key=lambda g: dd.geom_xpos[g][2] - m.geom_rbound[g]); p = dd.geom_xpos[g].copy(); p[2] -= m.geom_rbound[g]; return p
    blow = np.zeros((nn, m.nbody, 3))
    for i, q in enumerate(Q):
        dq.qpos[:] = q; mujoco.mj_forward(m, dq)
        for b in bodies_all: blow[i, b] = lowest(dq, b)
    act_b = [sorted({b for k in a for b in g_bodies[k]}) for a in A]
    # bodies the path will need on the floor at this node or later (a hand on its way down, a freed foot on its way to be placed)
    ever_after = [set() for _ in range(nn)]
    s = set()
    for i in range(nn - 1, -1, -1): s |= set(act_b[i]); ever_after[i] = set(s)
    # start: the path's first pose, at rest
    d = mujoco.MjData(m); d.qpos[:] = Q[0]; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    pts = []
    stand_pts, feet = contact_points(S, S["q_settled"])
    for b in bodies_all:
        k = 3 if b in feet else 1                        # a foot may need its sole polygon later; others one point, refreshed from contact
        lp = local_points(m, d, [b]); lp = lp if lp else [(b, np.zeros(3))]
        pts += [lp[0]] * k
    ctl = WBC(S, R, pts, bodies_all, mu_floor(S, S["q_settled"]), pelvis=torso, hold_points=True,
              q_ref=d.qpos[R["qad"]].copy(), com_ref=np.array(d.subtree_com[0], float),
              kp_ori=KP_ORI, kd_ori=2.0 * np.sqrt(KP_ORI), kp_com=KP_COM, kd_com=2.0 * np.sqrt(KP_COM),
              w_hold=float(os.environ.get("GETUP_W_HOLD", "1000")), w_post=float(os.environ.get("GETUP_W_POST", "0.05")),
              w_com_z=float(os.environ.get("GETUP_W_COMZ", "1.0")), w_ori=float(os.environ.get("GETUP_W_ORI", "30")), hold="soft")
    ctl.w_swing = W_SWING; ctl.kp_sw = float(os.environ.get("GETUP_KP_SW", "400")); ctl.kd_sw = 2.0 * np.sqrt(ctl.kp_sw)

    def touching():
        return {b for (_, b, _) in _support_contacts(m, d, set(bodies_all))}

    def refresh_points():
        """Each support body's point entries take its ACTUAL floor contacts (local frame); a body with several entries spreads them."""
        acc = {}
        for (i, b, _g) in _support_contacts(m, d, set(bodies_all)):
            Rm = d.xmat[b].reshape(3, 3); acc.setdefault(b, []).append(Rm.T @ (np.asarray(d.contact[i].pos) - d.xpos[b]))
        new = []; seen = {}
        for (b, pl) in ctl.points:
            if b in acc:
                j = seen.get(b, 0); seen[b] = j + 1; new.append((b, acc[b][j % len(acc[b])]))
            else:
                new.append((b, pl))
        ctl.points = new
    refresh_points()
    rec = None
    if record:
        from ubal.rec import Recorder
        rec = Recorder(dt, dict(kind="getup_path", program=pid, tscale=tscale))
    every = max(1, int(round(CTRL_DT / dt))); dtc = every * dt
    tv, wait, pauses, tr, stand_t, last_touch = 0.0, 0.0, [], [], None, None
    T_MAX = float(tn[-1]) + 2.0 + GATE_MAX * 12
    Jc = np.zeros((3, m.nv)); ok_run = 0; n_ok = int(round(0.4 / dt))
    i = 0
    for s_ in range(int(T_MAX / dt)):
        t = s_ * dt
        if s_ % every == 0:
            mujoco.mj_forward(m, d)
            i = int(np.clip(np.searchsorted(tn, tv), 1, nn - 1)); i0 = i - 1
            touch = touching(); declared = set(act_b[i])
            missing = {b for k in A[i] if not (set(g_bodies[k]) & touch) for b in g_bodies[k]}     # a declared GROUP with no body touching
            if touch != last_touch:
                refresh_points(); last_touch = set(touch)
            if missing and wait < GATE_MAX:
                if wait == 0.0:
                    pauses.append([round(t, 2), sorted(nm(b) for b in missing), 0.0])
                wait += dtc; pauses[-1][2] = round(wait, 2); rate = 0.0
            else:
                if not missing:
                    wait = 0.0
                tv = min(tv + dtc, float(tn[-1]) + 1e-6); rate = 1.0
            a = float(np.clip((tv - tn[i0]) / max(tn[i] - tn[i0], 1e-6), 0.0, 1.0))
            ctl.stance = {b for b in touch if body_group[b] in A[i]}
            ctl.q_ref = (Q[i0] + a * (Q[i] - Q[i0]))[R["qad"]]
            ctl.com_ref = com[i0] + a * (com[i] - com[i0])
            ctl.quat_ref = slerp(quats[i0], quats[i], a)
            seg = max(tn[i] - tn[i0], 1e-6)
            tasks = []
            for b in sorted(ever_after[i] - touch):
                p = blow[i0, b] + a * (blow[i, b] - blow[i0, b]) + (d.xpos[b] - lowest(d, b)); v = (blow[i, b] - blow[i0, b]) / seg * rate
                tasks.append(dict(body=b, ref=(lambda tt, p=p, v=v: (p, v, np.zeros(3))), quat=bquat[i, b].copy()))
            ctl.swings = tasks
            ctl.tick(d, t)
        backemf_all(m, d, R); mujoco.mj_step(m, d)
        if rec:
            rec.step(d, s_, t)
        # standing rule
        z = float(d.qpos[2]); up = float(_up(d, torso)); mujoco.mj_jacSubtreeCom(m, d, Jc, 0); vc = float(np.linalg.norm(Jc @ d.qvel))
        ok = abs(z - Z_STAND) < Z_TOL and up > np.cos(np.radians(15)) and vc < 0.15
        ok_run = ok_run + 1 if ok else 0
        if ok_run >= n_ok and stand_t is None:
            stand_t = round(t - 0.4, 3)
        if s_ % int(0.5 / dt) == 0:
            fz = {}
            if getattr(ctl, "x", None) is not None:
                for j, (b, _) in enumerate(ctl.points):
                    fz[nm(b)] = fz.get(nm(b), 0.0) + float(ctl.x[m.nv + 3 * j + 2] * ctl.FS)
            hz = {nm(b): (round(float(lowest(d, b)[2]), 3), round(float(blow[i0, b, 2] + a * (blow[i, b, 2] - blow[i0, b, 2])), 3)) for b in sorted(ever_after[i] - touch)}
            qerr = np.abs(d.qpos[R["qad"]] - ctl.q_ref); jn_ = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or "" for j in R["jnt"]]
            worst = sorted(zip(qerr, jn_), reverse=True)[:3]; hz["qerr"] = [(round(float(e), 2), n_.replace("_joint", "")) for e, n_ in worst]
            tr.append((round(t, 2), "tv", round(tv, 2), "node", i, "enroute", hz, "decl", "+".join(sorted(nm(b) for b in declared)), "touch", "+".join(sorted(nm(b) for b in touch)),
                       "z", round(z, 3), "ref", round(float(ctl.com_ref[2]), 3), "up", round(up, 2), "fz", {k: round(v) for k, v in fz.items()}, "fail", ctl.stats["fail"]))
            if verbose:
                print(tr[-1], flush=True)
        if stand_t is not None and t > stand_t + 1.0:
            break
        if z < 0.12 and tv > 1.0:          # on the floor: over
            break
    out = dict(program=pid, dt=dt, tscale=tscale, stand=stand_t is not None, t_stand=stand_t, t_path_end=round(tv, 2), T_path=round(float(tn[-1]), 2),
               z_end=round(float(d.qpos[2]), 3), up_end=round(float(_up(d, torso)), 3), qp_fail=ctl.stats["fail"], pauses=pauses[:30], n_nodes=nn,
               events=[(int(a_), b_, list(c_)) for a_, b_, c_ in r["events"]], trace=tr)
    if rec:
        rec.save(record, stand=out["stand"], z_end=out["z_end"], up=out["up_end"])
    print("GETUP_PATH", json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    execute(a[0] if a else "P27_kneel_to_stand", float(a[1]) if len(a) > 1 else 1e-3, float(a[2]) if len(a) > 2 else 1.0, record=os.environ.get("REC_NPZ"))
