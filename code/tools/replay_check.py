"""Physical sanity checks on a recorded dev episode (engineering diagnostics; not evidence). MIT licence.

  python tools/replay_check.py SKILL BODY [--instance N] [--perturbation P] [--every 0.002]
Re-runs the episode recording qpos at --every seconds and reports, per free object and for the robot:
  * penetration: deepest contact (MuJoCo contact dist < 0) at each recorded state, with the geom pair;
  * teleport: largest single-step displacement of any body vs. what its recorded speed allows (> 3x and > 5 mm);
  * jitter: high-frequency reversal energy of resting objects (sign changes of velocity while |v| < 2 cm/s);
  * flight: for free objects, airborne time, apex height, launch speed, landing distance.
Prints one JSON line; a nonzero 'flags' list means the replay shows something physically suspicious."""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(HERE, "src"))


def check(skill, body, instance=None, perturbation="nominal", every=0.002, params=None):
    import mujoco
    from movement_law.runner import run_episode
    r = run_episode(body, skill, params, seed=instance if instance is not None else 0, perturbation=perturbation, instance=instance, record_every_s=every, keep_model=True)
    m = r["_model"]; qs = r["_trace"].arrays()["qpos"]; d = mujoco.MjData(m)
    free = [b for b in range(1, m.nbody) if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE and int(m.body_rootid[b]) == b]
    names = {b: mujoco.mj_id2name(m, 1, b) for b in free}
    P, pen = [], (0.0, None, None)
    for i, q in enumerate(qs):
        d.qpos[:] = q; mujoco.mj_forward(m, d); P.append(np.array(d.xpos))
        for k in range(d.ncon):
            c = d.contact[k]
            if c.dist < pen[0]: pen = (float(c.dist), i * every, (mujoco.mj_id2name(m, 5, int(c.geom1)), mujoco.mj_id2name(m, 5, int(c.geom2))))
    P = np.array(P); step = np.linalg.norm(np.diff(P, axis=0), axis=2); flags = []
    med = np.median(step, axis=0) + 1e-9
    tele = [(float(step[i, b]), i * every, mujoco.mj_id2name(m, 1, b)) for i, b in zip(*np.where((step > 0.005) & (step > 3 * np.maximum.accumulate(step, axis=0) * 0 + 3 * np.roll(step, 1, axis=0) + 1e-3)))]
    out = dict(skill=skill, body=body, ok=bool(r["ok"]), steps=len(qs), every=every, max_penetration_m=round(-pen[0], 5), penetration_at_s=pen[1], penetration_pair=pen[2],
               teleports=[t for t in tele if t[2] not in (None, "world")][:5], objects={})
    for b in free:
        z = P[:, b, 2]; v = np.diff(P[:, b], axis=0) / every; sp = np.linalg.norm(v, axis=1)
        z0 = float(np.min(z)); air = z > z0 + 0.01
        o = dict(apex_m=round(float(z.max() - z0), 3), peak_speed=round(float(sp.max()), 3), travel_m=round(float(np.linalg.norm(P[-1, b, :2] - P[0, b, :2])), 3))
        slow = sp < 0.02; rev = np.sum((np.sign(v[1:, 2]) != np.sign(v[:-1, 2])) & slow[1:] & slow[:-1]) if len(v) > 2 else 0
        o["rest_reversals"] = int(rev); out["objects"][names[b]] = o
        if rev > 0.2 * len(v): flags.append(f"jitter: {names[b]} reverses vertical velocity {rev} times while at rest")
    if -pen[0] > 0.003: flags.append(f"penetration {(-pen[0]) * 1000:.1f} mm at t={pen[1]:.2f} s between {pen[2]}")
    if out["teleports"]: flags.append(f"teleport-like jumps: {out['teleports'][:2]}")
    out["flags"] = flags; return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("skill"); ap.add_argument("body"); ap.add_argument("--instance", type=int, default=None)
    ap.add_argument("--perturbation", default="nominal"); ap.add_argument("--every", type=float, default=0.002)
    ap.add_argument("--params", default=None, help="JSON parameter overrides (a hard dev variant)"); a = ap.parse_args()
    print(json.dumps(check(a.skill, a.body, a.instance, a.perturbation, a.every, json.loads(a.params) if a.params else None)))
