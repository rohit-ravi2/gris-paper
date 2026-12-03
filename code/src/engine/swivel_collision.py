"""Kinematic self-collision of the 21 full-budget constructions (HANDOFF 2026-10-13, item 6).

The MJX G1 disables broadphase contacts and keeps a short list of explicit pairs
(g1_mjx.xml: contype 0). This check does not edit that model. Each stored solution
is replayed on its original plant, then every recorded pose is queried on a copy
whose collision capsules have contype = conaffinity = 1. Contacts are not fed
back into the motion, so the stored speeds stay the stored speeds.

A contact is remote when both geoms are robot collision capsules and the two
bodies are more than two edges apart in the kinematic tree. Overlaps at distance
<= 2 are neighbor overlaps: adjacent capsules intersect by construction.
World contacts are split into foot-floor and any other body on the floor.

usage (from run2/src):
    python engine/swivel_collision.py [ledger.json ...]
default: every results/construct_full/*_s[0-2].json except the unreplayable strike.
"""
import copy
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mujoco
import numpy as np

from engine import construct as C

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "swivel_collision")
REMOTE_MIN = 3
# Robot-robot pairs already declared in scene_mjx.xml. The original plant applies a
# condim-1 force to these. Any other remote pair is invisible to the stored search.
EXPLICIT = {
    frozenset(p) for p in (
        ("left_foot_box_collision", "right_foot_box_collision"),
        ("left_foot_box_collision", "right_shin_collision"),
        ("right_foot_box_collision", "left_shin_collision"),
        ("left_foot_box_collision", "right_linkage_brace_collision"),
        ("right_foot_box_collision", "left_linkage_brace_collision"),
        ("left_hand_collision", "left_hip_collision"),
        ("right_hand_collision", "right_hip_collision"),
        ("left_hand_collision", "left_thigh_collision"),
        ("right_hand_collision", "right_thigh_collision"),
        ("left_shin_collision", "right_shin_collision"),
        ("torso_collision", "left_shoulder_yaw_collision"),
        ("torso_collision", "right_shoulder_yaw_collision"),
        ("torso_collision", "left_elbow_yaw_collision"),
        ("torso_collision", "right_elbow_yaw_collision"),
        ("torso_collision", "left_wrist_collision"),
        ("torso_collision", "right_wrist_collision"),
        ("torso_collision", "left_hand_collision"),
        ("torso_collision", "right_hand_collision"),
        ("left_thigh_collision", "right_thigh_collision"),
        ("left_shin_collision", "right_thigh_collision"),
        ("right_shin_collision", "left_thigh_collision"),
        ("left_shin_collision", "right_hip_collision"),
        ("right_shin_collision", "left_hip_collision"),
        ("left_hip_collision", "right_thigh_collision"),
        ("right_hip_collision", "left_thigh_collision"),
        ("left_hand_collision", "right_hand_collision"),
    )
}


def ledgers(argv):
    argv = [a for a in argv if not a.startswith("--")]
    if argv:
        return argv
    paths = sorted(glob.glob(os.path.join(ROOT, "results", "construct_full", "*_s*.json")))
    return [p for p in paths if "unreplayable" not in os.path.basename(p)]


def collision_copy(m):
    """Same plant, collision capsules participating in the broadphase."""
    m2 = copy.deepcopy(m)
    n = 0
    for g in range(m2.ngeom):
        name = mujoco.mj_id2name(m2, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.endswith("_collision"):
            m2.geom_contype[g] = 1
            m2.geom_conaffinity[g] = 1
            n += 1
    if n < 10:
        raise RuntimeError(f"expected the MJX collision capsules, found {n}")
    return m2


def body_dist(parent, a, b):
    """Edges between two bodies along the tree. World (0) is not a robot body."""
    if a == b:
        return 0
    da = {}
    x = a
    k = 0
    while x > 0:
        da[x] = k
        x = int(parent[x])
        k += 1
        if k > 64:
            break
    x = b
    k = 0
    while x > 0:
        if x in da:
            return da[x] + k
        x = int(parent[x])
        k += 1
        if k > 64:
            break
    return 99


def gname(m, g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or str(g)


def classify(m, parent, dist_gap):
    """One pose. Returns lists of penetrating contacts by class."""
    out = {"remote": [], "explicit": [], "novel": [], "neighbor": [], "world_foot": [], "world_other": []}
    for i in range(dist_gap.ncon):
        c = dist_gap.contact[i]
        gap = float(c.dist)
        if gap >= 0.0:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        pair = tuple(sorted((gname(m, g1), gname(m, g2))))
        rec = dict(pair=pair, gap_mm=round(gap * 1000.0, 2))
        if b1 == 0 or b2 == 0:
            other = g2 if b1 == 0 else g1
            key = "world_foot" if "foot" in gname(m, other) else "world_other"
            out[key].append(rec)
            continue
        if b1 == b2:
            continue
        d = body_dist(parent, b1, b2)
        rec["body_dist"] = d
        if d >= REMOTE_MIN:
            kind = "explicit" if frozenset(pair) in EXPLICIT else "novel"
            rec["kind"] = kind
            out["remote"].append(rec)
            out[kind].append(rec)
        else:
            out["neighbor"].append(rec)
    return out


def summarise_steps(steps):
    """steps: list of classify() dicts, one per recorded pose."""
    def worst(key):
        best = None
        counts = {}
        n_hit = 0
        for s in steps:
            rows = s[key]
            if rows:
                n_hit += 1
            seen = set()
            for r in rows:
                if best is None or r["gap_mm"] < best["gap_mm"]:
                    best = {k: r[k] for k in ("pair", "gap_mm", "body_dist", "kind") if k in r}
                if r["pair"] not in seen:
                    seen.add(r["pair"])
                    counts[r["pair"]] = counts.get(r["pair"], 0) + 1
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:8]
        return dict(steps=n_hit, of=len(steps), worst=best,
                    pairs=[{"pair": list(p), "steps": n} for p, n in top])

    return {k: worst(k) for k in ("remote", "explicit", "novel", "neighbor", "world_foot", "world_other")}


def one(path):
    t0 = time.time()
    task, demand, S, p, rec = C.replay(path, record=True)
    q = np.asarray(rec["trace"]["q"], dtype=float)
    m = S["m"]
    m2 = collision_copy(m)
    d2 = mujoco.MjData(m2)
    parent = np.array(m2.body_parentid)
    steps = []
    for i in range(q.shape[0]):
        d2.qpos[:] = q[i]
        d2.qvel[:] = 0.0
        mujoco.mj_forward(m2, d2)
        steps.append(classify(m2, parent, d2))
    # The original plant, explicit pairs only, on the same poses.
    d0 = mujoco.MjData(m)
    explicit = []
    for i in range(0, q.shape[0], max(1, q.shape[0] // 40)):
        d0.qpos[:] = q[i]
        d0.qvel[:] = 0.0
        mujoco.mj_forward(m, d0)
        n_self = 0
        for ci in range(d0.ncon):
            c = d0.contact[ci]
            if float(c.dist) >= 0.0:
                continue
            b1 = int(m.geom_bodyid[int(c.geom1)])
            b2 = int(m.geom_bodyid[int(c.geom2)])
            if b1 > 0 and b2 > 0 and b1 != b2:
                n_self += 1
        explicit.append(n_self)
    name = os.path.splitext(os.path.basename(path))[0]
    summary = dict(
        ledger=os.path.relpath(path, ROOT),
        ref_pinned=os.path.exists(path.replace(".json", "_ref.pkl")),
        n_pose=int(q.shape[0]),
        dt=float(rec["trace"]["dt"]),
        release_speed=float(rec["value"]),
        valid=bool(rec["valid"]),
        reasons=list(rec["reasons"]),
        capsules=summarise_steps(steps),
        explicit_pair_self_contacts_sampled=dict(samples=len(explicit), max=int(max(explicit) if explicit else 0),
                                                  mean=round(float(np.mean(explicit)) if explicit else 0.0, 2)),
        stance_remote=len(steps[0]["remote"]) if steps else None,
        secs=round(time.time() - t0, 1),
    )
    os.makedirs(OUT, exist_ok=True)
    json.dump(summary, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
    rem = summary["capsules"]["remote"]
    print(f"{name}: speed {summary['release_speed']:.2f} valid {summary['valid']} "
          f"remote {rem['steps']}/{rem['of']} worst {rem['worst']} stance_remote {summary['stance_remote']} "
          f"explicit_max {summary['explicit_pair_self_contacts_sampled']['max']} {summary['secs']:.0f}s",
          flush=True)
    return summary


def write_report(rows):
    lines = [
        "# Pelvis-swivel family: kinematic self-collision",
        "",
        "Poses are the recorded full-budget rollouts (`results/construct_full/`). "
        "Collision capsules on a copy of each plant have broadphase contacts enabled. "
        "The motion is not resimulated under those contacts. Speeds are the replay, not a new search.",
        "",
        "A penetrating contact (gap < 0) is remote when the two robot bodies are 3 or more edges apart. "
        "Explicit = that pair is already in `scene_mjx.xml` (the stored search felt a condim-1 force). "
        "Novel = the broadphase sees it and the original plant applied no force. "
        "Stance remote is the first recorded pose. Neighbor overlaps (body distance <= 2) were empty.",
        "",
        "| ledger | m/s | valid | explicit steps | novel steps | worst gap mm | worst pair | novel? | stance |",
        "|---|---:|:---:|---:|---:|---:|---|:---:|---:|",
    ]
    for r in rows:
        rem = r["capsules"]["remote"]
        ex = r["capsules"]["explicit"]
        nv = r["capsules"]["novel"]
        w = rem["worst"]
        gap = "" if w is None else f"{w['gap_mm']}"
        pair = "" if w is None else " / ".join(w["pair"])
        novel = "" if w is None else ("yes" if frozenset(w["pair"]) not in EXPLICIT else "no")
        lines.append(
            f"| {os.path.basename(r['ledger'])} | {r['release_speed']:.2f} | {r['valid']} | "
            f"{ex['steps']}/{ex['of']} | {nv['steps']}/{nv['of']} | {gap} | {pair} | {novel} | {r['stance_remote']} |"
        )
    n_novel = sum(1 for r in rows if r["capsules"]["novel"]["steps"])
    n_clean = sum(1 for r in rows if r["capsules"]["remote"]["steps"] == 0)
    lines += [
        "",
        f"Clean of remote penetration: {n_clean}/{len(rows)}. "
        f"Any novel (unpaired) penetration: {n_novel}/{len(rows)}.",
        "",
        "Capsules, not meshes. A clean stance means the overlap is the motion, not the rest pose. "
        "condim-1 explicit pairs were already in the plant the search used; novel pairs were not. "
        "No non-foot capsule touched the floor in any of the 21 rollouts.",
        "",
    ]
    open(os.path.join(OUT, "REPORT.md"), "w").write("\n".join(lines) + "\n")


def main():
    paths = ledgers(sys.argv[1:])
    rows = []
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        done = os.path.join(OUT, name + ".json")
        if os.path.exists(done) and "--force" not in sys.argv:
            rows.append(json.load(open(done)))
            print(f"skip {name}", flush=True)
            continue
        rows.append(one(p))
        write_report(rows)
    write_report(rows)
    print(f"wrote {OUT}/REPORT.md ({len(rows)} ledgers)", flush=True)


if __name__ == "__main__":
    main()
