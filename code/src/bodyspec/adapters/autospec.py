"""Draft a body.yaml from an MJCF alone ("bring your own robot"). Output is a DRAFT to review, never loaded as-is.

Derives: robot root (world child carrying actuators), base type (free joint / planar joints / welded), feet (contact geoms
of distinct leaf-ward bodies within 1.5 cm of the lowest robot point at the keyframe, floating bases only), wheels (hinge
joints driven by velocity actuators, or with 'wheel' in the name), thrust sites, gripper candidates (actuated tendons or
slide joints near a leaf, or bodies/sites named finger/pad/grip/pinch), end-effector sites, keyframes.
usage: PYTHONPATH=src python -m bodyspec.adapters.autospec <mjcf> [keyframe]
"""
import sys, re
import numpy as np
from . import mjcf as X


def draft(path, key=None):
    import mujoco
    m = mujoco.MjModel.from_xml_path(path); d = mujoco.MjData(m)
    if m.nkey:
        k = X.nid(m, "KEY", key) if key else 0
        mujoco.mj_resetDataKeyframe(m, d, max(k, 0))
    mujoco.mj_forward(m, d)
    roots = X.robot_roots(m); root = roots[0] if roots else 1; st = set(X.subtree(m, root)) | {root}
    base = X.base_of(m, root)
    out = dict(root=X.nm(m, "BODY", root), candidate_roots=[X.nm(m, "BODY", r) for r in roots], base=base,
               keyframes=[X.nm(m, "KEY", i) for i in range(m.nkey)])
    cg = [g for g in X.contact_geoms(m, root)]
    feet = []
    if base == "floating" and cg:
        # lowest point of each contact geom (bounding-sphere approximation for meshes/boxes, exact for spheres)
        low = {g: float(d.geom_xpos[g][2] - (m.geom_rbound[g] if int(m.geom_type[g]) != 2 else m.geom_size[g][0])) for g in cg}
        zmin = min(low.values()); near = [g for g in cg if low[g] - zmin < 0.015]
        feet = sorted({(X.nm(m, "GEOM", g) or f"geom{g}", X.nm(m, "BODY", int(m.geom_bodyid[g]))) for g in near}, key=lambda x: x[1])
    out["foot_candidates"] = feet
    wheels = []
    for a in range(m.nu):
        if X.transmission(m, a) == "joint":
            j = int(m.actuator_trnid[a][0]); n = X.nm(m, "JOINT", j) or ""
            if int(m.jnt_type[j]) == 3 and (X.control_class(m, a) == "velocity" or "wheel" in n.lower()): wheels.append(n)
    out["wheel_joints"] = wheels
    out["thrust_sites"] = [X.nm(m, "SITE", int(m.actuator_trnid[a][0])) for a in range(m.nu) if X.transmission(m, a) == "site"]
    rx = re.compile(r"finger|pad|grip|pinch|claw|jaw|tip|distal|ds$", re.I)
    out["gripper_bodies"] = [X.nm(m, "BODY", b) for b in sorted(st) if rx.search(X.nm(m, "BODY", b) or "")]
    out["gripper_actuators"] = [X.nm(m, "ACTUATOR", a) for a in range(m.nu)
                                if X.transmission(m, a) == "tendon" or rx.search(X.nm(m, "ACTUATOR", a) or "")
                                or (X.transmission(m, a) == "joint" and int(m.jnt_type[int(m.actuator_trnid[a][0])]) == 2
                                    and base != "planar")]
    out["ee_sites"] = [X.nm(m, "SITE", s) for s in range(m.nsite) if int(m.site_bodyid[s]) in st
                       and re.search(r"ee|tcp|grip|pinch|attach|tool|palm|hand", X.nm(m, "SITE", s) or "", re.I)]
    out["leaf_bodies"] = [X.nm(m, "BODY", b) for b in X.leaf_bodies(m, root)]
    out["actuator_kinds"] = X.derive(m, X.nm(m, "BODY", root))["actuator_kinds"]
    out["mass"] = round(float(sum(m.body_mass[b] for b in st)), 3)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(draft(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None), indent=1))
