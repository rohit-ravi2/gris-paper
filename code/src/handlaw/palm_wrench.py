"""Stage 2 of PALM_PLAN.md: palm contact wrench space (GWS, Ferrari-Canny).

The palm model (stage 1) is sampled against a dev fixture placed on the
palmar side of the palm. Patch sample points inside a contact shell become
contact points; each contributes the 4 vertices of its unit-normal friction
pyramid as wrench generators about the object COM. The grasp wrench space is
their convex hull.

Metrics (Ferrari-Canny, unit-normal primitives, reported as-is):
  eps        radius of the largest origin-centred ball inside the GWS,
             sampled over 192 unit directions in wrench space
  V          hull volume (6D)
  isotropy   eps / max ||g_j||

Two variants: palm-only (no reaction limit) and arm-capped, where the
support along a direction is also limited by the gantry actuator box
(|f_x|, |f_y|, |f_z| <= 27.32 N, |tau_z| <= 4.01 N·m).

Task support functions (absolute newtons) use the same contact set with
unbounded contact forces and the arm limits as the only capacity, via
capacity.max_force in pull mode: push along the palmar normal, lift along
world +z, and a horizontal push.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from handlaw.capacity import max_force  # noqa: E402
from handlaw.palm_model import build_palm_model, _unit  # noqa: E402

OUT_JSON = ROOT / "results" / "handlaw" / "palm_gws.json"

SHELL_LO = -0.0005
SHELL_HI = 0.0010
SAMPLE_STEP = 0.003
MU_PALM_FALLBACK = 1.0
N_DIRS = 192
RNG_SEED = 0
ARM_F = 27.32
ARM_TZ = 4.01


# -- object surface distance -----------------------------------------
def sdf_box(x, p, R, half):
    l = R.T @ (np.asarray(x) - p)
    q = np.abs(l) - np.asarray(half)
    return float(np.linalg.norm(np.maximum(q, 0.0)) + min(float(np.max(q)), 0.0))


def sdf_cylinder(x, p, R, r, hh):
    l = R.T @ (np.asarray(x) - p)
    dxy = float(np.linalg.norm(l[:2])) - r
    dz = abs(float(l[2])) - hh
    if dxy > 0 or dz > 0:
        return float(np.hypot(max(dxy, 0.0), max(dz, 0.0)))
    return float(max(dxy, dz))


def sdf_sphere(x, p, R, r):
    return float(np.linalg.norm(np.asarray(x) - p) - r)


def sdf(x, obj):
    kind = obj["kind"]
    if kind == "box":
        return sdf_box(x, obj["p"], obj["R"], obj["half"])
    if kind == "cylinder":
        return sdf_cylinder(x, obj["p"], obj["R"], obj["r"], obj["hh"])
    return sdf_sphere(x, obj["p"], obj["R"], obj["r"])


# -- direction sampling on the wrench sphere -------------------------
def wrench_directions(n=N_DIRS, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 6))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def arm_bound(u):
    """Largest t with t*u inside the gantry actuator box."""
    b = np.inf
    for i in range(3):
        if abs(u[i]) > 1e-12:
            b = min(b, ARM_F / abs(u[i]))
    if abs(u[5]) > 1e-12:
        b = min(b, ARM_TZ / abs(u[5]))
    return float(b)


# -- contact set and primitives --------------------------------------
def contact_points(palm, obj, mu):
    """Patch sample points inside the contact shell; returns (points, normals).

    Only compression-realizable contacts are kept: the object centre must lie
    in front of the patch along its outward normal. A patch on the far side of
    the object cannot push it.
    """
    pts, nrm = [], []
    com = np.asarray(obj["p"], dtype=float)
    for pid in range(len(palm.patches)):
        p, n = palm.sample_points(pid, step=SAMPLE_STEP)
        n = _unit(n)
        for x in p:
            if not (SHELL_LO <= sdf(x, obj) <= SHELL_HI):
                continue
            if float(np.dot(com - np.asarray(x), n)) <= 0.0:
                continue
            pts.append(x)
            nrm.append(n)
    return np.array(pts), np.array(nrm)


def primitives(points, normals, com, mu):
    """Unit-normal friction-pyramid vertices as 6D wrenches about com."""
    out = []
    c = np.asarray(com, dtype=float)
    for x, n in zip(points, normals):
        n = _unit(n)
        a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        t1 = _unit(np.cross(n, a))
        t2 = np.cross(n, t1)
        r = np.asarray(x) - c
        for s1 in (1.0, -1.0):
            for s2 in (1.0, -1.0):
                v = n + mu / np.sqrt(2.0) * (s1 * t1 + s2 * t2)
                out.append(np.concatenate([v, np.cross(r, v)]))
    return np.array(out) if out else np.zeros((0, 6))


def gws_metrics(prims, arm_cap=True):
    if len(prims) < 4:
        return {"eps": 0.0, "V": 0.0, "isotropy": 0.0, "n_prim": len(prims)}
    dirs = wrench_directions()
    sup = prims @ dirs.T            # (n_prim, n_dirs)
    support = sup.max(axis=0)
    if arm_cap:
        support = np.minimum(support, np.array([arm_bound(u) for u in dirs]))
    eps = float(np.min(support))
    try:
        V = float(ConvexHull(prims).volume)
    except QhullError:
        V = float("nan")
    gmax = float(np.max(np.linalg.norm(prims, axis=1)))
    iso = float(eps / gmax) if gmax > 0 else 0.0
    return {"eps": eps, "V": V, "isotropy": iso, "n_prim": int(len(prims))}


# -- task support functions (absolute N) ------------------------------
def task_supports(palm, points, normals, obj, mu, plant_lim, finger_dofs):
    """Pull-mode LP per task direction; palm contacts only, arm-limited."""
    if len(points) == 0:
        return {"push_palmar": 0.0, "lift_up": 0.0, "push_x": 0.0}
    import mujoco
    m, d, maps = palm.m, palm.d, palm.maps
    rows = []
    for x, n in zip(points, normals):
        n = _unit(n)
        a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        t1 = _unit(np.cross(n, a))
        t2 = np.cross(n, t1)
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, jacr, np.asarray(x), palm.palm_body)
        rows.append({"name": "palm", "n": n, "t1": t1, "t2": t2,
                     "pos": np.asarray(x), "jac": jacp, "mu": mu})
    lim = np.full(m.nv, np.inf)
    for name, v in plant_lim.items():
        lim[maps["dof"][name]] = v
    lim[list(finger_dofs)] = np.inf
    passive = np.zeros(m.nv, dtype=int)
    out = {}
    # NOTE: no grip sum here. With the palm alone the sum of normals is a
    # self-stress the model cannot bound (no per-contact structural limit);
    # the meaningful palm-alone tasks are wrench directions below. The grip
    # sum appears in stage 4, palm + opposition.
    palmar = np.array([0.0, 0.0, 1.0])
    z_body = palm.frame @ palmar
    dirs = {"push_palmar": z_body, "lift_up": np.array([0.0, 0.0, 1.0]),
            "push_x": np.array([1.0, 0.0, 0.0])}
    for k, dd in dirs.items():
        sol = max_force(rows, lim, mode="pull", direction=dd,
                        mu_scale=1.0, passive=passive)
        out[k] = float(sol["t"]) if sol["ok"] else 0.0
    return out


# -- driver -----------------------------------------------------------
# align: object axes in palm axes. box: thin local-Y along the palmar normal;
# cylinder: handle axis (local z) across the palm (local z -> palm X), like the
# grasp-lab handle. sphere: irrelevant.
OBJECTS = {
    "box": {"kind": "box", "half": (0.020, 0.010, 0.020), "mu": 0.50,
            "align": [[1, 0, 0], [0, 0, 1], [0, 1, 0]]},
    "cylinder": {"kind": "cylinder", "r": 0.020, "hh": 0.040, "mu": 0.50,
                 "align": [[0, 0, 1], [1, 0, 0], [0, 1, 0]]},
    "sphere": {"kind": "sphere", "r": 0.020, "mu": 0.50},   # dev sphere, not held-out H3
}


def main():
    pm = build_palm_model()
    m = pm.m
    mu_palm = float(m.geom_friction[pm.palm_geoms[0], 0])
    mu_p = max(mu_palm, MU_PALM_FALLBACK)
    finger_dofs = {pm.maps["dof"][n] for n in
                   ("if_mcp", "if_rot", "if_pip", "if_dip", "mf_mcp", "mf_rot",
                    "mf_pip", "mf_dip", "rf_mcp", "rf_rot", "rf_pip", "rf_dip",
                    "th_cmc", "th_axl", "th_mcp", "th_ipl")}
    plant_lim = {"arm_x": ARM_F, "arm_y": ARM_F, "arm_z": ARM_F, "arm_yaw": ARM_TZ}
    report = {"mu_palm": mu_palm, "shell": [SHELL_LO, SHELL_HI],
              "step": SAMPLE_STEP, "n_dirs": N_DIRS, "seed": RNG_SEED, "objects": {}}
    origin = pm.palm_center
    for name, spec in OBJECTS.items():
        mu = max(spec["mu"], mu_palm)
        obj_report = {"mu": mu, "placements": []}
        M = spec.get("align")
        for off in np.arange(0.020, 0.081, 0.005):
            p = pm.to_body(np.array([0.0, 0.0, off])) + origin
            R = pm.frame @ (np.eye(3) if M is None else np.asarray(M, dtype=float))
            obj = dict(spec)
            obj["p"] = p
            obj["R"] = R
            pts, nrm = contact_points(pm, obj, mu)
            com = p
            prims = primitives(pts, nrm, com, mu)
            gws_only = gws_metrics(prims, arm_cap=False)
            gws_cap = gws_metrics(prims, arm_cap=True)
            tsup = task_supports(pm, pts, nrm, obj, mu, plant_lim, finger_dofs)
            rec = {"offset": off, "n_points": int(len(pts)),
                   "gws_palm_only": gws_only, "gws_arm_capped": gws_cap,
                   "task_supports_N": tsup}
            obj_report["placements"].append(rec)
            print(f"{name} off={off:.3f} pts={len(pts)} "
                  f"eps_only={gws_only['eps']:.3f} eps_cap={gws_cap['eps']:.3f} "
                  f"V={gws_only['V']:.4g} tasks={tsup}", flush=True)
        # best placement = most contact points
        best = max(obj_report["placements"], key=lambda r: r["n_points"])
        obj_report["best_offset"] = best["offset"]
        report["objects"][name] = obj_report
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=1))
    print(f"WROTE {OUT_JSON}", flush=True)
    return report


if __name__ == "__main__":
    main()
