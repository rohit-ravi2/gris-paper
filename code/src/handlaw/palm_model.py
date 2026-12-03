"""Stage 1 of PALM_PLAN.md: palm geometry model of the LEAP right hand.

Everything is derived from the compiled plant (`handlaw.plant.build`), in the
palm-body frame, so the description is pose-independent. Conventions:

- Palm frame: origin at the centroid of the palm collision geoms; +Y toward
  the open-fingertip mean; +X toward the thumb-base mean (orthogonalised
  against +Y); +Z = X x Y. The palmar normal is the Z direction pointing at
  the closed-fingertip mean (the side objects sit on).
- Patches: faces of the palm collision boxes, merged when their normals agree
  within 1 degree and their rectangles touch or overlap. Boxes are flat
  (curvature k = 0); edge radii are zero in the collision model.
- Compliance: the compiled geom_solref / geom_solimp of the source geom.
- Regions (convention, not data): thenar if the patch centroid has
  x > +0.012 m, hypothenar if x < -0.012 m, otherwise central; a central
  patch whose normal is within 30 deg of the palmar normal is 'arch'.
- DOF: the palm is rigid. Its placement DOF is the gantry (arm_x/y/z slides,
  arm_yaw) with the actuator force limits computed in plant.build. There are
  no articulated palm joints in the LEAP model.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from handlaw.constants import FINGER_JOINTS, TAU_MAX_NM

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "results" / "handlaw" / "palm_geometry.json"

FACE_NORMALS = (
    (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
)
NORMAL_MERGE_DEG = 1.0
TOUCH_TOL = 0.001
THENAR_X = 0.012
ARCH_DEG = 30.0


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / max(np.linalg.norm(v), 1e-12)


def _quat_rotate(q, v):
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, dtype=float), np.asarray(q, dtype=float))
    return out


class PalmModel:
    def __init__(self, m, d, maps):
        self.m, self.d, self.maps = m, d, maps
        self.palm_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "palm")
        self.palm_geoms = [
            g for g in range(m.ngeom)
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("palm_collision")
        ]
        self.thumb_root_geoms = [
            g for g in range(m.ngeom)
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(("th_bs", "th_mp"))
        ]
        self._build_frame()
        self._build_patches()
        self._build_dof()

    # -- frame ---------------------------------------------------------
    def _geom_center_body(self, g):
        """Geom centre in the palm-body frame (world-posed, then mapped)."""
        m, d = self.m, self.d
        R = d.xmat[self.palm_body].reshape(3, 3)
        o = d.xpos[self.palm_body]
        return R.T @ (np.array(d.geom_xpos[g], dtype=float) - o)

    def _landmarks_body(self, q):
        """World-pose at finger pose q; return tip means and thumb root mean
        in the palm-body frame."""
        m, d = self.m, self.d
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        for i, n in enumerate(FINGER_JOINTS):
            d.qpos[self.maps["qadr"][n]] = float(q[i])
        mujoco.mj_forward(m, d)
        R = d.xmat[self.palm_body].reshape(3, 3)
        o = d.xpos[self.palm_body]

        def body_pt(name):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            return R.T @ (np.array(d.geom_xpos[g], dtype=float) - o)

        fingers = [body_pt(n) for n in ("if_tip", "mf_tip", "rf_tip")]
        thumb = body_pt("th_tip")
        th_root = [self._geom_center_body(g) for g in self.thumb_root_geoms]
        return (np.mean(fingers, axis=0), thumb,
                np.mean(th_root, axis=0) if th_root else body_pt("th_tip") * 0.0)

    def _build_frame(self):
        m = self.m
        lo = np.zeros(len(FINGER_JOINTS))
        hi = np.zeros(len(FINGER_JOINTS))
        for i, n in enumerate(FINGER_JOINTS):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            lo[i] = float(m.jnt_range[j, 0])
            hi[i] = float(m.jnt_range[j, 1])
        # palm centre from world-posed palm geoms
        mujoco.mj_forward(m, self.d)
        self.palm_center = np.mean(
            [self._geom_center_body(g) for g in self.palm_geoms], axis=0)
        fingers_open, thumb_open, th_root = self._landmarks_body(lo)
        fingers_closed, _, _ = self._landmarks_body(hi)
        y = _unit(fingers_open - self.palm_center)   # finger direction
        x = th_root - self.palm_center               # toward the thumb base
        x = _unit(x - np.dot(x, y) * y)
        z = np.cross(x, y)
        self.frame = np.stack([x, y, z], axis=1)  # columns are palm axes in body frame
        closed = fingers_closed - self.palm_center
        self.palmar_sign = 1.0 if np.dot(closed, z) >= 0 else -1.0
        # palm-frame convention: palmar normal is +/-Z
        self.palmar_normal = np.array([0.0, 0.0, self.palmar_sign])

    def to_palm(self, v_body):
        return self.frame.T @ np.asarray(v_body, dtype=float)

    def to_body(self, v_palm):
        return self.frame @ np.asarray(v_palm, dtype=float)

    # -- patches -------------------------------------------------------
    def _build_patches(self):
        m = self.m
        faces = []
        for g in self.palm_geoms:
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            size = np.array(m.geom_size[g], dtype=float)
            pos_b = np.array(m.geom_pos[g], dtype=float)
            quat = np.array(m.geom_quat[g], dtype=float)
            for ax in FACE_NORMALS:
                a = np.array(ax, dtype=float)
                n_body = _quat_rotate(quat, a)
                n_palm = self.to_palm(n_body)
                c_body = pos_b + _quat_rotate(quat, size * a)
                c_palm = self.to_palm(c_body - self.palm_center)
                ext = sorted(size[np.abs(a) < 0.5])
                faces.append({
                    "geom": name, "axis_local": list(ax),
                    "normal_palm": np.round(n_palm, 6).tolist(),
                    "center_palm": np.round(c_palm, 6).tolist(),
                    "half_extents": [float(ext[0]), float(ext[1])],
                    "area": float(4.0 * ext[0] * ext[1]),
                    "solref": np.round(np.array(m.geom_solref[g]), 6).tolist(),
                    "solimp": np.round(np.array(m.geom_solimp[g]), 6).tolist(),
                    "friction": np.round(np.array(m.geom_friction[g]), 4).tolist(),
                })
        # merge faces with matching normals and touching rectangles
        used = [False] * len(faces)
        patches = []
        for i, fi in enumerate(faces):
            if used[i]:
                continue
            used[i] = True
            members = [fi]
            for j in range(i + 1, len(faces)):
                if used[j]:
                    continue
                fj = faces[j]
                if float(np.degrees(np.arccos(np.clip(np.dot(
                        _unit(fi["normal_palm"]), _unit(fj["normal_palm"])), -1, 1)))) > NORMAL_MERGE_DEG:
                    continue
                if not self._rect_touches(fi, fj):
                    continue
                used[j] = True
                members.append(fj)
            n = _unit(np.mean([_unit(f["normal_palm"]) for f in members], axis=0))
            area = float(sum(f["area"] for f in members))
            # bounding rectangle of the merged members in the patch plane
            a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
            u = _unit(np.cross(n, a))
            v = np.cross(n, u)
            uu, vv, eu, ev = [], [], [], []
            for f in members:
                cf = np.array(f["center_palm"])
                uu.append(float(np.dot(cf, u)))
                vv.append(float(np.dot(cf, v)))
                eu.append(f["half_extents"][0])
                ev.append(f["half_extents"][1])
            uu = np.array(uu)
            vv = np.array(vv)
            u0 = 0.5 * (float(np.min(uu - eu)) + float(np.max(uu + eu)))
            v0 = 0.5 * (float(np.min(vv - ev)) + float(np.max(vv + ev)))
            hu = float(np.max(uu + eu)) - u0
            hv = float(np.max(vv + ev)) - v0
            patches.append({
                "id": len(patches),
                "geoms": sorted({f["geom"] for f in members}),
                "normal_palm": np.round(n, 6).tolist(),
                "center_palm": np.round(u0 * u + v0 * v, 6).tolist(),
                "half_extents": [float(hu), float(hv)],
                "area": area,
                "n_faces": len(members),
                "compliance": {"solref": members[0]["solref"], "solimp": members[0]["solimp"],
                               "friction": members[0]["friction"]},
                "curvature_k": 0.0,
                "region": self._region(np.mean([f["center_palm"] for f in members], axis=0), n),
            })
        self.faces = faces
        self.patches = patches

    def _rect_touches(self, fi, fj):
        """True when two parallel face rectangles touch or overlap in-plane."""
        ni = _unit(fi["normal_palm"])
        c_i = np.array(fi["center_palm"])
        c_j = np.array(fj["center_palm"])
        dp = c_j - c_i
        dp = dp - np.dot(dp, ni) * ni
        # orthonormal in-plane axes from fi
        a = np.array([1.0, 0, 0]) if abs(ni[0]) < 0.9 else np.array([0, 1.0, 0])
        u = _unit(np.cross(ni, a))
        v = np.cross(ni, u)
        du = abs(float(np.dot(dp, u)))
        dv = abs(float(np.dot(dp, v)))
        hi = sorted(fi["half_extents"])
        hj = sorted(fj["half_extents"])
        return du <= hi[0] + hj[0] + TOUCH_TOL and dv <= hi[1] + hj[1] + TOUCH_TOL

    def _region(self, center_palm, normal_palm):
        x, _y, z = center_palm
        if x > THENAR_X:
            return "thenar"
        if x < -THENAR_X:
            return "hypothenar"
        ang = float(np.degrees(np.arccos(np.clip(
            np.dot(_unit(normal_palm), self.palmar_normal), -1, 1))))
        return "arch" if ang <= ARCH_DEG else "central_dorsal"

    # -- dof -----------------------------------------------------------
    def _build_dof(self):
        m = self.m
        dof = {}
        for n in ("arm_x", "arm_y", "arm_z", "arm_yaw"):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n + "_act")
            dof[n] = {
                "type": "slide" if n != "arm_yaw" else "hinge",
                "range": np.round(np.array(m.jnt_range[j]), 5).tolist(),
                "forcerange": np.round(np.array(m.actuator_forcerange[aid]), 3).tolist(),
            }
        self.dof = dof
        self.palm_joints = []  # none: the LEAP palm is rigid

    # -- sampling (for stage 2) --------------------------------------
    def sample_points(self, patch_id, step=0.002):
        """Sample a patch's rectangle in the palm frame. Returns (points, normal)."""
        p = self.patches[patch_id]
        n = _unit(p["normal_palm"])
        a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        u = _unit(np.cross(n, a))
        v = np.cross(n, u)
        he = sorted(p["half_extents"])
        pts = []
        for su in np.arange(-he[0], he[0] + 1e-9, step):
            for sv in np.arange(-he[1], he[1] + 1e-9, step):
                pts.append(np.array(p["center_palm"]) + su * u + sv * v)
        return np.array(pts), n

    def record(self):
        return {
            "hand": "leap_right",
            "palm_body": "palm",
            "palm_joints": self.palm_joints,
            "frame": {
                "origin_body": np.round(self.palm_center, 6).tolist(),
                "axes_body_columns_x_y_z": np.round(self.frame, 6).tolist(),
                "palmar_normal_palm": np.round(self.palmar_normal, 6).tolist(),
                "palmar_normal_body": np.round(self.palmar_sign * self.frame[:, 2], 6).tolist(),
                "convention": ("+Y toward open fingertips, +X toward thumb base, "
                               "+Z = XxY; palmar normal points at closed fingertips"),
            },
            "n_palm_geoms": len(self.palm_geoms),
            "n_patches": len(self.patches),
            "patches": self.patches,
            "faces": self.faces,
            "dof": self.dof,
            "finger_torque_limit_nm": TAU_MAX_NM,
        }


def build_palm_model(obj=None):
    from handlaw.plant import build, index_maps, mount_quat
    if obj is None:
        obj = {"name": "probe", "shape": "box", "size": (0.02, 0.01, 0.02),
               "mass": 0.05, "mu": 0.5, "xy": (0.0, 0.0)}
    m, d, _ = build(obj, mount_quat(), dt=0.001)
    return PalmModel(m, d, index_maps(m))


def main():
    pm = build_palm_model()
    rec = pm.record()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(rec, indent=1))
    print(f"palm geoms {rec['n_palm_geoms']} patches {rec['n_patches']}")
    print("frame\n", np.round(pm.frame, 3), "palmar_sign", pm.palmar_sign)
    for p in pm.patches:
        print(f"  patch {p['id']} {p['region']:15s} n {p['normal_palm']} "
              f"area {p['area']*1e4:.2f} cm2 geoms {p['geoms']}")
    print("dof", json.dumps(rec["dof"]))
    print(f"WROTE {OUT_JSON}")
    return rec


if __name__ == "__main__":
    main()
