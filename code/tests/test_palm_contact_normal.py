"""Stage 0 of PALM_PLAN.md: palm contact-model audit.

Places the dev box flush on each face of each palm collision box and compares
the MuJoCo contact normal to the analytic face normal. Edge/corner probes
record what the solver reports at a box boundary. A digit pad box is the
control. This gates every palm wrench-space result; runs 9-10's palm-digit
dot of -0.68 must be explained before palm contacts are trusted.

Run: PYTHONPATH=src python -m pytest tests/test_palm_contact_normal.py -q
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import force_ceiling as fc  # noqa: E402
import force_max as fm  # noqa: E402

FACE_MAX_DEG = 1.0
PEN = 0.0005  # 0.5 mm penetration, face centre
OUT = ROOT / "results" / "handlaw" / "palm" / "contact_normal_audit.json"

AXES = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def place_and_read(plant, q, yaw, arm, world, quat, geom_id):
    """Set hand + object, return (contact normal onto object, dist) for geom_id."""
    m, d, maps = plant.m, plant.d, plant.maps
    d.qpos[:] = 0.0
    d.qvel[:] = 0.0
    fm.set_hand(m, d, maps, arm, q, yaw, world, quat)
    for i in range(d.ncon):
        g1, g2 = int(d.contact.geom1[i]), int(d.contact.geom2[i])
        if geom_id not in (g1, g2) or maps["object_geom"] not in (g1, g2):
            continue
        nrm = np.array(d.contact.frame[i][:3], dtype=float)
        onto = nrm if g1 != maps["object_geom"] else -nrm
        return onto, float(d.contact.dist[i])
    return None, None


def geom_pose(plant, geom_id):
    R = plant.d.geom_xmat[geom_id].reshape(3, 3)
    return np.array(plant.d.geom_xpos[geom_id]), R


def probe(plant, geom_id, obj_half_norm, q, yaw, arm, lateral=0.0, local_axis_sel=None):
    """Probe one face (or a corner with lateral offset). Returns a record."""
    # Pose the hand first: the geom pose must be read at the same
    # configuration the contact is generated at (yaw moves the palm).
    d = plant.d
    d.qpos[:] = 0.0
    d.qvel[:] = 0.0
    fm.set_hand(plant.m, d, plant.maps, arm, q, yaw,
                np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    pos, R = geom_pose(plant, geom_id)
    size = np.array(plant.m.geom_size[geom_id], dtype=float)
    rows = []
    for ax in AXES:
        a = np.array(ax, dtype=float)
        if local_axis_sel is not None and tuple(ax) != local_axis_sel:
            continue
        axis_w = R @ a
        face_c = pos + R @ (size * a)
        # lateral offset moves the object along the face plane (corner probe)
        if lateral:
            perp = np.array([1.0, 0, 0])
            if abs(np.dot(perp, axis_w)) > 0.9:
                perp = np.array([0, 1.0, 0])
            t1 = np.cross(axis_w, perp); t1 /= np.linalg.norm(t1)
            face_c = face_c + lateral * t1
        world = face_c + axis_w * (obj_half_norm - PEN)
        quat = fc.quat_to(axis_w, np.array([0.0, 1.0, 0.0]))
        onto, dist = place_and_read(plant, q, yaw, arm, world, quat, geom_id)
        ang = None if onto is None else float(np.degrees(np.arccos(
            np.clip(np.dot(onto, axis_w), -1.0, 1.0))))
        rows.append({"axis_local": list(ax), "angle_deg": ang, "dist": dist})
    return rows


def run_audit(obj_spec, geoms, lateral):
    plant = fc.Plant(obj_spec)
    q = np.clip((plant.lo + plant.hi) / 2.0, plant.lo, plant.hi)
    yaw = 0.3
    arm = np.array([0.0, 0.0, 0.08])
    if obj_spec["shape"] == "box":
        half_norm = float(obj_spec["size"][1])  # local Y half-extent
    else:
        half_norm = float(obj_spec["size"][0])  # cylinder radius along radial
    out = []
    for name in geoms:
        gid = mujoco.mj_name2id(plant.m, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert gid >= 0, name
        rows = probe(plant, gid, half_norm, q, yaw, arm, lateral=lateral)
        for r in rows:
            out.append({"geom": name, "lateral": lateral, **r})
    return out


PALM_GEOMS = [f"palm_collision_{i}" for i in range(1, 11)]
DIGIT_GEOMS = ["if_ds_collision_1", "th_ds_collision_3"]


def main():
    results = {}
    # 1. face centres, box object, palm geoms + digit control
    r_box = run_audit(dict(fm.DEV_BOX), PALM_GEOMS + DIGIT_GEOMS, lateral=0.0)
    results["box_face_center"] = r_box
    # 2. corner probes (contact at a box edge), box object, palm only
    r_corner = run_audit(dict(fm.DEV_BOX), PALM_GEOMS[:3], lateral=0.012)
    results["box_corner"] = r_corner
    # 3. cylinder object against palm faces (curved surface)
    r_cyl = run_audit(dict(fm.DEV_CYL), PALM_GEOMS[:3], lateral=0.0)
    results["cyl_face_center"] = r_cyl

    angs = [r["angle_deg"] for r in r_box if r["angle_deg"] is not None]
    miss = [r for r in r_box if r["angle_deg"] is None]
    results["summary"] = {
        "box_face_center_n": len(r_box),
        "box_face_center_missing": len(miss),
        "box_face_center_max_deg": max(angs) if angs else None,
        "box_face_center_mean_deg": float(np.mean(angs)) if angs else None,
        "corner_angles_deg": [r["angle_deg"] for r in r_corner],
        "cyl_angles_deg": [r["angle_deg"] for r in r_cyl],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1))
    print(json.dumps(results["summary"], indent=1))
    return results


def test_palm_face_center_normals():
    res = main()
    s = res["summary"]
    assert s["box_face_center_missing"] == 0, "a face-centre probe found no contact"
    assert s["box_face_center_max_deg"] is not None
    assert s["box_face_center_max_deg"] <= FACE_MAX_DEG, (
        f"face-centre normal off by {s['box_face_center_max_deg']} deg")


if __name__ == "__main__":
    main()
