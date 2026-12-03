"""Write CITED rated_speed rows (v1 `actuators`) into spec/bodies/<id>/body.yaml from vendor primary sources.

Sources are fetched by the box (pinned raw.githubusercontent URLs at a commit SHA) into /home/rohit/scratch/robot-bodies/speed_sources/
(not committed: third-party files); speeds_raw.json + SHA256SUMS there are the parsed values and file hashes. This script records, per row:
value (rad/s, or m/s for prismatic), tag CITED, src = '<repo>@<sha>:<path> <limit velocity>|max_velocity, sha256 <16>'.
Only vendor (manufacturer-published) repositories count as primary. Joints with no match stay uncited (OVERSPEED disclosed off).
usage: python models/tools/cite_speeds.py [--dry]"""
import json, os, sys, re
import mujoco, yaml
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from bodyspec.adapters import spec as SP

SRC = "/home/rohit/scratch/robot-bodies/speed_sources"
U = "unitreerobotics/unitree_ros@157ff950351e5f535e03c5d85a16b7d594b3dbcc"
FILES = {   # parsed file -> (vendor repo@sha:path, field)
    "go1.urdf": (f"{U}:robots/go1_description/urdf/go1.urdf", "<limit velocity>"),
    "a1.urdf": (f"{U}:robots/a1_description/urdf/a1.urdf", "<limit velocity>"),
    "h1.urdf": (f"{U}:robots/h1_description/urdf/h1.urdf", "<limit velocity>"),
    "ur_g1_29dof_rev_1_0.urdf": (f"{U}:robots/g1_description/g1_29dof_rev_1_0.urdf", "<limit velocity> (the Menagerie README names g1_29dof_rev_1_0 as its source; unitree_rl_gym@276801e4 g1_29dof_rev_1_0.urdf gives 37 not 30 rad/s on 6 joints: vendor files disagree)"),
    "ur_g1_29dof_with_hand_rev_1_0.urdf": (f"{U}:robots/g1_description/g1_29dof_with_hand_rev_1_0.urdf", "<limit velocity> (Menagerie CHANGELOG source for the hands model)"),
    "anymal_c.urdf": ("anybotics/anymal_c_simple_description@87b68511622f0f17e78d9ddca7d862f150a93fb4:urdf/anymal.urdf", "<limit velocity>"),
    "sawyer_base.urdf.xacro": ("RethinkRobotics/sawyer_robot@d1ef3d0ca83d0a943839783efd9b162e6930f2b7:sawyer_description/urdf/sawyer_base.urdf.xacro", "<limit velocity>"),
    "vx300s.urdf.xacro": ("Interbotix/interbotix_ros_manipulators@0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9:interbotix_ros_xsarms/interbotix_xsarm_descriptions/urdf/vx300s.urdf.xacro", "<limit velocity=${pi}> (uniform pi on every joint: vendor nominal)"),
    "gen3_7dof_vision_v12.urdf": ("Kinovarobotics/ros_kortex@c3280d8a6a6b5d96590d51538e3f265710a6c77d:kortex_description/arms/gen3/7dof/urdf/GEN3-7DOF-VISION_ARM_URDF_V12.urdf", "<limit velocity>"),
    "xarm7_xarm7.urdf.xacro": ("xArm-Developer/xarm_ros@cf51617d98bc55a88d9aa735acfa43a0bbb8e425:xarm_description/urdf/xarm7/xarm7.urdf.xacro", "<limit velocity> (uniform 3.14)"),
    "lite6_lite6.urdf.xacro": ("xArm-Developer/xarm_ros@cf51617d98bc55a88d9aa735acfa43a0bbb8e425:xarm_description/urdf/lite6/lite6.urdf.xacro", "<limit velocity> (uniform 3.14)"),
    "panda_joint_limits.yaml": ("frankaemika/franka_ros@35e1f654426e04bc9f83b73af4ab68a3fb145c84:franka_description/robots/panda/joint_limits.yaml", "limit.velocity"),
    "fr3_joint_limits.yaml": ("frankarobotics/franka_description@7aeeddc449edf8d62b594f9e36a81da53e7796f9:robots/fr3/joint_limits.yaml", "limit.velocity"),
    "ur5e_joint_limits.yaml": ("UniversalRobots/Universal_Robots_ROS2_Description@0eb1a861f7772fceb38510d90fa2f98ec668070c:config/ur5e/joint_limits.yaml", "max_velocity (file cites the UR5e User Manual v5.8)"),
    "ur10e_joint_limits.yaml": ("UniversalRobots/Universal_Robots_ROS2_Description@0eb1a861f7772fceb38510d90fa2f98ec668070c:config/ur10e/joint_limits.yaml", "max_velocity"),
}
BODIES = {"unitree_g1": "ur_g1_29dof_rev_1_0.urdf", "unitree_g1_hands": "ur_g1_29dof_with_hand_rev_1_0.urdf", "unitree_go1": "go1.urdf", "unitree_a1": "a1.urdf", "unitree_h1": "h1.urdf", "anybotics_anymal_c": "anymal_c.urdf",
          "rethink_robotics_sawyer": "sawyer_base.urdf.xacro", "trossen_vx300s": "vx300s.urdf.xacro", "aloha": "vx300s.urdf.xacro",
          "kinova_gen3": "gen3_7dof_vision_v12.urdf", "ufactory_xarm7": "xarm7_xarm7.urdf.xacro", "ufactory_lite6": "lite6_lite6.urdf.xacro",
          "franka_emika_panda": "panda_joint_limits.yaml", "franka_fr3": "fr3_joint_limits.yaml",
          "universal_robots_ur5e": "ur5e_joint_limits.yaml", "universal_robots_ur10e": "ur10e_joint_limits.yaml"}


UNCITED = {
    "boston_dynamics_spot": "no Boston Dynamics-published joint velocity limit found (spot-sdk publishes none in a URDF; community spot_ros URDFs are not primary)",
    "boston_dynamics_spot_arm": "as boston_dynamics_spot",
    "anybotics_anymal_b": "anymal_b_simple_description not checked; ANYmal C limits are a different robot",
    "unitree_z1": "unitreerobotics/z1_ros@d3bafd38 searched at the guessed description paths, file not found",
}


class _NoAlias(yaml.SafeDumper):
    def ignore_aliases(self, data): return True


def norm(s): return re.sub(r"[^a-z0-9]", "", re.sub(r"_joint$", "", s.lower()))


def match(j, names):
    if j in names: return j
    c = [u for u in names if norm(u) == norm(j)]
    if len(c) == 1: return c[0]
    c = [u for u in names if j.endswith(u) or u.endswith(j)]
    if len(c) == 1: return c[0]
    c = [u for u in names if norm(j).endswith(norm(u)) or norm(u).endswith(norm(j))]
    if len(c) == 1: return c[0]
    c = sorted(c, key=len, reverse=True)
    return c[0] if c and (len(c) == 1 or len(c[0]) > len(c[1])) else None


def main(dry=False):
    raw = json.load(open(f"{SRC}/speeds_raw.json"))
    sha = dict(l.split()[::-1] for l in open(f"{SRC}/src/SHA256SUMS"))
    report = {}
    for bid, f in BODIES.items():
        b = SP.get(bid); m = mujoco.MjModel.from_xml_path(b.mjcf); src, field = FILES[f]
        act_j = sorted({mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) for a in range(m.nu)
                        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT})
        rows, miss = {}, []
        for j in act_j:
            u = match(j, list(raw[f]))
            if u is None or isinstance(raw[f][u], str): miss.append(j); continue
            rows[j] = dict(value=round(float(raw[f][u]), 6), tag="CITED",
                           src=f"{src} joint '{u}' {field}; file sha256 {sha['src/' + f][:16]}; fetched 2026-11-23")
        report[bid] = dict(cited=len(rows), uncited=miss)
        path = b.path; txt = open(path).read(); hdr = txt.split("\n", 1)[0]; r = yaml.safe_load(txt)
        acts = {a["name"]: a for a in (r.get("actuators") or [])}
        for j, v in rows.items(): acts.setdefault(j, dict(name=j))["rated_speed"] = v
        r["actuators"] = list(acts.values())
        r["rated_speed_status"] = (f"CITED {len(rows)}/{len(act_j)} actuated joints ({src.split('@')[0]})" + (f"; UNCITED: {miss}" if miss else ""))
        if not dry: open(path, "w").write(hdr + "\n" + yaml.dump(r, Dumper=_NoAlias, sort_keys=False, width=160, allow_unicode=True))
        report[bid]["map"] = {j: v["src"].split("joint '")[1].split("'")[0] for j, v in rows.items()}
        print(bid, report[bid]["cited"], report[bid]["uncited"], report[bid]["map"])
    for bid in SP.ids():                       # every other body: say so explicitly
        if bid in BODIES: continue
        b = SP.get(bid); path = b.path; txt = open(path).read(); hdr = txt.split("\n", 1)[0]; r = yaml.safe_load(txt)
        has = [a for a in (r.get("actuators") or []) if "rated_speed" in a]
        r["rated_speed_status"] = (f"CITED {len(has)} rows (pre-existing)" if has else
                                   f"UNCITED: {UNCITED.get(bid, 'not yet searched (2026-11-23)')}; OVERSPEED gate disclosed off")
        report[bid] = dict(status=r["rated_speed_status"])
        if not dry: open(path, "w").write(hdr + "\n" + yaml.dump(r, Dumper=_NoAlias, sort_keys=False, width=160, allow_unicode=True))
    json.dump(report, open(os.path.join(os.path.dirname(__file__), "..", "speed_citations.json"), "w"), indent=1)


if __name__ == "__main__":
    main("--dry" in sys.argv)
