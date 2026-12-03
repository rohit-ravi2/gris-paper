"""Published hardware limits for the real robots behind the MuJoCo models, keyed by body name and joint / actuator name.
Values are the manufacturer's numbers (sources inline); where only a servo's 12 V no-load speed / stall torque is published the
value is an UPPER bound (the joint under load is slower / weaker). Toy bodies have no real counterpart and no entry.
Units: rad/s, N*m (or N for linear actuators)."""

RPM = 3.141592653589793 / 30.0
XM540_W270 = dict(speed=30 * RPM, torque=10.6)     # ROBOTIS XM540-W270: 30 rpm no-load, 10.6 N*m stall @12 V (robotis.us/collections/xm)
XM430_W350 = dict(speed=46 * RPM, torque=4.1)      # ROBOTIS XM430-W350: 46 rpm no-load, 4.1 N*m stall @12 V

SPECS = {
    "franka_emika_panda": dict(
        source="Franka FCI docs 'Limits for Franka Emika Robot (FER)' (frankarobotics.github.io/docs/robot_specifications.html); franka_ros joint_limits.yaml",
        joint_speed={f"joint{i}": (2.175 if i <= 4 else 2.61) for i in range(1, 8)},
        joint_torque={f"joint{i}": (87.0 if i <= 4 else 12.0) for i in range(1, 8)},
        cartesian_speed=1.7, note="1.7 m/s is the FCI Cartesian motion-generator limit; joint-space control is bounded by the joint limits"),
    "trossen_vx300s": dict(
        source="Trossen ViperX-300 6DOF spec (docs.trossenrobotics.com/interbotix_xsarms_docs/specifications/vx300s.html): XM540-W270 on "
               "waist, shoulder (x2), elbow (x2), forearm_roll, wrist_angle; XM430-W350 on wrist_rotate and gripper; ROBOTIS XM datasheet",
        joint_speed=dict(waist=XM540_W270["speed"], shoulder=XM540_W270["speed"], elbow=XM540_W270["speed"], forearm_roll=XM540_W270["speed"],
                         wrist_angle=XM540_W270["speed"], wrist_rotate=XM430_W350["speed"]),
        joint_torque=dict(waist=XM540_W270["torque"], shoulder=2 * XM540_W270["torque"], elbow=2 * XM540_W270["torque"], forearm_roll=XM540_W270["torque"],
                          wrist_angle=XM540_W270["torque"], wrist_rotate=XM430_W350["torque"]),
        note="no-load speed / stall torque at 12 V: upper bounds"),
}
# ALOHA 2 (Menagerie 'aloha'): two ViperX 300 6DOF follower arms, model derived from trossen_vx300s (Menagerie aloha README) -> the
# same Dynamixel spec per arm. The Menagerie model's joint actuatorfrcrange (shoulder 144, elbow 59, others 35 N*m) exceeds it.
_vx = SPECS["trossen_vx300s"]
SPECS["aloha"] = dict(source="ALOHA 2 (aloha-2.github.io) follower arms = ViperX 300 6DOF; " + _vx["source"],
                      joint_speed={f"{side}/{k}": v for side in ("left", "right") for k, v in _vx["joint_speed"].items()},
                      joint_torque={f"{side}/{k}": v for side in ("left", "right") for k, v in _vx["joint_torque"].items()},
                      note=_vx["note"])

# Stanford TidyBot++ (Menagerie 'stanford_tidybot'): Kinova Gen3 7-DoF arm + holonomic powered-caster base. Model actuators allow
# 105 / 52 N*m (arm) and an unlimited-force kp=1e6 base servo.
_D2R = 3.141592653589793 / 180.0
SPECS["stanford_tidybot"] = dict(
    source="Kinova Gen3 user guide (EN-UG-014): joint speed limits 79.64 deg/s (j1-4) / 69.91 deg/s (j5-7), actuator peak torque 54 N*m "
           "(large, j1-4) / 34 N*m (small, j5-7); TidyBot++ base controller defaults (github.com/jimmyyhwu/tidybot2 base_controller.py "
           "Vehicle max_vel=(0.5, 0.5, 1.57), max_accel=(0.25, 0.25, 0.79))",
    joint_speed={**{f"joint_{i}": (79.64 if i <= 4 else 69.91) * _D2R for i in range(1, 8)}, "joint_x": 0.5, "joint_y": 0.5, "joint_th": 1.57},
    joint_torque={f"joint_{i}": (54.0 if i <= 4 else 34.0) for i in range(1, 8)},
    base_accel=(0.25, 0.25, 0.79), note="arm torque = actuator peak (upper bound); base speed = the real controller's limit (m/s, rad/s)")


def joint_speed_limits(body_name, joint_names):
    """[limit or None] per joint name (None: no published spec, e.g. toy bodies)."""
    s = SPECS.get(body_name, {}).get("joint_speed", {})
    return [s.get(n) for n in joint_names]


def joint_torque_limits(body_name, joint_names):
    s = SPECS.get(body_name, {}).get("joint_torque", {})
    return [s.get(n) for n in joint_names]
