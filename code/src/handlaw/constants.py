"""Body constants and task definitions for the unfrozen exploratory law.

Torque is the LEAP current limit, not a value fit to a grasp.
Menagerie leaves actuator forcerange at zero (unlimited); the limit below
is applied on top of that file and recorded in every result.
"""

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
from pathlib import Path

LEAP_RIGHT = (
    f"{_MODELS}/menagerie_hands/leap_hand/right_hand.xml"
)

# ROBOTIS e-manual XC330-M288-T: 0.515 N·m/A on the 3.7 V stall line.
# LEAP Hand API readme (leap-hand/LEAP_Hand_API): full-hand current limit
# 550 mA. The 0.93 N·m figure at 5 V is stall, not the operating limit.
TORQUE_CONSTANT_NM_PER_A = 0.515
CURRENT_LIMIT_A = 0.550
TAU_MAX_NM = TORQUE_CONSTANT_NM_PER_A * CURRENT_LIMIT_A

# Stand-in wrist until the hand is mounted on G1. Capacity above the
# hand's own weight, same number for every object. Not fit to outcomes.
ARM_PAYLOAD_N = 20.0
ARM_KP = 5000.0
ARM_KV = 80.0

# Menagerie position actuators. gainprm[0] == 3, biasprm[1] == -3.
FINGER_KP = 3.0

# "Lift" means support the weight and accelerate upward at this rate.
A_LIFT = 0.5
LIFT_HEIGHT = 0.06
PASS_DZ = 0.03
# Object still in the hand: horizontal distance from the planned grasp center.
PASS_RADIUS = 0.08

# Inside the friction cone by this fraction of mu*fn. A feasibility cut,
# identical for every object. Not fit to a result.
MARGIN_MIN = 0.15
# Force residual allowed, relative to the requested force, plus an absolute Newton floor.
FORCE_SLACK_FRAC = 0.10
FORCE_SLACK_FLOOR_N = 0.05
TORQUE_SLACK_MAX_NM = 0.02

# Mobility metric: keep synergies until this fraction of tr(J^T J), cap the count.
SYNERGY_VAR = 0.85
SYNERGY_MAX = 4
SYNERGY_SAMPLES = 96
SYNERGY_SEED = 0

# Kinematic search. One axis per kept synergy, fixed density.
S_STEPS = 4
ARM_STEPS = 3
ARM_XY = 0.02
ARM_Z = 0.015
# Back off the surface by the object's bounding radius plus this gap,
# then let the close travel do the rest. The 1 cm is a non-penetration margin.
SURFACE_CLEARANCE = 0.01
APPROACH_CLEARANCE = 0.04
# A contact is a geom that is already at the surface. The torque-limited
# squeeze can close an extra gap of about (TAU_MAX/FINGER_KP)*distal_length.
# Distal offset on this hand is 0.036 m, so 0.094 rad closes ~3.4 mm.
# Virtual contacts centimeters away are not contacts.
CONTACT_GAP = 0.004

# Reference closure used only to name the grasp center: this fraction of
# the first synergy's joint-limit travel. Same fraction for every object.
REFERENCE_CLOSE = 0.40

G = 9.81

FINGER_JOINTS = (
    "if_mcp", "if_rot", "if_pip", "if_dip",
    "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
    "rf_mcp", "rf_rot", "rf_pip", "rf_dip",
    "th_cmc", "th_axl", "th_mcp", "th_ipl",
)
FLEXION_JOINTS = (
    "if_mcp", "if_pip", "if_dip",
    "mf_mcp", "mf_pip", "mf_dip",
    "rf_mcp", "rf_pip", "rf_dip",
    "th_mcp", "th_ipl",
)
TIP_GEOMS = ("if_tip", "mf_tip", "rf_tip", "th_tip")
ARM_JOINTS = ("arm_x", "arm_y", "arm_z")

ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "results" / "handlaw"
