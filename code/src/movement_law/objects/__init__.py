"""Object awareness: specs derived from an object's own MuJoCo model (mass, COM, inertia, geometry, grasp segments, affordances),
COM-aware grasping and held-load compensation, and ball release / landing prediction. See docs/framework/OBJECT_AWARENESS.md."""
from .spec import extract, ObjectSpec, OBJECTS_VERSION
from .affordances import derive as derive_affordances
from .grasp import jaw_capacity, choose_grasp, pivot_torque, load_ff, inertia_ff, arm_inertia_ff
from . import ballistics
from .hand import finger_grip, joint_torque_limit
