"""Physical goals = effect predicates, checked on the SIMULATED world (never on the plan).

Every goal has a monitor (called every physics step; accumulates what the predicate needs, e.g. contact forces or attitude)
and evaluate() -> (ok, metrics, reasons). Goals know nothing about any robot: they read body ids resolved by the episode
context (effector point, robot geoms, support geoms, object ids).

effect families (Revision 1): relocate (EffectorAt, ObjectAt, BaseAt), contact/grasp (ObjectHeld), impulse (ObjectSpeed),
sustained force (SustainedForce), support change / locomotion (BaseAt), absorb momentum (Upright, Landed),
constrained rotation (JointRotated), constrained translation (JointTranslated), reorient (Toppled, BaseYaw),
sliding force (SlidingForce), paths (EffectorVisited, BaseVisited), posture (BasePosture), join / separate (Stacked, Separated), transfer (ObjectAt between surfaces), aerial hold (Hover)."""
from .base import Goal, Context, contacts_between, forbidden_contacts  # noqa: F401
from .effects import (EffectorAt, ObjectAt, ObjectHeld, ObjectSpeed, SustainedForce, Upright, BaseAt, Hover, JointRotated,  # noqa: F401
                      Stacked, Separated, Landed, AllOf, NoForbiddenContact, ObjectPoseAt)
from .more import Toppled, JointTranslated, SlidingForce, EffectorVisited, BaseVisited, BaseYaw, BasePosture, ComShift, ClimbTo  # noqa: F401
from .more2 import BaseTracking, EffectorTracking, Perched, BasePose, CorridorFollow, Docked, StruckInOrder, ButtonPressed, EffectorLine, BaseHeld, BaseMoved, FeetLifted, LevelOnSlope, FingertipsAt  # noqa: F401
from .more3 import Overhang, ObjectsInZone, Leaning, Carried, LandedBeyond, Flipped, BimanualHeld, GripForceBand, Scooped, Regrasped  # noqa: F401
from .more4 import Sitting, StoodUp  # noqa: F401
from .more5 import Caught, Kicked, Jumped  # noqa: F401
from .more6 import MovingPadLanded, ThroughAperture, GatesPassed, ToolPulled, ClutterPicked, ShelfPlaced  # noqa: F401
from .more7 import CapRemoved, ArticulationControlled  # noqa: F401
from .more8 import BaseBearing, TerrainClearance, ContactAligned, BrakedAtMark, PostureTracking, CarriedLoaded, OrbitFacing  # noqa: F401
from .more9 import ObjectYawedHeld  # noqa: F401
from .more11 import PinnedAloft  # noqa: F401
from .more12 import SwingPumped  # noqa: F401
from .more13 import SwingDamped  # noqa: F401
from .more14 import SpinRate  # noqa: F401
from .more16 import NailDriven  # noqa: F401
from .more17 import MaterialTransferred  # noqa: F401
from .more18 import BagOnTable, TowelsOut, TowelFolded, BagFolded  # noqa: F401
