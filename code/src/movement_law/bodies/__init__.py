"""Built-in bodies that need no downloads: small MJCF models written for this package (Apache-2.0, see LICENSE in each folder).
They exist so a new user can run every skill family on a CPU laptop in minutes, and so the test suite covers every form factor.
Real robots (Menagerie models) are added as spec files on the search path; see docs/BRING_YOUR_OWN_ROBOT.md."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
TOYS = ("toy_arm", "toy_quad", "toy_quad3", "toy_quadrotor", "toy_diffdrive", "toy_planar", "toy_mobile_manip", "toy_hand", "toy_legged_arm", "toy_dual_arm")
