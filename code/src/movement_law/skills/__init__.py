"""Effect-level skill library. One definition per (physical effect, contact mode); it instantiates on every body whose
capabilities cover its `requires` set.

    from movement_law import skills
    skills.list_skills()                       # every registered skill
    skills.available("toy_arm")                # skills this body can instantiate (and why the others cannot)
    skills.get("pick_place").episode(body, params, dt=1e-3, seed=0)

Status per skill: "implemented" means the constructor exists and its unit tests pass; it does NOT mean certified. A skill
counts toward the library number only with a certificate graded under a pre-registration (SKILL-D), listed in the claim
registry. Legacy G1 capabilities (engine.v1) are exposed as skills with their v1.0 release status."""
from .base import Skill, Episode, register, get, list_skills, available, matrix, REGISTRY  # noqa: F401


def _load():
    from . import library, library2, library3, library4, library5, library6, library7, library8, library11, library12, library14, library15, library16, library17, library18, library19, library20, library21, library22, library23, library24, library25, library26, library27, library28, library29, library30, library31, library33, library34, library35, library36, library38, library41, planar_push, library43, legacy, generators  # noqa: F401  (registration side effect inside the package only; no mujoco import)
    generators.attach(REGISTRY)
    from . import library9, library10, library13, library37, library39, library40, library42, library44, library45, library46, library47, library48  # noqa: F401  (form wrappers: copy the wrapped skills' attached ranges, so after attach)


_load()
from .generators import generate, HELDOUT_MIN  # noqa: E402,F401
