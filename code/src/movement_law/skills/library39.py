"""Generic skills, set 39 (g1-ports, 2026-11-27): the legged-base skills on two flat feet (form biped).

The quadruped cells (lift_foot, step_in_place, jump, foot_push, kick_object) are built from the body's posture IK and the Stance
controller; on four feet the support polygon left after a lift is wide. On two feet it is ONE sole, and the posture-only stance
tipped every biped within ~1 s (LIMITATIONS BIP-01). The biped variants run the same builders with the Stance's capture-point
CoP control on (Stance.enable_cop): every step the commanded centre of pressure is xi + (k_xi / omega)(xi - xi_ref), clamped into
the support soles' hull, realised through the support-force feedforward (ankle torque). Goals and nulls are the wrapped skill's own;
the biped defaults below are body-general (no G1 numbers): cop_k 3 /s, a 1 cm hull margin, and the remaining-support COM margin."""
import dataclasses
from .base import REGISTRY, register

BIPED = frozenset({"legged", "biped", "flat_feet", "statically_stable_stance"})
BIPED_DEFAULTS = dict(cop_k=3.0, cop_margin=0.01, cop_kb=1.0)
WRAPPED39 = ("lift_foot", "step_in_place", "jump", "foot_push", "kick_object")


def biped(name, **over):
    sk = REGISTRY[name]
    return dataclasses.replace(sk, name=f"{name}_biped", requires=BIPED, defaults=dict(sk.defaults, **BIPED_DEFAULTS, **over),
                               description=sk.description + " (on two flat feet: capture-point CoP balance in single support)")


for _n in WRAPPED39:
    if _n in REGISTRY and f"{_n}_biped" not in REGISTRY: register(biped(_n))
