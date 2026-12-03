"""Generic skills, set 37 (g1-ports, 2026-11-27): the rest of the single-arm library on a legged body (form legged_arm).

library9 wraps 13 arm skills for legged bodies; this wraps every other registered single-arm skill (requires stable_base, not
multi_root) with the same wrapper: the legs run the Stance controller (support-force feedforward, posture hold, capture-point
balance), the arm skill's own controller drives the arm, and on a two-footed body BaseComp re-aims the arm for the base motion the
balance makes. Plans, goals and nulls are the wrapped skill's own; nothing is tuned per body. Cells are form variants (they do
not add behaviours to the catalog count); they put existing behaviours on humanoids such as the Unitree G1."""
from .base import REGISTRY, register
from .library9 import WRAPPED, legged

SKIP = set(WRAPPED)


def _arm_skills():
    out = []
    for n, sk in sorted(REGISTRY.items()):
        if n in SKIP or n.endswith(("_legged", "_dual")) or n.startswith("mm_"): continue
        r = set(sk.requires)
        if "stable_base" in r and "multi_root" not in r and ("arm" in r or "effector" in r) and sk.backend == "movement_law": out.append(n)
    return out


WRAPPED37 = tuple(_arm_skills())
for _n in WRAPPED37:
    if f"{_n}_legged" not in REGISTRY: register(legged(_n))
