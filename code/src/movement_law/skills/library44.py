"""Generic skills, set 44 (g1-full): legged-base wrappers for skills absorbed from public demonstration datasets
(ring_over_peg, push_to_pose), so a balancing legged body with an arm (the G1) can attempt them. MIT licence."""
from .library9 import legged as _legged
from .base import REGISTRY as _R, register

for _s in ("ring_over_peg", "push_to_pose"):
    if _s in _R and f"{_s}_legged" not in _R: register(_legged(_s))
