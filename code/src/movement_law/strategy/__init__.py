"""Body-derived task strategy (g1-ports, 2026-11-27). MIT licence.

The robot reads its own form factor, finds what binds on this task, and picks a grasp and a motion
it can actually do. It does not retarget a human movement. Output is a structured limiter table plus
the chosen strategy, so the same step works for other tools and bodies.
"""
from .select import analyze_and_choose, SAFETY

__all__ = ["analyze_and_choose", "SAFETY"]
