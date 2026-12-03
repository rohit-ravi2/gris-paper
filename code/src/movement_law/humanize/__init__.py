"""Humanizing layer: a human demonstration becomes an effect-level GOAL (object poses, contact mode, tolerance), never a trajectory.

The spec-derived law then plans how THIS body achieves it, with an infeasibility-then-alternative ladder (match.py). Demo data stays outside
the repo; only derived goal specs (schema human-demo-goal/v0) are stored. Not part of movement_discovery (which forbids demo data)."""
from .match import plan_attempts, run_goal  # noqa: F401
