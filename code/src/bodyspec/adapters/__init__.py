"""Body adapters (bodies-dev lane, 2026-11-23): bodies beyond the legacy humanoids, derived from their MJCF.

  spec        v0 + extension loader for spec/bodies/<id>/body.yaml (planar/wheeled/aerial, thrust, cited speeds)
  mjcf        model-derived tree, base type, actuator table (gear-aware ratings), contact geoms, effector candidates
  control     spec-derived hold controllers (position/velocity/torque/thrust) for the smoke test
  smoke       compile-and-settle at 1 ms and 0.5 ms (not a certificate)
  capability  per-body effect-family report (feeds the body x skill matrix)
  nleg        W3 N-legged locomotion (engine/nleg.py) driven from an extended body spec
  hands       H5b second-hand construction (engine/second_hand.py) driven from an extended body spec

Nothing here changes legacy behaviour: no module under src/ outside this package imports it, and the core loader does
not index spec/bodies/<id>/ subdirectories. Import is cheap (mujoco is imported lazily).
"""
from . import spec  # noqa: F401
from .spec import get, ids  # noqa: F401
