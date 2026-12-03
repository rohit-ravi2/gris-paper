"""Body-spec layer (portability groundwork, 2026-11-23).

A body is described by one schema file, spec/bodies/<name>.yaml (schema `movement-law/body-spec/v0`): model path and
license, base type, support mode and contacts, end effectors, joint roles, tuned files, and the legacy registry fields
the engine already used. Everything the MJCF itself declares (tree, ranges, actuator limits, transmissions) is DERIVED
from the model at run time (bodyspec.actuators, bodyspec.kinematics), never re-typed.

Import is cheap: no mujoco import and no model compile at import time; spec YAML files are read on first use.

    from bodyspec import get, robots_registry
    g1 = get("G1"); g1.root_body, g1.support_mode, g1.foot_bodies
"""
from .loader import BodySpec, get, names, robots_registry, load_file, register, unregister, SPEC_DIR, clear_cache  # noqa: F401
from .schema import SCHEMA_ID, SUPPORT_MODES, BASE_TYPES, validate  # noqa: F401
