"""movement_law.spec: the body spec (any robot form factor).

A body is ONE MJCF model plus ONE small YAML file. Everything the MJCF already declares (kinematic tree, joint ranges, actuator
types and limits, transmissions, masses) is DERIVED from the compiled model; the YAML only declares what the model cannot say
(license, which bodies are feet / end effectors, support mode, cited ratings), and every number in it carries a source tag.

Schemas:
  movement-law/body-spec/v0  the portability-groundwork schema (spec/bodies/*.yaml for G1, G1H, H1, Apollo, T1); still valid.
  movement-law/body-spec/v1  superset of v0 for every form factor: base fixed|floating|mounted|wheeled; support legged|
                             fixed_base|mounted|wheeled|aerial|floating; actuator types torque|position|velocity|thrust|moment;
                             contact sites; end-effector kinds parallel_jaw|dex_hand|tool|foot|thruster|weld|none.

Import is cheap: no mujoco import here (Body / derive import it lazily)."""
from .schema import (SCHEMA_V0, SCHEMA_V1, SCHEMAS, BASE_TYPES, SUPPORT_MODES, EFFECTOR_KINDS, ACTUATOR_TYPES, TG_CLASSES,  # noqa: F401
                     ROLES, SOURCE_TAGS, validate)
from .registry import list_specs, spec_path, load_spec, get_spec, register_spec, unregister_spec, search_dirs  # noqa: F401


def __getattr__(name):            # lazy: these import mujoco
    if name in ("Body", "load_body", "ActuatorRow"):
        from . import derive
        return getattr(derive, name)
    if name in ("draft_spec", "write_draft"):
        from . import draft
        return getattr(draft, name)
    if name in ("capabilities",):
        from . import capabilities as C
        return C.capabilities
    raise AttributeError(name)
