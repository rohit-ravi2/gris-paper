"""The v1.0 G1 capabilities (engine.v1) exposed as skills. They run through the frozen release engine unchanged: the adapter
generates a task with the v1 generator at a DEV seed (< 100; release seeds are refused here so held-out sets are never spent by
the library) and calls engine.v1.run_task at the requested timesteps. Their status is the v1.0 release result on G1 (see
CLAIM_REGISTRY.md / MOST_IMPRESSIVE_VERIFIED); they are NOT re-certified in the SKILL-D format and do not count toward the
library number until that happens under a pre-registration."""
from .base import Skill, register

LEGACY_BODIES = {"G1H": "legacy-g1", "G1": "legacy-g1"}     # bodies the v1 engine drives (G1 + Dex3 hands)
RELEASE_SEED_MIN = 100

# name -> (v1 capability, effect, contact mode, description, v1.0 release result on 48 held-out tasks, both dt)
V1 = {
    "g1_place":    ("place", "relocate:object", "pinch", "pick-place / stack / bin on the table", "see release table"),
    "g1_throw":    ("throw", "impulse", "dynamic_release", "throw a ball to hit a floor target 5.5-8 m away", "46/48"),
    "g1_catch":    ("catch", "absorb_momentum", "dynamic_capture", "catch a tossed ball in one hand", "39/48 (point estimate only)"),
    "g1_wrap":     ("wrap", "contact:grasp", "power_wrap", "pick up and hold a long tool in a whole-hand wrap", "48/48"),
    "g1_push":     ("push", "support:maintain", "stance_step", "recover balance from a 30-200 N push", "43/48"),
    "g1_carry":    ("carry", "transfer:load", "hands_or_head", "stand holding a load 10 s (head or between the palms)", "47/48"),
    "g1_walkto":   ("walkto", "relocate:base", "gait", "step to a new stance 3-15 cm away", "48/48"),
    "g1_wipe":     ("wipe", "sustained_force", "tool_sliding", "wipe a drawn patch with a held brush (2-8 N)", "41/48 (experimental)"),
    "g1_fall":     ("fall", "absorb_momentum", "whole_body", "hard push: recover or fall head-free and come to rest", "41/48"),
}


def run_legacy(skill_name, seed=0, k=0, dts=(1e-3, 5e-4), render=None):
    """Generate one v1 task at a DEV seed and run it through engine.v1 (imports the engine lazily; it sets its own env)."""
    if seed >= RELEASE_SEED_MIN: raise ValueError(f"seed {seed} is a release seed (>= {RELEASE_SEED_MIN}); the library only runs dev seeds")
    cap = V1[skill_name][0]
    from engine import v1 as V
    spec = V.CAPS[cap]["gen"](k, seed)
    return V.run_task(spec, dts=tuple(dts), render=render)


def _no_episode(*a, **k):
    raise NotImplementedError("legacy skills run through engine.v1 (movement_law.skills.legacy.run_legacy), not as an Episode")


for _n, (_cap, _eff, _cm, _desc, _rel) in V1.items():
    register(Skill(_n, _eff, _cm, frozenset({"engine:legacy-g1"}), _no_episode, _desc + f" [v1.0 release on G1: {_rel}]",
                   "G1 reference capability (v1.0 release engine)", defaults=dict(capability=_cap), status="legacy-v1", backend="engine.v1"))
