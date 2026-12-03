"""Skill and Episode: the contract between a skill definition and the certifier."""
from dataclasses import dataclass, field
from typing import Callable

REGISTRY = {}


@dataclass
class Episode:
    """Everything one rollout needs. Built fresh per (dt, seed, perturbation) so every run gets a new plant."""
    model_fn: Callable            # () -> MjModel with timestep set
    init_fn: Callable             # (m, d) -> None
    controller: Callable          # (m, d) -> None (writes d.ctrl), constructed lazily on the first call
    goal: object                  # movement_law.goals.Goal, bound to a Context by the runner
    horizon: float
    objects: tuple = ()
    events: tuple = ()
    effector: str = None
    info: dict = field(default_factory=dict)


class ConstructionError(RuntimeError):
    """The controller could not be built for this body (raised by Lazy on its first call); the run counts as a construction failure."""


class Lazy:
    """Controller that is built on its first call (gains derived from the compiled model and the initial state)."""
    def __init__(self, factory): self.factory = factory; self.c = None

    def __call__(self, m, d):
        if self.c is None:
            try: self.c = self.factory(m, d)
            except Exception as ex: raise ConstructionError(f"{type(ex).__name__}: {ex}") from ex
        self.c(m, d)


@dataclass
class Skill:
    name: str
    effect: str                   # physical effect (SKILL-D effect vocabulary)
    contact_mode: str             # how the body makes the effect happen (none, pinch, push, strike, press, stance, thrust, rolling, ...)
    requires: frozenset           # capabilities every instantiating body must have
    build: Callable               # (body, params, dt, seed, perturbation) -> Episode
    description: str = ""
    use: str = ""                 # what the skill is useful for (SKILL-D requires a stated use)
    defaults: dict = field(default_factory=dict)
    perturbations: tuple = ("nominal",)
    version: str = "1"
    status: str = "implemented"   # implemented | legacy-v1 (release numbers on G1) | experimental
    backend: str = "movement_law" # movement_law | engine.v1
    ranges: dict = field(default_factory=dict)   # task generator: param -> (lo, hi) | [choices]; see skills.generators

    def can_run(self, body, caps=None):
        caps = caps if caps is not None else body.capabilities()
        missing = sorted(self.requires - caps)
        return not missing, missing

    def episode(self, body, params=None, dt=1e-3, seed=0, perturbation="nominal"):
        ok, missing = self.can_run(body)
        if not ok: raise ValueError(f"skill {self.name} cannot run on {body.name}: missing {missing}")
        p = dict(self.defaults); p.update(params or {})
        return self.build(body, p, dt, seed, perturbation)

    def card(self):
        return dict(name=self.name, effect=self.effect, contact_mode=self.contact_mode, requires=sorted(self.requires), version=self.version,
                    status=self.status, backend=self.backend, perturbations=list(self.perturbations), description=self.description, use=self.use,
                    defaults=self.defaults, ranges={k: list(v) for k, v in self.ranges.items()})


def register(skill):
    if skill.name in REGISTRY: raise ValueError(f"skill {skill.name} already registered")
    REGISTRY[skill.name] = skill; return skill


def get(name):
    if name not in REGISTRY: raise KeyError(f"no skill {name!r} (have {sorted(REGISTRY)})")
    return REGISTRY[name]


def list_skills(): return [REGISTRY[k] for k in sorted(REGISTRY)]


def available(body):
    """{skill name: (ok, missing capabilities)} for one body (Body or name)."""
    from movement_law.spec import load_body
    b = load_body(body) if isinstance(body, str) else body; caps = b.capabilities()
    return {s.name: s.can_run(b, caps) for s in list_skills()}


def matrix(bodies):
    """body x skill instantiation matrix: {body: {skill: ok}}. Bodies whose model cannot load are reported as errors."""
    from movement_law.spec import load_body
    out = {}
    for n in bodies:
        try:
            b = load_body(n); caps = b.capabilities(); out[b.name] = {s.name: s.can_run(b, caps)[0] for s in list_skills()}
        except Exception as ex: out[str(n)] = {"_error": f"{type(ex).__name__}: {ex}"[:200]}
    return out
