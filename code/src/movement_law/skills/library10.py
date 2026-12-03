"""Generic skills, tenth set: arm skills on a two-arm body (form dual_arm). The wrapper tries each arm effector in turn (declared
order) and keeps the first whose plan constructs; the idle arm (every joint actuator outside the working chain and its fingers) is
held at its start pose by a joint servo, and the episode's goal measures the working effector. Bimanual cells (both effectors
on one object) are separate skills (library11)."""
import copy
import dataclasses
from .base import Lazy, register, get

WRAPPED = ("reach", "trace_path", "track_target", "pick_place", "lift_hold", "stack", "push_object", "press", "wipe", "turn_lever", "slide_rail", "hold_payload", "flip_object")


def arm_effectors(body):
    return [n for n, e in body.end_effectors.items() if e.get("kind") not in ("foot", "thruster", "none", "weld")]


def with_effector(body, name):
    """a copy of the body whose default effector is `name` (declared first)."""
    b = copy.copy(body); ee = dict(body.end_effectors); first = {name: ee.pop(name)}; first.update(ee); b.end_effectors = first; return b


def _wrap_build(inner_build):
    def build(body, p, dt, seed, pert):
        errs = []; order = arm_effectors(body)
        if p.get("arm") in order: order = [p["arm"]] + [n for n in order if n != p["arm"]]
        for name in order:
            b = with_effector(body, name)
            try: ep = inner_build(b, p, dt, seed, pert)
            except RuntimeError as ex: errs.append(f"{name}: {ex}"); continue
            arm = ep.controller
            def factory(m, d, b=b, arm=arm):
                from movement_law.construct.servo import JointServo
                hold = JointServo(b, m, d); q0 = hold.q(d)
                def f(m_, d_): hold.command(m_, d_, q0); arm(m_, d_)
                return f
            return dataclasses.replace(ep, controller=Lazy(factory), effector=name, info=dict(ep.info, arm=name))
        raise RuntimeError("no arm can do it: " + "; ".join(errs))
    return build


def dual(name):
    sk = get(name); req = set(sk.requires) | {"multi_root"}
    return dataclasses.replace(sk, name=f"{name}_dual", requires=frozenset(req), build=_wrap_build(sk.build),
                               description=sk.description + " (two-arm body: the arm that can do it, the other arm held still)",
                               defaults=dict(sk.defaults, arm=None))


for _n in WRAPPED:
    try: register(dual(_n))
    except KeyError: pass
