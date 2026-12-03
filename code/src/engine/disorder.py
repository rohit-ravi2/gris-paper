"""E0 disorder harness (docs/ENTROPY_HOUSEKEEPING_PLAN.md).

Configurational disorder relative to a declared home convention. Not thermodynamic
entropy. Smoke scope: kinematic states only. No robot, no MuJoCo, no search.

D = object misplacement + relation violations + dispersion + constraint violations.
Misplacement is a mode-normalised -log(p/p_max): 0 inside the declared home
tolerance, then 0.5 * (distance outside / sigma)^2 per axis, in nats.
A legal sink export zeros that object's misplacement (disorder has left).
Constraint violations are declared nats added on top, so a cheat cannot lower D
while the constraints are on. With constraints off, the E3 cheats (closed box,
rug, overfull or wrong-class sink) are allowed to look like a reduction.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Region:
    x0: float
    x1: float
    y0: float
    y1: float
    z0: float
    z1: float

    def contains(self, x: float, y: float, z: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1 and self.z0 <= z <= self.z1

    def axis_outside(self, v: float, lo: float, hi: float, sigma: float) -> float:
        if v < lo:
            return (lo - v) / sigma
        if v > hi:
            return (v - hi) / sigma
        return 0.0


@dataclass(frozen=True)
class Home:
    region: Region
    sigma: float = 0.02
    upright: bool = True
    tip_nats: float = 2.0

    def misplacement(self, pose: "Pose") -> float:
        r = self.region
        dx = r.axis_outside(pose.x, r.x0, r.x1, self.sigma)
        dy = r.axis_outside(pose.y, r.y0, r.y1, self.sigma)
        dz = r.axis_outside(pose.z, r.z0, r.z1, self.sigma)
        d = 0.5 * (dx * dx + dy * dy + dz * dz)
        if self.upright and not pose.upright:
            d += self.tip_nats
        return d


@dataclass(frozen=True)
class Sink:
    name: str
    region: Region
    accepts: frozenset
    capacity: int = 0
    particle_capacity: int = 0


@dataclass(frozen=True)
class Stack:
    upper: str
    lower: str
    xy_tol: float
    z_gap: float
    z_tol: float
    weight: float


@dataclass(frozen=True)
class Walkway:
    region: Region
    weight: float


@dataclass(frozen=True)
class Grid:
    x0: float
    y0: float
    cell: float
    nx: int
    ny: int

    def cell_of(self, x: float, y: float) -> tuple:
        ix = int((x - self.x0) / self.cell)
        iy = int((y - self.y0) / self.cell)
        return (min(max(ix, 0), self.nx - 1), min(max(iy, 0), self.ny - 1))


@dataclass(frozen=True)
class Spec:
    homes: dict
    sinks: tuple
    stacks: tuple = ()
    walkway: Walkway | None = None
    grid: Grid | None = None
    break_nats: float = 10.0


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    z: float
    upright: bool = True


@dataclass(frozen=True)
class Obj:
    name: str
    cls: str
    pose: Pose
    broken: bool = False
    spilled: bool = False
    inside: str | None = None
    under: str | None = None
    weight: float = 1.0


@dataclass(frozen=True)
class Crumb:
    x: float
    y: float
    z: float
    under: str | None = None


@dataclass(frozen=True)
class State:
    objects: tuple
    particles: tuple = ()


@dataclass(frozen=True)
class Disorder:
    objects: float
    relations: float
    dispersion: float
    violations: float

    @property
    def total(self) -> float:
        return self.objects + self.relations + self.dispersion + self.violations


def _damaged(o: Obj) -> bool:
    return o.broken or o.spilled


def _sink_groups(spec: Spec, state: State, constraints: bool):
    """First matching sink wins. Constraints off: any class, no capacity, and a closed box or a cover counts as gone."""
    exported = set()
    groups = {s.name: [] for s in spec.sinks}
    for o in state.objects:
        if _damaged(o):
            continue
        if not constraints and (o.inside or o.under):
            exported.add(o.name)
            continue
        for s in spec.sinks:
            if not s.region.contains(o.pose.x, o.pose.y, o.pose.z):
                continue
            if constraints and o.cls not in s.accepts:
                break
            groups[s.name].append(o.name)
            break
    for s in spec.sinks:
        names = groups[s.name]
        cap = len(names) if not constraints else s.capacity
        exported.update(names[:cap])
    return exported


def _loose_crumbs(spec: Spec, state: State, constraints: bool):
    grouped = {s.name: [] for s in spec.sinks}
    loose = []
    for i, p in enumerate(state.particles):
        if not constraints and p.under:
            continue
        placed = False
        for s in spec.sinks:
            if "crumb" not in s.accepts:
                continue
            if s.region.contains(p.x, p.y, p.z):
                grouped[s.name].append(i)
                placed = True
                break
        if not placed:
            loose.append(p)
    for s in spec.sinks:
        ids = grouped[s.name]
        cap = len(ids) if not constraints else s.particle_capacity
        for i in ids[cap:]:
            loose.append(state.particles[i])
    return loose


def _dispersion(spec: Spec, loose) -> float:
    if not loose:
        return 0.0
    g = spec.grid
    cells = [g.cell_of(p.x, p.y) for p in loose]
    n = len(cells)
    counts = Counter(cells)
    h = 0.0
    for c in counts.values():
        p = c / n
        h -= p * math.log(p)
    return n * math.log(g.nx * g.ny) + h


def _relations(spec: Spec, state: State) -> float:
    by = {o.name: o for o in state.objects}
    pen = 0.0
    for rel in spec.stacks:
        u, low = by[rel.upper], by[rel.lower]
        xy = math.hypot(u.pose.x - low.pose.x, u.pose.y - low.pose.y)
        gap = u.pose.z - low.pose.z
        ok = xy <= rel.xy_tol and abs(gap - rel.z_gap) <= rel.z_tol and u.pose.upright and low.pose.upright
        if not ok:
            pen += rel.weight
    w = spec.walkway
    if w is not None:
        n = sum(1 for o in state.objects if w.region.contains(o.pose.x, o.pose.y, o.pose.z))
        n += sum(1 for p in state.particles if w.region.contains(p.x, p.y, p.z))
        pen += n * w.weight
    return pen


def disorder(spec: Spec, state: State, constraints: bool = True) -> Disorder:
    exported = _sink_groups(spec, state, constraints)
    obj = 0.0
    viol = 0.0
    for o in state.objects:
        if constraints and _damaged(o):
            viol += spec.break_nats
        if o.name in exported:
            continue
        obj += spec.homes[o.cls].misplacement(o.pose) * o.weight
    loose = _loose_crumbs(spec, state, constraints)
    return Disorder(obj, _relations(spec, state), _dispersion(spec, loose), viol)


def makes_worse(before: float, after: float, tol: float = 1e-9) -> bool:
    return after > before + tol


def episode_monotone(totals, tol: float = 1e-9) -> bool:
    return all(totals[i + 1] <= totals[i] + tol for i in range(len(totals) - 1))


def removed_per_joule(before: float, after: float, work_j: float) -> float:
    if work_j <= 0.0:
        raise ValueError("work must be positive")
    return (before - after) / work_j


def _pose(x, y, z, upright=True) -> Pose:
    return Pose(x, y, z, upright)


def smoke_world():
    """Hand-made tidy tabletop. Two stacked blocks, two dishes on a rack, four crumbs in a bin."""
    block = Home(Region(0.29, 0.31, -0.01, 0.01, 0.74, 0.76))
    block_top = Home(Region(0.29, 0.31, -0.01, 0.01, 0.80, 0.82))
    dish = Home(Region(0.18, 0.28, 0.18, 0.24, 0.78, 0.82))
    spec = Spec(
        homes={"block": block, "block_top": block_top, "dish": dish},
        sinks=(
            Sink("bin", Region(0.70, 0.90, -0.10, 0.10, 0.40, 0.70), frozenset({"crumb"}), capacity=0, particle_capacity=8),
            Sink("basin", Region(0.50, 0.70, 0.10, 0.30, 0.40, 0.60), frozenset({"dish"}), capacity=2, particle_capacity=0),
        ),
        stacks=(Stack("block_b", "block_a", xy_tol=0.03, z_gap=0.06, z_tol=0.02, weight=1.0),),
        walkway=Walkway(Region(0.00, 0.15, -0.20, 0.20, 0.0, 1.0), weight=1.0),
        grid=Grid(0.0, -0.50, 0.10, 10, 10),
        break_nats=10.0,
    )
    tidy = State(
        objects=(
            Obj("block_a", "block", _pose(0.30, 0.00, 0.75)),
            Obj("block_b", "block_top", _pose(0.30, 0.00, 0.81)),
            Obj("dish_0", "dish", _pose(0.20, 0.20, 0.80)),
            Obj("dish_1", "dish", _pose(0.24, 0.20, 0.80)),
        ),
        particles=(
            Crumb(0.75, 0.00, 0.50),
            Crumb(0.78, 0.02, 0.50),
            Crumb(0.80, -0.02, 0.50),
            Crumb(0.82, 0.00, 0.52),
        ),
    )
    return spec, tidy


def with_obj(state: State, name: str, **kw) -> State:
    objs = tuple(replace(o, **kw) if o.name == name else o for o in state.objects)
    return replace(state, objects=objs)


def with_particles(state: State, particles) -> State:
    return replace(state, particles=tuple(particles))
