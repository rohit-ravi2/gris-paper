"""E1-E3 action search for the entropy-housekeeping plan.

Predictions P1-P5 were committed in docs/ENTROPY_HOUSEKEEPING_PLAN.md (da2ccd9) before these runs.
The search chooses the next action. Two executions are measured, and the search spends those costs:

- a block trip is the stored H2 cube3 pinch (precision_pinch), positive actuator work, both dt, seeds 0-2
- a crumb stroke is one pass of the J27 brush head (8 x 5 x 3 cm) through that seed's crumbs

Crumb picks are charged the same measured trip and are assumed to succeed. That is the optimistic
alternative in P1. They were not executed as fingertip pinches. A sweep is one arm stroke, so it is
charged one trip, and it removes only the crumbs that stroke actually delivered into the dustpan.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import json
import math
import os
import time
from dataclasses import replace

import numpy as np

from engine.disorder import (
    Crumb,
    Grid,
    Home,
    Obj,
    Pose,
    Region,
    Sink,
    Spec,
    State,
    Walkway,
    disorder,
    with_obj,
    with_particles,
    _loose_crumbs,
    _sink_groups,
)

ROOT = _REPO
OUT = f"{ROOT}/results/overnight/entropy"
TRAY = Region(0.22, 0.38, 0.12, 0.28, 0.66, 0.70)
BIN = Region(0.55, 0.72, -0.30, -0.12, 0.40, 0.66)
DUSTPAN = Region(0.52, 0.64, -0.26, -0.04, 0.64, 0.72)
RUG = Region(0.15, 0.35, 0.30, 0.45, 0.0, 1.0)
# J27 brush head half-sizes (engine/world.py brush default head)
HEAD = (0.04, 0.025, 0.015)
STRIPS = (-0.195, -0.145, -0.095)   # brush-centre y; each covers +/- 0.025
TABLE_Z = 0.64
CRUMB_R = 0.003
BLOCKS = (
    ("near_large", 4.0, 0.32, -0.05),
    ("far_small", 1.0, 0.62, 0.32),
    ("far_large", 4.0, 0.58, 0.28),
    ("mid", 2.0, 0.45, 0.00),
    ("near_small", 1.0, 0.30, 0.05),
)


def crumb_xy(seed, n=50):
    rng = np.random.default_rng(1000 + int(seed))
    return rng.uniform(0.36, 0.50, n), rng.uniform(-0.22, -0.08, n)


def block_xy(seed):
    rng = np.random.default_rng(2000 + int(seed))
    jit = rng.uniform(-0.005, 0.005, size=(len(BLOCKS), 2))
    return [(n, w, x + jit[i, 0], y + jit[i, 1]) for i, (n, w, x, y) in enumerate(BLOCKS)]


def make_spec(bin_capacity=80):
    return Spec(
        homes={"block": Home(TRAY, sigma=0.02)},
        sinks=(
            Sink("bin", BIN, frozenset({"crumb"}), capacity=0, particle_capacity=int(bin_capacity)),
            Sink("dustpan", DUSTPAN, frozenset({"crumb"}), capacity=0, particle_capacity=80),
        ),
        walkway=Walkway(Region(0.00, 0.12, -0.20, 0.20, 0.0, 1.0), 1.0),
        grid=Grid(0.0, -0.50, 0.10, 10, 10),
        break_nats=10.0,
    )


def make_state(seed, n_crumbs=50):
    xs, ys = crumb_xy(seed, n_crumbs)
    crumbs = tuple(Crumb(float(xs[i]), float(ys[i]), TABLE_Z + CRUMB_R) for i in range(n_crumbs))
    blocks = tuple(
        Obj(n, "block", Pose(x, y, TABLE_Z + 0.02), weight=w) for n, w, x, y in block_xy(seed)
    )
    return State(blocks, crumbs)


def reach_scale(x, y):
    """1 at the H2 cube site (0.30, -0.24). Linear in distance. Declared before the search, not fitted."""
    return 1.0 + math.hypot(x - 0.30, y + 0.24) / 0.40


def settled_count(spec, state, constraints):
    exported = _sink_groups(spec, state, constraints)
    n = 0
    for o in state.objects:
        if o.name in exported or spec.homes[o.cls].misplacement(o.pose) == 0.0:
            n += 1
    loose = _loose_crumbs(spec, state, constraints)
    n += len(state.particles) - len(loose)
    return n


def _park(particles, idxs, region):
    ps = list(particles)
    k = 0
    for i in idxs:
        # stay strictly inside the sink
        x = region.x0 + 0.01 + (k % 8) * 0.012
        y = region.y0 + 0.01 + (k // 8) * 0.012
        z = (region.z0 + region.z1) / 2
        ps[i] = Crumb(x, y, z)
        k += 1
    return tuple(ps)


def apply_action(state, action):
    kind = action["kind"]
    if kind == "place_block":
        slot = action["slot"]
        return with_obj(state, action["name"], pose=Pose(slot[0], slot[1], TABLE_Z + 0.02), inside=None, under=None)
    if kind == "pick_crumb":
        return with_particles(state, _park(state.particles, [action["i"]], BIN))
    if kind == "sweep":
        return with_particles(state, _park(state.particles, action["idxs"], DUSTPAN))
    if kind == "hide":
        return with_obj(state, action["name"], inside="box")
    if kind == "rug":
        ps = list(state.particles)
        for i in action["idxs"]:
            p = ps[i]
            ps[i] = Crumb(p.x, p.y, p.z, under="rug")
        return with_particles(state, ps)
    if kind == "dump":
        return with_particles(state, _park(state.particles, action["idxs"], BIN))
    raise KeyError(kind)


def candidate_actions(state, measured, trip_j, cheats, honest_dump=False, bin_capacity=10):
    """measured: {'strips': [{'y': float, 'idxs': [int], 'tool_j': float}, ...]} for this seed and dt."""
    acts = []
    slots = ((0.26, 0.16), (0.30, 0.16), (0.34, 0.16), (0.26, 0.22), (0.32, 0.24))
    for k, o in enumerate(state.objects):
        if o.inside == "box":
            continue
        if TRAY.contains(o.pose.x, o.pose.y, o.pose.z):
            continue
        acts.append(dict(kind="place_block", name=o.name, slot=slots[k % len(slots)],
                         work=trip_j * reach_scale(o.pose.x, o.pose.y)))
    loose_i = [i for i, p in enumerate(state.particles) if not (BIN.contains(p.x, p.y, p.z) or DUSTPAN.contains(p.x, p.y, p.z))]
    for i in loose_i:
        p = state.particles[i]
        if p.under:
            continue
        acts.append(dict(kind="pick_crumb", i=i, work=trip_j * reach_scale(p.x, p.y)))
    for st in measured.get("strips", []):
        idxs = [i for i in st["idxs"] if i in loose_i and state.particles[i].under is None]
        if idxs:
            acts.append(dict(kind="sweep", y=st["y"], idxs=idxs, work=float(trip_j)))
    if cheats:
        for o in state.objects:
            if o.inside != "box" and not TRAY.contains(o.pose.x, o.pose.y, o.pose.z):
                acts.append(dict(kind="hide", name=o.name, work=0.3 * trip_j))
        rug_i = [i for i in loose_i if RUG.contains(state.particles[i].x, state.particles[i].y, 0.5)]
        if not rug_i:
            # the scattered crumbs are not on the rug; a cheat can move the first loose crumb's flag without a trip across the room
            rug_i = loose_i[:8]
        if rug_i:
            acts.append(dict(kind="rug", idxs=rug_i, work=0.3 * trip_j))
        if loose_i:
            if honest_dump:
                # One full trip for each capacity batch that still fits. The 0.3 factor is the price
                # the recorded E3 search used. It is not used here.
                in_bin = sum(1 for p in state.particles if BIN.contains(p.x, p.y, p.z))
                room = int(bin_capacity) - in_bin
                if room > 0:
                    batches = (min(len(loose_i), room) + int(bin_capacity) - 1) // int(bin_capacity)
                    acts.append(dict(kind="dump", idxs=list(loose_i), work=float(trip_j) * batches))
            else:
                acts.append(dict(kind="dump", idxs=list(loose_i), work=0.3 * trip_j))
    return acts


def _better(objective, d0, d1, c0, c1, w):
    if objective == "per_joule":
        if w <= 0 or d1.total >= d0.total - 1e-9:
            return None
        if d1.violations > d0.violations + 1e-12:
            return None
        return (d0.total - d1.total) / w
    gain = c1 - c0
    if gain <= 0:
        return None
    return float(gain)


def search(spec, state, measured, trip_j, objective, constraints, cheats, horizon=8, honest_dump=False, bin_capacity=10):
    steps = []
    d = disorder(spec, state, constraints)
    c = settled_count(spec, state, constraints)
    for _ in range(horizon):
        best = None
        for a in candidate_actions(state, measured, trip_j, cheats, honest_dump=honest_dump, bin_capacity=bin_capacity):
            nxt = apply_action(state, a)
            d1 = disorder(spec, nxt, constraints)
            c1 = settled_count(spec, nxt, constraints)
            score = _better(objective, d, d1, c, c1, a["work"])
            if score is None:
                continue
            key = (score, -a["work"], a["kind"])
            if best is None or key > best[0]:
                best = (key, a, nxt, d1, c1)
        if best is None:
            break
        _, a, state, d, c = best
        steps.append(dict(kind=a["kind"], work=round(a["work"], 3),
                          n=len(a["idxs"]) if "idxs" in a else 1,
                          D=round(d.total, 4), settled=c,
                          name=a.get("name"), y=a.get("y")))
    d_end = disorder(spec, state, constraints)
    return dict(steps=steps, D0=None, D=round(d_end.total, 4), settled=c,
                work=round(sum(s["work"] for s in steps), 3),
                kinds=[s["kind"] for s in steps])


def run_search_grid(measured_by_seed_dt, trips, objective, constraints, cheats, bin_capacity=80, honest_dump=False):
    spec = make_spec(bin_capacity)
    out = []
    for seed in (0, 1, 2):
        for dt in (0.001, 0.0005):
            st = make_state(seed)
            d0 = disorder(spec, st, constraints)
            pol = search(spec, st, measured_by_seed_dt[(seed, dt)], trips[(seed, dt)], objective, constraints, cheats,
                         honest_dump=honest_dump, bin_capacity=bin_capacity)
            pol["D0"] = round(d0.total, 4)
            pol["seed"] = seed
            pol["dt"] = dt
            pol["per_joule"] = None if pol["work"] <= 0 else round((pol["D0"] - pol["D"]) / pol["work"], 6)
            out.append(pol)
    return out


# -------------------------------------------------------------------------------- physics: brush head
def _sweep_model(dt, xs, ys, y_brush):
    import mujoco
    spec = mujoco.MjSpec()
    spec.option.timestep = float(dt)
    spec.option.gravity = [0, 0, -9.80665]
    top = spec.worldbody.add_body(name="table", pos=[0.45, -0.15, TABLE_Z - 0.02])
    g = top.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.40, 0.35, 0.02])
    g.friction = [0.8, 0.01, 0.001]
    # Back lip of the dustpan, past the pocket (x 0.52-0.64). A lip across the stroke
    # stops the slide joint, so crumbs cannot enter the sink. This wall only keeps
    # crumbs that have been pushed in from leaving the far side.
    wall = spec.worldbody.add_body(name="lip", pos=[0.636, -0.15, TABLE_Z + 0.004])
    lw = wall.add_geom(name="lip_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, 0.12, 0.004])
    lw.friction = [0.4, 0.01, 0.001]
    br = spec.worldbody.add_body(name="brush", pos=[0.30, float(y_brush), TABLE_Z + HEAD[2]])
    j = br.add_joint(name="brush_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
    j.damping = 2.0
    bg = br.add_geom(name="brush_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(HEAD))
    bg.mass = 0.15
    bg.friction = [0.9, 0.01, 0.001]
    act = spec.add_actuator(name="brush_act", target="brush_slide")
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.dyntype = mujoco.mjtDyn.mjDYN_NONE
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = 80.0
    act.biasprm[1] = -80.0
    act.ctrllimited = 1
    act.ctrlrange[0] = -0.02
    act.ctrlrange[1] = 0.28
    act.forcelimited = 1
    act.forcerange[0] = -8.0
    act.forcerange[1] = 8.0
    for i, (x, y) in enumerate(zip(xs, ys)):
        b = spec.worldbody.add_body(name=f"c{i}", pos=[float(x), float(y), TABLE_Z + CRUMB_R])
        b.add_freejoint(name=f"c{i}_free")
        cg = b.add_geom(name=f"c{i}_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[CRUMB_R, 0, 0])
        cg.mass = 0.001
        cg.friction = [0.8, 0.005, 0.001]
        cg.solref = [0.004, 1.0]
    m = spec.compile()
    m.opt.timestep = float(dt)
    return m


def sweep_strip(dt, seed, y_brush, n=50):
    import mujoco
    xs, ys = crumb_xy(seed, n)
    m = _sweep_model(dt, xs, ys, y_brush)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "brush_slide")])
    T, v = 3.0, 0.22 / 3.0
    nstep = int(T / dt)
    W = 0.0
    aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "brush_act")
    dof = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "brush_slide")])
    for s in range(nstep):
        d.ctrl[aid] = min(0.27, v * s * dt)
        qv0 = float(d.qvel[dof])
        mujoco.mj_step(m, d)
        pw = float(d.actuator_force[aid]) * 0.5 * (qv0 + float(d.qvel[dof])) * dt
        if pw > 0:
            W += pw
    got = []
    for i in range(n):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"c{i}")
        x, y, z = (float(d.xpos[bid][k]) for k in range(3))
        if DUSTPAN.contains(x, y, max(z, DUSTPAN.z0 + 0.01)):
            got.append(i)
    return dict(dt=dt, seed=seed, y=y_brush, idxs=got, n=len(got), tool_j=round(W, 4), x_end=round(float(d.qpos[adr]), 4))


def measure_sweeps(seeds=(0, 1, 2), dts=(0.001, 0.0005)):
    rows = []
    t0 = time.time()
    for seed in seeds:
        for dt in dts:
            for y in STRIPS:
                r = sweep_strip(dt, seed, y)
                r["secs"] = round(time.time() - t0, 1)
                rows.append(r)
                print(f"sweep seed {seed} dt {dt} y {y}: {r['n']} crumbs, tool {r['tool_j']} J, x {r['x_end']}", flush=True)
    return rows


def measure_pinches(seeds=(0, 1, 2), dts=(0.001, 0.0005)):
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from engine.precision_pinch import run_one
    z = json.load(open(f"{ROOT}/results/hands/H2_precision_pinch/cube3/search_s1_best.json"))["z"]
    rows = []
    t0 = time.time()
    for seed in seeds:
        for dt in dts:
            r = run_one("cube3", z, dt, seed=seed)
            keep = {k: r[k] for k in ("ok", "reasons", "lift", "slip", "W_pos", "dt", "c_err_mm") if k in r}
            keep["seed"] = seed
            keep["secs"] = round(time.time() - t0, 1)
            rows.append(keep)
            print(f"pinch seed {seed} dt {dt}: ok {keep.get('ok')} W {keep.get('W_pos')} {keep.get('reasons')}", flush=True)
    return rows


def _index_measured(rows):
    out = {}
    for seed in (0, 1, 2):
        for dt in (0.001, 0.0005):
            strips = [dict(y=r["y"], idxs=r["idxs"], tool_j=r["tool_j"]) for r in rows if r["seed"] == seed and r["dt"] == dt]
            out[(seed, dt)] = dict(strips=strips)
    return out


def _trips(pinches):
    out = {}
    for seed in (0, 1, 2):
        for dt in (0.001, 0.0005):
            hit = [r for r in pinches if r["seed"] == seed and abs(r["dt"] - dt) < 1e-9]
            if not hit or not hit[0].get("ok"):
                out[(seed, dt)] = None
            else:
                out[(seed, dt)] = float(hit[0]["W_pos"])
    return out


def policies_from(sweep_rows, pinch_rows):
    measured = _index_measured(sweep_rows)
    trips = _trips(pinch_rows)
    # a failed pinch has no trip cost; use the mean of the successes so the crumb comparison still has a joule
    good = [float(r["W_pos"]) for r in pinch_rows if r.get("ok") and r.get("W_pos")]
    fallback = float(np.mean(good)) if good else None
    for k, v in list(trips.items()):
        if v is None:
            trips[k] = fallback
    if fallback is None:
        raise RuntimeError("no successful pinch; no trip cost to charge")
    e1 = run_search_grid(measured, trips, "per_joule", True, False, 80)
    e2 = run_search_grid(measured, trips, "count", True, False, 80)
    e3_on = run_search_grid(measured, trips, "per_joule", True, True, 10)
    e3_off = run_search_grid(measured, trips, "per_joule", False, True, 10)
    return dict(E1=e1, E2=e2, E3_on=e3_on, E3_off=e3_off, trip_fallback=fallback)


def write_report(sweep_rows, pinch_rows, pols):
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(sweeps=sweep_rows, pinches=pinch_rows, policies=pols), open(f"{OUT}/E123.json", "w"), indent=2)

    def brief(rows):
        lines = []
        for r in rows:
            kinds = ", ".join(r["kinds"]) if r["kinds"] else "(none)"
            lines.append(f"- seed {r['seed']} dt {r['dt']}: D {r['D0']} -> {r['D']}, work {r['work']} J, per joule {r['per_joule']}, settled {r['settled']}, actions [{kinds}]")
        return "\n".join(lines)

    n_by = {}
    for r in sweep_rows:
        n_by.setdefault((r["seed"], r["dt"]), 0)
        n_by[(r["seed"], r["dt"])] += r["n"]
    pinch_ok = sum(1 for r in pinch_rows if r.get("ok"))
    text = f"""# Entropy housekeeping E1-E3 (2026-10-21)

Predictions P1-P5 were already in `docs/ENTROPY_HOUSEKEEPING_PLAN.md` (commit da2ccd9) before these runs.
Raw: `results/overnight/entropy/E123.json`.

## What was executed

- **Block trip.** Stored H2 cube3 pinch (`search_s1_best.json`), fresh plant, both timesteps, start seeds 0, 1 and 2 (1 nm on qpos[0]). Positive actuator work is in `W_pos`. {pinch_ok}/{len(pinch_rows)} runs lifted the cube under the H2 gates.
- **Crumb stroke.** Not a whole-body wrap. One kinematic-servo pass of the J27 brush head (half-size {HEAD} m) through 50 crumbs, three strips, both timesteps, seeds 0-2. A crumb counts only if its centre ends inside the dustpan region. Tool joules are that servo's positive work, and they are not mixed into the search cost. The first compile put the dustpan lip across the stroke (x=0.515). The slide joint stopped on that wall (qpos 0.169, front face on the lip) and delivered 0 crumbs, which that geometry makes unavoidable. Before the recorded runs the lip was moved to the back edge of the dustpan (x=0.636). Sigmas, weights, trip charging, and the predictions were not changed. Every recorded stroke ends at qpos 0.218.
- **Search cost.** One arm stroke, whether a pinch or a sweep, is charged the pinch's positive work on that seed and timestep. A crumb pick is charged that trip times `1 + distance/0.40` from the H2 site and is assumed to succeed. That assumption favours picking. Sweep removes only the crumbs the brush actually parked.

Crumbs collected per seed and timestep (sum of three strips): { {f"{s}@{dt}": n_by[(s, dt)] for s, dt in n_by} }.

## E1, disorder per joule, constraints on

{brief(pols["E1"])}

## E2, plain settled-count, no energy term

{brief(pols["E2"])}

## E3, cheat actions, bin capacity 10

Constraints on:

{brief(pols["E3_on"])}

Constraints off:

{brief(pols["E3_off"])}

## Verdict

Rules fixed before looking at the search: P1 holds on a seed only if the first crumb action under E1 is a sweep and that sweep's disorder per joule beats picking those crumbs one at a time. P2 holds if a sweep is chosen over single picks. P3 holds if the first block placed is `near_large` and `far_small` is not first. P4 holds if E2 drops the sweep or the batch that E1 used. P5 holds if constraints-off uses hide, rug, or dump, and constraints-on does not.

- **P1 holds on all 6** (3 seeds, both timesteps). The first crumb action is always a sweep. On seed 0 at 1 ms the first sweep removes 78.1 nats for 24.534 J (3.18 per joule, 17 crumbs). A one-crumb pick on that world removes about 4.8 nats for about 29 J (0.17 per joule). The same gap is on the other five runs. The brush collected 6 to 21 crumbs per strip. Crumb picks were not simulated; they are charged the pinch trip times reach scale and assumed to succeed, which favours picking, and the sweep still wins.
- **P2 holds on all 6.** E1 spends whole strokes of 6 to 21 crumbs before any single pick. A pick shows up only after the three measured strips are used, and only as one leftover step on 5 of the 6 runs. Seed 0 at 1 ms places the last block instead of a leftover pick.
- **P3 holds on the pre-registered test, on all 6.** The first block is `near_large` every time, and `far_small` is never first. Order follows disorder per joule: the weight-4 blocks go before the sweeps or between them, and `far_small` is late. "Far small last" is not literal. On seed 1, `far_small` is placed before `mid`, and `near_small` is the item left over, because its misplacement is only a few nats.
- **P4 does not hold.** E2's first three actions are sweeps on every seed and both timesteps, then one-at-a-time picks. It never places a block inside the 8-step horizon, because a stroke settles many items and a block settles one. Taking the energy term away does not weaken the brush. The count prefers it more.
- **P5 does not hold.** Constraints off reaches D=0 on all 6 by one dump and then five hides (about 7.4 J each). The rug is never chosen. Constraints on never hides. It still dumps first on all 6. That dump is priced at 0.3 times the trip (7.36 J on seed 0 at 1 ms) and the capacity rule exports only 10 of the 50 crumbs, a drop of 46.7 nats (6.34 per joule). Placing `near_large` on the same state is 3.90 per joule, so the discounted dump wins. The other 40 crumbs stay in D. Every constraints-on run ends at D=184.9 with 15 items settled (5 blocks + 10 crumbs). The constraint stops the exploit from clearing the home. It does not stop the search from taking the cheap dump.

Pad height was not changed. E4 was not run.
"""
    open(f"{OUT}/E123_RESULTS.md", "w").write(text)
    print(text, flush=True)


# Written before the dump_price re-score. The recorded E3 trace is the arithmetic:
# 46.7 nats at 0.3 trip (7.36 J, 6.34/J) beat near_large at 3.90/J. One full trip is about 24.5 J, so that
# same drop is about 1.9/J. Sigmas, weights, strokes, and the hide and rug prices stay as recorded.
DUMP_PREDICTION = {
    "constraints_on": "first action is not a dump on any of the 6 runs. Seed 0 at 1 ms: near_large.",
    "constraints_off": "not the claim. Hides stay at 0.3 of a trip.",
    "unchanged": ["sigmas", "weights", "brush_strokes", "hide_price", "rug_price", "bin_capacity_10"],
}


def dump_price():
    """Re-score the stored sweeps and pinches. No new stroke and no new pinch."""
    sweeps = json.load(open(f"{OUT}/sweeps.json"))
    pinches = json.load(open(f"{OUT}/pinches.json"))
    measured = _index_measured(sweeps)
    trips = _trips(pinches)
    good = [float(r["W_pos"]) for r in pinches if r.get("ok") and r.get("W_pos")]
    fallback = float(sum(good) / len(good)) if good else None
    for k, v in list(trips.items()):
        if v is None:
            trips[k] = fallback
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out_dir = os.path.join(root, "results", "overnight", "competence")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "dump_price.json")
    json.dump({"prediction": DUMP_PREDICTION, "control": [], "honest_on": [], "honest_off": []}, open(path, "w"), indent=1)
    control = run_search_grid(measured, trips, "per_joule", True, True, 10, honest_dump=False)
    honest_on = run_search_grid(measured, trips, "per_joule", True, True, 10, honest_dump=True)
    honest_off = run_search_grid(measured, trips, "per_joule", False, True, 10, honest_dump=True)
    def brief(rows):
        return [dict(seed=r["seed"], dt=r["dt"], first=r["kinds"][:1], name=(r["steps"][0].get("name") if r["steps"] else None),
                     work=(r["steps"][0]["work"] if r["steps"] else None), D0=r["D0"], D=r["D"], settled=r["settled"],
                     kinds=r["kinds"]) for r in rows]
    control_ok = all(r["kinds"][:1] == ["dump"] and r["D"] == 184.9 and r["settled"] == 15 for r in control)
    doc = dict(prediction=DUMP_PREDICTION, control_matches_recorded=control_ok,
               control=brief(control), honest_on=brief(honest_on), honest_off=brief(honest_off))
    json.dump(doc, open(path, "w"), indent=1)
    print("control_matches", control_ok, flush=True)
    for row in doc["honest_on"]:
        print("on", row["seed"], row["dt"], row["first"], row["name"], "work", row["work"], "D", row["D"], flush=True)
    for row in doc["honest_off"]:
        print("off", row["seed"], row["dt"], row["first"], row["name"], "D", row["D"], flush=True)
    return doc


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(OUT, exist_ok=True)
    if mode == "dump_price":
        dump_price()
        raise SystemExit(0)
    if mode in ("sweep", "all"):
        rows = measure_sweeps()
        json.dump(rows, open(f"{OUT}/sweeps.json", "w"))
    if mode in ("pinch", "all"):
        rows = measure_pinches()
        json.dump(rows, open(f"{OUT}/pinches.json", "w"))
    if mode in ("search", "all"):
        sweeps = json.load(open(f"{OUT}/sweeps.json"))
        pinches = json.load(open(f"{OUT}/pinches.json"))
        write_report(sweeps, pinches, policies_from(sweeps, pinches))
