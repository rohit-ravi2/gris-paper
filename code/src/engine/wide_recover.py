"""Closed-loop recovery for executed wide-world runs (opt-in, WIDE_RECOVER=1; written 2026-11-22, Mac session). Pure functions; task_wide
wires them into run_wide's execution loop. Plan-only runs never use them (the planner and the frozen plans are unchanged).

Today an executed run fails at the first step whose checks fail, and a step that knocks an earlier goal out of place is only seen at the
end-of-run checks (wide92_3 in the loose A/B: every step ok, the tower on the table at the end). With recovery, after every executed
step the run looks at the measured scene and:
  - retry: a place step that dropped its object or missed its spot (failed checks only among RETRY_REASONS: a drop, a short lift, a
    slip, the distance, a missed support) while the object ends standing upright on the table top inside the usable area is picked
    again from where it lies: a relay hop re-plans the rest of its object's chain from there, every other step is queued again;
  - repair: a goal reached earlier in this run that no longer holds (an 'on' whose object was knocked off) is re-queued when every
    object it needs is upright on the table with nothing on it, bottom-up through the goal's column;
  - stop early: a broken goal that cannot be repaired (tipped, raised, loaded, budget spent) ends the run at once with the reason, since
    no later step would mend it (no physics spent on a run that has already failed).
Bounded: at most MAX_PER_OBJ recoveries per object and MAX_TOTAL per run. Only 'on' goals are repaired; 'in' and 'table' goals and
rearrangements (blocks_plan sequences, whose intermediate moves are not goals) are recorded and left as before."""
import numpy as np

UP_MIN = 0.985          # object_path placed_ok: an object counts as upright when its z axis keeps R[2,2] > 0.985 (~10 deg)
Z_TOL = 0.01            # m: standing on a top (the end-of-run 'on' rule's dz)
XY_TOL = 0.02           # m: the end-of-run 'on' rule's dd
MAX_PER_OBJ = 2
MAX_TOTAL = 4
EDGE = 0.02             # m: a landing must keep this from the table's usable edge in y (relay_accept's rule)
# failed checks after which the object may lie where it can be picked again (object_path's reasons); 'tipped' and 'hand_not_free' and
# any planner/executor failure string (reach, IK, no grasp) never are. The measured pose decides the rest.
RETRY_REASONS = frozenset({"dropped", "lift<9cm", "slip>=5mm", "balance", "on_table_after_lift", "place_err>=2cm", "not_on_support"})


def goal_check(g, world, half, regions, top, region_half):
    """The end-of-run check of one goal (run_wide's rule, unchanged): the check dict, or None for a goal kind it does not cover.
    Spatial relations (engine.relations) use their own rules."""
    from engine import relations as RL
    if g[0] in RL.RELATIONS: return RL.check(g, world, half, top)
    if g[0] == "on":
        a, b = g[1], g[2]; dd = float(np.linalg.norm(world[a][:2] - world[b][:2])); dz = float(world[a][2] - world[b][2] - half(a) - half(b))
        return dict(pred=g, ok=bool(dd < XY_TOL and abs(dz) < Z_TOL), xy_mm=round(1000*dd, 1), z_mm=round(1000*dz, 1))
    if g[0] == "table":
        dz = float(world[g[1]][2] - top - half(g[1])); return dict(pred=g, ok=bool(abs(dz) < Z_TOL), z_mm=round(1000*dz, 1))
    if g[0] == "in":
        off = np.abs(world[g[1]][:2] - regions[g[2]])
        return dict(pred=g, ok=bool(np.all(off < np.array(region_half) + 0.02) and world[g[1]][2] > top), off_mm=np.round(1000*off, 1).tolist())
    return None


def foot_r(size, shape):
    """The radius that bounds an object's footprint (box: half-diagonal; cylinder: radius)."""
    return float(np.hypot(size[0], size[1])) if shape == "box" else float(size[0])


def on_table(world, half, k, top):
    return abs(float(world[k][2]) - half(k) - top) < Z_TOL


def standing_on(world, half, foot, k, top):
    """What k stands on, from the measured scene: None (the table top), the id of the highest object whose top meets k's bottom under
    k's centre, or '?' (neither: tilted, floating, or off the table)."""
    if on_table(world, half, k, top): return None
    zb = float(world[k][2]) - half(k); best = None
    for j in world:
        if j == k: continue
        zt = float(world[j][2]) + half(j)
        if abs(zt - zb) < Z_TOL and float(np.linalg.norm(world[k][:2] - world[j][:2])) < foot(j):
            if best is None or zt > float(world[best][2]) + half(best): best = j
    return "?" if best is None else best


def supports(world, half, foot, top):
    """{id: what it stands on} for the whole measured scene (standing_on)."""
    return {k: standing_on(world, half, foot, k, top) for k in world}


def loaded(sup, k):
    """The objects standing on k."""
    return sorted(j for j, s in sup.items() if s == k)


def retryable(reasons, landing, up, half_a, top, x_min, y_lo, y_hi):
    """Can this failed place step be tried again? Its failed checks are all in RETRY_REASONS, and the object stands upright on the table
    top inside the usable area. landing: the object's measured centre (task frame). Returns (ok, why-not)."""
    if not reasons or not set(reasons) <= RETRY_REASONS: return False, f"failed checks {sorted(set(reasons or []) - RETRY_REASONS) or sorted(set(reasons or []))} are not retried"
    if up is not None and up < UP_MIN: return False, f"not upright (up {up:.3f})"
    if abs(float(landing[2]) - (top + half_a)) >= Z_TOL: return False, "not standing on the table top"
    if float(landing[0]) < x_min or not y_lo + EDGE <= float(landing[1]) <= y_hi - EDGE: return False, "off the table's usable area"
    return True, None


def _depth(goal_on, k, seen=()):
    """How many goal supports lie below k's goal ('on' chains); 0 when k's support is not itself a goal object."""
    b = goal_on.get(k)
    if b is None or b not in goal_on or b in seen: return 0
    return 1 + _depth(goal_on, b, seen + (k,))


def repairs(goals, reached, world, up, half, foot, top, counts, total, pending=(), regions=None, region_half=None):
    """After an executed step: which goals reached earlier in the run no longer hold, and the steps that would restore them.
    goals: the task's goal list; reached: objects whose goal step has executed (and whose goal held then); world: measured centres;
    up: {id: R[2,2]} (missing = upright); counts: {id: recoveries so far}; total: recoveries so far this run; pending: objects that still
    have a step in the queue (their goal is not expected to hold yet); regions, region_half: for 'in' goals. Returns (steps, broken, why): steps to put at the front of the
    queue (bottom-up), the broken goals, and why it cannot be repaired (None when it can, or when nothing is broken)."""
    goal_on = {g[1]: g[2] for g in goals if g[0] == "on"}
    sup = supports(world, half, foot, top)
    broken = []
    for g in goals:
        if g[1] not in reached or g[1] in pending: continue
        c = goal_check(g, world, half, regions or {}, top, region_half)
        if c is not None and not c["ok"]: broken.append(g)
    if not broken: return [], [], None
    for g in broken:
        if g[0] != "on": return [], broken, f"goal {g} broken: only 'on' goals are repaired"
    todo = sorted({g[1] for g in broken}, key=lambda k: (_depth(goal_on, k), k))
    if total + len(todo) > MAX_TOTAL: return [], broken, f"goal(s) {[g for g in broken]} broken: recovery budget spent ({total} of {MAX_TOTAL})"
    for k in todo:
        if counts.get(k, 0) >= MAX_PER_OBJ: return [], broken, f"goal of {k} broken again: {MAX_PER_OBJ} recoveries already"
        u = up.get(k)
        if u is not None and u < UP_MIN: return [], broken, f"goal of {k} broken: {k} is not upright (up {u:.3f})"
        if sup[k] is not None: return [], broken, f"goal of {k} broken: {k} is not on the table top (on {sup[k]})"
        if loaded(sup, k): return [], broken, f"goal of {k} broken: {loaded(sup, k)} stand on it"
        b = goal_on[k]
        if b not in todo:       # the support stays where it is: it must still be upright and free on top
            ub = up.get(b)
            if ub is not None and ub < UP_MIN: return [], broken, f"goal of {k} broken: its support {b} is not upright (up {ub:.3f})"
            if loaded(sup, b): return [], broken, f"goal of {k} broken: {loaded(sup, b)} stand on its support {b}"
    steps = [dict(executor="place", obj=k, onto=goal_on[k], pred=["on", k, goal_on[k]], recover="repair") for k in todo]
    return steps, broken, None
