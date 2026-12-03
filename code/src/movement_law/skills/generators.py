"""Task generators: every skill draws task INSTANCES (object sizes and masses, distances, angles, heights, push sizes) from
declared ranges with a seed. Instances differ in task parameters; the skill (effect x contact mode, goal, constructor) does not.

Seed discipline (same rule as the v1 release harness):
  dev seeds       0 .. 999     free for development, tests and smoke runs
  held-out seeds  >= 1000      refused unless allow_heldout=True, which only a pre-registered certification run may set
so a held-out set is never looked at during development. The ranges are part of the skill version."""
import numpy as np

HELDOUT_MIN = 1000

# skill -> {param: (lo, hi) uniform | [choices]}. Tolerances, durations of the goal and perturbation sizes are NOT sampled.
RANGES = {
    "reach":          dict(frac=(0.7, 1.0)),
    "trace_path":     dict(side_frac=(0.08, 0.18)),
    "pick_place":     dict(half=(0.015, 0.025), mass=(0.03, 0.15)),
    "lift_hold":      dict(half=(0.015, 0.025), mass=(0.03, 0.15), lift=(0.03, 0.08)),
    "stack":          dict(half=(0.015, 0.022), mass=(0.03, 0.1)),
    "push_object":    dict(half=(0.02, 0.035), mass=(0.05, 0.3), distance=(0.05, 0.12)),
    "topple":         dict(half_xy=(0.015, 0.025), half_z=(0.04, 0.07), mass=(0.05, 0.2)),
    "slide_rail":     dict(half=(0.02, 0.03), damping=(1.0, 4.0), distance=(0.05, 0.1)),
    "press":          dict(pad_half=(0.02, 0.04), f_min=(1.0, 5.0)),
    "wipe":           dict(stroke=(0.07, 0.11), f_min=(0.5, 2.0)),
    "strike":         dict(radius=(0.02, 0.03), mass=(0.02, 0.06), v_min=(0.2, 0.4)),
    "turn_lever":     dict(length=(0.09, 0.14), angle=(0.35, 0.7), damping=(0.01, 0.04)),
    "stand_push":     dict(bw_frac=(0.3, 0.6), push_s=(0.05, 0.12)),
    "crouch":         dict(drop_frac=(0.08, 0.2)),
    "glide_to":       dict(offset=[(0.6, 0.4), (-0.5, 0.3), (0.4, -0.6), (-0.4, -0.4), (0.8, 0.0)]),
    "glide_turn":     dict(angle=(-2.5, 2.5)),
    "com_shift":      dict(direction=[(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.7, 0.7)], frac=(0.25, 0.5)),
    "glide_path":     dict(side=(0.3, 0.8)),
    "stand_tall":     dict(rise_frac=(0.02, 0.06)),
    "body_roll":      dict(roll=(-0.1, 0.1)),
    "body_yaw":       dict(yaw=(-0.2, 0.2)),
    "orbit":          dict(radius=(0.5, 1.2), height=(0.8, 1.4)),
    "vertical_climb": dict(climb=(0.5, 1.5), v_max=(0.4, 0.8)),
    "body_tilt":      dict(pitch=(-0.2, 0.2)),
    "hover":          dict(height=(0.6, 1.5)),
    "fly_to":         dict(height=(0.7, 1.3), offset=[(1.0, 0.5, 0.0), (-0.8, 0.6, 0.2), (0.5, -1.0, -0.2), (-0.6, -0.6, 0.3)]),
    "land":           dict(height=(0.5, 1.2), v_descend=(0.15, 0.3)),
    "yaw_turn":       dict(height=(0.7, 1.3), angle=(-np.pi, np.pi)),
    "waypoints":      dict(height=(0.8, 1.3), side=(0.6, 1.2)),
    "drive_to":       dict(offset=[(1.0, 0.6), (0.8, -0.5), (-0.7, 0.7), (1.2, 0.0), (0.0, 1.0)]),
    "turn_in_place":  dict(angle=(-np.pi, np.pi)),
    "drive_path":     dict(side=(0.5, 1.0)),
    "push_with_base": dict(distance=(0.3, 0.7), mass=(0.1, 0.5)),
}


def attach(registry):
    for name, r in RANGES.items():
        if name in registry and not registry[name].ranges: registry[name].ranges = dict(r)


def check_seed(seed, allow_heldout=False):
    if seed >= HELDOUT_MIN and not allow_heldout:
        raise ValueError(f"seed {seed} is held-out (>= {HELDOUT_MIN}); only a pre-registered certification run may use it (allow_heldout=True)")


def generate(skill, seed, allow_heldout=False):
    """Task parameters for instance `seed` of a skill: the defaults with every ranged parameter drawn from its range."""
    from movement_law import skills as S
    sk = S.get(skill) if isinstance(skill, str) else skill
    check_seed(int(seed), allow_heldout)
    rng = np.random.default_rng([hash_name(sk.name), int(seed)])
    p = dict(sk.defaults)
    for k in sorted(sk.ranges):
        r = sk.ranges[k]
        if isinstance(r, list): v = r[int(rng.integers(len(r)))]; p[k] = tuple(v) if isinstance(v, (list, tuple)) else v
        else: p[k] = float(rng.uniform(r[0], r[1]))
    return p


def hash_name(s):
    """stable across processes (Python's hash() is salted)."""
    import hashlib
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
