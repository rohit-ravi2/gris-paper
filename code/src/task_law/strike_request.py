"""Strike effect requests. The body answers without starting a rollout.

A strike names an effector and the point it has to meet. A joint trajectory and a
task rule are UNSUPPORTED. The cone around the ball's velocity is a task rule, so
this layer does not report it and does not grade it. A stored reach is not a strike:
a reach that failed at both timesteps means the effector cannot be placed there, and
a reach that succeeded is still only feasible-but-unverified as a strike.

The comparison's scalars use the tscale range that was in effect when
strike_ball_s0 was written. Commit 1377174 later that night changed the default
range from (0.87, 1.17) to (0.57, 1.17). Decoding this ledger's z with the later
range does not return the recorded tscale.
"""
import os

import numpy as np

STATUSES = ("executed", "UNSUPPORTED", "failed", "feasible-but-unverified")
EFFECTORS = ("right_palm", "left_palm", "right_foot", "left_foot")
# strike_ball, as stored. The shift is a taller tee, inside the stationary-ball
# family's height range. It is not a sweep.
NOMINAL_POS = (0.30, -0.25, 0.70)
SHIFT = (0.0, 0.0, 0.12)
BALL_RADIUS = 0.05
# Effector collider sphere at the palm site (ImpactTask.scene). A body fact.
PALM_RADIUS = 0.04
AIM_CAP = 0.30
# Range in unpack() before commit 1377174. z = 0 is the prior.
LEDGER_TSCALE_RANGE = (0.87, 1.17)
QUARTER = 0.25


def _status(status, reason, facts, ran=False):
    if status not in STATUSES:
        raise ValueError(status)
    return dict(status=status, reason=reason, facts=list(facts), ran=ran)


def repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def ledger_path():
    return os.path.join(repo_root(), "results", "construct", "strike_ball_s0.json")


def perturbed_pos():
    return tuple(float(a + b) for a, b in zip(NOMINAL_POS, SHIFT))


def prior_amp():
    """Amplitude at z = 0. This formula was not changed by the tscale-range edit."""
    return 0.2 + 0.8 * 0.5


def prior_tscale():
    lo, hi = LEDGER_TSCALE_RANGE
    return lo + (hi - lo) * 0.5


def amp_from_z(z_latent):
    return 0.2 + 0.8 * (float(z_latent) + 1) / 2


def tscale_from_z(z_latent, lo, hi):
    return float(lo) + (float(hi) - float(lo)) * (float(z_latent) + 1) / 2


def expert_step(stored_tscale):
    """One quarter of the way from the stored tscale toward the z = 0 prior."""
    stored = float(stored_tscale)
    prior = float(prior_tscale())
    delta = QUARTER * (prior - stored)
    return dict(stored=stored, prior=prior, delta=delta, after=stored + delta)


def sphere_clearance():
    """Gap between a palm sphere sitting on the nominal ball center and the shifted ball.

    Positive means that particular palm does not intersect the shifted ball.
    A wider swing still might.
    """
    shift = float(np.linalg.norm(np.asarray(SHIFT, float)))
    return shift - BALL_RADIUS - PALM_RADIUS


def aim_from(palm, ball):
    """World direction from a palm position to the ball center.

    windup_reference consumes (elev, az) as that world direction. Azimuth 0 is +x.
    """
    v = np.asarray(ball, float) - np.asarray(palm, float)
    horiz = float(np.hypot(v[0], v[1]))
    elev = float(np.arctan2(v[2], horiz))
    az = float(np.arctan2(v[1], v[0])) if horiz > 1e-9 else 0.0
    return (elev, az)


def cap_aim(old, new, limit=AIM_CAP):
    old = np.asarray(old, float)
    new = np.asarray(new, float)
    return tuple(float(x) for x in (old + np.clip(new - old, -float(limit), float(limit))))


def revise_aim(aim, palm_closest, ball):
    """One capped step from the current aim toward the ball, measured from where the palm got closest."""
    proposed = aim_from(palm_closest, ball)
    revised = cap_aim(aim, proposed)
    changed = max(abs(a - b) for a, b in zip(aim, revised)) > 1e-4
    return revised, proposed, changed


def contact_geometry(dist):
    """True when the palm site is close enough that the collider sphere can meet the ball."""
    return float(dist) <= BALL_RADIUS + PALM_RADIUS + 1e-9


def classify(request, stored_fn, ray_fn):
    """Feasibility from the effector and the point. No rollout. No cone."""
    if request.get("joints") is not None:
        return _status("UNSUPPORTED", "the body does not take a joint trajectory", [])
    if request.get("task_rule"):
        return _status("UNSUPPORTED", "a task rule is not a mechanical fact", [])
    if request.get("kind") != "strike":
        return _status("UNSUPPORTED", "not a strike request", [])
    if request.get("effector") not in EFFECTORS:
        return _status("UNSUPPORTED", "this body has no strike effector by that name", [])
    target = request.get("target")
    if target is None or len(tuple(target)) != 3:
        return _status("failed", "a strike names the point the effector has to meet", [])
    stored = stored_fn(target)
    facts = [ray_fn(target)]
    if stored is not None and stored.get("status") == "failed":
        facts.append(dict(kind="stored_reach", status="failed"))
        return _status("failed", "the effector cannot be placed at this point", facts)
    if stored is not None and stored.get("status") == "executed":
        facts.append(dict(kind="stored_reach", status="executed", note="a reach is not a strike"))
    return _status("feasible-but-unverified", "no stored strike of this point", facts)
