"""Whole-body recruitment (humanizing layer). A person does not shovel, lift from low or reach far with the arm alone: the legs lower
the body to the work (crouch), the hips hinge the trunk over it, and the waist turns the trunk toward each station so the shoulder
stays in its comfortable range. On a legged body the arm skills otherwise run from a fixed stance with the waist held by the balance
controller (the G1 spec roots the arm chain at the torso), and the planner then reaches by swinging the shoulder in toward the
body (shovel17: the upper arm stalled 1.1 rad short against the torso).

A SYNERGY is a rule, keyed by the skill's effect, that says which of the body's own joints join the task:
  waist   True -> the effector chain is rooted at the base (pelvis): waist yaw / pitch / roll are solved with the arm
  dz      base height change (m, negative = crouch) held by the stance, feet fixed (posture_q)
  pitch   base pitch (rad, positive = hinge the trunk forward) held by the stance, feet fixed
Only the body's declared joints are used, at their stock limits and actuators (no spec change). The stance's capture-point / CoP
balance still runs on the legs. Rules are data: a skill factory can add rows. The arm-only plan stays the fallback."""

SYNERGY = {
    # digging and scooping: crouch to the bed, hinge over it, turn the trunk between the bin and the tray
    "transfer:granular:dig": dict(waist=True, dz=-0.06, pitch=0.10),
    "transfer:granular:scoop": dict(waist=True, dz=-0.06, pitch=0.10),
}


def synergy_for(effect):
    """The whole-body recruitment rule for an effect (None = arm only)."""
    return SYNERGY.get(effect)


def whole_body(body, waist=True):
    """A copy of the body whose arm effectors are rooted at the base (the waist joints join the arm chain). Nothing else changes."""
    import copy
    b = copy.copy(body)
    ee = {n: dict(e) for n, e in body.end_effectors.items()}
    if waist:
        for e in ee.values():
            if e.get("chain_root"): e["chain_root"] = body.root_body
    b.end_effectors = ee
    return b
