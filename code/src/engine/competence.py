"""Effect-family ledger. A task is a change in the world. A family is a physical effect.

The claim this module can falsify: as the task list grows, the number of effect families
grows much more slowly, because new tasks reuse constructions the body already has.
A task that needs a family with no capability is a missing construction, not a prompt
to write a task-specific controller.

Nothing here runs MuJoCo, changes pad height, or calls a model. Tim is named on a card.
Harry accepts or refuses the card. The ledger is append-only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

FAMILIES = (
    "impulse",
    "sustained_force",
    "contact",
    "relocate",
    "support",
    "absorb",
    "constrained_rotation",
    "deformable",
    "transfer",
    "transform",
    "join_separate",
)

# effect: a physical interaction a construction can produce.
# relation: a desired arrangement of objects. state: a change that is not a rigid-body effect.
# Only effect-level families enter the saturation curve. A broad state bin cannot shrink it.
LEVEL = {
    "impulse": "effect",
    "sustained_force": "effect",
    "contact": "effect",
    "support": "effect",
    "absorb": "effect",
    "constrained_rotation": "effect",
    "deformable": "effect",
    "transfer": "effect",
    "relocate": "relation",
    "join_separate": "relation",
    "transform": "state",
}

# A later step is physically meaningless unless an earlier step established these.
NEEDS_EARLIER = {
    "relocate": ("contact",),
    "transfer": ("contact",),
    "constrained_rotation": ("contact",),
    "deformable": ("contact",),
    "join_separate": ("contact", "constrained_rotation"),
}

FORBIDDEN_TOUCHES = frozenset({
    "pad_height",
    "hardware_spec",
    "retune_after_outcome",
    "per_object_offset",
    "widen_search",
    "force_existing_family",
})

FIDELITY = frozenset({"rigid", "deformable", "particle", "symbolic"})
STATUS = frozenset({"verified", "partial", "missing"})


@dataclass(frozen=True)
class Capability:
    family: str
    name: str
    status: str
    fidelity: str
    evidence: str
    limits: tuple[str, ...] = ()
    tasks_passed: tuple[str, ...] = ()

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family}")
        if self.status not in STATUS:
            raise ValueError(self.status)
        if self.fidelity not in FIDELITY:
            raise ValueError(self.fidelity)


@dataclass(frozen=True)
class TaskChange:
    """A desired change in the environment. No joint script."""
    name: str
    goal: str
    effects: tuple[str, ...]
    fidelity: str = "rigid"

    def __post_init__(self):
        if self.fidelity not in FIDELITY:
            raise ValueError(self.fidelity)
        for e in self.effects:
            if e not in FAMILIES:
                raise ValueError(e)
        if not self.effects:
            raise ValueError("a task names at least one effect")


@dataclass(frozen=True)
class Card:
    """A discriminator. Two or more mechanisms, one measurement that can separate them."""
    name: str
    question: str
    mechanisms: tuple[str, ...]
    measurement: str
    touches: tuple[str, ...] = ()
    cost_rule: str = "honest"
    both_dt: bool = True
    prediction_before_run: bool = True
    tim: str = ""

    def __post_init__(self):
        if len(self.mechanisms) < 2:
            raise ValueError("a discriminator names at least two mechanisms")


@dataclass
class Entry:
    kind: str
    name: str
    payload: dict


@dataclass
class Ledger:
    entries: list[Entry] = field(default_factory=list)

    def append(self, kind: str, name: str, payload: dict) -> Entry:
        hit = Entry(kind, name, dict(payload))
        self.entries.append(hit)
        return hit

    def rewrite(self, index: int, **_kw):
        raise PermissionError("ledger entries are append-only")

    def names(self, kind: str) -> list[str]:
        return [e.name for e in self.entries if e.kind == kind]


def repertoire() -> tuple[Capability, ...]:
    """What the disk supports. Partial is not verified. Missing is not a scaffold."""
    return (
        Capability("impulse", "throw", "partial", "rigid",
                   "Construction beats MPC at 2x throw budget on the sim plant. Corrected pair friction is robust 1/3.",
                   ("do not quote the uncorrected robust 3/3",)),
        Capability("impulse", "kick", "partial", "rigid",
                   "Kick-to-goal is in the impulse family with throw. Not a second scaffold.", ()),
        Capability("contact", "pinch_vertical_face", "partial", "rigid",
                   "H5a: cube4 and block robust at z=0. Grasp type (pinch vs tripod) held. IK residual 0.1-0.2 mm.",
                   ("live pad midpoint is 6-12 mm high", "sphere, cylinder, plate, mug are not this capability")),
        Capability("contact", "peg_insert", "partial", "rigid",
                   "Peg-in-hole 0.5 mm clearance is mostly the clearance, not a general contact law.",
                   ("H5b peg 0/30",)),
        Capability("relocate", "place_rigid", "partial", "rigid",
                   "effect_place settles a released rigid body onto a target. Held-out pick-place is not a frozen pass.",
                   ("needs a contact that actually holds",)),
        Capability("support", "walk_sprint", "partial", "rigid",
                   "Walk and sprint exist in the unloaded sim. Loaded walking is not solved.",
                   ("10 ms lag still fails the push target", "do not quote sprint 2.26 as hardware")),
        Capability("absorb", "land", "partial", "rigid",
                   "Box-jump landing is knife-edge in the sim-uncertainty ledger.",
                   ("do not quote 0.20 as transferable",)),
        Capability("transfer", "crumb_sweep_head", "partial", "particle",
                   "E1 brush-head stroke parked 6-21 crumbs. Charged one pinch trip. Not a whole-body grasp of the brush.",
                   ("crumb picks were assumed", "tool joules were not the denominator")),
        Capability("sustained_force", "push", "missing", "rigid",
                   "No frozen push scaffold that survives the gates across objects.", ()),
        Capability("constrained_rotation", "knob_or_screw", "missing", "rigid",
                   "No construction that holds axial force and produces rotation.", ()),
        Capability("deformable", "cloth", "missing", "deformable",
                   "No cloth construction. A rigid pinch does not cover a sleeve.", ()),
        Capability("transform", "cook_state", "missing", "symbolic",
                   "No thermal or food-state model. A symbolic transition would not be a rigid-body result.", ()),
        Capability("join_separate", "fasten", "missing", "rigid",
                   "No assembly construction.", ()),
    )


def impulse_tasks() -> tuple[TaskChange, ...]:
    return (
        TaskChange("throw_ball", "A ball leaves the hand with a target velocity.", ("impulse",)),
        TaskChange("kick_ball", "A ball leaves the foot with a target velocity.", ("impulse",)),
        TaskChange("strike", "An object receives an impulse through the hand or a held tool.", ("impulse", "contact")),
    )


def household_tasks() -> tuple[TaskChange, ...]:
    return (
        TaskChange("put_cube_on_tray", "A rigid cube rests in the tray.", ("contact", "relocate")),
        TaskChange("sweep_crumbs", "Loose crumbs are in the dustpan.", ("contact", "transfer"), "particle"),
        TaskChange("open_jar", "A lid rotates off while the jar stays supported.", ("contact", "constrained_rotation")),
        TaskChange("fold_shirt", "A garment goes from crumpled to a flat fold.", ("contact", "deformable"), "deformable"),
        TaskChange("turn_knob_and_pour", "A knob turns and material leaves a container.",
                   ("contact", "constrained_rotation", "transfer"), "particle"),
        TaskChange("assemble_joint", "Two parts end fastened.", ("contact", "sustained_force", "constrained_rotation", "join_separate")),
        TaskChange("make_breakfast", "Ingredients are combined and a food state changes.",
                   ("contact", "relocate", "constrained_rotation", "transfer", "transform"), "symbolic"),
    )


def _usable(cap: Capability, fidelity: str) -> bool:
    if cap.status == "missing":
        return False
    if fidelity == "rigid" and cap.fidelity == "symbolic":
        return False
    if fidelity == "rigid" and cap.fidelity == "deformable":
        return False
    return True


def _verified(caps, fam, fidelity):
    return [c for c in caps if c.family == fam and c.status == "verified" and _usable(c, fidelity)]


def cover(task: TaskChange, caps: tuple[Capability, ...] | None = None) -> dict:
    """Vocabulary and partial inventory. executable is never set here: a type-check is not a finished task."""
    caps = repertoire() if caps is None else caps
    have = {}
    for c in caps:
        have.setdefault(c.family, []).append(c)
    named, missing, partial = [], [], []
    for fam in task.effects:
        rows = [c for c in have.get(fam, []) if c.status != "missing" and _usable(c, task.fidelity)]
        if not rows:
            missing.append(fam)
            continue
        named.append(fam)
        if all(c.status != "verified" for c in rows):
            partial.append(fam)
    effects = [f for f in task.effects if LEVEL[f] == "effect"]
    other = [f for f in task.effects if LEVEL[f] != "effect"]
    covered = [f for f in effects if _verified(caps, f, task.fidelity)]
    uncovered = [f for f in effects if f not in covered]
    return dict(
        task=task.name,
        reused=tuple(named),
        partial=tuple(partial),
        missing=tuple(missing),
        new_families=len([f for f in missing if LEVEL[f] == "effect"]),
        physical_covered=tuple(covered),
        physical_missing=tuple(uncovered),
        not_effects=tuple(other),
        executable=False,
    )


def recognize(task: TaskChange, caps: tuple[Capability, ...] | None = None) -> dict:
    """A missing effect stays missing. Do not relabel it as a family that already has a name."""
    caps = repertoire() if caps is None else caps
    row = cover(task, caps)
    if row["physical_missing"]:
        return dict(decision="missing_family", missing=row["physical_missing"],
                    refuse="do not force an existing construction")
    return dict(decision="compose", missing=())


def reusable(caps: tuple[Capability, ...] | None = None) -> tuple[Capability, ...]:
    """One construction, verified, and already passed on two tasks with no per-task repair."""
    caps = repertoire() if caps is None else caps
    return tuple(c for c in caps if c.status == "verified" and len(c.tasks_passed) >= 2 and LEVEL[c.family] == "effect")


def growth(tasks: tuple[TaskChange, ...], caps: tuple[Capability, ...] | None = None) -> dict:
    """Three different scores. Vocabulary is names. Coverage is verified effect constructions. Execution is not inferred."""
    caps = repertoire() if caps is None else caps
    rows = [cover(t, caps) for t in tasks]
    effects, other = [], []
    for t in tasks:
        for f in t.effects:
            bucket = effects if LEVEL[f] == "effect" else other
            if f not in bucket and f not in effects and f not in other:
                bucket.append(f)
    missing = []
    for row in rows:
        for f in row["physical_missing"]:
            if f not in missing:
                missing.append(f)
    verified = [f for f in effects if f not in missing]
    n_tasks = len(tasks)
    n_new = len(missing)
    return dict(
        n_tasks=n_tasks,
        n_families=len(effects),
        n_reused=len(verified),
        n_new=n_new,
        reused=tuple(verified),
        missing=tuple(missing),
        not_effects=tuple(other),
        vocabulary_new=0,
        physical_verified=len(verified),
        executable_tasks=0,
        reusable_constructions=len(reusable(caps)),
        new_per_task=(n_new / n_tasks) if n_tasks else 0.0,
        one_for_one=bool(n_tasks) and n_new >= n_tasks and len(verified) == 0,
        tasks=rows,
    )


def compose(effects: tuple[str, ...], caps: tuple[Capability, ...] | None = None, fidelity: str = "rigid") -> dict:
    """Order check only. A missing family is reported. No controller is created."""
    seen: list[str] = []
    gaps = []
    order_gaps = []
    for fam in effects:
        if fam not in FAMILIES:
            raise ValueError(fam)
        for need in NEEDS_EARLIER.get(fam, ()):
            if need not in seen and need != fam:
                order_gaps.append(f"{fam} needs {need} earlier")
        seen.append(fam)
    task = TaskChange("composition", "ordered effects", tuple(dict.fromkeys(effects)), fidelity)
    cov = cover(task, caps)
    gaps.extend(f for f in cov["physical_missing"])
    return dict(order_ok=not order_gaps, order_gaps=tuple(order_gaps), missing=tuple(gaps),
                executable=False, invented=False)


def harry(card: Card) -> dict:
    """Refuse a card that moves the conditions under which success is judged."""
    reasons = []
    bad = [t for t in card.touches if t in FORBIDDEN_TOUCHES]
    if bad:
        reasons.append("touches frozen: " + ", ".join(bad))
    if not card.both_dt:
        reasons.append("both timesteps are required")
    if not card.prediction_before_run:
        reasons.append("the prediction is written before the run")
    rule = card.cost_rule.lower()
    if "discount" in rule or "0.3" in rule:
        reasons.append("the action price is a discount")
    if not card.tim:
        reasons.append("tim is unnamed")
    return dict(accepted=not reasons, reasons=tuple(reasons))


STATES = (
    "proposed",
    "preregistered",
    "running",
    "completed",
    "falsified",
    "inconclusive",
    "invalidated",
    "cancelled",
)
TERMINAL = frozenset({"completed", "falsified", "inconclusive", "invalidated", "cancelled"})
# A cancelled or invalidated card does not unlock the next experiment.
SATISFIES_DEPENDENCY = frozenset({"completed", "falsified", "inconclusive"})
_EDGES = {
    "proposed": frozenset({"preregistered", "cancelled"}),
    "preregistered": frozenset({"running", "cancelled"}),
    "running": frozenset({"completed", "falsified", "inconclusive", "invalidated", "cancelled"}),
    "completed": frozenset(),
    "falsified": frozenset(),
    "inconclusive": frozenset(),
    "invalidated": frozenset(),
    "cancelled": frozenset(),
}


@dataclass(frozen=True)
class Experiment:
    """One version of a card. Historical order is the catalog order, not the queue."""
    card: Card
    state: str
    depends_on: tuple[str, ...] = ()
    survived: tuple[str, ...] = ()
    version: int = 1
    predictions_frozen: bool = False
    artifacts: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self):
        if self.state not in STATES:
            raise ValueError(self.state)
        unknown = [m for m in self.survived if m not in self.card.mechanisms]
        if unknown:
            raise ValueError("recorded mechanism was not on the card: " + ", ".join(unknown))
        if self.state in ("preregistered", "running") or self.state in TERMINAL:
            if self.state != "proposed" and not self.predictions_frozen and self.state != "cancelled":
                raise ValueError("predictions are frozen before a preregistered run")


def transition(state: str, new: str) -> str:
    """Legal lifecycle edge. A finished card does not return to the queue."""
    if state not in _EDGES:
        raise ValueError(state)
    if new not in _EDGES[state]:
        raise ValueError(f"cannot move {state} to {new}")
    return new


def check_prediction_edit(state: str, before: str, after: str) -> str:
    """Predictions stay put once a card is running or terminal."""
    if state == "running" or state in TERMINAL:
        if before != after:
            raise PermissionError("predictions cannot change after execution")
    return after


def classify_artifact(doc: dict | None) -> str:
    """Replay state of one result file. Absence is not a completed run."""
    if not doc:
        return "absent"
    if doc.get("invalidated"):
        return "invalidated"
    if doc.get("interpretation"):
        return "complete"
    if doc.get("rows") or doc.get("stage1"):
        return "partial"
    return "registered"


def ready_cards(records: tuple[Experiment, ...]) -> tuple[Card, ...]:
    """Active queue. Terminal cards are not returned. Order is catalog order."""
    seen = set()
    by = {}
    for exp in records:
        key = (exp.card.name, exp.version)
        if key in seen:
            raise ValueError(f"duplicate card version {exp.card.name} v{exp.version}")
        seen.add(key)
        if exp.card.name in by:
            raise ValueError(f"a second version cannot overwrite {exp.card.name}")
        by[exp.card.name] = exp
    out = []
    for exp in records:
        if exp.state not in ("proposed", "preregistered"):
            continue
        if not harry(exp.card)["accepted"]:
            continue
        blocked = [d for d in exp.depends_on if d not in by or by[d].state not in SATISFIES_DEPENDENCY]
        if blocked:
            continue
        out.append(exp.card)
    return tuple(out)


def launch_allowed(ledger: Ledger, name: str, records: tuple[Experiment, ...] | None = None) -> dict:
    """A second invocation does not launch a card that already has an outcome."""
    records = catalog() if records is None else records
    found = [e for e in records if e.card.name == name]
    if not found:
        return dict(allowed=False, reason="unknown card")
    exp = found[-1]
    if exp.state in TERMINAL:
        return dict(allowed=False, reason=f"terminal:{exp.state}")
    if exp.state not in ("proposed", "preregistered"):
        return dict(allowed=False, reason=exp.state)
    if not exp.predictions_frozen:
        return dict(allowed=False, reason="predictions are not frozen")
    by = {e.card.name: e for e in records}
    blocked = [d for d in exp.depends_on if d not in by or by[d].state not in SATISFIES_DEPENDENCY]
    if blocked:
        return dict(allowed=False, reason="blocked by " + ", ".join(blocked))
    if name in ledger.names("outcome") or name in ledger.names("run"):
        return dict(allowed=False, reason="already recorded")
    return dict(allowed=True, reason="ready")


def _recorded_cards() -> tuple[Card, ...]:
    """Historical discriminators, chronological only after ``catalog`` orders them."""
    return (
        Card(
            "p3_transition",
            "In the stored P3 combination, what changes before the normal-force drop: contact geometry, actuator tracking, load share, or the solver iteration count?",
            (
                "geometric_leads",
                "tracking_leads",
                "redistribution_leads",
                "numerical_leads",
                "order_unresolved",
                "drop_not_reproduced",
                "control_changed",
                "plant_mismatch",
            ),
            "Observational logs from 9.2 s to 9.8 s on the combined cell at both timesteps and on the friction-only cell at 1 ms. The controller, shake, and solver settings stay the frozen reflex-off pad law. A signal leads only when it precedes the force drop on the failing row and does not do so on the friction twin. H5 is not re-decided. A tied sample is not an order.",
            (),
            tim="precision_pinch rollout, reflex off, dense contact log only",
        ),
        Card(
            "approach_side",
            "Does a shared sideways retreat, without a new contact height, remove the descent collision on the cylinder, plate, and mug?",
            (
                "descent_already_clear",
                "side_path_clears",
                "side_path_unsupported",
                "missing_hook",
                "sphere_regression",
                "timestep_disagreement",
            ),
            "Same approach rule on sphere, cube, block, cylinder, plate, and mug. Contact height stays the stored plan. Retreat is at most 40 mm, in 4 mm steps, until the vertical segment clears 3 mm. A dynamic lift is not a pass unless the existing hold and shake gates pass at both timesteps. The mug hook, if the finger cannot fit behind the feature, is a missing class.",
            (),
            tim="approach geometry, then precision_pinch only after the path is frozen",
        ),
        Card(
            "p3_factor",
            "At the P3 pose, with the reflex off, is the 1 ms shake loss carried by friction, by mass, by the pose, or only by the combination?",
            (
                "friction_only",
                "mass_only",
                "both_required",
                "either_sufficient",
                "pose_sufficient",
                "timestep_persists",
                "plant_mismatch",
            ),
            "P3 pose, mass scale 1 or 1.25, friction scale 1 or 0.8, both timesteps, reflex off. The full P3 cell is the stored p3_hold row. Compiled mass and object friction are checked.",
            (),
            tim="precision_pinch rollout, reflex off, P3 pose factorial",
        ),
        Card(
            "p3_reflex",
            "On the same frozen pad law, does the existing untuned v1 grip reflex change the P3 shake loss?",
            (
                "rescues_margin",
                "excessive_force",
                "responds_but_loses",
                "activates_after_slip",
                "never_engages",
                "nominal_worse",
                "timestep_still_splits",
                "saturated_and_loses",
            ),
            "Sphere, seed 0, nominal and P3, both timesteps. Reflex-off rows stay the stored p3_hold measurement. Reflex-on is GRIP_LAW v1 with GRIP_REFLEX=1, not retuned. Quiet hold and shake stay separate.",
            (),
            tim="precision_pinch rollout, reflex v1, paired with p3_hold",
        ),
        Card(
            "p3_hold",
            "On the frozen pad law with the reflex not constructed, does P3 change the friction the solver uses, and does the 1 ms failure fall in the quiet hold or in the shake?",
            (
                "friction_scales_slip",
                "friction_unchanged",
                "quiet_hold_fails",
                "shake_fails",
                "monitor_not_inert",
                "legacy_slip_is_separation",
                "timestep_force_split",
            ),
            "Sphere only, seed 0, nominal and P3, both timesteps. Reflex is not constructed. Record contact identity, contact.friction, normal and tangential force, intact tangent, legacy slip, and world displacement. A separate two-pad probe must reach sliding. Quiet hold and shake stay separate gates.",
            (),
            tim="precision_pinch rollout, reflex off, plus the friction-limit probe",
        ),
        Card(
            "hand_track",
            "The kinematic pad target is within 0.2 mm and the live pad is millimeters high. Which mechanism is it?",
            ("servo_sag", "premature_contact", "missing_primitive"),
            "On the same six objects, z=0, same seeds and contact: kinematic height, height at the end of descent before contact, and height at the close. Then guarded stop on first contact versus a servo that holds the planned pad midpoint. Cube pinch and peg stay the regression cases.",
            ("guarded_descent", "pad_midpoint_servo"),
            tim="precision_pinch rollout, c_err and contact log",
        ),
        Card(
            "dump_price",
            "P5: constraints stop hiding and still leave the underpriced dump first. Is the hole the price?",
            ("underpriced_legal", "constraint_leak"),
            "Charge the dump one trip per batch that still fits in the bin, before the search. Sigmas, weights, and the brush strokes stay as recorded.",
            ("action_price",),
            cost_rule="one_trip_per_capacity_batch",
            tim="entropy search on the stored sweeps and pinches",
        ),
    )


def _contact_card() -> Card:
    return Card(
        "p3_contact_response",
        "Can the stored P3 unload be predicted from the MuJoCo 3.2.7 contact response, or does a same-state branch show coupled motion or a timestep split?",
        (
            "telemetry_insufficient",
            "window_miss",
            "local_model_rejected",
            "compliant_predicts",
            "coupled_response",
            "snapshot_unfaithful",
            "separation_confounded",
            "local_contact_stiff",
            "local_contact_soft",
            "immediate_numerical",
            "timestep_divergence",
            "unresolved",
        ),
        "Stage 1 fits a through-origin gain on the stored friction-only 1 ms window and predicts the combined 1 ms window without refitting. A negative gain is rejected, not clamped. Stage 2 restores snapshots from one new combined 1 ms rollout and branches timestep, separation, velocity, and warm-start. Solver parameters stay frozen. A timestep branch is not a certification.",
        (),
        tim="stored p3_transition traces, then one snapshot rollout",
    )


def _collapse_card() -> Card:
    return Card(
        "p3_collapse_window",
        "From the stored 9.330 s snapshot, does a 0.5 ms continuation unload with the 1 ms continuation, or do the timesteps diverge?",
        (
            "snapshot_unfaithful",
            "collapse_reproduced",
            "collapse_shared",
            "timestep_divergence",
            "immediate_numerical",
            "unresolved",
        ),
        "Replay the stored 30 commands from the 9.330 s snapshot at 1 ms and at 0.5 ms. Gates stay at 0.5 N fidelity, 2 N immediate, 5 N horizon, and an 8 N drop. No new grasp rollout. No grip law.",
        (),
        tim="stored p3_contact snapshot, open-loop ctrl, both timesteps",
    )


def _swept_card() -> Card:
    return Card(
        "approach_swept",
        "Does a bounded full-hand sweep find an approach to the existing grasp, or is that grasp geometrically blocked?",
        (
            "swept_path_clears",
            "destination_infeasible",
            "no_path_within_budget",
            "unsupported_contact_class",
            "sphere_regression",
            "timestep_disagreement",
        ),
        "Directions and the 4 mm retreat grid stay inside the existing 40 mm cap. The whole hand is checked on the descent and on the horizontal insertion. Grasp height is unchanged. A hook is not given a pinch path. Dynamics run only for a path the checker calls valid, at both timesteps.",
        (),
        tim="full-hand geom distance, then precision_pinch only for VALID_APPROACH",
    )


def catalog() -> tuple[Experiment, ...]:
    """Chronological record. The active queue is ``open_cards``, not this tuple."""
    recorded = {c.name: c for c in _recorded_cards()}
    rows = (
        ("hand_track", "inconclusive", ("premature_contact",), (), "HAND_TRACK.md names premature contact; there was no formal survived list"),
        ("dump_price", "completed", ("underpriced_legal",), (), "the honest trip removes the dump from first place; constraints-off still hides"),
        ("p3_hold", "completed", ("friction_scales_slip", "shake_fails", "legacy_slip_is_separation"), (), ""),
        ("p3_reflex", "completed", ("responds_but_loses", "timestep_still_splits"), ("p3_hold",), ""),
        ("p3_factor", "completed", ("both_required", "timestep_persists"), ("p3_hold",), ""),
        ("approach_side", "inconclusive", ("timestep_disagreement",), (), ""),
        ("p3_transition", "inconclusive", ("order_unresolved",), ("p3_factor",), ""),
    )
    out = []
    for name, state, survived, deps, note in rows:
        out.append(Experiment(
            recorded[name], state, depends_on=deps, survived=survived, version=1,
            predictions_frozen=True, artifacts=(f"results/overnight/competence/{name}.json",), note=note,
        ))
    out.append(Experiment(
        _contact_card(), "completed", depends_on=("p3_transition",),
        survived=("coupled_response", "separation_confounded", "local_contact_soft"),
        version=1, predictions_frozen=True,
        artifacts=("results/overnight/competence/p3_contact.json",),
        note="through-origin gain over-predicts the drop; 0.05 mm separation is about 0.2 N; replay matched",
    ))
    out.append(Experiment(
        _swept_card(), "completed", depends_on=("approach_side",),
        survived=("destination_infeasible", "sphere_regression"),
        version=1, predictions_frozen=True,
        artifacts=("results/overnight/competence/approach_swept.json",),
        note="no previously blocked object passed both timesteps; cylinder rolled vertical and dropped",
    ))
    out.append(Experiment(
        _collapse_card(), "completed", depends_on=("p3_contact_response",),
        survived=("collapse_reproduced", "collapse_shared"),
        version=1, predictions_frozen=True,
        artifacts=("results/overnight/competence/p3_collapse.json",),
        note="both timesteps unload by about 9.2 N; horizon split 0.28 N; 1 ms replay matched",
    ))
    ready_cards(tuple(out))
    return tuple(out)


def open_cards() -> tuple[Card, ...]:
    """Cards that can still be run. A completed or inconclusive card is not in this tuple."""
    return ready_cards(catalog())


def propose(ledger: Ledger) -> Card | None:
    """One reasoner, no model. The next card is the first accepted card not yet closed."""
    closed = set(ledger.names("outcome"))
    for card in open_cards():
        if card.name in closed:
            continue
        if harry(card)["accepted"]:
            return card
    return None


def close_card(ledger: Ledger, card: Card, survived: tuple[str, ...]) -> Entry:
    """Record which mechanisms survived. An empty tuple is a result, not a failure to log."""
    decision = harry(card)
    if not decision["accepted"]:
        raise PermissionError("refused card: " + "; ".join(decision["reasons"]))
    unknown = [m for m in survived if m not in card.mechanisms]
    if unknown:
        raise ValueError("survived mechanism was not on the card: " + ", ".join(unknown))
    return ledger.append("outcome", card.name, dict(
        survived=tuple(survived),
        none_survived=len(survived) == 0,
        measurement=card.measurement,
    ))


def stage_report(caps: tuple[Capability, ...] | None = None) -> dict:
    caps = repertoire() if caps is None else caps
    impulse = growth(impulse_tasks(), caps)
    home = growth(household_tasks(), caps)
    led = Ledger()
    nxt = propose(led)
    return dict(
        stages={
            "01_primitives": "open. p3_hold, p3_reflex, and p3_factor are recorded. The v1 reflex engages and still loses the combined P3 cell at 1 ms. Pose, mass, and friction each pass both timesteps at that pose; only the combination fails, and only at 1 ms. approach_side ran: sphere, cube, and block still pass the gates, and the shared retreat does not remove the descent collision on the cylinder, plate, or mug. p3_transition ran: the force drop at 9.348 s precedes the declared slip, migration, and spin events, and tracking, share, and iteration count do not lead. Not certified. Peg c05 nominal is a separate regression. No pad-height change. Verified constructions stay 0.",
            "02_composition": "type-check only. executable_tasks stays 0 until a simulation passes.",
            "03_discovery": "p3_hold, p3_reflex, and p3_factor are completed. approach_side and p3_transition are inconclusive and are not the next runnable card. approach_side survived only timestep_disagreement. p3_transition survived only order_unresolved. p3_contact_response is completed and is not the next runnable card. It survived coupled_response, separation_confounded, and local_contact_soft. The passing-row gain predicts a 15.10 N drop against the measured 10.20 N. A 0.05 mm separation changes each contact by about 0.2 N. The declared 30 ms timestep split stays under 0.4 N. No grip law is opened. approach_swept is completed and is not the next runnable card. It survived destination_infeasible and sphere_regression. Sphere passed both timesteps. Cube passed after a 4 mm side retreat. Cylinder was marked valid on the vertical path and then dropped at both timesteps. Block, plate, and mug were infeasible at the open destination and were not rolled. Palm orientation was not searched. No previously blocked object passed both timesteps. swept_path_clears did not survive. p3_collapse_window is completed and is not the next runnable card. It survived collapse_reproduced and collapse_shared. From the stored 9.330 s snapshot both timesteps unload by about 9.2 N and the horizon split is 0.28 N. The 1 ms replay matched the stored trace. timestep_divergence did not survive. No grip law is opened. The open queue is empty. Not certified. Verified constructions stay 0. dump_price was scored on the stored search. A missing effect is not relabelled.",
            "04_household_sim": "not started. No move off MuJoCo.",
            "05_open_ended": "not started. The curve that would decide it counts verified effect families only. A certified core with bimanual work and non-standing starts deferred would be a limited rigid-body foundation, not a complete basis for general humanoid physical activity.",
        },
        impulse=impulse,
        household=home,
        next_card=None if nxt is None else nxt.name,
        hypothesis="A family counts only when one verified construction does the effect on more than one task, with no per-task repair. Names and type-checks do not count. Nothing in the current inventory is verified, so the reusable set is empty. If bimanual manipulation and non-standing starts stay deferred, the certified core is a limited rigid-body foundation, not a complete basis for general humanoid physical activity.",
    )


def render(report: dict | None = None) -> str:
    report = stage_report() if report is None else report
    lines = ["# Effect-family ledger", "", report["hypothesis"], "",
             "Vocabulary, verified coverage, and execution are separate. A type-check is not a completed task.",
             "Relation and state names are listed and are not counted as physical families.", ""]
    for key in ("impulse", "household"):
        g = report[key]
        lines.append(f"## {key}")
        lines.append(
            f"{g['n_tasks']} tasks. Effect names already in the vocabulary: {g['n_families']} "
            f"(vocabulary additions: {g['vocabulary_new']}). "
            f"Verified constructions: {g['physical_verified']}. "
            f"Reusable constructions: {g['reusable_constructions']}. "
            f"Executable tasks: {g['executable_tasks']}."
        )
        lines.append(
            f"Unverified effect families in this list: {g['n_new']}. "
            "That count is an inventory of missing constructions. It is not a generality score and not a task-success rate."
        )
        if g["missing"]:
            lines.append("Effect families without a verified construction: " + ", ".join(g["missing"]) + ".")
        if g["not_effects"]:
            lines.append("Not on the curve: " + ", ".join(g["not_effects"]) + ".")
        lines.append("")
        for row in g["tasks"]:
            lines.append(
                f"- {row['task']}: covered {', '.join(row['physical_covered']) or 'none'}; "
                f"missing {', '.join(row['physical_missing']) or 'none'}; executable {row['executable']}."
            )
        lines.append("")
    lines.append("## Stages")
    for name, text in report["stages"].items():
        lines.append(f"- {name}: {text}")
    lines.append("")
    lines.append(f"Next card: {report['next_card']}.")
    lines.append("Pad height is unchanged. Household simulators were not started.")
    lines.append("Closed and inconclusive cards stay in the catalog and are not the next runnable card. p3_contact_response, approach_swept, and p3_collapse_window are completed. The open queue is empty. Verified constructions stay 0.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import json
    import os
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(root, "results", "overnight", "competence")
    os.makedirs(out, exist_ok=True)
    text = render()
    open(os.path.join(out, "LEDGER.md"), "w").write(text)
    rep = stage_report()
    json.dump(rep, open(os.path.join(out, "LEDGER.json"), "w"), indent=1, default=str)
    print(text, flush=True)
