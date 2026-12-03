# INTEGRATION NOTES (agent INTEGRATION 2026-10-12; CONSOLIDATION pass 2026-10-12): what was unified, what remains
The first version of this file listed the duplicated abstractions and contract mismatches found after the family builds. The
consolidation pass resolved most of them; each entry below says RESOLVED (where it lives now, and what was re-checked) or REMAINING.

## 1. The demand shape — RESOLVED
- `core.contracts.Plan(steps=[Step(task, demand, held, world, event, representation, z)], robot, missing, settle_T, freeze_T, settle_last)`
  is the one shape. `TaskProgram.plan(scenario)` = `as_plan(self.demand(scenario))`: the 78 programs returning `(task, dict)` are
  untouched (one-step Plan); the 18 others return Plans directly: compound P89–P96, payload P65–P72 (P70 = one-step Plan on
  `contact_schedule+knots` over `BaseEffectTask`, `_pay.carry_task`), force_interaction P59/P61/P62/P64 (P61's open start is now world
  state applied by `WorldReachTask.plant` from `demand["start_open"]`).
- `runner.assemble` builds one representation per step (`asm["steps"]`; `asm["task"/"demand"/"rep"]` = the first step, the view every
  caller had); `runner.simulate` runs one step straight or `runner.run_sequence` for several: the ONE sequence runner (replaces
  `force_interaction/_base.run_steps` over `engine.compose.run_sequence`): real handed-off state, `construction.state_map` across differing
  plants (compose's NQ_MAPPING gap), `engine.core.handoff` (or `demand["initial_state"]` for a chained ContactSchedule), held objects carried
  forward, compose's freeze / settle between steps, no adaptation search. Record = compose's `steps` format + the single-rollout keys
  (value = last step, reasons `s<i>:`-prefixed, violation summed, `missing` from the Plan). `runner.rollout(pid, scenario)` is the
  families' former `program.run(scenario)`; the family bases keep `run()` as thin wrappers to it. `runner.run(execute=True)` on a
  multi-step Plan raises: the search over a sequence (per-step adaptation at the handoff) is a REMAINING asset; plan-only reports per-step counts.
- Checks through the Plan runner (one prior-only rollout each): P90 value -0.058 achieved True (3 steps ok), P60 0.153 [NOT_MOVED,
  CONTACT_TOO_BRIEF], P66 -0.000 (13 step-prefixed reasons) — all reproduce the former compose-path lines; P70 now rolls out (7 phases,
  payload held, zero-knot one-foot phases fall). P93 (no scene on JumpTask) and P95's carry step (terrain) remain `missing`.
- Compound steps that wrap an ImpactTask / CatchTask carry `representation="torque_knots+tracked_prior"` (P91, P92, P94); their docstring
  lines predate the Plan runner (old path: servo-delegated zeros). Not re-run.

## 2. Capacity perturbations — RESOLVED
`embodiment.capacity.apply(demand, scenario.params, robot)` in `runner.assemble` copies `tau_scale` / `jnt_ranges` (re-keyed onto the
robot's joints) into every step's demand; `consumed_by()` goes into the check line (`capacity {...}`); `ensure_ranges()` applies
`jnt_ranges` on plants whose frozen plant ignores the key (ImpactTask family; LABEL `jnt_ranges_applied=runner`, after the settle).
Verified on P41 with the bank's `arm_x0.5` row: `EffectTask.caps` = 0.5 on the five right-arm types, one rollout value 0.887 [OUT_OF_CONE].
The 48 capacity rows are wired, not merely declared.

## 3. Duplicated abstractions
| abstraction | status | where it lives now | re-checked |
|---|---|---|---|
| effector sphere collider | RESOLVED | `world.colliders.scene / effector_spheres / enable_effector_geoms`; `force_interaction/_local.py` deleted; `_mech.make` and `interception/_catch.make` use it (same cached file names as before) | P79 -6.550 [STANCE_LOST, NOT_CAPTURED] = the recorded value (violation 42.51 vs 42.33: the runner path re-judges energy with W_ext) |
| scene wrapper | RESOLVED | `reaching/_local.make_task` builds through `world.build(WorldSpec(objects, surfaces))` (same cached scene the runner builds); `engine.world.build_scene` is used only by the frozen `tasks/impact.py` | P33 (bare) FELL/STANCE_LOST/NOT_REACHED as recorded; P34 (table + ball scene): see its docstring |
| validity report from a record | RESOLVED | `physics.validity._FLAG` (reason -> flags tuple, 60 reasons incl. the OBJECT families' and the projection / aerial / negotiation goal reasons), `flags()`, `classify(rec, extra_reasons, **presets)`; `strip_phase` handles `P2:` and `s1:`. `force_interaction/_base.validity`, `locomotion/_local.base_validity`, `reaching`, `impact`, `projection.effect_validity` delegate to it. Flags are the UNION of the families' conventions (never narrowed; e.g. IMPULSIVE_CONTACT clears contact AND object_interaction; step-prefixed reasons now clear flags where they did not before) | offline: classify vs the old `_base.validity` on every reason — only broadenings |
| prior-only rollout helper | RESOLVED | `runner.check` / `runner.rollout` (+ `Representation.z0`); `_base.prior_rollout`, `aerial/_local.prior_rollout`, `projection/_local.prior_params` deleted (scratch scripts under `results/md_build/` that imported them are stale) | P60, P79, P33 |
| disturbance application | RESOLVED | `physics.disturbance.apply_power` (apply + power for W_ext); `_catch.apply_disturbance` and its fallback deleted | P79 |
| sequence runner | RESOLVED | `runner.run_sequence`; `_base.run_steps`, `CompoundProgram.run` / `PayloadProgram.run` bodies deleted (thin wrappers) | P90, P66 |
| world dict fallbacks | RESOLVED | `locomotion/_local.terrain/obstacle/impulse/force/platform_motion` call the `world/` factories directly | import + manifest |
| custom Task subclasses built lazily | REMAINING (by design) | `impact/_local.ImpactTaskX`, `interception/_catch.CatchTask`, `force_interaction/_mech.WorldReachTask`, `reaching/_local.ReachTaskX`, `p57.FrictionImpactTask`, `p48._Start`, `balance/_local.StandTask` are the families' physics; `rep.task.name` is what the archive records | — |
| observer gates by subclassing `rollout` | REMAINING | `ReachTaskX` / `WorldReachTask` / `CatchTask` gates; a hook-chain observer owned by the runner would need the frozen rollouts to expose their per-step state | — |
| scenario constructor | REMAINING (cosmetic) | `BodyProgram.scenario`, `_base.scenario`, inline dicts; a `TaskProgram.make_scenario` default would remove them | — |
| record formats | REMAINING | `locomotion/_local.q_trace` reads A/B/C; the sequence record carries `trace_q=[(t, qpos)]` and `trace=None` (telemetry descriptors / events read single rollouts only) | — |

## 4. Integration-check lines — RESOLVED
All 96 programs carry `integration check:` in the module docstring (the 8 interception programs now too, generated from
`results/md_build/checks_interception.json`). `MANIFEST.md` quotes them.

## 5. Minor / remaining
- `interception/_catch` and `_mech` assume `right_palm`; the `two_hands` programs (P69, P76) need the left palm collider and refuse on G1H / H1.
- `runner.run(execute=True)` searches single-step Plans only (sequence search = per-step adaptation at the handoff, a named missing asset).
- The world hooks and a CatchTask's own disturbance application both write `xfrc_applied` each step (identical values; `apply` zeroes first):
  no double force, but the telemetry `disturbance_work` and the task's `W_ext` are two accountings of the same work.
- The pytest suite is byte-compiled, not executed (build phase).

## 6. ABSORB prior for the receiving regime (2026-10-14) — `construction/absorb.py`, `torque_knots+absorb_prior`
- The screen gave 0/8 in INTERCEPTION with the wind-up prior (it moves the hand away, then fast along a direction: the opposite of
  receiving; closest approach 0.44-0.87 m). ABSORB is the receiving analogue, one family for P73, P74, P76-P80 (appended to their
  `strategy_space`, first entry unchanged; P75 is G1H finger-grasp and not touched).
- Reference = (1) the world predicts its own object: the plant steps the launched/rolling/sliding object with the robot pinned and
  non-colliding (`object_path`); (2) interception time + point: every 30 ms candidate, receivers' collider centres at the object's
  leading face (one effector on the line, two in a 45 deg cradle), whole-body IK (support feet pinned, COM over the support, minimum
  kinetic energy weights Mc^-1, null-space posture term then a pure-task polish), retreat line followed both ways by continuation;
  chosen by least predicted impact speed, then most preparation slack; (3) `stroke_plan`: v_c within the room, inelastic
  v' = (m v + L v_c)/(m + L), s = (m + L) v'^2 / (2 F_use), L = operational-space mass along the velocity, F from
  `priors.brace.force_capacity` (limb torque cap for the effector's own motion, tipping/friction caps for the object's momentum);
  COM pre-shifted toward the object by the ZMP of the peak absorb force (<= 4 cm).
- Controller: `timing_law` (stance -> ready -> constant-acceleration match -> deceleration -> hold) led by the 40 ms actuator filter,
  `StanceTracker` (throw.tracker's PD law, hip/waist gains from the feet-pinned inertia diag(Mc): the free-floating gains let the
  trunk pitch 18-38 deg under the arm's reaction), the reference's inertial inverse dynamics as upper-body feedforward, omega =
  4/T_stroke clipped to [demand omega, 40] (PD + 40 ms lag is unstable above 2/tau = 50 rad/s), torque knots on top.
  z = [knots | release | stroke scale 0.5-2 (log) | arrival shift +-0.08 s]; z0 = scale 1, shift 0, release 20 ms after the stroke.
- Geometry costs 5-17 s once per (object, effector, support, driven) and is shared by both timesteps' plants; ~0.45 s/eval after that.
- Prior-only (s0, both dt, support valid at both): P73 dmin 0.093 (contact radius 0.09), P74 foot contact 120 N rel 0.66,
  P76 contact on both hands rel 2.8, P80 dmin 0.45 (the box is still at x = 0.66 at 0.8 s: the region [0.3, 0.5] is out of the
  horizon for this seed). Smoke search 160 evals: P73 rel_end 0.502 (gate 0.5), P74 rel 0.18 and captured+valid at 0.5 ms only.
- Defects: capture on G1 is contact + relative speed at the end of a search-chosen release (a 4 cm sphere cannot hold: the ball rolls
  off once the stroke ends, so the release time is part of the solution); `record=False` (search) judges contact as "ever" while the
  final `record=True` replay needs contact within 10 ms of the end (P74 1 ms); `TorqueKnotsTrackedPrior.ref` evicts only
  `brace_prior` pins, so a tracked-prior rep sharing a task instance after an absorb rep would read the pinned absorb reference
  (runner.assemble builds a fresh task per job: not hit); the foot collider offset is taken at rest (foot assumed flat).

## RISE: support-transition prior for the non-standing-start regime (2026-10-14) — `construction/rise.py`, `torque_knots+rise_prior`
- The screen gave 0/7 for P25-P31 with free torque knots (pelvis stays low). RISE is one prior family for rises and lowerings,
  appended to the `strategy_space` of P25-P29 and P31 (first entry unchanged). P30 (roll to an orientation) is NOT covered: a rolling
  support with an orientation goal is not a sequence of static poses; `goal_from_spec` returns `unsupported` for it.
- Scaffold (`construction/priors/rise.py`): support surfaces and load-bearing groups are read from the MODEL (floor plane + world box
  tops paired with robot geoms; groups pelvis/torso/<side>_thigh/_shin/_foot/_arm/_hand; limbs = one side's leg or arm). The static
  certificate is generalised to ARBITRARY support sets (plant.static_certificate's LP over the active groups' points on any
  horizontal surface). `support_path` is a greedy certified differential-IK path (active contacts pinned, everything else kept clear
  of the surfaces, joint limits as soft inequalities, capacity-weighted metric 1/(tau om)): a contact is released only when the
  certificate holds without it (COM >= 60 % of the way to the deepest point of what remains); an unplaced goal foot is freed by
  releasing its limb, swung clear and placed flat at the goal stance's offset; when no limb can be freed a free hand is acquired at
  the floor point maximising the remaining polygon's margin. Goals from the GoalSpec: standing (canonical settled stance), lower
  (pelvis_target), seated (pelvis onto the named seat).
- Tracking (`RiseController`): u = tau_LP (the refined certificate's holding torque) + PD (Tracker law, inertia under the node's
  support, capped 5x the free value) + COM feedback J_c^T M (wc^2 e + 2 wc de) through the constrained COM Jacobian (free legs masked)
  + torque knots; every actuated joint torque-driven (full_body when the demand leaves `driven` None); PCHIP through shortcut nodes.
  z = [knots nT x nk | tscale | omega | wc]; horizon = the program's upper bound (demand["horizon"][1]) or the representation's.
- Rollout: own loop, throw.rollout's actuator model and gates; the support contract generalised to the certified schedule (declared
  groups loaded inside their intervals with 0.15 s grace; NONFOOT on the floor only, as throw.rollout; start contacts allowed until
  they break; FELL relative to the path's COM).
- Shared-code findings (no edit made): HiGHS returns status 4 ("numerical difficulties") on the unscaled certificate LP at certified
  stances (8 cm margin) — this, not friction, is the GOTCHAS "FRICTION_INFEASIBLE artefact"; scaling the equality rows by the body
  weight fixes it (done in priors/rise.certificate only). `posture_validity` strips NONFOOT/STANCE_LOST/FELL reasons but keeps the
  record's violation, so a kneeling/lying start rolled out by throw.rollout can never be achieved (NONFOOT +5 from t = 0).
- Program defects found (not touched): P26 seed 0's canonical stance overlaps the seat box (seat_x -0.20, half-depth 0.25): the
  settle ejects the robot, which starts lying on the floor (pelvis x 0.96, z 0.13), so stand-to-sit cannot start. P25's seat box
  (centred under the pelvis, half-depth 0.25) contains the heels of the seated start: ~12-25 kN heel-box contacts for the whole
  rollout, the feet cannot be re-placed, and the rise is dt-sensitive (a heel pops out on one side while standing up).
- Results (s0; results/md_build/rise/ prior_only_*.json, smoke_*.json): P31 prior-only ACHIEVED at 1 ms and 0.5 ms (pelvis 0.757 ->
  0.462, target 0.459; 98 certified waypoints, feet only). P25 prior-only rises 0.433 -> 0.724 then falls (both dt); smoke search 160
  evals: valid at both dt, achieved, t_stand 1.74 s (screen torque_knots: z_max 0.433), 3.6 s/eval. P27: certified path on the 1 ms
  plant (1493 waypoints; +right hand, -right shin, right foot placed, -left shin, +left hand, left foot placed, -hands), not on the
  0.5 ms plant's start (max_steps); tracking fails at the first limb swing (the arm support collapses; pelvis <= 0.55); smoke 160:
  score 223 -> 199, not standing, 5.0 s/eval. P28 path stalls (greedy arm releases leave a torque-infeasible one-arm support),
  P29 does not converge, P26 cannot start (above).
- Open: limb swings and hand supports do not survive tracking (P27); the planner is sensitive to the start (0.5 ms vs 1 ms settle);
  prone/supine need a torque-reserve release rule and knee acquisition; P30 needs an orientation-goal family.

## 7. STEP prior for the stepping / base regime (2026-10-14) — `construction/step.py`, `servo_knots+step_prior`
- The screen gave 0/17 in STEPPING/BASE: with `contact_schedule+knots` the best candidate on both seeds was the zero-knot prior
  (standing) in 766-1,072 dimensions. STEP is one prior family for the regime: a step = place the swing sole at (x, y, yaw) by T with
  a landing state the balance controller holds; walking = the chained sequence of constructed steps, executed in one continuous servo
  rollout (a chained Plan step or handed-off start enters through `demand["initial_state"]` / `engine.core.handoff`). Appended (first
  entry kept) to `strategy_space` of P01-P03, P05-P08, P20, P70, P83 and the negotiation base (`negotiation/_local.py`: P81, P82,
  P84, P87, P88). Not P04 (stop from an initial velocity) / P24 (support loss): no displacement goal, the prior plans zero steps.
- Derived, never per program: footsteps from the GoalSpec (`goal_waypoints`: com_displacement target_xy / x_min / along_slope,
  com_velocity, heading, path arc, stability x_min; `demand["path"]` for P70) and the body (`Body.limits`: single-support reach at
  touchdown with the COM 85% toward the stance sole, 95% joint ranges; walking height = the drop maximising min(fwd, back) reach;
  x STRIDE_FRAC 0.65 -> G1 s_f 0.21 m, s_b 0.19 m, psi 0.38 rad, lateral widening 5 mm (flat soles + ankle-roll range), dh 6 cm).
  Heading option (keep / face / turn-then-walk) = least remaining distance under the step cap; the cap = steps that fit the program
  horizon at the nominal timing (LIPM tau = 0.26 s: single support 2.4 tau, double 1.6 tau = 1.04 s per step on G1); a capped plan
  ends with a squaring-up step. Footholds and swing apex from rays in the plant's own scene (sole rectangle + 2 cm flat within 1 cm,
  else shifted along the walking direction; apex = highest swept ground + one foot height).
- Reference (pure kinematics, ~3-8 s once per job and per searched pace/stride level): ZMP plan on the soles -> LIPM COM (sparse least
  squares, at rest at both ends) -> per-frame whole-body IK (soles, COM, pelvis height / upright; the swing sole may pitch mid-swing;
  pelvis yaw turns only in double support) + 50% cancellation of the vertical angular momentum by the shoulder pitches. The slow
  single step reproduces the certified quasi-static shift (`certify` / `throw._cert_ok`: STATIC_FEASIBLE at mid-swing).
- Execution (servo mode, `tasks/reach.py` lineage): Phase-14 `BalanceController` (stand mode) on the legs, made yaw-aware through its
  own `cp_offset` / `tilt_ref` hooks (it maps errors in world x / y: a robot turned 50 deg got corrections rotated by 50 deg); anchored
  online leg IK per 2 ms tick (desired pelvis / CP / swing sole = reference mapped by the actual stance sole's planar pose; support
  soles latched at start / touchdown); swing leg = its IK (no balance correction); touchdown 4 mm above the loaded sole's penetration,
  contact-detected early touchdown, 0.15 s blend of the landed leg; double-support load-share admittance (reference ZMP -> per-foot
  share, differential leg length); the held hip-roll / ankle-roll servos get the driven legs' dt-independent stiffness during the
  rollout (kp ~ I/dt^2 made 0.5 ms behave differently from 1 ms). z = [knot offsets (12 legs + driven trunk/arms) x one knot per
  0.5 s of the prior's reference (normalised time), +-0.15 rad | tscale 0.85-1.15 | k_cp, k_trunk scales | pace level (step time
  x 0.7 .. 1.3) | stride level (0.5 / 0.65 / 0.8 of reach)]; pace / stride select cached references (the step count follows them);
  z0 = 0 = the prior. Record: format C trace + base_displacement / phases / held_after, read by the evaluators unchanged.
- Measured (prior only, seed 0): one 0.2 m step valid at 1 ms and 0.5 ms, placement 0.74 / 0.73 cm, at rest (0.003 m/s), loads
  0.50 / 0.50 BW; straight walks of 6 and 8 steps at 0.15 / 0.20 m stride valid at both dt (1.32 m, placement <= 7.4 cm). Faster pace
  (0.7, 0.85) and stride 0.25-0.3 fall over 6 steps: available to the search, not robust. runner.check prior-only (value vs the
  screen's standing prior): P01 -1.921 vs -2.092 valid (4 steps fit 7.2 s; the goal is 2.1 m lateral), P02 -0.988 vs -1.060 valid
  (1 step fits 4 s; 1.06 m/s demanded), P83 -0.872 vs -1.185 (stops before the barrier, shin touches it), P20 -3.0 vs -3.0 valid
  stepping, NOT_PAST_BAR (1 step fits 3.5 s). Smoke search 160 evals, robust=False: P01 5.3 s/eval, best = the prior (sigma 0.1
  rarely reaches another pace / stride level); P83 5.1 s/eval, moved off the prior (|z| 1.81): valid at 1 ms (shin contact gone,
  -0.880), falls at 0.5 ms. Re-screen projection: 2,400 evals x ~5.2 s = ~3.5 h per job, 30 jobs ~ 104 CPU-h.
- Defects / abstractions: quasi-static pace only (0.2 m/s; velocity programs P02/P03/P05 are out of the prior's reach); no capture
  step (a body that overshoots its stance sole falls: P84 after a bump); the sweep clears the sole only (a shin can touch an obstacle:
  P83); a barrier needing a stride beyond the kinematic reach is not crossed (P83 s0: ~0.37 m needed, 0.32 m reach); turning is
  slow (psi 0.38 rad per step); the reference COM ignores a welded payload (P70 falls); no arm tuck (P82 corridor: hands on walls); the
  program's moving starts (P04, P20 v0) are not realised; the reference is open-loop in timing (no re-planning from the actual state).
