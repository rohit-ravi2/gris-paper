# movement_discovery — architecture and build rules (2026-10-12)

## Principle
Engineer the problems (tasks, worlds, validity) and the search machinery. Never the movement solutions. Preparation DERIVED
from constraints (a support contract forcing a weight shift, a certificate forcing a flat foot) is encouraged; AUTHORED phase
sequences, prescribed recruitment, technique screening are forbidden.

## Reference implementation (do not refactor; wrap)
`engine/construct.py` (entry point, ledger), `tasks/effect.py` (EffectTask: any effector/mass/support/direction, counterfactual
ranges and torque scales), `tasks/impact.py` (object effects, sustained-force gates), `throw.py` (plant, generic wind-up/release
reference, one-foot preparation, rollout + gates), `engine/emergence.py` (descriptive mechanics), `engine/ledger.py`,
`engine/grasps.py` + `engine/grasp_lab.py` (Dex3 wrap), `engine/world.py` (scenes), `engine/compose.py` (handoff chaining),
`balance.py` + `engine/core.landing_controller` (capture-point controller), `tasks/reach.py`, `tasks/wipe.py` (quasi-static servo
construction with balance controller), `HANDOFF_2026-10-12.md` (results and caveats).

## Layers and owners
| layer | package | owner |
|---|---|---|
| contracts, registry | core/ | (written) |
| embodiment adapters, capability resolution | embodiment/ | agent CORE |
| construction representations, priors, contact modes | construction/ | agent CORE |
| optimization interfaces, archive, telemetry, physics validity | optimization/, archive/, telemetry/, physics/ | agent CORE |
| world factories (terrain, objects, mechanisms, disturbances, platforms) | world/ | agent WORLD |
| families locomotion, aerial, balance, posture, negotiation | tasks/{locomotion,aerial,balance,posture,negotiation}/ | agent BODY |
| families reaching, projection, impact | tasks/{reaching,projection,impact}/ | agent EFFECT |
| families force_interaction, payload, interception, compound | tasks/{force_interaction,payload,interception,compound}/ | agent OBJECT |
| scenarios manifest, cli, tests, docs, task manifest ledger | scenarios/, cli/, tests/, docs/ | agent INTEGRATION (last) |

CORE notes (2026-10-12, additive): representations in `construction/` expose the engine.task.Task interface by delegation, so
`engine.task.optimize/measure` run on them unchanged (`optimization.cmaes.optimize_task`); programs supply the reference task
through `demand(scenario) -> (task, demand)` (worked example P41). Variable horizon = `construction.base.bind_horizon(H)` (binds
`horizon=` on `throw.rollout` for the call; knots sized by `Representation.nk()`). `runner.check(pid, seed)` is the one allowed
integration check (plant + ONE prior-only rollout + evaluate + validity, one line). `runner.program_()` loads families defensively:
a family package that raises ImportError mid-edit is skipped and recorded in `runner.IMPORT_ERRORS` (registry.load_all only catches
ModuleNotFoundError). Validity policies per family live in `physics/validity.py` (`policy_for(family)`); disturbances are applied by
`physics.disturbance.wrap(ctrl_fn, dicts, nT)` (keys: kind, t0, t1, vec, body[, local]). Embodiment capabilities are detected from the
model (`embodiment.probe`): G1 therefore reports WRIST_3DOF and TWO_HANDS (both exist in the model; the throw driven set simply does not
drive them) and no BODY_COLLISION; G1H/H1 report BODY_COLLISION.

## Hard rules for every agent
1. Build phase: no optimisation campaigns. ALLOWED integration checks: MjSpec compile of a world, plant build, ONE tracked rollout
   (prior only, no search) per program to prove the task evaluates and the gates fire; log the result in the program's docstring as
   "integration check: <date> <one line>". Never mark EXECUTED/VALIDATED. Never claim performance.
2. Never write into `results/construct*` or `results/reference_g1t_3` (live runs). Scratch under `results/md_build/`.
3. Do not edit `throw.py`, `tasks/throw.py`, `tasks/effect.py`, `tasks/impact.py`, `engine/*` except ADDITIVE hooks; prefer wrapping.
4. Imports of `movement_discovery.tasks.*` must be MuJoCo-free at module import (MuJoCo only inside methods).
5. Known gotchas: the MJX G1 body geoms carry NO collision bits (impact scenes add an effector sphere collider; body-collision tasks
   must enable geoms explicitly and say so); `plant.static_certificate` fails spuriously with FRICTION_INFEASIBLE (use
   `throw._cert_ok`); a free object in the plant's model breaks the certificate LP (build references on the bare robot as
   `tasks/impact.py` does); one-foot support needs the hold schedule (`S["hold_sched"]`); the rollout horizon (`throw.HOR` 0.8 s)
   and knot count (`throw.NK` 10) are module constants: representations that need longer horizons must pass `horizon=` to
   `throw.rollout` and size their knots accordingly; budget tiers: 2,400 evals = feasibility screen, 38,400 = emergence tier.
6. Capability contract: a program declares `requires`; `embodiment.adapter.resolve(robot, program)` returns the EmbodimentSpec or
   raises `UnsupportedCapability` with the missing items. No silent approximation (no weld presented as a grasp).
7. A program counts as SOURCE_IMPLEMENTED only with: real objective, suitable world, scenario sampling, outcome + validity,
   strategy_space, observe hooks, serialize, documented requirements. Distinct programs differ in physics, not parameters.
8. One file per program (`tasks/<family>/p<NN>_<slug>.py`), family `__init__.py` imports them. Keep files under ~200 lines.

CORE round 2 (2026-10-12, additive): base-level effects: a demand with effector "pelvis" | "com" | "base" makes every representation
swap a plain EffectTask for `construction.base_effect.BaseEffectTask` (value = pelvis displacement/velocity on the direction; plant from
demand["scene"], demand["initial_posture"] (qpos), demand["start_z"]; body-derived option = engine.strategy.ascent_prior on the COM).
ContactSchedule maps the state across phase plants by joint name (`construction.state_map`, also for compose chains over bare vs
world plants) and carries demand["held"] objects (engine.world weld / finger conventions; a declared-held object starts in the hand:
LABEL held_start_abstraction). Any engine.task.Task (JumpTask, StandTask, ...) is delegated to as-is by the torque/servo
representations. demand["initial_state"]=(qpos, qvel) starts a rollout there (core.handoff, hold="keep" by default). Raised terrain:
`physics.settle.settle_on_terrain(S, dz)` (runner passes world.start_z_offset as demand["start_z"], not for posed starts).
Rollout hooks (`physics.hooks.world_hooks`: mocap, objects' qvel0 at the first call, wrenches) are chained by the runner in front of
the task controller; tasks whose rollout never calls ctrl_fn (StandTask over balance.simulate) do not receive them (the check line
says so). Energy: `physics.validity.rejudge_energy_closure(rec, W_ext)` (LABEL energy_rejudged) and `strip_object_rest` (rest on
robot dofs when objects are launched) are applied by runner.evaluate before the program's evaluate. The PROGRAM's validity is kept;
the family policy report goes to measures["policy_validity"]. core.registry.load_all now records import errors in
registry.IMPORT_ERRORS (shared by runner.IMPORT_ERRORS) instead of raising.

CONSOLIDATION (2026-10-12, additive): the demand shape is `core.contracts.Plan` (Steps = reference task + demand + held + event +
optional representation / world / z; `missing` names absent bridges); `TaskProgram.plan(scenario)` coerces the legacy pair. The runner
owns stepping (`runner.run_sequence`: state_map handoffs across plants, compose's freeze/settle, no adaptation) and forwards the scenario's
capacity perturbations (`embodiment.capacity`). One effector-collider helper (`world.colliders`), one scene builder (`world.build`), one
reason -> flag table (`physics.validity._FLAG` / `classify`), one disturbance applier (`physics.disturbance.apply_power`). Family helpers
that duplicated these are gone (`force_interaction/_local.py`, `_base.run_steps / prior_rollout`, `aerial.prior_rollout`,
`projection.prior_params`, `_catch.apply_disturbance`, locomotion's world dict fallbacks). docs/INTEGRATION_NOTES.md keeps the ledger.

CORE round 3 (2026-10-13, additive): BRACE representations "torque_knots+brace_prior" / "servo_knots+brace_prior" (construction/brace.py):
reference = stance -> brace (priors/brace: COM over the feet, limb on the contact point, sagittal mirrored legs, torque/tipping/friction
caps, hold-checked by the plant's own settle) over t_w = half the horizon, then a constant direction field (no reversal) to the horizon;
the brace's settled hold torques are scheduled in (EffectTask prep_qpos mechanism) and, in torque mode, the brace statics tau_ff =
Jc^T (f_push d) (f_push = demand["f_push"] or half the capacity) ramp in after t_w scaled by amp. Contact point = demand["contact_point"],
else the near face point closest to the effector's rest pose (box) / the near surface (ball) / target_world (servo). A demand key
prior="brace" selects it inside any torque/servo representation. Prior-only P58: 0.10 s contact at 239 N peak, box moved 5 cm, standing
(the wind-up slap: 30-40 ms at 1.3-1.6 kN). Multi-step Plans: runner.run(execute=True) now searches SEQUENTIALLY per step
(optimization/sequence.py: budgets = total x weights, each step from the best previous end state, run_sequence(step_fn=...)), one
ArchiveEntry per step ("<scenario>#s<i>") plus the sequence entry whose provenance lists them; robust two-dt measure is NOT applied
inside sequence searches.
