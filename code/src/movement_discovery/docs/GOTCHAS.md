# GOTCHAS (consolidated from ARCHITECTURE.md and the agents' docstrings, 2026-10-12)

## Simulator / models
- The MJX G1 body geoms carry NO collision bits: floor contact is through explicit pairs (feet; pelvis/torso/thighs/shins/hands/head
  for posture starts). Impact / force / interception scenes add a 4 cm EFFECTOR SPHERE at the palm or foot site (`tasks/impact.py`,
  `world.colliders.scene`); programs must say so. G1H / H1 collide by contype (`embodiment.probe` → BODY_COLLISION).
- G1 reports WRIST_3DOF and TWO_HANDS because the model has them; the throw's driven set simply does not drive them.
- H1 has no foot sites (`left_foot`/`right_foot`) and no waist pitch: 54 programs refuse on H1 (`MANIFEST.md`). Never approximate.
- `plant.static_certificate` fails spuriously with FRICTION_INFEASIBLE; use `throw._cert_ok` (support margin ≥ 2 cm accepted).
- A free object inside the plant's model breaks the certificate LP: build references on the bare robot (`tasks/impact.py`).
- One-foot support needs the hold schedule `S["hold_sched"]` (without it the support knee buckles).
- Horizon `throw.HOR` (0.8 s) and knot count `throw.NK` (10) are module constants: longer horizons go through
  `construction.base.bind_horizon(H)` (binds `horizon=` on `throw.rollout` for the call; knots sized by `Representation.nk()`).
- World scenes are cached as `scene_md_<robot>_<spec hash>_<base6>v<VERSION>.xml` next to the robot assets; bump `world/build.VERSION`
  when contact logic changes or a stale scene is reused.
- Raised terrain under the start: the plant's settle puts the lowest foot on the floor plane; `world.start_z_offset(spec)` must be
  re-added (`runner.assemble` passes `demand["start_z"]`; `physics.settle.settle_on_terrain`). `StandTask` (balance) raises
  NotImplementedError on raised starts (beam / platform) until a terrain-aware settle exists.
- Posture starts (seated / kneeling / prone / supine) are INITIAL CONDITIONS solved from the seat height; NONFOOT_CONTACT is not a
  violation there (`physics.validity.POLICIES["posture"]`).

## Representations and demand
- `demand["effector"] in ("pelvis","com","base")` swaps a plain EffectTask for `construction.base_effect.BaseEffectTask`.
- `demand["initial_state"] = (qpos, qvel)` starts the rollout there (`engine.core.handoff`; hold torques recomputed).
- `TorqueKnotsTrackedPrior` is NATIVE only for the EffectTask family (`one_foot_hold` attribute); JumpTask / StandTask / ReachTask
  are delegated to as-is (their own `n_params`, `unpack`, `controller`); `z0` = zeros with a trailing tscale → 1.0.
- `tscale_range` default (0.57, 1.17) in the representation; the kick relies on (0.9, 1.45) + omega 40 (HANDOFF §6).
- The capacity counterfactuals (`scenario.params["tau_scale"]` / `["jnt_ranges"]`) are forwarded by `runner.assemble` into every Plan
  step's demand (`embodiment.capacity`); the check line reports `capacity {...}` with who consumes them (EffectTask natively; the
  frozen ImpactTask plant ignores `jnt_ranges`, the runner applies them after the settle: LABEL `jnt_ranges_applied=runner`).
- `demand()` returns a `core.contracts.Plan` or the legacy `(task, dict)` pair; `program.plan(scenario)` always yields a Plan and
  `runner.assemble` / `check` / `run` consume Plans (multi-step ones through `runner.run_sequence`). A Plan with no steps raises
  `runner.NotExecutable` naming its missing assets. Sequence records carry `steps`, `trace_q` (list of (t, qpos)) and `trace=None`.
- A chained `ContactSchedule` step inside a sequence receives the handed-off state as `demand["initial_state"]` (it builds its own phase
  plants), every other task through `engine.core.handoff` on its plant.

## Validity and energy
- The PROGRAM owns validity; the family policy (`physics.validity.policy_for`) is attached as `measures["policy_validity"]` for comparison.
- Phase-prefixed reasons (`P2:STANCE_LOST`) are stripped before policy matching.
- `throw.rollout`'s energy gate credits ACTUATOR work only: an external disturbance is an "unexplained" residual by construction;
  `physics.disturbance.apply_power` returns the wrenches' power so a task can integrate W_ext (interception does), and
  `runner.evaluate` re-judges the closure with the telemetry's disturbance work (LABEL energy_rejudged).
- `runner.check` prints `(ctrl_fn not called by the task: hooks NOT applied)` when a task ignores `ctrl_fn`: world hooks (mocap
  obstacles, object initial velocities, wrenches) did not reach that rollout.
- `START_NOT_AT_REST` is expected mid-sequence (locomotion / posture policies allow it; stationary ones do not).

## Process
- Build phase: no optimisation campaigns; ONE prior-only rollout per program (`runner.check`); never mark EXECUTED / VALIDATED.
- Never write under `results/construct*` or `results/reference_g1t_3`; scratch is `results/md_build/`; the archive default root is
  `results/md_build/archive`.
- Do not edit `throw.py`, `tasks/throw.py`, `tasks/effect.py`, `tasks/impact.py`, `engine/*` except additive hooks.
- `runner.program_` loads families defensively: a family mid-edit lands in `runner.IMPORT_ERRORS` instead of hiding the others.
- CPU is shared with the live construct runs: `nice -n 10` the checks; a `check` is ~25 s (P41) to ~35 s (compound).
- `pkill -f <pattern>` inside a compound shell line kills the line itself when the pattern appears elsewhere in it.
- Scenario ids are `<program>_<robot>_<12-hex params hash>`; a program whose `sample_scenario` ignores the seed yields ONE row per robot
  (P09, P28–P30), so the bank count is a real count of distinct configurations.
