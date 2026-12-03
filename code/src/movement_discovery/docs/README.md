# movement_discovery — platform README (build phase, 2026-10-12)

## What it is
A movement-construction platform: a *body* (embodiment), a *physical objective* (task program), a *world* and a *support/validity
contract* go in; a search over a construction representation produces a technique; the archive keeps it with its provenance.
No movement is ever authored and no demonstration data is used (see `tests/test_no_demonstration_data.py`). The reference
implementation (`src/throw.py`, `src/tasks/effect.py`, `src/tasks/impact.py`, `src/engine/*`) is wrapped, never refactored
(HANDOFF_2026-10-12.md §3 for what it does and why).

## The principle
Engineer the problems (tasks, worlds, validity gates) and the search machinery; never the solutions. Preparation that is DERIVED
from a constraint (a support contract that forces a weight shift, a certificate that forces a flat foot) is allowed; authored
phase sequences, prescribed recruitment and technique screening are forbidden (`ARCHITECTURE.md`, rule 1).

## Layer map
| layer | package | what it holds |
|---|---|---|
| contracts, registry | `core/` | `TaskProgram`, `Scenario`, `WorldSpec`, `GoalSpec`, `Candidate`, `Outcome`, `ValidityReport`, `ArchiveEntry`; `registry.manifest()` |
| embodiment | `embodiment/` | capabilities DETECTED from the model (`probe`), `resolve(robot, program)` → `EmbodimentSpec` or `UnsupportedCapability`; capacity helpers (`torque_scale`, `human_rom`, `scaled_ranges`) |
| construction | `construction/` | representations exposing the engine Task interface by delegation: `torque_knots+tracked_prior`, `torque_knots`, `servo_knots`, `contact_schedule+knots`; `bind_horizon` |
| optimization | `optimization/` | `cmaes`, `random`, `sobol`, `cross_entropy`; `TaskObjective` (robust two-timestep); tiers SCREEN 2,400 / EMERGENCE 38,400 |
| physics | `physics/` | validity policies per family, disturbance wrenches, event detection, settle on terrain, world hooks |
| telemetry | `telemetry/` | per-step observer, behaviour descriptors (descriptive only), `engine.emergence` summary |
| archive | `archive/` | JSONL entries + pickled references + compressed traces; warm-start retrieval (optional) |
| world | `world/` | terrain / objects / mechanisms / obstacles / disturbances factories → `build(spec, robot)` MJCF (cached) |
| programs | `tasks/<family>/pNN_*.py` | 96 programs, 12 families × 8; one file each; `_local.py`-style helpers per family |
| runner | `runner.py` | `assemble` (one representation per Plan step) → `check` (ONE prior-only rollout, sequences through `run_sequence`) → `run(execute=False)` plan / `run(execute=True)` campaign (single-step Plans) |
| scenarios | `scenarios/` | deterministic bank (`manifest.jsonl`, 862 rows, status `defined`), JSON schemas |
| cli, tests, docs | `cli/`, `tests/`, `docs/` | argparse CLI; pytest suite (written, not executed); this documentation |

## How to add a program
1. Create `tasks/<family>/pNN_<slug>.py` (< ~200 lines), MuJoCo-free at import; import it from the family `__init__.py`.
2. Subclass `TaskProgram` (or the family base in `_local.py`), decorate with `@register`, set `id`, `family`, `title`, `requires`
   (capabilities), `status`, `distinct_from` (one sentence: why it is a different physical problem, not a parameter change).
3. Implement `world(scenario) -> WorldSpec`, `sample_scenario(seed, **overrides) -> Scenario` (deterministic in `seed`; overrides
   applied last; `robot` arrives as an override), `goal`, `evaluate(rec, scenario) -> Outcome`, `validity`, `observe`, `strategy_space`.
4. Implement `demand(scenario)`: the bridge to the construction, returning a `core.contracts.Plan` (steps = reference task + demand +
   event; `missing` names any sub-goal without a bridge) or, for a single step, the legacy `(reference task, demand dict)` pair
   (worked example `tasks/projection/p41_*.py`; multi-step examples `tasks/payload/p66_*.py`, `tasks/compound/p90_*.py`).
5. Run the allowed integration check (below), paste its one line into the module docstring as `integration check: <date> <line>`,
   and set the status honestly (SOURCE_IMPLEMENTED needs rule 7 of `ARCHITECTURE.md`; INTEGRATED after the check).
6. `python -m movement_discovery.cli scenarios all --write` then `python -m movement_discovery.cli manifest`.

## How to run a check (from `run2/src`, python `~/venvs/wave2-neuron/bin/python`)
```
python -m movement_discovery.cli list [--family balance]
python -m movement_discovery.cli inspect P17_impulse_recovery [--robots]
python -m movement_discovery.cli check P41_max_release_speed --seed 0          # plant + ONE prior-only rollout, one line (~25 s)
python -m movement_discovery.cli run P41_max_release_speed 0 --budget screen   # PLAN only; add --execute to search
```
`check` is the only execution the build phase allows per program. It never marks anything EXECUTED.

## Status ladder
`DESIGNED → SCAFFOLDED → SOURCE_IMPLEMENTED → INTEGRATED → EXECUTED → VALIDATED` (`core/contracts.py`). Scenarios in the bank carry
`defined` (below DESIGNED: a configuration, never assembled). Current programs: 64 source_implemented, 26 integrated, 6 scaffolded,
0 executed, 0 validated (`MANIFEST.md`).

## Budget tiers
SCREEN = 2,400 evaluations (150 CMA iterations × 16: feasibility; solutions are shoulder-owned at this budget), EMERGENCE = 38,400
(2,400 × 16: the g1t_3 budget, 2.5–3 h per run on 16 cores; the whole-body organisation appears here). `--budget screen|emergence|<int>`.
