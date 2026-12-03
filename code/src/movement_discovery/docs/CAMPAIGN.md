# Campaign driver (`movement_discovery.campaign`, agent CAMPAIGN, 2026-10-13)

A resumable, crash-tolerant driver for the four execution phases over the scenario bank. Nothing in it authors a movement or
filters a technique: it claims jobs, calls `runner.run(..., execute=True)` in a subprocess, judges validity, and reports.
All commands from `run2/src` with `~/venvs/wave2-neuron/bin/python`; results under `results/md_campaign/` (never `results/construct*`).

```
python -m movement_discovery.campaign plan <phase> [--replace] [--programs P41_max_release_speed,...]
python -m movement_discovery.campaign run <phase> --workers 14 --max-hours 8 [--wall-cap-min M]
python -m movement_discovery.campaign status [<phase>]
python -m movement_discovery.campaign report <phase>          # -> results/md_campaign/<phase>/REPORT.md
python -m movement_discovery.campaign ledger                  # -> results/md_campaign/LEDGER.md (append-only)
```

## Phases (`campaign/phases.py`)
| phase | jobs | budget | input |
|---|---|---|---|
| `screen` | every program x nominal scenario (recipe `seed`, seed 0, G1 if it resolves) x optimizer seeds {0, 1} x `strategy_space()[0]` | 2,400 | the bank |
| `breadth` | every manifest scenario (all robots, factorial and capacity rows) of every SCREEN passer, seed 0 | 2,400 | `screen/*.json` |
| `emergence` | every SCREEN passer, nominal scenario, seeds {0, 1, 2} | 38,400 | `screen/*.json` |
| `counterfactual` | every EMERGENCE passer x arms {`tau_arm_0.5`, `tau_legs_0.5`, `human_rom`, `mirror`}, seed 0 | 38,400 | `emergence/*.json` |

A program passes a phase when ANY of its jobs passed; the per-seed detail stays in the result files. Phase inputs are read from
disk, so `plan <phase>` can be re-run at any time: existing jobs keep their state (merge), new ones are added, jobs no longer
generated stay recorded (`--replace` rebuilds from scratch).

Multi-step Plans (12 programs: P59 P62 P64 P65-P69 P72 P90 P95 P96) run through CORE's `optimization.sequence.search_sequence`
(detected by `phases.plan_search_available()`: the module imports and `runner.run` calls it); they were skipped before it landed and
`plan screen --append-skipped` requeued them on the live queue (2026-10-13). The sequence search replays at ONE timestep, so their
PASS = valid at that dt AND achieved, tagged `SINGLE_DT_ONLY(sequence)` (`valid_both_dt` = null). P93 has no
executable step (Plan.missing) and is skipped with that reason. Programs whose Plan has `missing` sub-goals but an executable step
(P89, P91, P92, P95) run their executable step; the `MISSING:` reasons are recorded in the result and the report, never a silent pass.

Counterfactual arms ride on the scenario (`embodiment.capacity` forwards `tau_scale` / `jnt_ranges` into every Plan step's demand):
`tau_arm_0.5` = `torque_scale(shoulder=.5, elbow=.5, wrist=.5)`, `tau_legs_0.5` = `torque_scale(legs=.5)`, `human_rom` =
`adapter.HUMAN_SHOULDER` (left-mirrored when the scenario's site is a left palm), `mirror` = left<->right of the scenario's lateral
parameters (`support`, `site`, `az`, `direction[1]`, `dir`, `offset`; `Jvec` / `F` recomputed). The result records which capacity keys
each step's task consumed (`capacity`), so an inert perturbation is visible. A program with no lateral parameter gets `mirror` skipped:
mirroring the driven set (`embodiment.mirror_driven`) needs a scenario -> `demand["driven"]` bridge the runner does not offer.

## Queue (`campaign/queue.py`)
`results/md_campaign/<phase>/queue.jsonl`, one JSON job per line; states `queued | running | done | failed | skipped`. Every state
change rewrites the file under an `fcntl` lock on `queue.lock` (temp + rename), so the claim is atomic across drivers and a kill
leaves a consistent file. `run` starts with `recover`: running jobs whose pid is gone (or over the wall cap) go back to `queued`,
`failed` after `MAX_ATTEMPTS` (2) launches. Job id = `<scenario id>_<rep>_<tier>_s<seed>[_<arm>]`, rep in {tkp, tk, sk, csk}.

`plan <phase> --requeue-failed` (live-safe): failed jobs whose result/log carries a Python exception go back to `queued` (attempts reset) and
their files are renamed `<job>.failed-<n>.json/.log` (kept for the record, excluded from results); wall-cap / process-gone failures stay
unless `--include-wallcap` is given (then WALL_CLOCK_CAP failures are requeued too, e.g. after the cap rule changed).

`plan <phase> --append --representation R --programs P57,P58,...` (live-safe): appends jobs for one named representation (nominal
scenario, the phase's seeds/budget, ids suffixed with the representation tag, e.g. `tkb` / `skb` for the brace priors CORE lists LAST in
strategy_space) without touching existing jobs; a program that does not list R is skipped with the reason. Screen 2026-10-13: appended
`torque_knots+brace_prior` on P57 P58 P59 P60 P62 P63 P64 and `servo_knots+brace_prior` on P65-P68.

## Worker (`campaign/worker.py`)
One `nice -n 10` subprocess per job (`python -m movement_discovery.campaign _exec <phase> <job>`; OMP/MKL threads 1), stdout+stderr to
`<phase>/<job>.log`, result to `<phase>/<job>.json` (job fields, runner plan fields, `outcome` {value, achieved, measures, validity},
`mechanics` (engine.emergence summary), `measured` {ok_all, meas per dt}, descriptors, events, candidate id, `pass`, `reasons`,
`valid_both_dt`, `secs`). The runner's archive entry goes to `<phase>/archive/entries.jsonl` (+ refs / traces). Worker cap =
`--workers` clamped to `cpu_count - 1`; per-job wall-clock cap computed at launch by `worker.job_cap_s`: tier base (90 min screen, 480
emergence; `--wall-cap-min` overrides the base) x 4 for multi-step Plans or servo representations (360 / 1920 min), x 1 for single-step
torque jobs. The rule is code, read once per driver process: changing it needs a driver restart (a running driver keeps its old caps);
`--max-hours` stops claiming and lets running jobs finish. SIGINT/SIGTERM terminate the children and requeue their jobs.

## Rules (`campaign/rules.py`)
PASS = every timestep measure valid with violation 0 (the robust 1 ms / 0.5 ms replay) AND the program's `achieved` flag; otherwise the
reasons are recorded as `dt<dt>:<GATE>`, `eval:<reason>`, `NOT_ACHIEVED`, `MISSING:<goal>`, `ERROR:<exception>`. Regime labels
(velocity_from_stance, one_foot, sustained_force, receiving, stepping_base, non_standing_start, aerial, compound) come from a table
keyed by program number and are descriptive, for the report's grouping only.

## Smoke (hidden)
`run <phase> --budget-override N --limit K` runs K jobs at N evaluations under `results/md_campaign/_smoke/<phase>/` (its own queue;
the real phase directory is untouched); `report <phase> --smoke` reports it; the ledger excludes override rows.
2026-10-13 integration check: `plan screen` = 192 jobs (166 queued, 26 skipped); `run screen --workers 2 --budget-override 32 --limit 4`
ran P09 s0/s1 and P10 s0/s1 (65 s each, NOT_LANDED at both dt, pass False) and `report screen --smoke` wrote the table.

## What the runner lacks (recorded, not worked around)
- a two-timestep robust measure for multi-step Plans (sequence results are single-dt; see rules.judge);
- a scenario -> `demand["driven"]` bridge for the driven-set mirror arm;
- `runner.run` returns `measured` with the task's demand and per-dt `extra` (final states, 13 KB per result after stripping traces).
