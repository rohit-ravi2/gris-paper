# NEXT SESSION — beginning controlled execution (written 2026-10-12, nothing below has been run)

All commands from `~/projects/movement-law/run2/src` with `~/venvs/wave2-neuron/bin/python`. CPU is shared: run one tier at a time,
`nice -n 10`, and `notify` at start / milestones / end.

## 0. Preconditions (5 min, no simulation)
```
python -m movement_discovery.cli list                      # 96 programs, no IMPORT ERRORS on stderr
python -m movement_discovery.cli manifest                  # refresh MANIFEST.* (probes G1/G1H/H1 models)
pytest movement_discovery/tests -q                         # MuJoCo-free + model-probe tests (byte-compiled only, NOT yet run: expect to fix test assumptions first)
pytest movement_discovery/tests -q --run-execution -k backcompat   # the 15.95 m/s regression through EffectTask (~2 min)
```

## 1. Screen tier (2,400 evals; ~10–15 min per run on 16 cores)
Start with the programs whose `demand()` is `(task, dict)` and whose integration check produced a valid-or-gated record
(`MANIFEST.md`, column "integration check"); one seed each, `torque_knots+tracked_prior` where the program lists it first:
```
for pid in P41_max_release_speed P49_stationary_object_impact P09_max_vertical P17_impulse_recovery P33_static_target_contact P60_open_articulated_door; do
  nice -n 10 python -m movement_discovery.cli run $pid 0 --budget screen --execute | tee -a ../results/md_build/screen_tier.log
done
```
Each run writes an `ArchiveEntry` to `results/md_build/archive/entries.jsonl` (program status is NOT changed by the runner; promote
by hand to EXECUTED only with the robust two-timestep measure `ok_all` true). Inspect with
`python -m movement_discovery.cli replay <candidate id> [--rollout]`.

Then the scenario bank: `python -m movement_discovery.cli scenarios P41_max_release_speed` lists its 18 rows; `runner.run` accepts a
row's `params` as the scenario (`dict(params, seed=...)`), so a factorial sweep is a loop over `scenarios.manifest.rows_for(pid)`.

## 2. Emergence tier (38,400 evals; 2.5–3 h each)
Only for programs that passed the screen (valid at 1 and 0.5 ms, above the floor), 3 seeds, G1 first:
```
nice -n 10 python -m movement_discovery.cli run P41_max_release_speed 0 --budget emergence --execute
```
Compare to HANDOFF §4 (throw 21–23 m/s at this budget; shoulder-owned at the screen tier). Descriptors (`telemetry.descriptors`)
and `archive.best_per_cell` give the diversity map; nothing in them filters a technique.

## 3. What is unexecuted / blocked (do these before the tiers that need them)
- Every program's `demand()` is a Plan (or the legacy pair) and `runner.check` runs multi-step Plans through `runner.run_sequence`
  (checked: P90, P60, P66, P70, P79, P33, P34). `runner.run --execute` searches SINGLE-step Plans only: the search over a sequence
  (per-step adaptation at the handoff) is the missing asset for the 14 multi-step programs; P93 and P95's carry step stay `missing`.
- Capacity scenarios (48 rows, `recipe == "capacity"`) are wired: `runner.assemble` forwards `tau_scale` / `jnt_ranges`; run them as
  `runner.run(pid, dict(row["params"], seed=row["seed"]), ...)` from `scenarios.manifest.rows_for(pid)` (P41 verified, one rollout).
- H1: 54 programs refuse (no foot sites, no waist pitch); a foot site on the H1 model (HANDOFF §7.3) unblocks ~45 of them.
- `contact_schedule+knots` on a base-level effect: 25 BODY programs (locomotion, negotiation, P20, P24) hand an EffectTask with
  `effector="pelvis"` to the representation; `base_effect.BaseEffectTask` exists but the chained-segment rollout has only the
  integration checks behind it (see those programs' docstrings before a screen run).
- The pytest suite has never been executed; run it first and fix assumptions, not code under other agents' ownership.
