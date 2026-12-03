# Bodies-lane preregs P-B1, P-B3, P-B4: dated amendment and FREEZE (2026-11-23, ~15:45 EST)

Amends the drafts in `/workspace/robotics-orchestrator/BODIES_PREREG_DRAFTS_20261123.md` (box) per Rohit's decisions of
2026-11-23 15:27 EST (relayed by Speculative Ideas): (1) LEAP pad direction approved -> landed as disclosed adaptation A9 in
commit 413639b4 (spec `end_effectors.hand.tip_axis`, `adapters/hands.py` dispatcher; undeclared hands bit-identical, tested);
(2) GO for P-B1, P-B3 (Allegro), P-B4 (PORT-1 Go2 and hand pieces); **P-B2 (gait search) NOT approved - not run**;
(3) **PORT-1 graded hand = LEAP** (Shadow is a reported, ungraded secondary). Frozen by the sha256 of this file, recorded in
`BODIES_BUILD_LOG.md` before any pilot. Any later change is a further dated amendment committed before the data it affects.
Code under test is the commit that adds this file (graded runners `tests/bodies/graded/*.py`, `adapters/graded.py`,
`smoke.episode(seed=, pert=)`).

What the author had seen before writing this: the S5 smoke (1 s, no seeds, no perturbations: 44/44 numerics, 42/44 expect met;
misses berkeley_humanoid, toddlerbot_2xc; H1/N1 weak stands still moving at 1 s), the Allegro z=0 cube2 smoke (0.5 ms ok, 1 ms
dropped), the LEAP pad-profile NaN (pre-A9) and the A9 pad points; a failed build probe of the G1 WBC hold path on Go2 (below).
No P-B1 perturbation, Q push, Allegro search or LEAP rollout had been run.

## Shared ops
- Machine rohit-pc; every process via `tests/bodies/run_capped.sh` (finite MemoryMax, MemorySwapMax 0, refuses below
  max(10 GB, cap+4 GB) MemAvailable). CPUQuota = cores used. My lane uses at most 5 cores at once and launches only with
  1-min loadavg < 11 (16 cores; the A/Bs keep priority, never touched). No foreign/Claude job is touched; the
  empirical_scheduler lock is never taken.
- Order: P-B1 pilot -> P-B1 graded (2 shards, 1 core each) ; in parallel, hands on <= 3 workers: Allegro pilot -> Allegro
  cube2/cube3/pen ; then Q pilot -> Q ; LEAP pilot -> (only if the pilot passes) LEAP H cell ; Shadow secondary last.
- Pilot pass (all stages) = rc 0, finite numerics, peak RSS < 80 % of the cap, outputs written. A pilot's physical outcome
  is reported, not required. Pilot outputs are never graded.
- Any non-zero exit / cap kill / exception row: STOP that stage, diagnose, record; no retry, no resume, no reuse of the folder.
- Interpreters: P-B1 and Q: `/home/rohit/projects/movement-law/v101/.venv` (the S5 smoke env). Hands: the H5b venv
  `/home/rohit/venvs/wave2-neuron` (on which the Shadow port is bit-identical to legacy H5b). Env H2_SEED=0, H5_CLOSE=h2,
  H5_COUPLE=equal (the H5b defaults).
- Results go to `tests/bodies/graded/<stage>/` and are reported exactly, failures included.

## P-B1 multi-body hold/stand (44 bodies)
- Controller `adapters.control.Hold` with WN 25, WP 4, WA 12 (INVENTED, identical for every body, frozen as committed).
- Grid: every body in `spec/bodies/*/body.yaml` x seeds 0-4 (start offset 1e-9*(1+seed) on every robot hinge/slide qpos)
  x dt {1 ms, 0.5 ms} x T = 5 s x conditions: nominal; P1 mass x1.10 and x0.90 (every robot body, inertia scaled with it);
  P3 sliding friction 0.6 on every geom; P2 (legged and wheeled only) push 0.5 x robot weight for 0.1 s at t = 1.0 s on the
  root body, world +y. 2000 episodes.
- Pass (per episode): the spec's `smoke.expect` predicate (`smoke.expect_met`, unchanged). A (body, condition) passes iff
  10/10 (5 seeds x 2 dt). A body is **hold-certified** iff every condition that applies to it passes.
- Graded outputs: hold-certified count per category and overall; per-condition pass counts; every failing row listed.
- Predictions (written now): nominal 40/44 (fail berkeley_humanoid, toddlerbot_2xc; H1 and N1 fail at 5 s, 50 % each);
  P1 and P3 same as nominal; P2: every humanoid/biped with expect=stand fails; quadrupeds Go1/Go2/A1/ANYmal pass 60 %;
  wheeled roll_still bodies fail P2 (root_disp > 5 cm). Hold-certified overall 30 +/- 4.

## P-B3 H5b on Allegro (wonik_allegro_right, rated_torque 0.70 N m DECLARED)
- The frozen H5b construction, unchanged (A1-A3 as in H5b; A9 does not apply: Allegro declares no tip axis).
- Objects cube2, cube3, pen; each: `SH.predict` -> `SH.search(iters=30, seed=1, pop 12, sigma 0.5, T1/T2 at 1 ms, stop
  at the first ok after it 5)` -> `SH.validate` (fresh plants, seeds 0-2, nominal + P1-P4 + V1-V3, 1 and 0.5 ms).
- Graded per object: the H5b `robust` rule (nominal 3/3, P >= 9/12, V >= 7/9 with both dt per row) and the pooled counts.
- Predictions: cube2 robust 35 %; cube3 robust 25 %; pen not robust (85 %).
- Workers 3 (amends the H5b default 4; Pool size does not change results: each rollout is a fresh plant).

## P-B4 PORT-1 pieces (amends the PORT-1 draft for this lane; D1 TG-1 and D4 remain open -> torque reported, not graded)
- **Q (Go2, unitree_go2).** Controller: the spec-derived `adapters.control.Hold`. DEVIATION, chosen before any Q run:
  PORT-1 names the G1 hold path (`wbc.run.rollout(stepper=None)`); a build probe on 2026-11-23 15:30 EST showed it cannot
  be built from a body spec (balance_law/robot_bound require a legacy robot spec file and `BI.ROBOTS` entry; logged in
  `BODIES_BUILD_LOG.md`), and porting it is outside this lane. So this Q result is "Go2 under the spec-derived joint hold",
  not "Go2 under the G1 construction". 10 graded runs = push directions 0/90/180/270/45 deg (base frame) x dt {1, 0.5 ms},
  seed 0, 0.5 BW x 0.1 s at t = 0.5 s on the base, horizon 2.5 s (G1 push prereg t_push_s / horizon_s). Lower rung 0.25 BW,
  same 10, reported never graded. Pass rule: PORT-1 Q verbatim (wbc.run TH: no non-foot robot-world contact > 5 N, COM >=
  0.55 h0, up >= 0.5 throughout; last 0.4 s mean |v_COM| < 0.20 m/s, |w| < 0.6 rad/s, up >= 0.90, COM >= 0.75 h0) + no
  foot out of contact > 50 ms. Certified iff 10/10; C per PORT-1 section 4. Label at best B (manual change: the controller
  substitution). Prediction: certified 35 %; lower rung 10/10 60 %; likeliest failure FOOT_LIFT.
- **H (graded hand = LEAP, leap_hand_right, rated 0.28325 N m CITED handlaw).** Runs ONLY after A9 (landed) and a passing
  LEAP pilot (one rollout, cube2, z = 0, 1 ms). Object cube2 (pinch-and-lift). Search as P-B3 (on T1/T2, disjoint from the
  certificate offsets); then `SH.validate`. **Certificate = 10 runs: seed 0 x {nominal, P1, P2, P3, P4} x {1, 0.5 ms}**, H5b
  gates + mounted rule; certified iff 10/10. The rest of the validation (seeds 1-2, V1-V3) reported, not graded. Manual
  changes: A9 (1; chosen after seeing the pad-profile NaN precondition, before any LEAP rollout); A1-A3 counted as shared
  mounted-hand infrastructure (identical code for every hand, no per-hand constants). Label at best B. Prediction:
  certified 30 % (PORT-1 E1); likeliest failure slip >= 5 mm or dropped at 1 ms.
- **Shadow secondary (ungraded).** The legacy H5b cube2 z_A replayed through the port (`SH.validate`, committed plans),
  48 rows compared ok-for-ok with the recorded `validation_h2_zA.json`. Prediction: 48/48 equal.

## Amendment 2 (2026-11-23 15:50 EST, before any P-B1 graded data is used)
- P-B1 graded stage `tests/bodies/graded/PB1/graded/` was OOM-killed at its 2 GB cap in both shards (systemd 'oom-kill',
  15:40:54 / 15:41:42 EST) inside apptronik_apollo. Diagnosis (capped probe, rohit-pc `/home/rohit/scratch/robot-bodies/probes/apollo_mem*.log`):
  one apollo model load is ~0.5 GB RSS and RSS grows 30-80 MB per further in-process episode; gc.collect() does not release it.
- Fix (infrastructure only, no effect on any episode: each episode already compiles a fresh model): every (body, condition)
  block of 10 episodes runs in a fresh child process; cap 4 GB per shard. The killed stage folder is kept as is; its 195
  rows are NOT used. The graded stage is rerun from scratch in `tests/bodies/graded/PB1/graded2/`. Nothing else changes.
- Hand pilots (both rc 0, peak RSS 0.53 / 0.71 GB of 3 GB): pilot pass. Their physical outcomes (reported, not required):
  Allegro z=0 cube2 1 ms dropped (lift 4 mm); LEAP z=0 cube2 1 ms dropped (slip 87 mm, contacts if_ds+th_ds at lift).
- P-B1 pilot and Q pilot: rc 0, peak RSS 0.36 / 0.26 GB: pilot pass. Q pilot (90 deg, 0.5 BW, 1 ms) ended FOOT_LIFT at 0.635 s.
