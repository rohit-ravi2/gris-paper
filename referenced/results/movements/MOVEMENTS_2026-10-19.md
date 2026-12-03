# Movements M1-M6: overnight synthesis (2026-10-18/19)

This file combines the movement jobs, their repair rounds, both adversarial verifier lenses (physics and honesty) and the completeness critic (880da77, 4baeb8f).
- **Results** lists only what a verifier reproduced on fresh plants at 1 ms and 0.5 ms.
- Claims that a verifier refuted, or that could not be checked, are listed as such.
- Where the builder and a verifier disagree, the verifier's (or the critic's later, larger-sample) reading is used.
- Per-job detail: `results/movements/<job>/RESULTS.md`. Each file ends with a completeness-critic addendum that takes precedence over the text above it.

**Shared rules for every row** (job-specific choices are listed per job):
- Stock Menagerie bodies only, under published ratings.
- G1 ratings: min(MJCF peak, Unitree URDF effort, vendor 120). That gives knee 120, ankle pitch/roll 35, waist roll/pitch 35, hip 88, waist yaw 88, shoulders/elbows 25 and wrists 5 N m.
- H1 ratings (M5): hip 200, knee 300, ankle 40, torso 200, shoulder 40, elbow 18 N m.
- 10 ms first-order actuator lag with torque-speed droop. Nothing in this file needed 2 ms.
- Solver iterations 50.
- Fresh plants at both dt, with a support/slip gate.
- "Robust" means at least 3/4 perturbations pass at both dt; on 16-draw sets the rule is at least 12/16.
- Every prediction was committed before its search; exceptions are flagged.

**M4 does not exist.** No M4 job appears under `results/movements/`, in RUN_STATE or in BUILD_QUEUE. It was never launched. This is OPEN for Rohit to decide, not a result.

---

## Headline table (verified)

| Job | Verified result (stock body, 10 ms lag, both dt, fresh plants) | Robust? | Verifier verdicts (physics / honesty) |
|---|---|---|---|
| M1 kick to goal | G1 scores a 5 m straight goal: ball 4.83-4.94 m/s, rolling, u +0.21 m | **1/12 config/seeds robust** (5 m straight s1: 16/16 + 4/4 new). 5/12 valid. Both 20 deg configs: 0/3 | fail / fail. Counts reproduce; fails are disclosure only |
| M2 throw to target | G1 hits all 6 targets nominally. 5 m x2: 0.07-0.11 m. 10 m: 0.12-0.15 m. 15 m: 0.18-0.45 m | **5 m x2 robust (R1). 10 m straight robust (14/16 held out). 10 m left 20 at threshold (12/16).** 15 m not robust (7/16, 10/16) | R2: fail (robustness on 4 draws) / fail (text). Critic's 16 new draws settle the 10 m labels |
| M3 box jump | **No box held by either robot** (G1, H1; 0.20-0.40 m) | n/a (failure) | Failure headline confirmed in every round. R2 landing claim refuted |
| M5 walking | Periodic double-support walks: G1 0.722 m/s, H1 0.986 m/s | **Both robust**: F 4/4, N9-N12 3/4 (G1) and 4/4 (H1). 14/16 and 15/16 across all held-out sets | **pass / pass** |
| M6 walk + head carry | G1H walks at 0.75 m/s carrying a free pot on its head: 15 kg robust, 20 kg valid | **15 kg robust (16/16 over P, V, W, X).** 20 kg valid, not robust (P 2/4; 12/16 pooled). 25 kg not valid | pass with wording / fail on wording (no number overturned) |

---

## M1 kick to goal (stock G1)

**Verified results.**
- **5 m straight, seed 1** (`M1_kick_goal/r2/searchA/g5_0_s1.json`) scores the goal at both dt:
  - ball speed 4.83 / 4.94 m/s;
  - the ball crosses rolling, at z 0.11 m;
  - robust 16/16 on an independent 16-draw set (seed base 910000+);
  - the physics verifier added 4/4 on new draws (970000).
- Kick-phase slip is at most 1.9 cm. Torque never exceeds rating (peak 1.000).
- A second, independent 5 m straight s1 solution, from the track-B search, scores 13/16.
- Valid at both dt: 5/12 config/seeds. 5 m straight 3/3; 10 m straight 2/3 (6.66 and 5.84 m/s, with the soft-stop guard); 5 m / 20 deg 0/3; 10 m / 20 deg 0/3.

**Failures and why.**
- **No standing kick.** Every valid kick falls after release (40/40 verifier runs). The only kick that stands (5/20 s2) overruns its ankle stops by 3.6-4.4 deg.
- **The binding constraint is the ankle stops.** In 16 of 22 search bests the deepest overrun is the kicking ankle; in the other 6 it is the support ankle roll. The overrun crosses 1 deg 17-210 ms before ball contact (verifier traces), so the swing drives it as well as the impact.
- **Acceptance (all configs robust) not met.** Whether the stock body can meet it is OPEN.

**Refuted or scoped by the verifiers.**
- **R1's "12/12 valid kicks" is refuted.** Under a 1 deg joint-stop gate plus closed-loop recovery, it is 0/12: 24/24 runs overrun the right ankle by 2.30-4.71 deg, and all fall.
- **The stop gate covers the kick phase only.** Every valid kick passes 1 deg in the 1 s recovery window: 1.05-2.24 deg on the verifier's plants, up to 3.79 deg in the builder's ledgers. On the 5 m s1 clip it reaches 1.36 deg at the right hip roll.
- **The gate sampled every 2nd step.** On a per-step trace, the "valid at 1 ms" half of 10/20 s1 is 1.02 deg, which is over the gate.
- **Undisclosed contact.** The 4 cm effector sphere (a labelled attachment) is contype 1. At the settled start it is the kicking foot's only floor contact, 1.7 mm deep.
- **Older kick clip.** The 11.8 m/s one-foot kick clip from the construct engine (website "Kicking") predates the ankle-stop and recovery gates and has not been re-checked under them.

**Simulation choices:**
- Attachment: massless 4 cm effector sphere.
- Whole-body ball contact; mid-phase disabled.
- Contact solref: ball 0.011, foot-floor 0.008, posts 0.002.
- Stock joint-limit solref.
- Recovery law: Phase-14 stand PD at omega 40 plus a capture step.
- Ball flight with drag, 8 s cap.
- Soft-stop guard on the 10 m configs only.
- Perturbations: 2 mrad joints, 5 mm ball, mass +-3 %, rolling +-20 %, sigma 0.02.

---

## M2 throw to a target (stock G1, free 0.145 kg ball released from a labelled weld)

**Verified results (hit = within 0.5 m at both dt).**

| target | ledger | err 1 / 0.5 ms (m) | release | held-out robustness | label |
|---|---|---|---|---|---|
| 5 m straight | `r1_robust/d5_straight_s13` | 0.069 / 0.088 | 6.36 m/s, 36 deg | 16/16 + 4/4 (61-64), pooled 20/20 | **robust** (R1 verifier pass) |
| 5 m left 20 | `r1_robust/d5_left20_s11` | 0.096 / 0.114 | 6.50 m/s, 30 deg | 16/16 + 4/4, pooled 20/20 | **robust** |
| 10 m straight | `r2/d10_straight_soft_error_s26` | 0.121 / 0.143 | 9.39 m/s, 40 deg, release 1.05 m at 0.15 s | 401-416: **14/16**. 71-74: 4/4. 81-84: 2/4. Held-out pooled 20/24 | **robust**. The verifier's own 4-draw set failed it (2/4); it passes on the larger set |
| 10 m left 20 | `r2/d10_left20_soft_error_s22` | 0.149 / 0.094 | 9.50 m/s, 33 deg | 401-416: **12/16**. 81-84: 2/4. Held-out pooled 18/24 | **at the threshold**. Quote as borderline |
| 15 m straight | `r2/d15_straight_soft_error_s50` | 0.416 / 0.446 | 11.51 m/s, 43 deg | 401-416: 7/16, pooled 11/24 | nominal hit, **not robust** |
| 15 m left 20 | `r2/d15_left20_soft_error_s58` | 0.223 / 0.183 | 11.63 m/s, 44 deg | 401-416: 10/16, pooled 14/24 | nominal hit, **not robust**. Wrist pitch 1.16-1.17x rating counting the back-EMF brake; weld spike 399 N at 1 ms only |

**Failures and why.**
- **15 m is not robust.** It needs 11.5-11.65 m/s at 42-44 deg, which the search reaches only at the support-gate edge (slip 1.5-1.95 of 2.0 cm; unload 13-18 of 20 ms).
- Landing sensitivity is about 2.6 m per m/s. A hit therefore needs +-1.7 % speed repeatability under +-20 % lag, and the open-loop torque knots scatter 1.2-1.4 m worst-case.
- 10 m misses also happen at a near-nominal 9.4 ms lag (draw 402), so lag is not the only cause.
- **OPEN:** a state-triggered release.

**Refuted or scoped by the verifiers.**
- **R1's "15 m is a physical limit" reading was wrong.** R2 hit both 15 m targets nominally after a general step-size change.
- **The 101-116 draws are not held out.** The R2 solutions were chosen among siblings by their 101-116 counts, so the 401-416 column is the held-out figure.
- **Stale SUPPLIED_R2 blocks.** The ledgers' SUPPLIED_R2 blocks are out of date. Sigma schedules were chosen per wave, not one for every target.
- **Unpredicted runs.** The 12.05 m/s ceiling run (R1) is unpredicted, and the 2-iteration smoke run preceded PREDICTION_R2.

**Simulation choices:**
- Lag +-20 % in draws.
- Droop plus back-EMF brake; OVERSPEED gate at 1.1x.
- Stock MJX foot-floor contact (solref 0.008, mu 1); ball solref 0.002.
- Held joints are capped position servos.
- Labelled weld grip with no grip-force limit.
- Vacuum flight twin after a 0.3 s follow-through.
- Gates: stance unload < 20 ms, slip <= 2 cm, self contact <= 1 N, no non-foot contact, no fall, energy closure.

---

## M3 box jump (stock G1 and H1)

**Verified result: failure.**
- No box is held by either robot on any rung (0.20, 0.30, 0.40 m at D 0.25 and 0.40), in rounds 0, R1 and R2.
- Each round was confirmed on fresh plants at both dt, with 0/4 new perturbations on every chain.
- Why each robot fails:
  - **G1 reaches the box but cannot stop on it.** Takeoff is 2.94-2.99 m/s, the soles clear the edge by 0.07-0.17 m, and the landing cannot hold a forward touchdown.
  - **H1 lands well but cannot jump high enough.** Its toes catch the front face of the 0.20 m box.

**Landing tolerance (flat floor, 0.20 m drop):**
- **0-0.30 m/s at both dt with unlagged landing servos.** This is not robust: 0.30 passes 2/4 new perturbations.
- **With the project's 10 ms lag** (critic, `M3_box_jump/critic/lag_landing.py`), the stock G1 landing holds **only vx 0**, and only with a one-lag-ahead prediction. Without the prediction it holds nothing.

**Refuted.**
- **R2's "capture-step landing holds 0.45 and 0.50 m/s" is refuted.** Those landings contain a 94-103 ms flight phase: they are hops. They are isolated tune-grid points, and they pass 1/4 and 0/4 new perturbations.
- The "limits are whole-body, not step reach" LIP inference is not supported. At the controller's 0.95 L cap, the reach at stance height is zero.

**OPEN:** a lag-aware landing re-tune (about 30 min on 4 workers; needs a committed prediction first).

**Simulation choices:**
- Landing servos unlagged except in the critic check.
- Stock contact.
- Joint-limit gate <= 0.05 rad.
- Overspeed gate 1.1 in all phases.
- Hold gates: foot travel <= 0.02 m, pelvis drift <= 0.05 m.

---

## M5 walking (stock G1 and H1, no attachments)

**Verified results** (both lenses pass, repair round 2):

| robot | gait | net speed 1 / 0.5 ms | F1-F4 | N1-N8 | N9-N12 (verifier) | all held-out | margins |
|---|---|---|---|---|---|---|---|
| G1 | `G1/search_v0.75_r2b` | **0.722 / 0.722** | 4/4 | 7/8 | 3/4 (N12, a -y shove, falls) | **14/16** | N3 double support 22-23 ms vs 20 ms gate; slip 0.40 cm; 108 J/m, CoT 0.33 |
| H1 | `H1/search_v1.0_r2b` | **0.986 / 0.987** | 4/4 | 7/8 (N2, +20 % lag, slips 3.9 cm) | 4/4 | **15/16** | N8 slip 1.96-1.98 cm vs 2 cm gate; right ankle at 1.00 of its 40 N m rating |

**Failures and why.**
- **G1 0.6 m/s lost its robust label in round 2**: F2 is aperiodic at 0.5 ms and F4 falls. A 21-min repair found nothing. It remains a valid 0.592 m/s walk.
- **Lateral push recovery is phase- and direction-dependent and is not claimed.** Every G1 fall on a label set is a -y shove, and every lateral search draw was +y.
- The H1 0.6 m/s gait and both turns were not repaired in round 2.

**Refuted in earlier rounds.**
- The R1 robust labels of G1 0.6 `_r1c`, G1 0.75 `_r1c` and H1 `_rob4` were withdrawn.
- The R1 friction perturbations were no-ops: MuJoCo takes the max of the pair's mu, and only the floor had been changed.
- The R0 speed measure counted sideways sway as progress.

**Simulation choices:**
- Stock floor contact (solref 0.02, pyramidal cone, condim 3, mu 1).
- Newton solver, 50 iterations. This departs from the MJCF defaults (G1 5, H1 100).
- **The controller reads the true COM** (optimistic state estimate; OPEN).
- Lag-aware controller at 10 ms.
- Gates: CoP-point slip <= 2 cm, no flight >= 20 ms, double support >= 20 ms, 10 periodic strides, speed +-5 %.

---

## M6 walking while head-carrying (stock G1H, free load, no weld)

**Verified results at the registered 0.75 m/s:**
- **15 kg pot: robust.**
  - 0.729 m/s over 8.34 m; the load stays within 2.0 cm of the head top (2.4 cm under P).
  - 16/16 across four perturbation sets (P, V, W, X).
- **20 kg pot: valid, not robust.**
  - Valid in search and on fresh plants: 0.751 / 0.750 m/s over 8.20 m.
  - Fails the registered rule: P 2/4, V 3/4, W 3/4, X 4/4 (12/16 pooled).
  - Every failure is an early load drop at 0.86-1.23 s.
  - One verifier fresh plant drops the load at 9.3 s nominal, so the nominal holds on a knife-edge.
- **25 kg: not valid.** 6/9 search draws fail, and 7/9 on a fresh verifier plant.
- **Law off:** the load drops in 0.56-0.63 s. The balance law is causal.

**Why 20 kg is not robust.**
- The gait starts at full speed (flying start). In the start window both waist joints (pitch and roll) sit at their 35 N m rating: waist pitch 78 % of the time under P2 vs 41 % nominal, on the same 0-0.9 s window.
- A load 10 % heavier than the controller's model, alone, drops the pot (both dt).
- A load 8 % heavier drops it with one of two robot-mass draws.
- **OPEN:** a general gait-initiation scaffold (stand with the load, then ramp the stride).

**Refuted or scoped.**
- The round-1 "20 kg valid" carried a diagnostic label; the search itself was not valid. It is superseded by the round-2 vector.
- The 0.6 m/s "15 kg most robust" was withdrawn.
- V and W are unscored sets but were not blind to the builder.

**Simulation choices:**
- Published ratings (knee 120; waist and ankles 35 N m).
- Held wrist and shoulder-yaw servos are lag-free.
- Stock contact; load contact rigid.
- Load placed at rest at t = 0.
- M5 flying start.
- Newton solver, 50 iterations.

---

## Predictor scorecard

All predictions were committed before the runs they cover. The ratio convention follows each job's file; the direction is stated per row.

| job | prediction (commit) | predicted | found | ratio / verdict |
|---|---|---|---|---|
| M1 R2b | track A valid at both dt (4dc9ec8) | 9/12 | 3/12 in the predicted runs (5/12 after the R2c guard runs) | 3.0 (pred/found); optimistic |
| M1 R2b | robust | 5/12 | 1/12 | 5.0; optimistic |
| M1 R2b | median 5 m ball speed | 5.0 m/s | 4.83 | 1.04 |
| M1 R2b | JOINT_LIMIT removed | 10/12 | 3/12 | 3.3; the ankle overrun was assumed removable |
| M1 R2b | track B standing kicks | 1/4 | 0/4 | miss |
| M1 R2c | 10 m valid / robust / median overrun (21920db, written after R2b results: not spec-only) | 2/6, 0/6, 1.3 deg | 2/6, 0/6, 1.72 deg | 1.00, 1.00, 0.76 |
| M2 R2 | d10 left 20 error (6d9eeab) | 0.30 m | 0.149 m | 0.50 (found/pred); better than predicted |
| M2 R2 | d10 straight error | 0.50 m | 0.012 m (plain s24) | 0.024 |
| M2 R2 | d15 directed speed | 9.6 / 9.8 m/s | 10.91 / 11.32 in the predicted runs (11.43 / 11.63 after refine) | 1.14 / 1.16 (found/pred) |
| M2 R2 | P(15 m hit) | 0.07 | both hit nominally | badly under-predicted: a search failure was read as a physical limit |
| M2 R2 | d10 left 20 s36 robust | P 0.8 | 11/16, not robust | wrong |
| M2 R2 | d15 soft robustness | 8/16 | 7/16 (and 10/16 on 401-416) | not robust, as predicted |
| M3 R0 | G1 highest box (d314b17) | 0.40 m (D 0.25), 0.30 m (D 0.40) | none | > 2.3 and > 2.0; optimistic |
| M3 R0 | H1 highest box | none | none | consistent |
| M3 R0 | G1 takeoff speed | 3.05 m/s | 2.94-2.99 | 1.02-1.04 |
| M3 R2 | step-landing tolerance, stage A (768b725) | 0.5 m/s | 0.25 (stage A); 0.30 unlagged after a re-tune; **0 with 10 ms lag** | 2.0 on stage A; optimistic |
| M3 R2 | v10 P(valid D 0.25 / D 0.40) | 10 % / 3 % | none | consistent |
| M5 R2 | P(robust on F), G1 0.75 `_r2b` / H1 1.0 `_r2b` (6fe04e5) | 0.45 / 0.25 | both robust (confirmed on N9-N12) | under-confident |
| M5 R2 | P(robust), G1 0.6 `_r1c` | 0.55 | not robust | wrong |
| M5 | speed ceiling vs fastest robust walk, G1 / H1 | 1.00 / 1.60 m/s | 0.722 / 0.986 | 1.39 / **1.62** (H1 outside 1.5x) |
| M5 | energy lower bound, G1 / H1 | 65.3 / 79.9 J/m | 108.1 / 225.7 | 0.60 / 0.35 |
| M6 | heaviest pot at 0.75 m/s, binding joint waist pitch (5e1abb3) | 10.9 kg | 15 kg robust, 20 kg valid | 1.38 / 1.84 (found/pred); right joint, about 2x conservative |
| M6 | box at 0.6 m/s | 12.5 kg | 20 kg valid, 15 kg robust | 1.60 / 1.20 |
| M6 R2 | P(20 kg robust) (373cede) | 0.4 | not robust | wrong, in the less likely direction |
| M6 R2 | P(25 kg valid) | 0.2 | not valid, load loss | correct in kind |

**Reading.**
- The spec predictors name the right binding joint (M6 waist pitch, M1 ankle stops after the fact, M3 G1 landing).
- Their capacity magnitudes miss by 1.4-2.3x, in both directions. They are optimistic where a phase they do not model binds (M3 landing, M1 ankle stops) and conservative where the body-derived law beats the static bound (M6).
- Probability calls on "robust" are near coin-flip quality: 4 right, 3 wrong.

---

## Clips (replay-checked; each capture refuses to render unless the replay matches the stored rows)

All clips are 1280x720 cinematic renders in `results/demo/cinematic/<job>/`, with stills alongside.

| clip | what it shows | verified label |
|---|---|---|
| `M1_kick_goal/m1_g5_0_s1.mp4` | 5 m straight goal, 4.85 / 4.94 m/s, then the post-release fall | robust 16/16 + 4/4. Falls after release; stop gate covers the kick phase only |
| `M1_kick_goal/m1_r1final_g5_0_s1_FAIL.mp4` | R1 final: scores, but the ankle goes 3.7 deg past its stop, then it falls | labelled failure |
| `M2_throw_target/m2_d10_straight_s26.mp4` | 10 m straight hit, 0.12 m | robust on 401-416 (14/16) |
| `M2_throw_target/m2_d10_straight_s26_draw84.mp4` | the same throw on verifier draw 84 (lag 11.5 ms): misses by 0.62 m | labelled failure |
| `M2_throw_target/m2_d15_straight_s50.mp4` | 15 m straight nominal hit, 0.42 m | not robust |
| `M3_box_jump/m3_v10_D025_s7_FAIL.mp4` | G1 v10 box jump: over-travels and falls | labelled failure |
| `M3_box_jump/m3_land_vx030.mp4` | flat-floor 0.30 m/s landing held | unlagged servos; 2/4 perturbations, not robust |
| `M3_box_jump/m3_land_vx050_HOP.mp4` | the refuted "0.50 m/s step" shown as a hop | labelled refuted claim |
| `M5_walking/m5_G1_075_r2b.mp4`, `m5_H1_100_r2b.mp4` | robust walks at 0.722 and 0.986 m/s | robust |
| `M5_walking/m5_G1_075_r2b_F4_shove.mp4` / `_N12_FAIL.mp4` | +y shove recovered / -y shove falls | pass / labelled failure |
| `M6_walking_headcarry/m6_pot15_v075_rFrob.mp4` | 15 kg pot carried at 0.73 m/s | robust 16/16 |
| `M6_walking_headcarry/m6_pot20_v075_rIens.mp4` / `_P2_FAIL.mp4` | 20 kg carried / dropped at 0.94 s when the load is 10 % heavier than modelled | valid, not robust / labelled failure |

**Deviation:** the M1 clips (and the earlier cinematic clips) were rendered on the GPU through NVIDIA EGL. No software renderer exists on this machine. Each render ran alone and took about 30 s.

---

## OPEN (Claude proposes; Rohit closes)
1. **M1:** re-search with a per-step stop gate over kick plus recovery, a stop-distance margin objective (at least 8 draws), and a support-foot step or hop recovery. A stiffer-limit what-if as a labelled side study.
2. **M2:** a state-triggered release for 15 m. Rewrite the ledgers' stale SUPPLIED_R2 blocks.
3. **M3:** a lag-aware landing re-tune on the flat-floor grid (prediction first), then v11 on the box.
4. **M5:** lateral push recovery scored in both directions at 4+ phases; a lag band in the score (H1); a model-COM estimator; the H1 0.6 m/s gait and turns.
5. **M6:** a gait-initiation scaffold, re-searched at 20 kg with the amendment-I draws.
6. **M4:** never run. Decide whether it exists.
7. **Text:** fold the verifier addenda into the main RESULTS text for M1, M2, M3 and M6. They are listed but not yet merged.
