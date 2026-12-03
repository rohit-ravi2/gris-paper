# PHASE11_RESULTS — the overarm throw on G1 (second explosive task)

Data: `results/phase11/throw_g1_main.json`, `throw_g1_ladder2400.json`, `throw_demand2.json` (v3: optimised at 1 ms,
counted only if valid AND in the direction cone at both 1 ms and 0.5 ms). Earlier campaigns (v0 flat penalty, v1
pattering, v2 4 ms) are kept as records; every rule change is logged with its reason in PHASE11_PLAN.md.
Code: `src/throw.py`, `src/throw_campaign.py`, `src/throw_demand2.py`.

## 1. What was measured
G1 (corrected plant), right-arm standing throw of a 0.145 kg ball. Objective: ball speed at a free release time,
direction cone elevation 0-45 deg / azimuth +-20 deg, both feet loaded (cumulative <= 20 ms unloaded per foot),
foot-only contact, energy closure. 17 driven joints (legs, trunk, throwing arm, counter-arm), 10 knots, 0.8 s.
Arms at equal budget: NATIVE (CMA-ES from the held stance) vs APRIOR (analytic wind-up -> release reference from
the spec: capacity-weighted constrained-Jacobian path, statically certified wind-up, searched amplitude, tracked
then refined). Demand: target speeds 3-15 m/s, least positive work, ARM-ONLY vs FULL chain warm-started from the
arm-only solution.

## 2. The numbers

**Prior vs native (valid at 1 and 0.5 ms):**
| budget | APRIOR | NATIVE | difference [95% bootstrap] |
|---|---|---|---|
| 2 400 evals | 10.5 m/s (8/8), 8.8-14.0 | 9.7 (6/8), 6.0-15.5 | +0.8 [-4.7, +4.2] |
| 9 600 | 17.0 (6/6), 15.8-17.9 | 15.4 (5/6), 11.4-18.3 | +1.6 [-1.3, +5.6] |
| 38 400 | 23.3-25.2 (3/4) | 17.9-21.5 (2/4) | ~+4 (n too small for a CI) |
APRIOR releases after a wind-up (median t_rel 0.46 s); NATIVE "snaps" from rest (0.16 s). 0.5 ms drift 0.7 / 1.3%.

**Recruitment vs demand (full chain warm-started from the arm-only solution; 6 seeds per target):**
| target | arm only | full chain | full-chain legs share | trunk share | total positive work |
|---|---|---|---|---|---|
| 3 | 3.0 | 3.0 | 0.21 | 0.16 | 57 J |
| 6 | 6.0 | 6.0 | 0.25 | 0.15 | 76 J |
| 9 | 9.0 | 9.0 | 0.19 | 0.17 | 108 J |
| 12 | 8.7 | 11.8 | **0.41** | 0.15 | 178 J |
| 15 | 8.7 | 11.6 | **0.44** | 0.17 | 189 J |
Arm-only MAXIMUM at 9 600 / 38 400 evals: 9.2-13.0 m/s valid at 1 ms, all sitting on the cone/stance boundary
(none survive the 0.5 ms re-check). Full chain at the same budgets: 15.4-25.2 m/s.

**Kinetic-chain sequencing (valid solutions):** peak angular speed rises proximal -> distal in both arms (pelvis
13-14, torso 16-19, upper arm 38-56, forearm 49-53, hand 59-68 rad/s). Median peak timing (ms before release):
NATIVE pelvis -41, torso -35, upper arm -22, forearm -16, hand -1 (proximal-to-distal); APRIOR -69, -57, -109,
-25, -7 (P-to-D except an early upper-arm peak). Strict 5-segment order per solution: 23% NATIVE, 12% APRIOR.

## 3. The mechanism
- **The chain is necessary above the arm's ceiling.** The 25 N m shoulder and elbow cap an arm-only throw at
  ~9-13 m/s; legs (88-139 N m) and trunk (88 N m waist yaw) more than double the attainable speed.
- **Recruitment switches on at the distal capacity limit.** While the target is within the arm's reach, the
  legs' share of full-chain work stays ~0.2; above the arm ceiling it doubles to ~0.42 and total work jumps.
  This is the original tennis-serve hypothesis (demand beyond distal capacity forces proximal recruitment),
  observed as a threshold on a robot.
- **Speed summation emerges unencoded;** proximal-to-distal timing emerges as a median tendency.
- **The analytic prior's effect on this task is reliability first, ceiling second:** every APRIOR seed is
  valid with a narrow spread at every budget; a median advantage appears only at the largest budget.

## 4. Alternatives considered and rejected
- Stance-breaking flings, foot pattering, 4 ms contact artefacts: each found and closed (PHASE11_PLAN.md).
- "Legs recruited at every demand" (v3 first demand sweep): a search artefact (all joints perturbed from the start);
  the warm-start design removes it.
- Whole-body translation inflating ball speed: COM speed at release 0.6-0.7 m/s (< 5% of ball speed).

## 5. What would change the conclusion
Native catching APRIOR at a still larger budget; an arm-only optimum above ~15 m/s; the legs' share NOT rising when
the work accounting counts held-joint work in the arm-only condition.

## 6. Caveats
- Work accounting: held joints' work is not counted (arm-only legs are stiff servos), so only WITHIN-condition
  shares are compared; the ~0.2 full-chain baseline is likely balance work.
- n is small at the top budget rung; the direction cone and 0.8 s horizon are INVENTED task choices.
- APRIOR prior design took four iterations (documented); the final construction was fixed before the v3 campaign.
- One robot (G1); H1 replication not yet run (no wrist; needs its own config).

## 7. Strongest next test
(a) More seeds at 38 400 evals (settle prior vs native); (b) count held-joint work in both conditions (servo
power) and re-measure the recruitment threshold; (c) vary the arm's capacity (counterfactual G1 with 2x shoulder
and elbow torque): the threshold should move to a higher speed if the recruitment law is capacity-driven;
(d) H1 replication.
