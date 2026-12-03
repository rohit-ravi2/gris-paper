# PREDICTION_P12 — pre-registered: does the recruitment threshold move with arm capacity as the spec predicts?

Written and committed 2026-10-07 BEFORE any counterfactual simulation. Mode: CONFIRMATORY (rule 14). Outcome
accepted as it lands, including a failed prediction.

## Claim under test
CLAIM-THROW-01/02 (Phase 11): on the G1 standing throw, legs and trunk are recruited when the demanded ball speed
exceeds what the arm alone can deliver. If recruitment is CAPACITY-DRIVEN, changing the arm's capacity must move
the threshold by an amount computable from the specification.

## Manipulation
Counterfactual G1: torque limits of the five throwing-arm joints (right shoulder pitch/roll/yaw, right elbow, right
wrist pitch) scaled by k in {0.5, 1, 2}; no-load speeds unchanged; everything else identical (plant, task,
validity, 1 ms optimisation, budget, seeds). k = 1 is re-run under the identical protocol.

## The prediction (from the spec, no simulation of the counterfactuals)
- The arm is torque/power-limited, not speed-limited: the spec's kinematic cap on palm speed with every arm joint at
  its no-load speed is ~50 m/s (sum of omega_max x lever arm), far above the observed arm-only ceiling (9-13 m/s).
- Single-effective-joint energy balance with the linear torque-speed envelope tau = k tau0 (1 - w/w0) over a fixed
  sweep: f(u) = -u - ln(1 - u) = k C, u = v / v_cap. C is calibrated ONCE from the k = 1 ceiling; k only scales it.
- **Predicted arm-only ceiling ratio v(k)/v(1): 0.72-0.73 at k = 0.5; 1.36-1.37 at k = 2** (insensitive to the
  baseline value over 10-13 m/s). Plain sqrt(k) gives 0.71 / 1.41.
- **Predicted leg-recruitment switch:** moves by the same ratio as the arm ceiling.
- Discriminated alternatives: NOT capacity-driven (ratio 1.0 at both k); linear-in-k (0.5 / 2.0).

## Operational definitions (fixed now)
- **Arm ceiling v_arm(k)** (PRIMARY): median over 6 seeds of the arm-only maximum release speed (legs, trunk,
  counter-arm held), 600 iterations x 16, optimised at 1 ms, counted if valid and in the direction cone at 1 ms
  (arm-only maxima sit on the cone/stance boundary and are knife-edge at 0.5 ms; the 0.5 ms result is reported).
- **Leg switch v_sw(k)** (SECONDARY): full chain warm-started from each target's arm-only solution (least positive
  work, Phase 11 protocol), targets 4, 6, ..., 20 m/s, 4 seeds per target; v_sw = the lowest target at which the
  median full-chain legs share of positive work exceeds 0.31 (midway between the k = 1 plateaus 0.20 and 0.42),
  linearly interpolated between targets. Counted at 1 + 0.5 ms validity.

## Decision rule (fixed now)
- **SUPPORTED** if both k = 0.5 and k = 2 primary ratios fall within +-15% of the predicted ratio
  (k = 0.5: 0.62-0.84; k = 2: 1.16-1.57) AND neither falls within +-15% of 1.0 on the wrong side of the prediction.
- **REFUTED** if either ratio is within +-15% of 1.0 (no capacity dependence) or outside the predicted band in the
  direction of the linear-in-k alternative by more than 15%.
- Otherwise **PARTIAL**, with the measured ratios reported.
- The secondary (leg switch) is reported against the same bands; it cannot rescue a failed primary.

## Caveats stated in advance
One robot, one task definition, 6 seeds for the primary; the arm-only maxima are constraint-boundary solutions.
