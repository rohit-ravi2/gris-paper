# PHASE13_RESULTS — the deep-crouch G1 jump: saturation, stop margins, landing, squat vs countermovement

Plan: PHASE13_PLAN.md (written before the campaign). Data: results/phase13/jump13.json. Code: src/jump13.py; opt-in
stop-margin and landing hooks in src/branch_i.py (default rollout verified bit-identical on stored solutions).

## Results
| condition (G1, standard start, analytic prior) | valid | median takeoff | range |
|---|---|---|---|
| Phase 9 reference, 1x budget (100 it) | 7/8 | 3.32 m/s | |
| A. 4x budget (400 it) | 4/6 | 3.47 | 3.13-3.52 |
| A. 16x budget (1600 it) | 6/6 | **3.50** | 3.14-3.52 |
| B. stop margin 0.10 rad (400 it) | 2/6 | **2.81** | 2.60-3.03 (all runs 2.25-3.40) |
| C. margin + optimised landing (APRIOR / NATIVE) | **0/6 / 0/6** | - | instrument failure (below) |
| D. squat jump from the HELD deep crouch (400 it) | 4/6 | **3.64** | 3.61-3.70 |
| (countermovement from standing = A at 400 / 1600 it) | | 3.47 / 3.50 | |

## Reading
- **A: the deep-crouch strategy saturates at ~3.5 m/s.** 4x -> 16x budget adds 0.03 m/s and the seed range collapses.
  Within this strategy family and parameterisation (22 knots, 6 bilateral joint types) the push-off is near its
  optimum. Not excluded: other strategy families, finer control, or a different start.
- **B: respecting a 0.10 rad stop margin costs ~0.7 m/s (-20%)** and makes solutions harder to find (2/6 valid); the
  margin-respecting jumps (2.6-3.0 m/s) still beat native search (~1.8 m/s) by ~1.5x.
- **C: landing was not achieved, and the result is about my controllers, not the jump.** Attempt 1 (joint-space PD
  toward an optimised landing posture) cannot even hold the robot standing still (sags at low gain, tips over at high
  gain). Attempt 2 (switch to the same stiff implicit servos that hold the robot at rest, optimised posture) lands
  the feet but the robot topples AFTER touchdown, even for native jumps with low takeoff rotation (tilt 1.7-2.3 rad).
  Landing needs feedback balance control (COM relative to the feet), which neither attempt has. Status:
  ATTEMPTED-FAILED twice, instrument-labelled; NOT evidence that the jump cannot be landed. Also found: condition A's
  objective has no rotation constraint, so its jumps leave the ground spinning (tilt 1.6-2.2 rad).
- **D: on G1 the countermovement adds nothing beyond crouch depth; the held-crouch squat jump is slightly higher**
  (3.64 vs 3.47-3.50 m/s). Crouch DEPTH (stroke length) is what makes the deep jump work; dropping into it dynamically
  does not add height on a robot with no series elasticity. (Humans gain 3-4 cm from a countermovement; the
  difference is consistent with the robot having no elastic storage, and with the 40 ms torque lag not being
  limiting when the robot is already held in the crouch.)

## What this establishes for "is it the optimal jump?"
- Push-off: near-optimal within the strategy found (saturated), and the strategy (deep crouch, then full extension)
  is robust across simulators, physics perturbations and robots (Phase 10).
- Not yet a deployable jump: it relies on the joint stops (-20% if forbidden) and has no landing.

## Next tests
1. A feedback balance controller for flight + touchdown (capture-point / whole-body QP, or a learned landing policy
   trained in MuJoCo), then joint optimisation with a rotation-constrained push-off.
2. Squat vs countermovement with series-elastic actuators added to the robot model (a design question: would
   springs make the countermovement worth it?).
3. Store tscale/omega for every ladder solution (jump13 ladder results cannot be replayed exactly; fixed in code below).
