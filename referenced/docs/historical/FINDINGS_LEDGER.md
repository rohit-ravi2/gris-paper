# FINDINGS_LEDGER

---
ID:            F-001
BRANCH:        A (bound tightening)
OBSERVATION:   The conditional-on-contact-duration branch dominates the peak-power branch
               everywhere. With u = dtheta/(t_contact*omega_0), the ratio of conditional work
               to power-branch work is exactly 4u(1-u), which is <= 1 for all u with equality
               only at u = 0.5. The power branch therefore never binds strictly once the
               conditional branch is present. Verified numerically across dtheta in
               {0.05,0.5,1.5,2.5} rad and t_contact in {0.05,0.1,0.25,0.5,2.0} s.
TIER:          LARGE
EFFECT/SPREAD: Closed-form algebraic identity; numerical tolerance 1e-9. Not a sampled effect.
EFFECTIVE N:   n/a (analytic)
FORMULATION:   498c971
SURVIVES:      Not applicable; this is a property of the bound's definition, not a measurement
               of a body. Branch F.5 tautology audit: this IS a definitional consequence and is
               labelled as such rather than as a finding about robots.
CAVEATS:       Holds for a linear torque-speed envelope. A non-linear envelope would need
               re-derivation.

---
ID:            F-002
BRANCH:        A (bound tightening)
OBSERVATION:   Planar human full-body bound against the published squat jump of 34.6 +/- 4.4 cm
               (Kyne & Cronin 2025). At the published concentric duration of 0.409 s the bound
               falls from 225.3 cm (6.51x) under the two-branch formulation to 154.7 cm (4.47x)
               under three branches, a 31% reduction. Across t_contact 0.15-0.70 s the bound
               ranges 61.4 cm (1.77x) to 194.8 cm (5.63x). The conditional branch binds for
               every joint at every duration tested.
TIER:          INCREMENTAL
EFFECT/SPREAD: 6.51x -> 4.47x at matched duration. Seed spread on the underlying pose
               optimization is below 0.05 m/s for converged subsets.
EFFECTIVE N:   1 body, 1 pose-optimization per duration; 9 durations are not independent samples.
FORMULATION:   498c971
SURVIVES:      n/a
CAVEATS:       The bound is conditional on t_contact, so the 1.77x figure at 0.15 s is only the
               valid bound if the movement actually completes in 0.15 s. For a human squat jump
               the published duration is 0.409 +/- 0.048 s, where the figure is 4.47x. Reporting
               the minimum over the range as the diagnostic is only valid when the duration is
               known; otherwise the maximum over the plausible range is the valid statement.

---
ID:            F-003
BRANCH:        C (normalization discovery)
OBSERVATION:   Across 80 synthetic bodies with per-group capacities drawn log-uniformly over
               0.2x-5x and mass over 0.5x-2x (maximum bound spanning 2.83-16.93 m/s, a 6.0x
               range), the normalizer that best collapses required_depth(D) is a velocity scale
               built from TOTAL TORQUE, sqrt(2*sum(tau)*2rad/M), at collapse SD 0.5118 against
               0.5909 for raw unnormalized demand, a 13.4% reduction. The form this project
               assumed since its earliest framing, distal-group POWER capacity, scores 0.7936,
               which is worse than using no normalization at all. On the narrower 21-body
               G1-to-H1 family (1.6x range) no normalizer beats raw demand.
TIER:          INCREMENTAL
EFFECT/SPREAD: 13.4% reduction in collapse spread. Absolute spread remains 0.51 in an integer
               depth ranging 1-6, so the curves do not collapse onto one another.
EFFECTIVE N:   80 synthetic bodies sharing ONE geometry and ONE pose bank (G1). Not 80
               independent morphologies; capacities and total mass vary, geometry does not.
FORMULATION:   0388275
SURVIVES:      Branch F.5 tautology audit. The collapse metric is not definitional: nothing in
               the construction forces any particular normalizer to win.
CAVEATS:       A first version of this metric expressed demand as a fraction of each body's own
               maximum bound, which pre-normalizes by capacity and collapses the curves by
               construction; it was caught and corrected before reporting. Result is conditional
               on the morphology range: the narrow family gives no winner, the wide family does.

---
ID:            F-004
BRANCH:        E (capacity ablations; the originating prediction)
OBSERVATION:   Scaling each group's capacity 0.25x-4x, elasticity d(required_depth)/d(log
               capacity) is negative for every group on both robots; no case of strengthening a
               group increasing required depth was found. Magnitude is concentrated in the
               knees: G1 -0.988 against -0.448 (shoulders), -0.359 (ankles, elbows), 0.000
               (hips, waist). H1 -0.857 (knees) and 0.000 for every other group.
TIER:          INCREMENTAL
EFFECT/SPREAD: Knee elasticity exceeds the next-largest group by 2.2x on G1. Zero entries are
               below the resolution of an integer depth measure at three probe demands.
EFFECTIVE N:   2 robots, 1 pose bank each, 6 and 5 groups. Scalings within a robot share poses.
FORMULATION:   0388275
SURVIVES:      F.4 non-monotonicity check: no violations.
CAVEATS:       Poses were optimized at baseline capacity and reused, so off-baseline values are
               lower bounds on that variant's true optimum. Depth is an integer, so groups with
               elasticity 0.000 may have sub-resolution effects.

---
ID:            F-005
BRANCH:        E.5 (torque against speed)
OBSERVATION:   Which capacity term binds reverses with scaling direction. At 0.25x, speed-only
               scaling reproduces the both-scaled maximum bound almost exactly (G1 knees 5.51
               vs 5.51 m/s), so speed binds under reduction. At 4x, torque-only recovers far
               more than speed-only (G1 knees 10.66 vs 8.23 m/s against 13.63 both), so torque
               binds under increase.
TIER:          INCREMENTAL
EFFECT/SPREAD: 2.43 m/s separation between torque-only and speed-only at 4x on G1 knees, far
               above the 0.05 m/s pose-optimization spread.
EFFECTIVE N:   2 robots, shared pose bank per robot.
FORMULATION:   0388275
SURVIVES:      n/a
CAVEATS:       Directly attributable to the conditional branch switching which of its two terms
               is active. Partially definitional; the magnitudes carry the information.

---
ID:            F-006
BRANCH:        F.3 (scrambled-capacity control)
OBSERVATION:   Permuting capacities across groups with the multiset held fixed changes H1's
               required_depth by mean absolute 0.28 depth units across 12 permutations, while
               making capacities uniform changes it by 1.00. On G1 the same comparison runs
               0.56 scrambled against 0.33 uniform.
TIER:          NULL (for H1)
EFFECT/SPREAD: H1 scramble effect 0.28 against a permutation-to-permutation range of 0.08-0.50.
               Within that range; not resolvable as a systematic effect at this sample size.
EFFECTIVE N:   12 permutations on 1 body per robot.
FORMULATION:   0388275
SURVIVES:      n/a
STRONGEST NEXT TEST: Scramble at finer demand resolution with a continuous recruitment measure
               (participation ratio from dynamic solves) instead of integer depth, which may be
               too coarse to register the permutation.
CAVEATS:       H1 has 5 groups of which 3 register zero elasticity, so most permutations move
               capacity between groups that do not affect depth.

---
ID:            F-007
BRANCH:        B (frontier shape)
OBSERVATION:   Marginal output per added group collapses sharply after the second group on both
               robots. G1: 2.54, 2.98, 0.63, 0.40, 0.33, 0.28 m/s. H1: 3.77, 1.60, 0.32, 0.02,
               0.02. The ratio across the k=2 to k=3 step is 4.7x on G1 and 5.0x on H1.
               Depth transitions, located by bisection to below 0.01 m/s: G1 at D = 2.537,
               5.519, 6.147, 6.548, 6.876 m/s; H1 at D = 3.768 and 5.368 m/s.
TIER:          INCREMENTAL
EFFECT/SPREAD: Marginal-output drop 4.7-5.0x against pose-optimization spread below 0.05 m/s.
EFFECTIVE N:   2 robots, 1 pose bank each. Cross-robot agreement here is NOT independent
               corroboration: both use the same code path, and the withdrawn ankle-exclusion
               finding agreed across robots for exactly that reason.
FORMULATION:   0388275
SURVIVES:      Definitional check: required_depth steps because depth is an integer, so the
               sharpness of a transition in D is not itself informative. The informative
               quantity is the marginal-output collapse, which is not definitional.
CAVEATS:       Both robots share G1-derived analysis code; see the effective-n note.

---
ID:            F-008
BRANCH:        C2 (assignment-sensitivity ceiling)
OBSERVATION:   The analytic bound is not assignment-invariant. Swapping the capacities of two
               groups both inside the full subset changed the maximum bound in 13 of 15 G1 swaps
               and 9 of 10 H1 swaps, with the largest at -0.603 m/s (G1 knees<->waist) and
               +0.620 m/s (H1 hips<->shoulders) against a 0.05 m/s tolerance. Ceiling, defined as
               the maximum mean absolute depth change over group permutations, is 1.333 for G1
               (240 permutations) and 0.750 for H1 (120, exhaustive). Phase 5's observed scramble
               effects of 0.560 and 0.280 are 42% and 37% of those ceilings.
TIER:          LARGE
EFFECT/SPREAD: Largest swaps 12x the 0.05 m/s pose-bank tolerance. Holds on both robots.
EFFECTIVE N:   2 robots, 1 pose bank each; permutations within a robot share poses.
FORMULATION:   553db66
SURVIVES:      Tautology check recorded: an additive bound with equal group excursions would be
               exactly permutation-invariant, so the sensitivity is measured, not definitional.
CAVEATS:       Poses optimized at baseline capacity and reused, compressing measured effects, so
               the ceiling is conservative. The channel is created by excursion asymmetry
               (G1 waist 0.52 rad against shoulders 3.70 rad).

---
ID:            F-009
BRANCH:        D2 (bifurcation margins)
OBSERVATION:   Of Phase 5's 24 identity-change events, 3 are GENUINE (margin above 3x the
               0.05 m/s tolerance on both sides), 5 MARGINAL, 16 TIE. The 3 genuine events are
               the same transition, ankles+elbows -> hips+knees at depth 2, sampled at demand
               fractions 0.50, 0.55 and 0.60 with minimum margin 0.156 m/s. One distinct switch.
TIER:          INCREMENTAL
EFFECT/SPREAD: 0.156 m/s against 0.05 m/s tolerance, a factor of 3.1.
EFFECTIVE N:   1 distinct switch, sampled 3 times. Not 3 independent observations.
FORMULATION:   553db66
SURVIVES:      Margin measured against the same pose bank that defines the tolerance; the two
               are not independent, and this is stated.
CAVEATS:       Classification is tolerance-dependent. Synthetic bodies on G1 geometry.

---
ID:            F-010
BRANCH:        E3 (elasticity, torque and speed separated)
OBSERVATION:   Speed elasticity exceeds torque elasticity for the KNEES only (-0.785 against
               -0.456, identical on both robots). For every other group that registers at all
               (G1 shoulders -0.359, ankles -0.359, elbows -0.203), the effect is entirely in
               torque and speed contributes 0.000. Correlation between absolute elasticity and
               share of the baseline bound is +0.477 (G1) and +0.774 (H1); the hips are the
               clear exception, carrying 0.302 and 0.372 of the bound at zero elasticity.
TIER:          INCREMENTAL
EFFECT/SPREAD: Knee speed-over-torque ratio 1.7x. Integer-depth resolution floors effects below
               roughly 0.3 at zero, so all zeros are upper bounds.
EFFECTIVE N:   2 robots, 1 pose bank each, 3 probe demands.
FORMULATION:   553db66
SURVIVES:      Sign is definitional and labelled so; ranking and magnitudes are not.
CAVEATS:       Poses reused from baseline. Zeros may be resolution artifacts.
STRONGEST NEXT TEST: Re-run with participation ratio from dynamic solves as the response, which
               removes the integer floor.

---
ID:            F-011
BRANCH:        I.2 (central test)
OBSERVATION:   On G1, dynamic participation ratio is 3.95, 3.53, 3.48, 3.47, 3.44, 3.66 across
               target takeoff velocities 0.5 to 2.4 m/s, a five-fold demand increase. Total
               variation 0.51 against per-point seed standard deviations of 0.18-0.53. The
               analytic required_depth is 1 at every demand in this range. Recruitment neither
               tracks required_depth nor increases with demand.
TIER:          NULL
EFFECT/SPREAD: Variation 0.51 within ~2x the seed spread. Not resolvable as a trend at n=3 seeds.
EFFECTIVE N:   3 seeds per demand level, 1 robot, 1 solver.
FORMULATION:   16e3f5e
SURVIVES:      Tautology check recorded: nothing in the objective rewards recruiting more groups.
               Bound-violation alternative rejected after correcting takeoff-velocity measurement.
STRONGEST NEXT TEST: Raise the CMA-ES budget until full-body seed spread falls below 0.2 m/s
               (currently 0.805 m/s) and repeat. The null currently rests on a solver whose own
               spread on the same quantity is larger than the effect sought.
CAVEATS:       Branch H blocked, so no independent solver check. Achieved/bound 0.08-0.35 means
               the analytic bound is far too loose to serve as the intended convergence diagnostic.

---
ID:            F-012
BRANCH:        I.3 (dynamic assignment test)
OBSERVATION:   Permuting capacities across joint groups on G1 with the multiset held fixed spans
               a jump-height range of 10.0 to 62.1 cm (factor 6.2) and a participation-ratio
               range of 2.09 units, against within-permutation seed spreads of 0.15-0.62. The
               analytic assignment ceiling measured in Branch C2 is 1.333 depth units.
TIER:          LARGE
EFFECT/SPREAD: Across-permutation range 2.09 against within-permutation spread 0.15-0.62, a
               factor of 3.4 to 14. Height range 6.2x.
EFFECTIVE N:   6 permutations, 2 seeds each, 1 robot.
FORMULATION:   16e3f5e
SURVIVES:      Seed-noise alternative rejected by the spread comparison. Tautology check: a body
               insensitive to assignment would give equal heights under every permutation.
CAVEATS:       One robot, one solver, no independent cross-check. Permutation capacity multiset
               spans 0.4x to 2.2x, which is wide; a narrower multiset would likely show less.

---
ID:            F-013
BRANCH:        I.1 (bound validity)
OBSERVATION:   Every valid dynamic solve on G1 reaches between 0.082 and 0.348 of the analytic
               bound of 7.16 m/s. No solve exceeded it.
TIER:          INCREMENTAL
EFFECT/SPREAD: 8 active-set configurations, all below the bound.
EFFECTIVE N:   8 configurations, 3 seeds each, 1 robot.
FORMULATION:   16e3f5e
SURVIVES:      An earlier measurement reported 7.56 m/s, exceeding the bound, which would have
               invalidated the entire analytic layer. Traced to measuring peak transient rather
               than takeoff velocity and corrected before any conclusion was drawn.
CAVEATS:       The bound is confirmed as an upper bound but at 0.35 achieved/bound it is too
               loose to function as the convergence diagnostic it was built to be.

---
ID:            F-014
BRANCH:        Phase 7 Stage 2 (asymmetry test, dynamic)
OBSERVATION:   At a fixed capacity multiset [2.2,1.7,1.3,0.9,0.6,0.45] applied to both torque
               and speed, the additive analytic bound rates PROXIMAL_STRONG at 9.578 m/s against
               DISTAL_STRONG at 6.809, a +40.7% proximal advantage. Dynamically on G1 the gap is
               -0.501 m/s best-of-6-seeds and -0.317 m/s on seed means, against a pooled seed sd
               of 0.680, so the dynamic gap is not resolvable in sign or magnitude. The analytic
               +2.769 m/s advantage would have been 4.1 pooled sd and is excluded.
TIER:          LARGE
EFFECT/SPREAD: Analytic gap 2.769 m/s = 4.1x the pooled dynamic seed sd of 0.680, and is not
               observed. The dynamic gap itself, 0.317 m/s = 0.47 sd, is not resolvable.
EFFECTIVE N:   6 seeds per condition, 21 of 24 valid, 1 robot, 1 solver.
FORMULATION:   e83a393
SURVIVES:      Convergence-artifact alternative tested directly: UNIFORM seed sd is 0.803 at 500
               iterations against 0.805 at 150, so a 3.3x iteration increase did not reduce
               spread. Total-capacity confound excluded by construction. Tautology check recorded.
CAVEATS:       Seed multi-modality dominates. Branch H still blocked so no independent solver.
               Wide multiset (0.45x-2.2x) inflates both layers' effects.
STRONGEST NEXT TEST: Warm-start every seed from the per-subset analytic pose pair to suppress
               multi-modality, then 20 seeds with best-of selection. Until seed spread falls below
               about 0.2 m/s a dynamic asymmetry of this size is not measurable.

---
ID:            F-015
BRANCH:        Phase 7 Stage 2 (solver diagnostics)
OBSERVATION:   Raising the CMA-ES budget from 150 to 500 iterations (3.3x) left the full-body
               seed spread unchanged: 0.803 m/s at 500 iterations against 0.805 m/s at 150.
TIER:          INCREMENTAL
EFFECT/SPREAD: Change of 0.002 m/s on a spread of 0.8 m/s.
EFFECTIVE N:   6 seeds at 500 iters, 3 at 150 iters, 1 robot.
FORMULATION:   e83a393
SURVIVES:      n/a
CAVEATS:       Compares a scaled-capacity UNIFORM body at 500 iters against the Phase 6 baseline
               body at 150 iters, so the two are not the identical configuration.
STRONGEST NEXT TEST: The diagnostic implication is that per-seed budget is the wrong lever and
               the parameterization or the initialization is the right one. Warm-starting from
               analytic poses is the concrete next step.

---
ID:            F-016  (supersedes F-011)
BRANCH:        Phase 7 re-run, central test on the CORRECTED G1 model
OBSERVATION:   Participation ratio is 3.78, 4.05, 3.70, 3.82, 3.77, 3.76 across target takeoff
               velocities 0.6 to 2.5 m/s, a 4.2x demand range. Total change -0.03 against a mean
               within-demand seed sd of 0.70, so |change|/sd = 0.04. Analytic required_depth is 1
               at every one of these demands. Recruitment neither tracks required_depth nor rises
               with demand. 30 of 30 solves valid.
TIER:          NULL
EFFECT/SPREAD: 0.03 change against 0.70 spread. Not resolvable.
EFFECTIVE N:   5 seeds per demand, 1 robot, 1 solver.
FORMULATION:   e1465ca (torque motors, all DOF held, true ground placement)
SURVIVES:      This is the same conclusion F-011 reached on a defective model. It now survives
               a correction that changed the actuation model entirely, which is the strongest
               check available on it. Tautology check: nothing in the objective rewards
               recruiting more groups.
CAVEATS:       Within-demand sd rose from 0.38 to 0.70 on the corrected model, so the test is
               less sensitive than before, not more. Branch H still blocked, no independent solver.
STRONGEST NEXT TEST: Warm-start every seed from a common basin to cut the 0.70 within-demand
               spread, then repeat. A true trend below about 1.4 PR units remains undetectable.

---
ID:            F-017  (supersedes and REVERSES F-014)
BRANCH:        Phase 7 re-run, asymmetry test on the CORRECTED G1 model
OBSERVATION:   At a fixed capacity multiset [2.2,1.7,1.3,0.9,0.6,0.45] applied to torque and
               speed, PROXIMAL_STRONG (strongest nearest the ground) reaches mean 2.595 m/s
               against DISTAL_STRONG at mean 1.880 m/s. Gap +0.714 m/s, pooled seed sd 0.329,
               ratio +2.17. Best-of-seed gap +0.159. On the defective model the same test gave
               -0.317 m/s, the opposite sign. The additive analytic bound predicts +2.769 m/s,
               so dynamics reproduces the SIGN and about 26% of the MAGNITUDE.
               PROXIMAL_STRONG seed sd is 0.044 against DISTAL_STRONG's 0.463, a factor of 10.
TIER:          INCREMENTAL
EFFECT/SPREAD: +2.17 pooled sd on seed means; resolvable. Best-of-seed gap +0.159 is not.
EFFECTIVE N:   5 seeds per condition, 1 robot, 1 solver. Conditions share a pose bank.
FORMULATION:   e1465ca
SURVIVES:      Total capacity held fixed by construction. The sign reversal between the defective
               and corrected models is itself the check: the earlier result was an artifact of
               position-servo actuation.
CAVEATS:       Mean-based and best-based comparisons disagree in magnitude (+0.714 vs +0.159),
               because DISTAL_STRONG's spread is 10x larger. The mean gap is partly a statement
               that the distal-strong body is HARDER TO OPTIMIZE, not only that it is worse.
               That distinction is not separable at this sample size.
STRONGEST NEXT TEST: More seeds with best-of selection to separate "worse optimum" from "harder
               to find the optimum". They are different claims and only the first supports the
               reaction-chain mechanism.

---
ID:            F-018  (supersedes F-013)
BRANCH:        Phase 7 re-run, bound validity on the CORRECTED G1 model
OBSERVATION:   Best valid dynamic takeoff 2.735 m/s at a median contact duration of 0.148 s.
               The bound evaluated at that same duration is 4.888 m/s, so achieved/bound = 0.560.
               The bound holds. Comparing against the nominal 0.25 s bound of 7.158 m/s would
               understate achievement, since the bound is conditional on contact duration and the
               movement completes in 0.148 s.
TIER:          INCREMENTAL
EFFECT/SPREAD: 5 of 5 maximal solves valid; seed spread 1.410 m/s.
EFFECTIVE N:   5 seeds, 1 robot.
FORMULATION:   e1465ca
SURVIVES:      On the defective model a solve reached 7.43 m/s, above the 7.16 m/s nominal bound
               and 1.56x the bound at its actual contact duration. That apparent violation was
               traced to position-servo actuation plus an incorrect spawn height, and is resolved.
CAVEATS:       achieved/bound of 0.560 is better than the 0.348 measured before, but the bound
               remains too loose to serve as a convergence diagnostic. The comparison must always
               be made at the measured contact duration, not the nominal one.
