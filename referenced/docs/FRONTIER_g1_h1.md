# Frontier — G1 and H1 (descriptive). Rewritten after the Part I fix.

No optimizer, no contact model, no dynamic solve. Torque-speed integration over range of
motion plus a potential-energy term, on MuJoCo kinematics.

`T_push = 0.25 s`, tagged INVENTED: no published humanoid-robot vertical-jump push-off
duration was found. Torque-angle shape is FLAT for both robots; electric actuators have no
muscle length-tension relation. Sagittal degrees of freedom only, selected by joint axis;
wrists locked; bilateral symmetry enforced.

## Formulation fix

Takeoff was previously forced to the maximum reachable height, which compelled an added
group to extend. That broke set inclusion, so subsets were not nested and the frontier was
non-monotone. Takeoff is now free within two retained constraints: takeoff height at or above
crouch height (blocks the direction exploit, where gravity donates energy), and centre-of-mass
height non-decreasing along the path (blocks the equal-height maximal-sweep exploit). Neither
constraint was removed.

A second, independent bug was found during the fix. Left/right mirroring was inferred from
whether a joint's range looked symmetric. H1's hip pitch range is exactly +/-1.57, so it was
classified as mirrored, putting the legs into a forward-backward split whenever the hips were
free; zero of 2000 sampled crouches could balance. G1's hip pitch range is asymmetric
(-2.53 to +2.88) so it escaped. Mirroring is now decided by joint axis: sagittal joints move
together, roll and yaw flip sign.

**Monotonicity after the fix:** H1 0 violations. G1 1 violation of 0.106 m/s, a superset
failing to rediscover its subset's solution. Corrected by lifting each estimate to the best of
itself and its proper subsets, justified by set inclusion since the numerical estimate is a
lower bound on the true maximum. One G1 row was lifted. All four frontiers are monotone
afterwards, asserted in the test suite.

## PRIMARY OUTPUT — required_depth(D)

Minimum number of joint groups whose bound clears demand D, with the minimal sufficient
subset. Monotone in D by construction.

**G1 / peak** (max bound 7.82 m/s = 312 cm)

| D (m/s) | depth | minimal sufficient subset |
|---|---|---|
| 0.5 - 2.5 | 1 | ankles |
| 3.0 - 5.5 | 2 | knees+hips |
| 6.0 - 6.5 | 3 | ankles+knees+hips |
| 7.0 | 4 | knees+hips+shoulders+elbows |
| 7.5 | 5 | ankles+knees+hips+shoulders+elbows |
| 8.0 | infeasible | |

**H1 / peak** (max bound 6.30 m/s = 202 cm)

| D (m/s) | depth | minimal sufficient subset |
|---|---|---|
| 0.5 - 4.0 | 1 | knees |
| 4.5 - 5.5 | 2 | knees+hips |
| 6.0 | 3 | ankles+knees+hips |
| 6.5 | infeasible | |

Depth transitions: G1 at D = 3.0, 6.0, 7.0, 7.5 m/s. H1 at D = 4.5 and 6.0 m/s.

## Capacity sensitivity on required_depth(D)

| robot | demand levels | depth differs | subset identity only |
|---|---|---|---|
| G1 | 30 | 1 (at D = 6.50, peak 3 vs continuous 4) | 12, spanning D 0.25 to 6.25 |
| H1 | 25 | 0 | 0 |

Depth is robust to the capacity ambiguity: it changes at exactly one of 30 G1 demand levels
and at none of H1's. The 12 identity-only differences are the minimal single group at low
demand (ankles under peak, elbows under continuous), where both give depth 1.

## Supporting view — best subset of each size (diagnostic, not the object)

| k | G1/peak best subset | v (m/s) | dv/dk | H1/peak best subset | v (m/s) | dv/dk |
|---|---|---|---|---|---|---|
| 1 | ankles | 2.72 | 2.72 | knees | 4.35 | 4.35 |
| 2 | knees+hips | 5.96 | 3.24 | knees+hips | 5.65 | 1.30 |
| 3 | ankles+knees+hips | 6.57 | 0.61 | ankles+knees+hips | 6.19 | 0.54 |
| 4 | knees+hips+shoulders+elbows | 7.06 | 0.48 | ankles+knees+hips+shoulders | 6.29 | 0.10 |
| 5 | ankles+knees+hips+shoulders+elbows | 7.80 | 0.74 | ankles+knees+hips+shoulders+elbows | 6.30 | 0.01 |
| 6 | ankles+knees+hips+waist+shoulders+elbows | 7.82 | 0.03 | n/a | | |

## Stated predictions, observed outcomes after the fix

**Prediction 1, both robots clear body weight.** Holds. G1 7.82 m/s (312 cm), H1 6.30 m/s
(202 cm). Both values rose after the fix, as expected when a forced constraint is removed.

**Prediction 2, H1's ankle group excluded at nearly all demand levels.** **Does not hold after
the fix.** Before the fix, ankles were absent from the best subset at k=1 through k=4 on both
robots. After the fix, G1's ankles appear at k=1, 3, 5 and 6, and are the minimal sufficient
single group for G1 at demands up to 2.5 m/s. H1's ankles appear at k=3, 4 and 5. The earlier
ankle exclusion was substantially an artifact of the mandatory-maximum-height takeoff, which
charged potential energy for heel rise that the ankle could not repay. The Task 2
interpretation of this as a structural human-robot divergence is withdrawn.

**Prediction 3, H1's missing waist shifts its transition.** G1's waist enters the best subset
only at k=6 and adds 0.03 m/s there. H1's frontier shows no visible shift attributable to the
waist's absence. Jumping is a weak discriminator for trunk recruitment.

## Observation: actuator speed against torque

G1 reaches 7.82 m/s at 33.3 kg; H1 reaches 6.30 m/s at 51.4 kg. H1 has more than twice G1's
knee torque (300 vs 139 N*m) and lower joint speeds throughout (knee 14 vs 20 rad/s, hip 23 vs
32, ankle 9 vs 30). The gap narrowed considerably after the formulation fix, from 7.50 vs 4.39
to 7.82 vs 6.30, so the Task 2 figure of "roughly 70%" was inflated by the same artifact. On
a per-kilogram basis the two remain far apart. This is descriptive; no dynamic solve has been
run.

## Effective n
Each row is one configuration of one robot under one capacity set. G1's 126 rows are 63
subsets times 2 capacity sets on a single machine, not 126 independent samples.
