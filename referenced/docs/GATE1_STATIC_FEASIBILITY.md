# Gate 1 — static feasibility of the analytic pose bank

## 1. What was measured
For every pose in the bank, whether it can be held at rest. Solve the static equilibrium LP

    qfrc_bias(q, 0) = S tau + sum_c J_c^T f_c

minimising s subject to |tau_i| <= s*tau_max_i, unilateral normals f_n >= 0, and an inner
pyramid friction cone at mu = 0.9. s <= 1 means holdable; the torque margin is 1 - s. Candidate
contacts are built from geometry (any collision geom within 3 mm of the ground contributes its
support points) rather than from MuJoCo's instantaneous contact set, which degenerates to a
single point per foot when toe capsules sit 0.57 mm high.

Instrument validation: at the `knees_bent` keyframe the LP returns total normal force 327.08 N
against a body weight of 326.96 N, a 0.03% match, with exact equilibrium residual.

## 2. The numbers

| | crouch feasible | takeoff feasible | median torque margin |
|---|---|---|---|
| G1 | 39/63 (62%) | 38/63 (60%) | 0.938 |
| H1 | 7/31 (23%) | 5/31 (16%) | 0.947 |

**Feasibility is anti-correlated with analytic score.**

| | G1 | H1 |
|---|---|---|
| median analytic score, feasible poses | 3.65 m/s | 1.82 m/s |
| median analytic score, infeasible poses | **5.59 m/s** | **4.19 m/s** |
| top 5 by score that are feasible | 1/5 | 0/5 |
| top 10 by score that are feasible | 3/10 | 0/10 |
| best-scoring subset | **INFEASIBLE** | **INFEASIBLE** |

Failure mode is uniform: **24 of 24 G1 failures and 24 of 24 H1 failures are
centre-of-mass-outside-support. Zero are torque-limited.** Infeasible G1 crouches are far
deeper: median centre-of-mass height 0.347 m against 0.685 m for feasible ones.

## 3. The mechanism
The pose optimizer maximised kinetic energy as work minus potential-energy cost. Deeper crouches
buy more joint excursion and therefore more work, so the optimum pushed toward deep, leaning
poses. Its only balance guard was a support-polygon check, and that check computed the foot's
horizontal extent from `geom_rbound`, the circumscribed-sphere radius. G1's foot contact geoms
are capsules, so this inflated the support by 40 mm and admitted leaning crouches the robot
cannot hold. A capsule resting on a plane contacts along its axis segment; the radius sets the
contact height, not its width.

Corrected, the analytic support polygon now matches the geometric one exactly:
x[-0.0710, +0.0940], width 0.1650 m, against a previous x[-0.0910, +0.1140], width 0.2050 m.

This is the **fourth** occurrence of the same bug class in this project (robot_bound placement,
human_planar placement, branch_i placement, and now the support polygon).

## 4. Alternatives considered and rejected
- **Torque limits being the binding constraint.** Rejected: zero of 48 failures across both
  robots were torque-infeasible given a balanced contact set.
- **The contact set being too pessimistic.** Addressed before certifying: MuJoCo reported one
  contact per foot because toe capsules sat 0.57 mm high, which would have made almost every
  pose infeasible by knife-edge. Geometric candidate contacts fixed that, and the keyframe then
  certified with 97.7% torque margin.
- **The certificate being wrong.** Rejected by the weight match (0.03%) and zero residual.

## 5. What would change the conclusion
A contact tolerance materially larger than 3 mm would admit more support points and could rescue
some leaning poses. 3 mm is already generous against a settled penetration of 0.4 mm.

## 6. Caveats specific to this result
Static feasibility is a necessary condition for starting a jump from rest, not for passing
through a pose dynamically. A crouch that cannot be held might still be reachable and traversable
with momentum. That distinction is real and is why the rebuilt bank constrains the START pose
only.

## 7. Strongest next test
Dynamically hold a stratified sample of certified poses under their LP equilibrium torques and
confirm they stay at rest, and that non-certified poses fail in the predicted way.

## Tautology check
Not definitional. The LP could have certified every pose; feasibility is measured, and the
anti-correlation with analytic score is a measured property of where the optimizer was pushed.

## Consequence-tree classification: CASE C
Top solutions are frequently infeasible. The analytic optimisation must be rebuilt with static
equilibrium as a hard constraint and all affected branches re-run.
