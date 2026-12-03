# Universal balance — a first-principles framework

2026-11-02. Design document for the balance line on `unified`. It builds on J1 (WBC-QP) and J2 (scoreboard v1).

## 0. What the data says before we start

- Scoreboard v1: 24/51 held-out at both timesteps. Stored capture-point is 20/51, law v1 15/51.
- Step triggers: the executor's measured-DCM rule fired 157 times, the law 13 times. The execution layer did the work.
- Law v1 predicted all 51 trials recoverable. Its agreement with the WBC outcomes is 24/51, which equals the pass rate, so as a predictor it carries no information.
- Five situations fail on every body: slope (H07), 6 cm strip (H11), 40 ms delay (H14), rail grab and no-rail (H16/H17).

Root cause: **the predictor and the executor are different models with different constraints.** Law v1 reasons with a LIPM, analytic "sets" and a cost ranking. The WBC enforces friction cones, unilateral normals, torque–speed limits and the actual contact geometry. A prediction made in one model is not a statement about the other.

## 1. Definition

Let x be the full state: q, q̇, the contact set C, and the environment E (surfaces, graspable objects).

- Failure set F: any non-permitted contact (anything but feet on support surfaces, or hands on graspable surfaces), or COM height below h_fall.
- **Balance**: x is balanced iff x lies in the viability kernel V = { x : some admissible input keeps the trajectory out of F forever }. "Admissible" means vendor torque within its torque–speed envelope, friction cones, unilateral contacts and joint limits, with sensing delay δ.
- **Recovery to rest**: the stronger, testable version. Some admissible input brings x to a static equilibrium (the scoreboard's quiet-stance rule).

Universal means two things:
1. Nothing in the definition or the computation is specific to a body or a situation. A body is (M(q), kinematics, ratings). A situation is data: surfaces, μ, gravity direction, payload, δ, graspables.
2. Ankle, hip, arm, step and grab are not chosen from a menu. They are what the solution looks like in different regions of state space.

## 2. The exact reduced model: centroidal dynamics

For any body and any contacts, exactly:

    m c̈ = Σ_i f_i + m g                         (linear momentum)
    L̇   = Σ_i (r_i − c) × f_i                   (angular momentum about the COM)

Every balance strategy is a choice of where the contact wrenches act and how large they are:

- **ankle**: move the CoP inside the current support polygon;
- **hip / arm**: make L̇ ≠ 0, so the CMP leaves the CoP; bounded by how much centroidal angular momentum the joints can generate (the CMM A_G(q) and joint speed / torque limits);
- **step**: add a contact on a reachable surface;
- **grab**: add a hand contact. Its wrench cone is bounded by grip capacity, which comes from the hand law (J3). Same language for feet and fingers.

The feasible wrench set at each instant is the **actuation-consistent contact wrench cone**: friction cones at the actual contact points, intersected with what the joint torques can deliver through the contact Jacobians. This is the same constraint set the J1 WBC enforces.

## 3. The framework: one program, used for both prediction and execution

**Recoverability program R(x, E)**, a centroidal MPC over a horizon T:

- variables: COM trajectory, angular momentum trajectory, contact wrenches, and a contact schedule (which surfaces, when, where);
- constraints: the centroidal dynamics (exact), the actuation-consistent wrench cones of the scheduled contacts, angular-momentum capacity, swing-time feasibility for new contacts (derived from leg torque–speed), and the terminal condition "at rest inside the final support";
- objective: minimum time-to-rest, then minimum effort.

Then:

- **Prediction** = feasibility of R. Recoverable iff R is feasible. The certificate is the solution; the reason is the binding constraints.
- **Strategy** = the solution's structure (CoP only → ankle; L̇ used → hip/arm; new foot contact → step; hand contact → grab). Strategies emerge rather than being ranked.
- **Execution** = the J1 WBC tracks the solution's centroidal trajectory and contact schedule, receding-horizon, re-solved at 50–100 Hz. Prediction and execution share their constraints by construction.

Contact scheduling is discrete. Surfaces come from E as convex regions (floor, strip, stair tread, rail). Mixed-integer region assignment over a small number of steps (N ≤ 3) is exact in the convex relaxation of each region. Enumeration over region × foot × timing grid is the first implementation.

Situations become data with no new controller:

| situation | enters as |
|---|---|
| friction μ | cone width |
| slope | surface normal *and* gravity direction (cones built about the surface normal) |
| payload | m, c, inertia of the composite body |
| narrow strip | support region polygon; off-strip footholds are not regions |
| stair | a region at height h |
| sensing delay δ | the program starts from the model-predicted state at t+δ (forward-simulate the known input) |
| rail | a graspable region; hand contact cone from grip capacity |
| push | the initial state |

## 4. Making it fast enough

R is solved online (convex once the schedule is fixed; small). For speed and for analysis, R is also sampled offline per body to learn a **recoverability classifier / time-to-rest value** V̂(x). It is a body-specific fit of the same program, not a policy, and it is checked against R.

## 5. Predictions this framework makes (testable on the existing grid)

1. **Self-prediction.** R's feasibility agrees with the WBC outcome far above law v1's 24/51. Target ≥ 85%, with the calibration reported (Brier score, confusion matrix per body).
2. **The five all-body failures move.** Slope (surface-normal cones), strip (region-aware footholds), delay (forward-predicted state) and rail (grab as a contact) either pass or are correctly predicted unrecoverable.
3. **H1 B2** (the battery push every version fails) passes with a step.
4. **Transfer.** The same code, with no parameter changed, runs on G1, H1, T1 and the held-out Apollo, and the self-prediction accuracy stays in the same band.
5. **Strategy structure.** The fraction of recoveries using L̇ grows with push size before steps appear (ankle → hip → step ordering emerges, not imposed). This is the human-like harness Rohit asked for, derived rather than copied.

## 6. Build order (job queue inside the balance line)

| job | deliverable | check |
|---|---|---|
| U1 | `src/ubal/capture.py`: R with the current contacts only (0-step), linear CoP/CMP program | prediction accuracy vs the 102 scoreboard-v1 outcomes, against law v1's 24/51 |
| U2 | angular-momentum capacity from A_G(q) and joint limits; CMP ≠ CoP | accuracy and the hip-strategy rows |
| U3 | regions from E plus N-step schedule enumeration | step rows, strip, stair |
| U4 | surface-normal cones and gravity, delay forward prediction | slope, delay rows |
| U5 | hand contact as a region with grip-capacity cone (needs J3) | rail rows |
| U6 | WBC tracks R's solution (receding horizon), replacing LawStepper | scoreboard v2 on the same grid, by hash |
| U7 | offline V̂ per body; transfer test on Apollo | prediction 4 |

## 7. Prior art (read before claiming)

The pieces are known: capturability and N-step capture regions (Koolen, Pratt et al. 2012), contact-wrench-cone stability (Caron et al. 2015), centroidal momentum (Orin and Goswami 2008/2013), and mixed-integer footstep planning in convex regions (Deits and Tedrake 2014). The candidate contribution is not any one of them. It is a single body-derived program that is both the predictor and the executor, measured by self-prediction accuracy and transfer across bodies and situations with nothing retuned. That claim stands or falls on predictions 1 and 4.
