# The viability program (2026-11-03)

Rohit's framing, adopted as the program. Balance, stepping, falling, rolling and standing up are not separate
problems: they are different trajectories through one physically constrained state space. The question at every
instant is *what motions remain possible given the state and the capacities of the components*; the named strategies
are outcomes of that question, never inputs to it.

## 0. The hypothesis, sharpened (review of 2026-11-03)

Not "movement is whatever keeps every component within its capacity" — staying under the ratings guarantees neither
balance nor recovery. The claim is:

> **A movement is a dynamically admissible trajectory through the robot's physical state space, and balance is the
> continued existence of such a trajectory to a desired stable state.**

The task outcome, the physical properties and the admissibility constraints are specified; the trajectories are
discovered computationally. Capacity is one part of admissibility, not the definition of movement.

## 1. The object

State x = (q, q̇), floating base and joints. Admissible inputs U(x): what the actuators, joint ranges and contacts
allow. The recoverable set

    V = { x₀ : ∃ u(t) ∈ U(x(t)) with the trajectory admissible throughout and reaching a stable standing state }

(a viability kernel with a target: a reach-avoid set). It sorts every state into three outcomes:

- **A — hold.** An admissible motion keeps the body up on the present support (ankles, hips, trunk, arms).
- **B — change support.** The present support is insufficient; a reachable new contact (a step, a brace) makes
  stabilisation possible.
- **C — descend and recover.** No upright recovery is admissible; the body takes a controlled fall, settles in a
  resting state from which standing is feasible, and stands.

"COM over the feet" is neither necessary (B) nor sufficient (falling too fast inside the polygon). The margin κ is
a fitted predictor of the A/B boundary on one executor; it is to be *tested against* V, not used in its place.

## 2. The utilisation ρ, as implemented and as proposed

    ρ(t) = max { |τ_j| / τ_rated,j ,  |q̇_j| / ω_rated,j ,  contact / structural terms }

| term | status | source |
|---|---|---|
| actuator torque against rating | modelled; **clipped to rating in the plant** (never reads > 1 by itself) | vendor |
| hard-stop torque (joint range limit) | modelled; read from the simulator's limit constraint forces | model |
| joint speed against rating | modelled | vendor |
| head contact | declared rule (sensor payload) | declared |
| rigid-chain proxy τ_int (contact wrench, joints held) | recorded, not scored | `ufall.capacity` |
| per-link normal force (BW) | recorded; **links are unrated** (no vendor data) | — |
| thermal, torque-rate limits | not modelled: no vendor data | — |

The realised demand across an actuated joint is actuator + passive + hard-stop torque = (M q̈ + h − J_cᵀλ)_a with the
actual q̈, read from the simulator each step. Stage-1 audit (D006): the forward force balance reconciles to 1.5%
(the `implicitfast` integrator's implicit term), `mj_inverse` to 5.7% (not used). Since the actuator part is clipped,
an overload in the model can only appear as hard-stop torque, speed, or a head/link hit. On D006 the rigid proxy
read 3.3× for the movement the table search preferred; the realised demand read **12.8×, at the waist roll stop**.
The proxy is retired from the objective.

What this leaves open, stated: a limp crash onto an unrated link registers only through stops, speed and the head
rule. A per-link force bound is a declared input the project does not have.

### 2a. Three constraint families, kept apart

The realised demand above compares actuator + passive + hard-stop torque to the *motor* rating. That is a diagnostic,
not a validated structural metric: the rating describes what the motor can produce, not what the stop, gearbox,
bearing or link can survive. A 12× hard-stop reaction is a serious event, not a proven 12× structural overload; and a
link can be damaged while every actuator reads under 1.0. The record (`ufall.capacity.Scorer.families`) therefore
reports three families in their own units and no single motor-normalised "safety" number:

| family | measured | outstanding |
|---|---|---|
| actuator | torque and speed against the vendor rating (torque clipped to rating in the plant) | continuous vs dynamic ratings |
| joint mechanics | hard-stop reaction torque (N·m, peak) and impulse (N·m·s) per joint | structural limits of stops and transmissions |
| body contact | per-link peak normal force (N) and impulse (N·s) | survivable loads per link |

The search objective still uses the modelled terms (actuator torque and speed, hard-stop reaction as a penalty,
head contact forbidden), because those are the only bounds the model has. **A score of 1.0 means no modelled
constraint was exceeded; it does not mean the movement is mechanically safe.** Example (D011, J = 1.0): hip link
peak 6.1 kN, 18.6 body weights, on an unrated link.

## 3. Mechanisms the solver may use (candidates, not prescriptions)

- **Ankle:** CoP authority bounded by foot geometry, friction, normal force and ankle torque; the largest corrective
  impulse over a window is derivable.
- **Hip / upper body:** Ḣ = Σ (rᵢ − r_COM) × fᵢ + Σ mᵢ. Internal motion redistributes momentum and reshapes the
  contact forces; it cannot change total angular momentum without external torque. The hip-strategy budget
  (≈ 4 kg m²/s available vs 1–2 needed on the strip rows) is this equation.
- **Step:** the reachable foot region R_foot(x, T) under joint limits, collision, dynamics and ratings, then whether
  any reachable support admits stabilisation.
- **Combinations** overlapping in time, when the dynamics permit them.

## 4. Objective and constraints

Safety-critical requirements are constraints, performance is the objective:

    min over admissible trajectories   max_{t,j} ρ_j(t)
    s.t. full dynamics, actuator and contact limits, collision, the terminal set of the task

The terminal set distinguishes the tasks (upright and quiet; settled and recoverable; standing). The substrate is
shared. **An empty feasible set is reported as such**, never returned as a finite-penalty trajectory. In the current
sampling search (CMA-ES over keyframes) the constraints are encoded lexicographically (head +10, unfinished +5,
divergent 1e3) and a best J ≥ 10 is reported as *infeasible in this family*; the family's limits are stated with the
result. CMA-ES is the offline discovery tool; the controller is to be a receding-horizon constrained optimiser.

## 5. Stages

| stage | work | criterion | status |
|---|---|---|---|
| 1 Physics audit | realised joint demand from the simulator's force balance; proxies retired | reconciles with simulator forces | **done** (1.5%; proxy retired) |
| 2 Balance oracle | feasible recoveries from the 25 dev failures, states at several times, several seeds, binding constraint recorded | recoveries missed by v5.1, or a defensible search bound | positive control (B) running; first pass was a kneel attractor; v2 shaping 16/100 done, 0 recovered |
| 3 Unified balance solver | ankle, hip, arm and step inside one constrained optimiser | held-out recovery up, within limits | — |
| 4 Viability frontier | approximate V across disturbances; test κ against it | predicts unseen outcomes with calibrated uncertainty | — |
| 5 Falling and rolling | joint search over commit time, contact transitions, load distribution; 3–4 keyframes, contact-indexed switching, then contact-implicit | settled falls within validated limits | 2 keyframes done (6/18 at the modelled floor on both timesteps); c4 written, deferred behind A–C |
| 6 Get-up | feasible paths from the actual post-fall rest states to standing | within limits | — |
| 7 Integration | balance → fall → recover on held-out rows, no oracle, no resets | handled rate | — |

### The next development cycle (review of 2026-11-03): recoverability before more falling

Order, ahead of broadening the fall search:

- **A — Verify feasibility independently.** Dynamics reconciled with actuator and contact forces (done, 1.5%);
  joint-stop reactions and link loads reported separately in physical units (done, §2a); simple known configurations
  before complex falls (stand: base force = BW, util 0.17; to extend: squat, one-leg stand, a known hard-stop event).
- **B — Establish that the oracle can recover.** Positive control: a ladder of pushes from the settled stand on flat
  ground, rising impulse, stepping permitted; v5.1's own outcome on each rung beside the oracle's (`ufall.control`).
  The oracle is admissible as a classifier only if it recovers every rung v5.1 recovers; the first rung v5.1 fails
  and the oracle recovers is the first independently replayable recovery v5.1 cannot produce.
- **C — Latest recoverable instant.** For each failure, search from several states along the original trajectory;
  record when upright recovery stops being found and when safe descent is still found. Transition windows, not a
  fixed tuck-derived commit rule. (The +0.1/+0.2/+0.3 s snapshots are the first slice; earlier states, during the
  push, are to be added.)
- **D — Validate the four-keyframe family** against the two-keyframe one under identical constraints, seeds and
  independent replay (both timesteps, contact-model variation); an improvement counts only if it survives replay and
  does not rely on hard-stop impacts. Deferred behind A–C.

Two timestep tests, kept distinct: *numerical sensitivity* replays the same commit state at 0.5 ms
(`traj verify_same`); *pipeline sensitivity* replays the movement from the state the pipeline produced at 0.5 ms
(`traj verify`). The first isolates integration; the second includes the balance phase.

**Immediate objective:** one independently verified, physically feasible recovery that v5.1 cannot produce, then its
systematic expansion across disturbances. Not another reduction in a fall objective that may be exploiting a
modelling limitation.

### The counterfactual recoverability experiment (stage 2 as it will be run)

For each of the 25 dev failures: save the state at push end and at +0.1, +0.2, +0.3 s; search upright recovery
(keyframes incl. stepping) from each, several seeds; record which constraint binds; where none is feasible, search
controlled falls from progressively earlier states; verify the chosen trajectories at 0.5 ms. Each row is then
classed: physically infeasible (no admissible recovery under strong search; a certificate only in a restricted
model) · controller insufficiency (feasible, v5.1 fails it) · contact insufficiency (needs a new support) · timing
insufficiency (was feasible earlier) · model discrepancy (hinges on contact/actuator assumptions).

## 6. The decision to fall

Two feasibility values, from the same substrate: V_upright(x) and V_fall→recover(x), each with a robustness
margin. Attempt upright recovery while it is robustly feasible; switch to a controlled fall *before* that option
disappears. The current commit rule (margin < 0 and head time-to-impact ≤ reach time) is the placeholder; it is
replaced by the two-value comparison once stages 2 and 5 produce the values. A fall's terminal state is scored for
recoverability (stage 6), not only for load.

## 7. What would make it a result

Not that G1 falls and gets up. That one capacity-based machinery produces hold, step, fall, roll and get-up without a
prescribed movement for any of them, and transfers:

- **Level 1** unseen disturbances (magnitude, direction, duration, friction, terrain) — the gb1 held-out set.
- **Level 2** changed configuration (payload, posture, available surfaces).
- **Level 3** degraded components (one actuator's torque or speed reduced, a mass moved, an arm disabled) with no
  retuning.
- **Level 4** another embodiment with its own parameters — **deferred under the standing G1-only rule**; it is the
  decisive test and is Rohit's call to open.

Baselines owed: model-based balance and whole-body MPC baselines, since "physical limits in an optimiser" is not
novel by itself; the claim is the unified, transferable derivation.

## 8. Standing decisions carried into the program

G1 only (Level 4 deferred). Stock model and vendor ratings; every model edit listed. No preregistration unless a
claim is headed for publication. Both timesteps. Existing `ufall.traj`, `ufall.capacity`, `ufall.oracle` are kept
as the first engine and as baselines; the engine evolves toward full constrained dynamics and reachability.
