# Falling as movement (2026-11-02)

Rohit: a body that never falls is unnatural. Falling well is part of the movement campaign, not an error of it. In martial
arts you learn to fall: you don't post a straight arm and break the wrist; you roll, brace with the forearms, roll over and
stand up. The robot should do the same: the optimal movement derived from intrinsic components, with a humanizing harness
around it.

## The movement has four phases, one objective

1. **Decide (commit).** The recoverability margin already says, around the end of the push, whether balance can be held:
   κ = ξ0/(d_edge + reach). κ ≥ 0.7: 0/10 recovered; 0.5–0.7: 4/32. A body that fights a lost balance falls worst (late,
   stiff, arms flailing). Commit early, when the margin says the push is lost, so the fall has time to be shaped. The
   margin policy gives a continuous version: hold < 0, best step < 0 and still falling ⇒ fall.
2. **Shape (descend).** Lower the COM before impact (crouch: less potential energy to dissipate, shorter drop). Turn
   so the first contact is a broad, padded surface on the side of the fall (the forearm-shoulder-back line), not a
   point (wrist, head, knee cap).
3. **Absorb (contact).** Spread impulse over time and area: a chain of contacts (forearm → shoulder → back/hip) and a
   roll that turns translational kinetic energy into rotation and then into joint work. Joints yield (negative work,
   within torque and speed ratings) rather than lock.
4. **Recover (get up).** End in a known posture (side-lying or supine), then a get-up sequence (roll to the side → hands
   and knee → squat → stand), itself a balance problem the stance controller already solves at the end.

**Objective (intrinsic, physics only):** minimise Σ_parts w_part · (peak normal force / BW)^p + λ · peak |q̇|/rated speed,
subject to no head contact and no wrist load above the wrist rating with a straight elbow. Then the time to standing.
The weights come from part fragility (head ≫ wrist > elbow > knee > shoulder/hip/back/pelvis), not from style.

## The humanizing harness (breakfall rules as structure, ukemi)

- **Chin tucked / head away:** head geom never in contact (G1 has no neck; the torso pitch/roll and arm frame carry this).
- **No straight-arm post:** the elbow is flexed before any hand contact; the forearm lands flat, not the wrist point first.
- **Slap and spread:** the arms touch first and briefly, taking part of the vertical impulse ahead of the trunk.
- **Roll along a diagonal:** shoulder → back → opposite hip, never down the spine or onto the knee cap.
- **Direction-dependent forms:**
  - backward: sit-back (crouch, sit on the hips and roll onto the back);
  - forward: forearm breakfall or a forward shoulder roll;
  - sideways: side breakfall (yoko ukemi).

Implementation shape: a small set of fall primitives, one per form, each a parameterised posture-and-compliance
schedule. The parameters are optimised per fall situation against the intrinsic objective, and the primitive is chosen
by the fall direction. The harness constrains the search to human-like forms. The objective, not the harness, decides the
numbers.

## Benchmark (gf1)

- **Rows:** every gb1 failure of the current balance version (dev for building, held-out once per frozen version).
  Strip rows are excluded: the strip scene has no floor under it.
- **Score per fall:** peak force per part (BW), impulse, first-contact speed, head contact, wrist load with a straight
  elbow, peak joint speed vs rated, kinetic energy at the end, final posture. Then the get-up: back on the feet and
  quiet (the same quiet rule as gb1).
- **Baselines:** rigid statue, soft (compliant PD on the commit pose), limp. **Combined score:** a push is handled if it
  is either recovered upright or ends in a safe fall followed by a successful get-up. That is the score the campaign
  climbs toward 100%.

## Plan

- **F0 — baseline.** How G1 falls today (rigid / soft / limp at the late commit point), `ufall.baseline`. Running.
- **F1 — early commit.** Commit at the margin's verdict, not at tip-over; measure the time gained and the COM height
  at commit.
- **F2 — breakfall primitives.** Backward sit-back, side breakfall, forward forearm breakfall; parameters (crouch depth,
  arm pre-position and elbow flexion, trunk turn, compliance schedule) optimised by CMA-ES per fall-direction class on
  dev falls against the intrinsic objective.
- **F3 — get-up.** From side-lying and supine to stand, on the stock model and within ratings.
- **F4 — combined score on gb1 held-out:** recovered or safe-fall-plus-get-up.

## Revision 2026-11-02 (Rohit): derive, don't tune. Expanded intrinsic properties

The fall must come out of first principles, not tuned primitives. The intrinsic property set grows from mass, inertia
and actuator ratings to:

1. **Load capacity per contact (structural fragility), derived.** A contact force f produces J_cᵀf. With the joints
   holding, the body responds as one rigid body, and every actuated joint carries the internal torque
   τ_int = (J_cᵀf)_a − M_ab M_bb⁻¹ (J_cᵀf)_b. The capacity is C_i(n) = min_j τ_rated_j / |τ_int,j(n)| (`ufall.intrinsic`).
   No fragility weights: the wrist is fragile because a force there loads a chain of small motors with leverage over
   the whole body's mass.
2. **Effective mass at the contact.** m_eff = 1/(nᵀJ_c M⁻¹ J_cᵀn). The impulse of a touchdown at normal speed v_n is
   about m_eff·v_n. Its ratio to capacity, m_eff/C, says which parts can take a hit.
3. **Direction of the load.** Capacities are 3–8× lower for tangential than for normal loads, so the contact point must
   not skid or scrape. Rolling (contact point at rest relative to the ground) is the derived answer.
4. **Rollability of a posture.** The convex hull of the body in a posture, and which link supports it as it turns
   about the rolling axis (support map), with the radius of curvature between support points. A good roll shape keeps
   every support point on high-capacity links and has no corners (a corner is an impact).
5. **Energy budget.** Kinetic plus potential energy at commit, against what can be dissipated: joint negative work
   within ratings, plus the conversion of translation into rotation in the roll, then friction.

**One objective, no weights:** minimise the worst utilisation max_i F_i(t)/C_i(n_i(t)) over the whole fall. Head contact
is the only declared input (sensor payload, zero tolerance).

Derived results (G1 stock, standing posture, `results/unified/fall/intrinsic.json`):
- Capacity straight down, in BW, with mass over capacity in brackets (lower = better at taking a hit):
  pelvis 16.8 [1.7], knee 4.2 [2.8], hip 3.9–4.3 [3.2], torso/back 8.1 [3.5], wrist 0.99 [4.8], hand 0.35 [5.7],
  elbow 1.13 [7.0], shoulder 1.28 [7.2].
- Read as rules, these are the human breakfall rules derived from the body:
  - land on the seat and roll onto the back;
  - never post a hand;
  - use the arms only for an early, light slap, never for the landing;
  - roll rather than slide.
- F0 rescored as utilisation: every baseline fall exceeds capacity (rigid 17/17, soft 16/17, limp 17/17). The median
  worst utilisation is 10.5 / 8.1 / 6.9×. The worst part is the shoulder in rigid and soft falls (11/17) and the wrist
  in limp falls (10/17): the classic human fall injuries.

Plan replaces F2's tuned primitives:
- **F2a** — compute the support map and rollability of candidate whole-body shapes (tuck, sit-back, side). These are
  generated from the intrinsic map, not from a style library.
- **F2b** — a trajectory optimisation of the fall with the single objective above (contacts emerge, nothing scripted):
  the "ninja roll" should appear as the solution.
