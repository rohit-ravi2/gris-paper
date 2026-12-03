# Movements derived from intrinsic component capacity (2026-11-03)

The catalogue under `docs/VIABILITY.md`: every item is one trajectory class through the same recoverable set V,
scored by the same realised utilisation (actuator + hard-stop torque and speed against rating; `ufall.capacity`).

One idea, applied at every point of the campaign, in its sharpened form (VIABILITY §0): **a movement is a
dynamically admissible trajectory through the robot's state space; balance is the continued existence of one to a
stable standing state.** Capacity is part of admissibility, not the definition. Nothing is declared about form. The inputs are the stock model (masses, inertias, joint ranges),
the vendor ratings (torque, speed), the contact model, and one declared rule (no head contact: sensor payload).
Everything else is derived, by computation or by search against one objective.

## The intrinsic quantities (all computed, none fitted)

| quantity | definition | where |
|---|---|---|
| Load capacity of a part, C_i(n) | min over joints j of τ_rated,j / \|τ_int,j\|, τ_int = (J_cᵀf)_a − M_ab M_bb⁻¹(J_cᵀf)_b, root-free | `ufall.intrinsic` |
| Effective mass at a contact, m_eff | 1 / (nᵀ J M⁻¹ Jᵀ n) | `ufall.intrinsic` |
| Vulnerability | m_eff / C (what one touchdown costs against what the part can take) | `ufall.rollability.vuln_map` |
| Load direction | tangential capacity is 3–8× below normal → roll, do not slide | `intrinsic.json` |
| Reach time to a posture | identified by a probe with the actual gains and ratings (gravity and contact off) | `ufall.harness.reach_time` |
| Time to impact | z + v t + ½ a t² = 0 from the head's measured state | `ufall.harness.time_to_impact` |
| Speed utilisation | peak \|q̇\| / rated speed | `ufall.traj` |
| Utilisation (live) | τ_int = G_a − M_ab M_bb⁻¹ G_b for the full contact wrench G = Σ J_iᵀ f_i (normal + shear), actual posture, the trial's own mass, against τ_rated — recorded as the rigid proxy; the objective uses the realised demand (actuator + passive + hard-stop) and speed | `ufall.capacity` |
| Three constraint families | actuator (torque, speed vs rating) · joint mechanics (stop reaction N·m, impulse) · body contact (link force N, impulse); separate units, no single safety score | `ufall.capacity.Scorer.families` |

## The list

Status: **D** derived and measured · **S** search running · **N** next · **O** open.

### Falling

1. **D — Which parts may carry a load.** Capacity straight down, in body weights: pelvis 16.8, torso 8.1, knee 4.2,
   hip 3.9, foot 4.1, shoulder 1.28, elbow 1.13, wrist 0.99, hand 0.35. The human breakfall rules fall out of this
   table: land on the seat, never post a hand, arms only for an early light slap.
2. **D — Which parts may take a hit.** Vulnerability m_eff/C: pelvis 1.7, knee 2.8, hip 3.2, torso 3.5, wrist 4.8,
   hand 5.7, elbow 7.0, shoulder 7.2. The trunk takes hits; the arm ends do not.
3. **D — Roll, do not slide.** Tangential capacity 3–8× lower than normal, so the contact point must be at rest
   relative to the ground: rolling is the derived answer to the load direction.
4. **D — Stiff in the air, compliant on contact.** Nothing to absorb before touchdown (reach the posture fast); joints
   yield after it (negative work within ratings). Both from the same ratings.
5. **D — When to give up (commit).** Lost (best margin over all balance actions < 0) and head time-to-impact ≤ identified
   reach time. On dev: 0–1 false commits in 34, commit at ~44° instead of 60°.
6. **D — Why no static shape exists.** Hull support maps over four rolling planes: G1's wrists are on the hull in every
   plane of every reachable symmetric posture (weak arc ≥ 0.44). The protection has to be a sequence, not a shape.
7. **S — The fall itself (F2b).** From the saved commit state, search two keyframes, their timing and the stiffness,
   scored by max utilisation (feet and joint speed included, head forbidden, must end at rest). Table-scored
   (normal force / standing capacity) on all 19 dev falls: no head hits, all at rest, 1 under 1.0, 18 at 1.09–1.91,
   speed binding in 10 — a floor of the two-keyframe family. The table under-read: it ignored shear, posture and
   payload (D006 1.5× → 3.3× live). Rerun under the live score in progress.
8. **N — The roll.** Expected to emerge from 7 when the search is given more keyframes: a roll is the trajectory that
   keeps the contact point at rest (3) on high-capacity links (1) with no corner (an impact ~ ω r sin φ).
9. **N — Falls that cannot be made safe from the commit state.** Whatever 7 leaves above 1.0× is a bound on commit
   timing, not on the fall: the gap says how much earlier the body had to give up. That feeds back into 5.

### Getting up (F3)

10. **N — The get-up as a capacity path.** From the rest state of 7, search the same way with the objective "standing
    and quiet, every utilisation ≤ 1". Each intermediate support (side, seat, knee, foot) must carry the body within its
    C; the feasible chain (side-lying → seat → kneel → squat → stand) is whichever sequence of supports the capacities
    allow, not a script.

### Balance (the same intuition, extended)

11. **D — The angular-momentum budget (hip strategy).** Waist + hip pitch torque × time available ≈ 4 kg m²/s; the
    κ < 0.4 strip failures need ~1–2. Derived; the executor cannot yet produce it (OPEN since v5.1).
12. **N — Reach, derived instead of fitted.** κ = ξ0/(d_edge + reach) uses a reach and a T_eff (0.24 s) fitted on this
    executor. The intrinsic version: the farthest foot placement reachable within rated joint speed and torque in
    time T, from the actual state. Same probe as the reach time in the fall arc.
13. **N — Ankle authority.** The CoP shift an ankle can hold is τ_ankle,rated / (m g) against the foot's half-length:
    the derived size of the ankle strategy's room, a term of d_edge that is currently geometric only.
14. **N — The balance oracle.** Save the state at the end of the push (no policy), search the recovery movement with
    the same keyframe/stiffness controller, score "upright and quiet, all utilisations ≤ 1". This is the
    capacity-limited bound on recoverability that PROGRESS asks for before calling κ ≥ 0.5 rows impossible, and it
    separates physically lost rows (→ commit, fall well) from executor-lost rows (→ fix the executor). Same code as 7.
15. **N — One commit rule for both arcs.** When the oracle says lost, the fall begins: the threshold in 5 (margin < 0)
    is replaced by the derived verdict of 14, and the commit time is the latest time at which 7 still finds a fall
    under 1.0×.

### Combined score (F4)

16. **N — Handled = recovered, or safe fall + get-up**, on gb1 held-out once per frozen version. The number the
    campaign climbs toward 100%.

## What is declared, in full

- No head contact.
- The benchmark (gb1 rows, pass rule, horizon, both timesteps).
- The controller family the search may use (keyframes + PD stiffness within ratings). The family limits what can be
  found; it does not choose what is found.
