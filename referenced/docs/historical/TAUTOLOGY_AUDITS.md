# TAUTOLOGY_AUDITS (Phase 9, V.4)

Question for each claim: is the relationship a consequence of how the quantities are defined?

## CLAIM-MECH-02 — "work migrates toward strong joints" — FAILS (largely by construction)

**Measured.** For each capacity ratio r (spec map, faithful 1 ms replays, 4 seeds each), compare the
observed positive-work shares w_i with the capacity-power shares c_i = P_i / sum P_j, where
P_i = sum over the group's joints of tau_i * omega_i / 4 (the peak of the linear torque-speed
envelope) scaled by the morphology's (tau, omega) factors s_i^2.

**Algebra.** A max-height objective maximises sum_i W_i subject to W_i <= integral of P_i(t) dt
over the push-off. If every joint runs near its power peak for the same push-off time T,
W_i ~ P_i T and w_i = W_i / sum W = P_i / sum P = c_i: the share equals the capacity share
identically, independent of any coordination principle.

**Numbers.** corr(c, w) = 0.75-0.97 across the 9 ratios; total-variation distance 0.09-0.15. The
participation-ratio curve over r tracks the PR of c itself (e.g. r=+0.5: 3.78 vs 3.77; r=0: 4.66
vs 4.71). **Verdict: the headline of MECH-02 is mostly definitional.** The informative residual is
the 0.09-0.15 departure (joints NOT used in proportion to power: the waist is under-used at every
r, the ankle over-used at r > 0).

## CLAIM-PR-01 — "push-off dimensionality rises with demand" — PASSES (with a ceiling caveat)

**Algebra.** PR = 1 / sum w_i^2 over positive-work shares. Nothing in the definition ties PR to
demand: a low-demand jump can be produced by any subset, including all joints lightly
(PR -> 6) or one joint (PR -> 1). The low-demand value is an optimizer choice, not an identity.
The target-matching objective has no cost on how many joints participate; the torque-reserve
formulation actively penalises peak utilisation, which would favour spreading (higher PR) at every
demand - the opposite of the observed low-demand concentration - and the rise persists there.

**Caveat (partly definitional ceiling).** At maximal demand the optimum saturates toward using
joints in proportion to capacity (MECH-02 algebra), so the PR plateau (4.5-4.7) is approximately
PR(c) = 4.66. The RISE is empirical; its CEILING is set by the capacity distribution.
Duration: PR also rises with push-off time at fixed demand (both coefficients significant,
faithful replay: demand +1.24 [0.78, 1.70] per m/s, T_push +9.6 [3.9, 14.8] per s).

## CLAIM-AN-03 — "knees carry the largest capacity elasticity of required depth" — FAILS (property of the bound)

**Algebra.** bound(S) = sum_{i in S} min(W_rom,i, W_power,i, W_cond,i) - M g dz. The elasticity of
required_depth with respect to log capacity of group g is non-zero only where changing that
group's term moves a subset's bound across a demand level; to first order it is proportional to
that group's term in the bound. With knees holding the largest share of the G1 bound (0.38 in
bank v2), the ranking follows from the bound's additive composition and the capacity spec, not
from any movement principle (this is the Phase 6 E3.3 question, answered).
**Verdict:** true of the specification, not a finding about movement. Keep only as a design-time
fact ("the knee is the capacity bottleneck in this bound").

## Previously caught (for the record)
- Phase 1 "work share tracks capacity share" (tautology, same algebra as MECH-02).
- Phase 5 Branch C self-normalised metric (caught before reporting).
