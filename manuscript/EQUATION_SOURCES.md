# EQUATION_SOURCES — map from every numbered equation to its source (revision r2)

Manuscript: `manuscript/main.tex` (r2, compiled 2026-12-02). Source tree (read-only): `/home/rohit/work/robot-framework/g1-full/`.
v1 map: `manuscript-v1/EQUATION_SOURCES_v1.md`. Each numbered equation carries a `% SOURCE:` comment on the line above it
in the tex. In r2 the main text (sections 1–8) names no file or function; the function names are in Appendix B,
Table "Numbered equations and their sources", and the paths are here and in Appendix C.

Status column:
- **code** = the equation is what the named function computes (re-read against the function in r2 where marked ✔).
- **doc** = stated in the named document; the paper adds nothing.
- **paper** = definition, standard inequality or derivation made in this paper; NOT in the code. The text says so.
- **heuristic** = computed by the code but not a proved bound; the text says so.

| eq. | label | section | source (function or document) | status |
|---|---|---|---|---|
| (1) | `eq:envelope` | 3.4 | `src/branch_i.py rollout()` (inline: `frac = max(0, 1-|w|/om)`; driving side capped at `tau*frac`, absorbing side at `tau`) ✔; `src/throw.py rollout()`; helper `motor_envelope()` same driving cap, not called | code |
| (2) | `eq:ppeak` | 3.4 | `src/robot_bound.py RobotBody.peak_power()` (`tau*omega/4`) ✔; `src/bound.py` module docstring | code |
| (3) | `eq:brake` | 3.4 | `src/branch_i.py backemf_brake()` (`ramp=0.1`) ✔; `OVERSPEED_TOL = 1.10` ✔ | code |
| (4) | `eq:fangle` | 3.4 | `src/bound.py Body.f_angle()`, `Body.tau_avail()` ✔; `src/human_planar.py Human.f_angle()` | code |
| (5) | `eq:pointwise` | 3.5 | consequence of Eq. (1)/(4): driving torque is zero for |ω| ≥ ω_max | **paper** |
| (6) | `eq:wpow` | 3.5 | `src/bound.py Body.peak_power()` × T in `subset_bound()` ✔ (max of f over a grid between the two endpoint angles); `src/robot_bound.py evaluate()` (`wp`) ✔ | code; the statement that the sup must be over the visited path, and that the code's interval equals it under a monotone sweep, is the **paper's** |
| (7) | `eq:wrom` | 3.5 | `src/bound.py Body.work_rom()` (`abs(trapezoid(...))`) ✔; `src/robot_bound.py RobotBody.work_rom()` (`tau*abs(th1-th0)`) ✔ | code. r2 writes the integral between ordered endpoints, matching the code's absolute value |
| (8) | `eq:wcond` | 3.5 | `src/robot_bound.py RobotBody.work_conditional()` (`frac = max(0, 1 - wbar/omega)`, `tau*frac*dth`, `dth = abs(th1-th0)`) ✔; `src/bound.py Body.work_conditional()` (`abs(trapezoid(tau*f*frac))`) ✔ | code for the expression; proof for flat f is the **paper's** (Prop. 1); **heuristic** for angle-dependent f (counterexample in App. B.2) |
| (9) | `eq:jensen` | 3.5 | Proposition 1 (Jensen's inequality on the concave majorant of g) | **paper**; proof in Appendix B.1 |
| (10) | `eq:fouru` | 3.5 | `docs/historical/FINDINGS_LEDGER.md` F-001 (first identity, 4u(1−u)); second identity (1−u) immediate from the flat forms | doc + trivial algebra. Domain stated: flat f, 0 ≤ u ≤ 1 |
| (11) | `eq:wmin` | 3.5 | `src/robot_bound.py evaluate()` (`u = min(wr, wp, wc)`) ✔; `src/bound.py subset_bound()` (`w_u`) ✔ | code |
| (12) | `eq:ke` | 3.6 | `src/robot_bound.py evaluate()` (`KE = W - M*G*dz`, `v = sqrt(max(0, 2KE/M))`) ✔; `src/bound.py subset_bound()` ✔ | code; assumptions (E1)–(E3) are stated by the **paper** (the code does not state them) |
| (13) | `eq:bhat` | 3.6 | `src/robot_bound.py optimize_subset()` (random scan, max-height pose by L-BFGS-B, Nelder–Mead refinement) ✔; `frontier()` | code (numerical search; a lower estimate of (14)) |
| (14) | `eq:bstar` | 3.6 | definition | **paper**; not computed anywhere |
| (15) | `eq:mono` | 3.6 | `src/robot_bound.py optimize_subset()` docstring (set-inclusion argument) ✔; `check_monotone()`; `enforce_monotone()` | code. r2 states it for B* and says the sampled values are lifted to satisfy it |
| (16) | `eq:depth` | 3.6 | `src/robot_bound.py required_depth()` | code; the inequality against the B*-depth is the **paper's** |
| (17) | `eq:pctv` | 3.7 | `src/branch_i.py rollout()` → `_finalize()`: `Pmax = sum(tau*om/4*amask)`, `E_avail = Pmax*T_push + max(W_held,0) - M*G*(z_to - z_start)`, `valid ... and vt <= v_bound + 1e-3` ✔ | code. The list of omitted terms (initial KE; contact/limit/passive/brake work, accumulated separately as `ACC["con"]`, `ACC["pas"]` and gated by energy closure; contact elastic energy gated as `0.5*peak_grf*max_pen`) is read from the same function ✔ |
| (18) | `eq:lp` | 3.9 | `src/plant.py static_certificate()` (`k = mu/sqrt(2)`, `tol=0.003`, re-solve at `mu=1e6`) ✔; `docs/GATE1_STATIC_FEASIBILITY.md` §1 | code. "Pyramid is inscribed, hence conservative" and "3 mm tolerance can admit absent support" are the **paper's** reading |
| (19) | `eq:leverage` | 3.9 | `src/engine/leverage.py` module docstring | code |
| (20) | `eq:tauint` | 3.10 | `src/ufall/intrinsic.py` docstring item 1; `analyse()` (`ti = gf[act] - Mab @ (Mbb_inv @ gf[:nb])`) ✔ | code; sign relation τ_a = −τ_int under M q̈ + h = Sτ + Jᵀf is the **paper's** |
| (21) | `eq:cap` | 3.10 | `analyse()` (`rat = abs(ti)/tau`, `capw = 1/max(rat)/BW`) ✔ — in body weights | code |
| (22) | `eq:meff` | 3.10 | `analyse()` (`1/(n @ Jp @ Minv @ Jp.T @ n)`, full M⁻¹) ✔ — in kg | code |
| (23) | `eq:vuln` | 3.10 | `src/ufall/intrinsic.py` docstring item 3; `src/ufall/rollability.py vuln_map()` | code. "Mixed assumptions; ranking, not a bound" and the rigid-body counterpart of m_eff are the **paper's**; the counterpart is not computed |
| (24) | `eq:live` | 3.10 | `src/ufall/capacity.py` docstring and `Scorer.step()`; `docs/DERIVED_MOVEMENTS.md` | code |
| (25) | `eq:realised` | 3.10 | `src/ufall/capacity.py Scorer.step()`; `docs/VIABILITY.md` §2 | code / doc |
| (26) | `eq:rho` | 3.10 | `docs/VIABILITY.md` §2; `src/ufall/capacity.py Scorer` | doc |
| (27) | `eq:V` | 4.1 | `docs/VIABILITY.md` §1 | doc (definition; reach-avoid set; not computed). The remarks on incomplete state (lag, contact mode) are the **paper's** |
| (28) | `eq:centroidal` | 4.1 | `docs/UNIVERSAL_BALANCE.md` §2 | doc (standard centroidal dynamics). "Not established as an outer approximation" is the **paper's** reading of §3 of that document (finite schedule enumeration, approximated limits) |
| (29) | `eq:reserve` | 4.2 | `src/branch_i.py solve()` (`task == "reserve"`) | code |
| (30) | `eq:minmax` | 4.2 | `docs/VIABILITY.md` §4 | doc |
| (31) | `eq:windup` | 4.5 | `src/throw.py windup_reference()` docstring ✔, inner `direction()`; `constrained_jacobian()` | code |
| (32) | `eq:tmin` | 4.5 | `src/throw.py windup_reference()` comment "CAPACITY-DERIVED TIMING", inner `t_min()` | code |
| (33) | `eq:pr` | 5.1 | `src/branch_i.py _finalize()` inner `_pr()` ✔ | code |
| (34) | `eq:capshare` | 5.2 | `docs/historical/TAUTOLOGY_AUDITS.md` (PR(c) = 4.66) | doc |
| (35) | `eq:own` | 5.6 | `src/engine/emergence.py analyze()` ("ownership at release": `c = (jacp.T @ u)*d.qvel`, grouped; `ownership_base = c[:6].sum()`) ✔; values from `results/construct/LEDGER.md` | code — **new in r2** (existing record, no re-run) |
| (36) | `eq:tti` | App. A.6 | `src/ufall/harness.py time_to_impact()`; `docs/DERIVED_MOVEMENTS.md` | code |
| (37) | `eq:p12` | App. B.3 | `docs/historical/PREDICTION_P12.md` (`f(u) = -u - ln(1-u) = k C`) | doc + **paper** (integration and the content of C reconstructed; labelled) |
| (38) | `eq:headcarry` | App. B.5 | `src/engine/dynpred_headcarry.py` module docstring (D1) | code docstring |
| (39) | `eq:zmp` | App. B.5 | `src/engine/dynpred_headcarry.py` module docstring (D3) | code docstring |

## Mathematics added by the paper in r2 (not in the code), and its status

| item | where | status |
|---|---|---|
| Proposition 1: W⁺ ≤ τ_max T ĝ(L/T); (a) monotone and u ≤ ½ ⇒ conditional bound with no speed assumption; (b) speed-limited ⇒ conditional bound for all u ∈ [0,1] when monotone, and for u ≥ ½ without monotonicity; (c) speed-limited ⇒ u ≤ 1 | §3.5, proof App. B.1 | proved (Jensen); sharp at constant speed |
| Hierarchy table (levels 1–3 with assumptions A0, A1, A2) | §3.5 | consequence of Prop. 1 and Eq. (10) |
| u > 1: code applies the positive part (credits zero work); pose pair is infeasible under A2; code does not reject it | §3.5 | read from `work_conditional()` |
| Angle-dependent conditional expression is not a bound in general; two-speed counterexample (piecewise-constant f), threshold u > 2φ/(1+φ); valid bound τ_max f̄ Δθ (1−u) | §3.5, App. B.2 | proved for the piecewise-constant example; NOT quantified for the cosine shape with the human spec's parameters (said in the text) |
| Four statuses of the energy bound: (i) per-trajectory, (ii) pose-pair B(q⁰,qᵀ;T), (iii) sampled B̂, (iv) global B*; B̂ ≤ B*; B̂ is not an upper bound | §3.6 | definitions; (iv) not computed |
| depth-hat ≥ depth* | §3.6 | immediate from B̂ ≤ B* |
| τ_a = −τ_int (sign) | §3.10 | from the stated equation of motion |
| V = m_eff/C mixes rigid-joint C with free-joint m_eff; rigid counterpart 1/(nᵀ J_b M_bb⁻¹ J_bᵀ n) | §3.10 | observation; counterpart not computed |
| Inscribed pyramid ⇒ conservative w.r.t. the cone | §3.9 | standard |

## Quantities described as computed (no closed form)

| quantity | where | source |
|---|---|---|
| pose pair maximising the energy bound (B̂) | §3.6 | `src/robot_bound.py optimize_subset()` |
| reach time to a protective posture | App. A.6 | `src/ufall/harness.py reach_time()` |
| stride-model speed ceiling | App. B.4 | `src/engine/sprint_ceiling.py` (grid search) |
| largest corrective arm moment | App. B.5 | `src/engine/dynpred_headcarry.py` (linear program) |

## Things checked while mapping (r2)

1. `work_rom` and `work_conditional` both use |Δθ| or the absolute value of the integral, so the code is already
   orientation-independent; v1's Eq. (5)/(7) wrote ∫ from θ⁰ to θᵀ, which is not. Fixed in the tex.
2. `bound.Body.peak_power()` maximises f over `linspace(th0, th1)`, i.e. the interval between the endpoints, not the path.
3. `_finalize()` uses only the peak-power branch for searched joints, adds `max(W_held, 0)`, subtracts the measured PE change.
4. `throw._cert_ok()` accepts `FRICTION_INFEASIBLE` when the support margin is ≥ 0.02 m. One clause in §3.9.
5. `intrinsic.json` re-read: all ten rows of the intrinsic table match the file (C in BW, m_eff in kg, BW = 327.1 N).
6. `emergence.analyze()`: segment "peak_omega" is the norm of the angular velocity (rad/s) for the construction ledger. The
   units of the segment-speed field in `mechanism_corrected_throw.json` were still not verified; the text quotes those values
   without a unit.
7. Known disagreement left as is: wrist overspeed 2.72× (registry, used) vs 3.1× (code comment in `src/throw.py`); now stated in App. C.
