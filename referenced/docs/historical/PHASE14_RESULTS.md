# PHASE14_RESULTS — the deep-crouch G1 jump with a feedback landing controller

Plan: PHASE14_PLAN.md (controller structure from Rohit; tuning protocol; robust two-timestep step). Code: src/balance.py,
src/tune_balance.py, src/jump14.py. Data: results/phase14/balance_tuning.json, jump14.json, jump14_robust.json.

## 1. Landing controller (drops, G1)
Tuned on 5 heights x 6 perturbations: 29/30 landed at 1 ms. Held-out perturbations: 19/20 at 1 ms, 17/20 at 0.5 ms
(62 cm: 3/4 and 2/4). Ablations before tuning: no feedback 0/6 heights, no landing crouch 0-2/6, both up to 5/6.

## 2. Jump + landing, optimised at 1 ms (jump14.json; 6 seeds x 200 it x 16)
| arm | landed at 1 ms | landed at 0.5 ms too | takeoff (landed at 1 ms) |
|---|---|---|---|
| APRIOR (deep-crouch prior) | 6/6 | 0/6 | 3.0-3.5 m/s |
| NATIVE | 6/6 | 6/6 | 0.9-1.5 m/s |
The deep jumps' takeoff SPIN (not speed) changes with the timestep (up to 1.3 rad), so they land at one timestep and
not the other: a knife-edge, consistent with push-offs that strike the knee/ankle joint stops.

## 3. Robust step: must land at BOTH 1 ms and 0.5 ms during optimisation (jump14_robust.json; APRIOR, 6 seeds x 200 it)
First launch (10-08 14:45) was killed by the OOM killer (another session's process); relaunched 16:57, finished 20:02.
| seed | takeoff 1 ms / 0.5 ms | crouch | landed both |
|---|---|---|---|
| 1 | 0.58 / 0.64 | 2 cm | yes (hop) |
| **2** | **3.21 / 3.27** | **42 cm** | **yes: the robust deep jump** |
| 3 | 0.58 / 0.60 | 7 cm | yes (hop) |
| 4 | 0.02 / 3.23 | 0 / 41 cm | yes, but the SAME control hops at 1 ms and jumps at 0.5 ms |
| 5 | 0.26 / 0.21 | 22 cm | yes (hop) |
| 6 | 0.59 / 0.69 | 17 cm | yes (hop) |
Reading, applied as the plan said (accepted as it lands):
- EXISTENCE: one seed produces a deep-crouch jump (3.2 m/s, 42 cm crouch, 0.05 rad takeoff spin) that lands at both
  timesteps. The robustly landable deep jump exists.
- SEARCH: 5/6 seeds collapsed into the trivial basin (small hops land easily under the doubled landing requirement;
  deep jumps mostly fail landing early in the search, so CMA leaves the deep basin). Not evidence against the deep jump;
  evidence that the from-scratch search under the two-timestep constraint is basin-unstable.
- DEFECT in the robust objective (found reading this result): when both timesteps landed the score was min(sc, sc2) =
  minus the BETTER takeoff, not the worse; seed 4 is the symptom (scored 3.23 while hopping 0.02 at 1 ms). Fixed in
  jump14.py (max(sc, sc2)). Seed 2's result does not depend on the bug (both takeoffs 3.2-3.3).
- NEXT (robust2, pre-stated here before running): warm-start each seed from its 1 ms-landed jump14 solution (the deep
  basin), sigma 0.10, 100 iterations, corrected worse-of-two objective. Question: how many of the six 1 ms-landed deep
  jumps can be made to land at both timesteps, and at what takeoff cost. Accepted as it lands.

## 4. robust2: warm-started from the six 1 ms-landed jumps, worse-of-two objective (jump14_robust2.json; 100 it, sigma 0.10)
| seed | takeoff 1 ms / 0.5 ms | crouch | takeoff spin | landed both |
|---|---|---|---|---|
| 1 | 0.92 / 0.94 | 25 cm | 0.21 | yes (collapsed) |
| **2** | **3.20 / 3.18** | **37 cm** | 0.07 / 0.05 | **yes** |
| 3 | 0.58 / 0.54 | 16 cm | 0.35 | yes (collapsed) |
| **4** | **3.50 / 3.33** | **41 cm** | 0.14 / 0.05 | **yes** |
| 5 | 0.12 / 0.12 | 0 cm | 0.00 | yes (hop) |
| 6 | 0.49 / 0.49 | 1 cm | 0.05 | yes (hop) |
Reading (accepted as it lands):
- The robustly landable deep jump exists at FULL speed: seed 4 lands at both timesteps at 3.50 m/s (1 ms), the same
  value as the unconstrained saturation ladder (Phase 13: 3.50). Seed 2 at 3.20. Takeoff spin 0.05-0.14 rad in both.
- Search reliability is poor: 2/6 from a warm start (1/6 from scratch). Four seeds left the deep basin under the
  two-timestep landing requirement even starting from a 1 ms-landed deep jump. The constraint is satisfiable near some
  deep jumps and not near others; CMA at sigma 0.10 walks out to the hop basin when it is not.
- Claim status: CLAIM-LAND-01 "the deep-crouch G1 jump can be landed by the feedback controller at both 1 ms and 0.5 ms
  with no takeoff cost" = EXISTENCE (2 solutions on disk), not a reliable procedure. A reliable procedure needs either
  a takeoff-speed floor in the objective (rejecting the hop basin) or joint-stop margins that remove the impact
  knife-edge; both are open.

## 5. robust3 (pre-stated before running, 2026-10-08 22:05): robust2 + takeoff-speed floor
Same as robust2 (warm start from the 1 ms-landed stage-6 jumps, worse-of-two objective, 100 it, sigma 0.10) plus: a
solution that lands at both timesteps but takes off below 2.0 m/s is scored as a violation (the hop basin is rejected;
2.0 is below every Phase 13 margin jump, 2.6-3.0, and above every native landed jump, 0.9-1.5). Question: does
rejecting the hop basin make the robust deep jump a reliable outcome (target: >= 4/6 seeds landed at both timesteps
above 2.0 m/s)? Accepted as it lands.

## 6. Phase 14b: H1 with its own tuned controller (jump14_h1.json; APRIOR vs NATIVE, 6 seeds x 200 it, 1 ms, from scratch)
| arm | landed at 1 ms | landed at BOTH | takeoff (landed both) | crouch |
|---|---|---|---|---|
| APRIOR (H1 bank deep-crouch prior) | 6/6 | 5/6 | 1.59-1.99 m/s (median 1.65) | 5-12 cm |
| NATIVE | 6/6 | 6/6 | 1.50-1.73 m/s (median 1.52) | 2-5 cm |
Phase 10 reference WITHOUT landing (aprior_h1.json): APRIOR T1 2.31 m/s (25-29 cm crouch), T2H 2.08; NATIVE 1.59-1.62.
Reading (accepted as it lands):
- The landing controller is ROBOT-GENERAL: the same code, with H1's own kinematics and its own 25-iteration tuning,
  lands 11/12 from-scratch H1 jumps at both timesteps (the one failure tips after touchdown at 0.5 ms with 0.45 rad
  takeoff spin). This is the two-robot "complete landed movement" result.
- The DEEP-CROUCH strategy did not survive the landing requirement on H1 in a from-scratch search: the prior's jumps
  retreated to 5-12 cm crouches at 1.6-2.0 m/s (vs 25-29 cm at 2.3-2.55 without landing). Same basin behaviour as G1
  (§3-4), milder. APRIOR's edge over native shrank to +0.13 m/s median. Whether an H1 deep jump CAN be landed is open.
- NEXT (pre-stated 23:15 before running): H1 robust3 = warm start from the Phase 10 H1 APRIOR T2H solutions (the deep
  basin, 2.0-2.3 m/s), worse-of-two objective, takeoff floor 2.0 m/s (rejects everything in this table), 100 it,
  sigma 0.10. Question: does a landed H1 deep jump above 2.0 m/s exist? Accepted as it lands.
Addendum (23:40): the first robust3 run (jump14_robust3_v0_noop.json) came back BYTE-IDENTICAL to robust2 on every
seed. Cause: the floor penalty (50 + shortfall) sat below the landing-failure scores (100 + viol), and CMA-ES is
rank-based, so hops still outranked deep jumps that failed to land and the search trajectory was unchanged. Defect in the
objective, not a result. Penalty raised to 200 + shortfall (above every landing-failure score) and robust3 relaunched for
G1 and H1 (the H1 run with the same flaw was killed at 18 minutes). Pre-stated question and threshold unchanged.

### robust3 result (corrected penalty; jump14_robust3.json, finished 01:06)
| seed | takeoff 1 ms / 0.5 ms | crouch | landed both |
|---|---|---|---|
| 2 | 3.20 / 3.18 | 37 cm | yes (same solution as robust2) |
| 4 | 3.50 / 3.33 | 41 cm | yes (same solution as robust2) |
| 1, 3, 5, 6 | 0.13-0.65 | 2-27 cm | NO: hops that land at 0.5 ms and miss the settle criterion at 1 ms by 0.01 m/s |
Pre-stated target (>= 4/6 landed at both above 2.0 m/s): NOT MET (2/6). Loophole found by the optimizer: the floor
applied only when BOTH timesteps landed, so a hop that fails one landing by a hair scores ~100.02, below the 200 floor
penalty and below any deep jump that fails to land. Third objective defect in this series; each is recorded here.

## 7. robust4 (pre-stated 01:10 before running): takeoff floor applied UNCONDITIONALLY
Same as robust3 except any solution whose worse takeoff is below 2.0 m/s scores 200 + shortfall (+ its landing
penalties), landed or not. The hop basin is now unreachable as an optimum; the only way below 200 is a deep jump that
lands at both timesteps. Question and threshold unchanged: >= 4/6 seeds landed at both timesteps above 2.0 m/s.
Accepted as it lands.

### H1 robust3 result (warm from Phase 10 T2H, floor 2.0 in the both-landed case only; jump14_h1_robust3.json, 01:55)
| seed | takeoff 1 ms / 0.5 ms | crouch | takeoff spin | landed both |
|---|---|---|---|---|
| 1 | 2.29 / 2.28 | 26 cm | 0.13 / 0.09 | yes |
| 2 | 2.07 / 2.03 | 28 cm | 0.08 / 0.10 | yes |
| 4 | 2.21 / 2.22 | 21 cm | 0.17 / 0.20 | yes |
| 6 | 2.22 / 2.22 | 26 cm | 0.16 / 0.14 | yes |
| 3, 5 | 0.12-0.27 | 0-1 cm | | no (hop, fails settle at 0.5 ms by 0.01-0.02 m/s: the §5 loophole) |
Pre-stated question ("does a landed H1 deep jump above 2.0 m/s exist?"): YES, 4/6 seeds, 2.03-2.28 m/s, 21-28 cm
crouch, spin <= 0.2 rad, from the Phase 10 deep solutions. Cost of landing on H1: 2.55 (unconstrained best) -> 2.2-2.3
(-13%); vs the from-scratch landed search (§6, 1.65) the warm start recovers +0.55 m/s. On H1 the deep basin is landable
in most seeds; on G1 (§5) in a third. CLAIM-LAND-02: the deep-crouch jump + feedback landing is a two-robot result.

### robust4 result (jump14_robust4.json, 02:19)
| seed | takeoff 1 ms / 0.5 ms | crouch | takeoff spin | landed both |
|---|---|---|---|---|
| 1 | **3.56 / 3.50** | 41 cm | 0.19 / 0.12 | yes |
| 2 | 3.21 / 3.29 | 39 cm | 0.08 / 0.01 | yes |
| 3 | 3.25 / 3.28 | 41 cm | 0.09 / 0.09 | yes |
| 4 | 3.32 / 3.39 | 41 cm | 0.08 / 0.05 | yes |
| 5 | 2.54 / 2.66 | 35 cm | 0.29 / 0.24 | yes |
| 6 | 3.21 / 3.22 | 37 cm | 0.11 / 0.12 | lands at 1 ms; at 0.5 ms touches down then does not settle (COM speed 2.0 m/s at 2.6 s) |
Pre-stated target (>= 4/6 landed at both timesteps above 2.0 m/s): **MET, 5/6**. Median landed takeoff 3.25 m/s
(1 ms), best 3.56 = the Phase 13 saturation value (3.50) within seed spread. No deep jump collapsed to a hop once the
hop basin was unreachable as an optimum.
CLAIM-LAND-01 (G1): the deep-crouch jump with the feedback landing controller lands at both 1 ms and 0.5 ms in 5/6
seeds at 2.5-3.6 m/s, with no speed cost at the top; procedure = warm start from a 1 ms-landed deep jump + worse-of-two
objective + unconditional takeoff floor. Grade B (one robot, one controller tuning, timestep robustness only; no
hardware-margin constraint, no external disturbance, no sim-to-real evidence).
Scope note on the objective-defect series (§3 better-of-two, §5 floor-below-failure, §5 floor-only-if-landed): each
was found from a result that looked wrong, fixed, and re-run with the question unchanged; the landed jumps of §4
(seeds 2, 4) reappear in §7, so the existence claims never depended on the defects.

### H1 robust4 result (unconditional floor; jump14_h1_robust4.json, 03:31)
| seed | takeoff 1 ms / 0.5 ms | crouch | takeoff spin | landed both |
|---|---|---|---|---|
| 1 | 2.32 / 2.35 | 25 cm | 0.23 / 0.26 | yes |
| 2 | 2.14 / 2.14 | 27 cm | 0.09 / 0.13 | yes |
| 3 | 2.12 / 2.15 | 26 cm | 0.08 / 0.01 | yes |
| 4 | 2.08 / 2.10 | 20-21 cm | 0.20 / 0.22 | yes |
| 6 | 2.34 / 2.31 | 26 cm | 0.28 / 0.29 | yes |
| 5 | 0.31 / 0.31 | 0 cm | | lands, but a hop below the floor (returned as CMA's xbest; unexplained, 1 seed) |
H1: **5/6** deep jumps land at both timesteps at 2.08-2.34 m/s (robust3, floor only-if-landed: 4/6 at 2.03-2.28).
Same reliability as G1 under the same procedure. Landing cost on H1 vs the unlanded best (2.55): -8 to -18%.

## 8. Phase 14 closing state
- G1: 5/6 robust landed deep jumps, 2.54-3.56 m/s (median 3.25; best = saturation). H1: 5/6, 2.08-2.34 m/s.
- Procedure (both robots): tuned feedback landing controller; warm start from a deep solution; objective = worse of
  the 1 ms and 0.5 ms rollouts; takeoff below 2.0 m/s rejected unconditionally.
- Open (not tested with landing): joint-stop margins (Phase 13: -20% speed on G1 without landing), external pushes
  in flight/at touchdown, model-parameter perturbation (friction, mass), hardware/sim-to-real. These bound the grade at B.

## 9. Phase 14c (pre-stated 2026-10-09 03:50 before running): deployability, step 1 = joint-stop margins WITH landing
robust5 = robust4 (warm start, worse-of-two, unconditional 2.0 m/s floor) + every driven joint kept >= 0.10 rad from its
mechanical stops during push-off (Phase 13 rule; lexicographic penalty), warm-started from each seed's robust4
solution. G1 6 seeds, H1 6 seeds. Phase 13 without landing: the margin cost G1 ~20% (3.5 -> 2.6-3.0, 2/6 valid).
Question: does a landed deep jump that never strikes its joint stops exist on each robot, at what speed, how many seeds?
Accepted as it lands.

## 10. Phase 14c step 2: disturbance replays of the landed jumps (disturb14.json; replay only, 1 ms)
Torso pushes of 0.10 s at mid-flight (takeoff + 0.10 s) and after touchdown (+0.02 s), 4 directions, 0.15 / 0.30 / 0.45
body weight; floor friction 0.6 and 1.2 (model 1.0). Counted if the jump still lands and stands.
| case | G1 (5 landed robust4 jumps, 2.5-3.6 m/s) | H1 (5 landed robust4 jumps, 2.1-2.3 m/s) |
|---|---|---|
| push in flight 0.15 BW | 4/20 (all four = the slowest jump, 2.54) | 10/20 |
| push in flight 0.30 / 0.45 BW | 0/20 / 0/20 | 0/20 / 0/20 |
| push at touchdown 0.15 BW | 19/20 | 19/20 |
| push at touchdown 0.30 BW | 10/20 | 14/20 |
| push at touchdown 0.45 BW | 5/20 | 9/20 |
| friction 0.6 | 0/5: seeds 2, 3, 5 push-off collapses (takeoff 0.25-1.07 m/s); seeds 1, 4 take off (3.2-3.5) and fail the landing | 5/5 (takeoffs unchanged) |
| friction 1.2 | 1/5 (takeoffs 2.6-3.6 unchanged; landings fail) | 4/5 |
Reading (accepted as it lands):
- IN FLIGHT the landed jumps are fragile on both robots: no in-flight push of >= 0.30 BW is survived, and 0.15 BW only
  by the slow G1 jump and half the H1 cases. Expected for a posture-only flight controller with no step recovery and no
  angular-momentum authority in the air; it bounds what "landable" means here.
- AT TOUCHDOWN the controller absorbs 0.15 BW pushes almost always and 0.30 BW about half the time, on both robots.
- FRICTION is a G1-specific weakness: at mu 0.6 three of five push-offs slip and lose most of their takeoff speed, so
  the 3.2-3.6 m/s deep jump REQUIRES floor friction above 0.6 on G1; the other two take off but land badly; at mu 1.2
  the push-offs are unchanged and the landings still fail in 4/5, i.e. the G1 landing is tuned to the nominal plant.
  H1's lower-speed jumps are indifferent to friction in both directions.
- Grade consequence: CLAIM-LAND-01/03 stay B; the forbidden wording "robust to disturbances" is now MEASURED, not just
  untested: landed = nominal plant, no in-flight pushes, touchdown pushes <= 0.15 BW, and on G1 mu in roughly (0.6, 1.2).

### Friction diagnostic on the G1 landed jumps (replay, contact-cone saturation; 04:00)
| seed | mu | takeoff | loaded steps at the friction limit (|f_t| = mu f_n) | sole-site horizontal travel before takeoff | landed |
|---|---|---|---|---|---|
| 1 | 1.0 / 0.6 | 3.56 / 3.54 | 27% / 37% | 12.9 / 14.5 cm | yes / no |
| 2 | 1.0 / 0.6 | 3.21 / 1.07 | 7% / 50% | 12.3 / 40.0 cm | yes / no |
| 4 | 1.0 / 0.6 | 3.32 / 3.20 | 20% / 23% | 2.6 / 1.4 cm | yes / no |
| 5 | 1.0 / 0.6 | 2.54 / 0.25 | 21% / 42% | 1.5 / 7.4 cm | yes / no |
Finding: at the NOMINAL friction (1.0) every landed G1 deep jump already spends 7-27% of its loaded push-off steps with a
foot contact AT the friction-cone limit, i.e. SLIDING, and two of them translate the sole 12-13 cm before takeoff. The
optimiser exploits the sliding regime (nothing penalises it). Consequences: (a) the friction fragility of §10 is the
nominal solution's own property, not an edge case; (b) a hardware push-off must not slide, so "no-slip" (friction-cone
margin, e.g. |f_t| <= 0.6 mu f_n throughout the push-off) is a deployability constraint of the same kind as the
joint-stop margin, and the deep jump's speed under it is unknown; (c) this is a solution-class finding, not a plant
defect (the plant's friction model is the MJX one, mu 1.0 on every foot pair, unchanged since Phase 8).
Pre-stated next (Phase 14c step 3, after robust5): robust6 = robust5 + no-slip margin as a lexicographic constraint.
H1 comparison (same diagnostic, mu 1.0): the five landed H1 jumps spend 4-8% of loaded steps at the friction limit
(G1: 7-27%), ankle-body travel 10-17 cm (mostly the foot pivoting; H1's ankle sits well above the sole). H1 slides less,
consistent with its friction indifference in §10. H1 has no explicit floor <pair>; floor geom friction 1.0.

### robust5 result (stop margin 0.10 rad WITH landing, warm from robust4; jump14_robust5.json, jump14_h1_robust5.json, 05:20)
G1 0/6, H1 0/6 margin-respecting landed jumps. Every G1 seed and 5/6 H1 seeds still LAND (upright, standing, settled at
both timesteps; G1 2.7-3.4 m/s, H1 2.0-2.4) but violate the margin (values in the diagnostic below). 100 warm
iterations at sigma 0.10 from a stop-striking solution do not reach the margin region; Phase 13 needed 400 iterations
from scratch to get 2/6 margin-valid push-offs without landing. Pre-stated question not answered by this run (no
counter-example either: landing was never the failing criterion).
Pre-stated next (05:25, before running): robust5b (G1) = same objective, warm-started from the six Phase 13
margin-respecting push-offs (results/phase14/warm_margin_g1.json: 2.6-3.0 m/s, 0.10 rad margin already satisfied in
2/6, near it in the rest), so the search starts inside the margin region and has to find the landing. H1 has no
Phase 13 margin solutions; deferred.
Also launched in parallel (pre-stated 05:25): robust6 (G1) = robust4 + no-slip cap 0.6 (|f_t| <= 0.6 mu f_n on every
loaded push-off contact), warm from robust4, floor 2.0, no stop margin. Question: does a non-sliding landed deep jump
exist on G1 and at what speed (the landed robust4 jumps violate the cap by 0.40 on 750-1400 contact-steps)?

### robust5b result (margin 0.10 WITH landing, warm from the Phase 13 margin set; jump14_robust5b.json, 07:00)
0/6. Seeds 1, 3, 4, 5: deep jumps (2.9-3.2 m/s, 37-42 cm) that LAND at both timesteps but violate the margin by
0.18-0.19 rad, i.e. the search returned to stop-striking push-offs even from margin-respecting starts (the landing
requirement pulls toward the stop-striking basin; the Phase 13 push-offs were margin-valid without landing). Seeds 2, 6:
hops (0.5-0.8 m/s), unexplained given the unconditional floor (xbest should not be a hop); logged, not chased.

## 11. robust6 result (no-slip cap 0.6 WITH landing, warm from robust4; jump14_robust6.json, 07:00)
0/6 non-sliding. All six remain deep jumps (3.1-3.5 m/s, 36-42 cm) that land at 1 ms (5/6; 4 of them fail to settle at
0.5 ms). Slip: the MAXIMUM cone ratio stays at 1.0 in every seed (some contact-step still saturates; slip_viol 0.40),
but the NUMBER of saturated contact-steps fell 16-65% (1295->725, 2419->835, 924->618, 757->636, 1369->488, 1213->687).
Reading: partial progress on slip at unchanged speed; the max-based cap may be unsatisfiable while the crouch arrest
(heel strike on the joint stops) produces an instantaneous saturated contact. A time-fraction cap would be the fairer
constraint; kept as is for now.

## 12. Pre-stated (07:05, launched at the same time): 4x budget on both constraints
robust5c = robust5b at 400 iterations (margin 0.10, warm from the Phase 13 margin set); robust6b = no-slip cap 0.6 at
400 iterations, warm from the robust6 solutions. Questions unchanged: does a landed deep jump exist that (a) never
strikes its joint stops, (b) never saturates friction; at what speed; how many seeds. Est. ~6 h each on 6 workers.
Accepted as they land.

### 400-iteration results (jump14_robust5c.json, jump14_robust6b.json; 13:27, ~6.2 h each)
Stop margin 0.10 + landing (robust5c): 0/6. Seeds 1, 3, 4, 5 are deep jumps (2.8-3.1 m/s, 38-41 cm) that land (3 of
them at both timesteps) with margin violations 0.163-0.190 rad (100 it: 0.184-0.190). Seeds 2, 6 hops again.
No-slip cap 0.6 + landing (robust6b): 0/6. All six deep jumps (2.7-3.4 m/s); max cone ratio 1.0 in every seed;
saturated contact-steps 313-1088 (100 it: 488-835; robust4 start: 757-2419). Landed at 1 ms 4/6, at both 3/6.
Reading: 4x the budget moved the margin violation by ~0.02 rad and the slip count by a factor <2; neither constraint is
approached. With landing active the warm-refinement search stays in the stop-striking, heel-slipping basin. Combined
with Phase 13 (margin without landing: 2/6 at 400 it from scratch, -20% speed) this says the violations are properties
of the deep-crouch strategy as generated (the analytic bank crouch sits ON the joint ranges, so the arrest is a stop
strike and the heel slap saturates friction), not search noise.

## 13. Phase 14c verdict (2026-10-09 13:30)
HARDWARE-SAFE LANDED DEEP JUMP: OPEN, not found. Found: (i) the landed deep jump on two robots (§7, nominal plant);
(ii) its disturbance envelope (§10); (iii) that it strikes its joint stops and saturates friction, and that 100-400
warm iterations under either constraint do not remove that (§9-12).
Strongest next tests (recorded, not run):
 A. CONSTRAINT-AWARE PRIOR: regenerate the analytic crouch/takeoff poses with the joint ranges shrunk by the margin
    (0.10 rad) and a friction-cone feasibility check in the static certificate, then run the landing pipeline from
    that prior. This puts the hardware constraints into the "analyse the body" step instead of the search, which is
    where the project's own principle says strategy is decided. Cheap (pose bank regeneration + one robust4-style run).
 B. FROM-SCRATCH margin + landing at the Phase 13 budget (400 it x 16, no warm start), to separate basin-trapping from
    infeasibility. ~6 h.
 C. Time-fraction slip cap (e.g. <= 2% of loaded contact-steps saturated) instead of the max-based cap, if the heel
    strike turns out to be a single unavoidable instant.
