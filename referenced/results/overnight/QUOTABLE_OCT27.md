# What can be quoted on Oct 27 (synthesis of Q1-Q4 and their verifiers, 2026-10-17)

> **2026-10-18 update:** see section E (K1 knee-120 sprint with flight gate; K2 lag-aware stand, pot 44 kg at 20 ms). Section E supersedes A2/A4/D where they conflict.

This sheet answers the four items Rohit set before Oct 27:
1. head carry under a 10 ms motor lag;
2. H1 at stock contact stiffness;
3. the G1 sprint at the "35 N·m continuous" rating;
4. the two predictor misses.

Every number below was checked by an adversarial verifier on fresh plants at 1 ms and 0.5 ms. Where builder and verifier disagree, the verifier's reading is used.

| Track | Builder commits | Verifier report | Verifier commit |
|---|---|---|---|
| Q1 | 09e1965, e8abfab | `VERIFY_Q1_headcarry_lag10.md` | c2fdc33 |
| Q2 | a331760, b310740 | `VERIFY_Q2_H1_stock_contact.md` | 9a96b42 |
| Q3 | 3541b1f, 02abf05 | `VERIFY_Q3_G1_continuous.md` | 74b8645 |
| Q4 | prereg cf52ae0, ed45410 | `VERIFY_Q4_predictor_fixes.md` | b327b27 |

**Hardware rule.** Every quotable number uses the stock Menagerie body: masses, geometry, limits and actuator force ranges are unchanged. Simulation and controller choices are listed per row. Time-step validity was checked on fresh plants at 1 ms and 0.5 ms with the support gate:
- standing tasks: loaded-foot travel ≤ 0.02 m and pelvis drift ≤ 0.05 m;
- sprint: its own slip gate of ≤ 0.03 m.

"n/m draws" counts σ 0.03 search-vector perturbations that are valid at **both** dt.

---

## A. Quotable (confirmed, stock hardware)

### A1. Head carry on stock G1H (34.4 kg robot), arm-balance law, 10 ms actuator lag

**Choices shared by every A1 row:**
- **Lag:** first-order 10 ms actuator lag with torque-speed droop (vendor rated speeds, 19 joints). The finger servos have no lag.
- **Controller:** a servo-gain cap (natural frequency ≤ c/τ, c searched in [1.41, 2.83]). This is a **controller** choice, and it is required: the as-built gains fall at any lag. The stand has no lag compensation.
- **Contact:** rigid load contact (solref 0.002). The load is placed at rest at t = 0 by a helper.
- **Solver and control:** 50 solver iterations, 2 ms control.

| Load | Value | Robustness | Law-off (same z, same lag) | Evidence |
|---|---|---|---|---|
| Box | **32 kg**, 10 s | **Robust.** Builder 2/2 draws; the verifier reproduced the nominal and 2 new draws, all valid. Feet ≤ 0.5 mm, pelvis ≤ 8.8 mm | drops at 0.89 / 0.87 s | `Q1/lag_maxima.json`, `Q1/verify_rerun.json` |
| Flat crate 0.40×0.30×0.12 m | **56 kg**, 10 s | **Valid, not robust.** 1 of 2 new verifier draws fails: OFF_PATCH at 9.96 s, and pelvis 56 mm at 0.5 ms | 3.68 / 3.68 s | `Q1/head_crate_56kg_lag10ms.json` |
| Pot | **40 kg**, valid | **Fragile:** 0/2 draws. 36 kg (the same z re-scored) is 1/2 | 0.44 / 0.55 s | `Q1/lag_maxima.json` |
| Tall cylinder r 0.08, h 0.40 m | **21 kg**, valid; pelvis drift 43 mm against the 50 mm gate | **Fragile:** 0/2 draws | 0.49 / 0.49 s | `Q1/head_tallcyl_21kg_lag10ms.json` |

Quote in one line: "Under a 10 ms actuator lag with torque-speed droop, a stock G1H with the body-derived arm law holds a 32 kg box on its head (robust) and a 56 kg flat crate (valid, not robust); with the law off, both drop in 0.9-3.7 s."

Caveats that must go with the quote:
- It needs a controller servo-gain cap.
- Lag robustness is shown only at 10 ms.
- The pot and box maxima are lower bounds; nothing above them was searched.

### A2. Sprint, stock G1, Unitree URDF effort limits

| Result | Value | Choices (one line each) | Robustness | Evidence |
|---|---|---|---|---|
| G1, 2 ms lag | **3.21 m/s** (3.2299 / 3.2131) | **Rating:** Unitree URDF effort limits: ankle pitch/roll and waist roll/pitch 35, hip roll 88, knee **139** N·m. **Lag:** 2 ms first-order, compensated, with droop and back-EMF brake. **Contact:** MJCF default. **Stride:** extrapolated past the scaffold ceiling (SPRINT_EXTRAP). **Gate:** 1.1× overspeed tolerance; slip 0.022/0.026 m against 0.03 | Robust to +0.05 m/s start vx, 2 mrad joint noise and +25 % lag mismatch, all valid at both dt (verifier) | `results/sprint/ladder_G1_cont_lag2ms_c2.json`, `VERIFY_Q3_adv.json` |
| G1, 10 ms lag | **2.20 m/s** (URDF effort); **2.36 m/s** at MJCF peak ratings | as above, with the lag at 10 ms | 2.20 is robust to state perturbations but goes **non-periodic at 1 ms under a +25 % lag mismatch** | `ladder_G1_cont_lag10ms.json` rung 0; `ladder_G1_peak_lag10ms_q3.json` |

Required wording for both rows:
- Call the gait **"near-grounded"**: mean flight is 16-24 ms (2 ms lag) and 9-20 ms (10 ms lag), and nothing gates flight time.
- Call 35 N·m the "Unitree URDF effort limit", **not** a continuous rating. Unitree publishes no continuous per-joint torque for the G1.
- **Knee caveat (binding on every G1 sprint quote):** every Unitree-derived model gives the knee 139 N·m, above Unitree's published joint maximum of 120 N·m (EDU) and 90 N·m (base). Every top gait saturates the knee at 139.

### A3. H1 sprint: only with the contact label

| Result | Value | Choices | Robustness |
|---|---|---|---|
| H1, 2 ms lag | **3.22 m/s** | **Contact solref 0.004** on all geoms (MuJoCo default 0.02; a simulation parameter, not hardware); stock body and ratings; 2 ms lag | **Point solution.** 1 % z-noise gives 0/4 valid even at 0.004. Still valid at solref 0.006; fails at 0.01 and above |

Quote in one line: "3.22 m/s with contact time constant 0.004 s; at the MuJoCo default 0.02 this controller finds no gait (the 14 mm foot capsules sink 12-18 mm at touchdown)."

### A4. Negatives that can be quoted as negatives

- **H1 at stock contact (solref 0.02).** No valid sprint at 2 ms or 10 ms lag. All 7 stored rungs fall, and 6 warm-started re-searches never produced a valid eval. Read this as "this controller fails"; it is **not** an H1 impossibility (`Q2/RESULTS.md`).
- **Stored zero-lag head-carry maxima.** 0/6 survive a 10 ms lag replay. Lag must be in the search score.
- **20 ms lag.** No valid head carry. The capped stand cannot reach the servo bandwidth it needs (≤ 141 rad/s at c ≤ 2.83). This is a failure of the capped stand, not a load limit.
- **Sled μ 0.3 push (pre-registered).** Nothing is valid at 19.75 or 39.5 kg. The predictor misses by more than 2× in the direction that was pre-registered.

---

## B. Do NOT quote

| Number | Why not |
|---|---|
| Head pot 40 kg "robust 10/10" (T1) | Zero actuator lag; the stored solution fails under 10 ms lag. Under lag, 40 kg is fragile (0/2) |
| Head crate 63 kg, tall cylinder 24 kg, hands 6 / 8 kg (T1/T2) | Zero lag. None replays valid at 10 ms. The lag maxima are 56 / 21 / 5 / 7 kg |
| Crate 56 kg "robust 4/4" | The verifier refuted it: 1 of 2 new draws fails at both dt |
| "36 kg pot holds 3 of 4" and "tall cylinder holds 2/4" | The counts are draws × dt. Under the both-dt rule they are 1/2 and 0/2 |
| "Lag cliff at 10-12 ms" and "the stand falls at ≥ 12 ms" | Based on one fixed solution with no re-search at 12-16 ms |
| Law-off at pot 36 / hands 4 / hands 6 kg | Never run (`jobs[:4]` slice) |
| Hands box 5 / pot 7 kg as robust | 0/2 draws |
| Medbox 45 kg on the head (Q4) | Zero lag, fragile (σ 0.03: 0/4). Never re-searched under lag. 34.7 kg is robust, but only at zero lag |
| H1 3.66 m/s (10 ms lag) | Fails at solref 0.006, and 1 % z-noise breaks it. Use 3.22 with its labels |
| H1 any speed without the solref 0.004 label | No gait at the stock 0.02 |
| G1 2.21 m/s (old quote) | Retracted. It was a search-effort limit, not a torque limit, and the same z is invalid at 1 ms under URDF effort |
| "The rating set does not bind the G1 top speed" | Refuted as a general claim. At 2 ms the gap is inside single-seed noise (3.21 vs 3.14, non-independent searches). At 10 ms URDF effort costs 7 % (2.20 vs 2.36) |
| G1 2.32 m/s at 10 ms | Valid only with the exact extrapolated stride. With the stored stride it slips |
| "35 N·m continuous rating" | No vendor source. It is an unlabelled URDF effort |
| G1 3.21 / 2.20 as a "running" speed | No flight gate; mean flight 9-24 ms |
| Sled push μ 0.5, 7.5 kg "feet planted, valid" | Fails the hard-rule support gate on 6/6 fresh replays: foot travel 3.3-4.8 cm against 2 cm, pelvis 13-20 cm |
| Sled μ 0.4 / 12.5 kg mechanism probe as valid | Foot travel 7-11 cm |
| "The sled limit is a start-transient mass cap" | Unverifiable. No intervention separates it from other causes; the delayed-weld test was not run |
| Static-predictor ceilings and "matches vendor speeds" | Retracted earlier (sign bug plus imposed cap) |

---

## C. Predictor scorecard after the Q4 fixes

Ratio = predicted / found. "Within 1.5×" means 1/1.5 ≤ ratio ≤ 1.5, judged on bracket endpoints.

### C1. Pre-registered cases: the only numbers to quote as prediction skill

| # | Case (registered at) | Predicted | Found | Ratio | Within 1.5× |
|---|---|---|---|---|---|
| 1 | Head tall cylinder (1c85c8f, T2 v1) | 11.3 kg | [24, 34) zero lag | 0.33-0.47 | no |
| 2 | Head flat crate (T2 v1) | 84.9 kg | [63, 85) zero lag | 1.00-1.35 | yes (wrong binding mechanism) |
| 3 | Sled push μ 0.6, weld (T2) | 9.0 kg | ≥ 9.0 | ≤ 1.00 | undetermined |
| 4 | Sled pull μ 0.6, weld (T2) | 48 kg | 24 kg | (1, 2] | undetermined |
| 5 | Sled push μ 0.25 (T2) | 52.5 kg | none valid | > 2 | no (wrong sign of the friction effect) |
| 6 | Sled pull μ 0.25 (T2) | 82.5 kg | none valid | > 2 | no (wrong sign) |
| 7 | H1 sprint 10 ms lag (T2) | 3.4 m/s | 3.66 at solref 0.004; **no gait at stock 0.02** | 0.93 at 0.004; miss at stock contact | yes at 0.004 only |
| 8 | Head medium box (cf52ae0, v2) | 26.7 kg | Ladder: all 4 rungs valid (≥ 34.7, robust). Extension: 45 valid (fragile), 55 fails | ≤ 0.77 on the ladder; 0.49-0.59 with the fragile 45 | undetermined on the robust standard; **no** if the fragile 45 counts |
| 9 | Sled push μ 0.5 (v2) | 15.0 kg | 7.5 valid under the pre-registered sled gate; **fails the hard-rule support gate** | (1, 2] under the protocol gate; > 2 under the hard rule | undetermined (protocol); no (hard rule) |
| 10 | Sled push μ 0.3 (v2) | 39.5 kg | none valid at 19.75 / 39.5 | > 2 | no; the pre-registered > 2× miss was met, the "≤ 1 s" timing claim was falsified |

**Tally for the 10 pre-registered cases:**

| Reading | Within 1.5× | Misses | Undetermined |
|---|---|---|---|
| Lenient: protocol gates, pre-registered ladder only, H1 at 0.004 | 2 | 4 | 4 |
| Strict: hard-rule gate, extensions counted, H1 at stock contact | **1** | **7** | 2 |

Quote the pre-registered score as **"2 of 10 within 1.5× at best; directional predictions met for the μ 0.3 / μ 0.5 sled"**. Do not quote the post-hoc score below as prediction skill.

### C2. Post hoc (structures designed after seeing outcomes)

**Head carry, v2 (waist term D5), against the zero-lag maxima: 6/6 within 1.5×** (T2: 5/6). Median error factor 1.17× (T2: 1.35×). Per case:

| Case | v2 / found | Ratio |
|---|---|---|
| Pot | 30.2 / 40 | 0.76 |
| Box | 37.4 / 32 | 1.17 |
| Tall cylinder | 25.4 / [24, 34) | 0.75-1.06 |
| Crate | 55.8 / [63, 85) | 0.66-0.89 |
| Hands box | 7.66 / 6 | 1.28 |
| Hands pot | 6.78 / 8 | 0.85 |

**Head carry, v2, against the 10 ms-lag maxima** (cross-check only; v2 has no lag term):

| Case | v2 / found | Ratio | Within 1.5× |
|---|---|---|---|
| Pot | 30.2 / 40 | 0.76 | yes |
| Box | 37.4 / 32 | 1.17 | yes |
| Crate | 55.8 / 56 | 1.00 | yes |
| Tall cylinder | 25.4 / 21 | 1.21 | yes |
| Hands box | 7.66 / 5 | 1.53 | no (just outside) |
| Hands pot | 6.78 / 7 | 0.97 | yes |

Result: **5/6 within 1.5×.** The lag maxima are lower bounds and mostly fragile.

**Tall-load fix status: improved, not fixed.** The head-carry terms still assume recovery from the 7 cm patch edge, while the measured excursion is 0.5-0.9 cm. D5 names the right joint (waist pitch saturates at the failures) but the wrong magnitude. Next: a closed-loop excursion model driven by a measured disturbance, not fitted to the found excursions.

**Sled friction-direction fix status: diagnosed, not fixed.** v2 = T2 for the sled. There is no sign error, and the stop/anchor/time term never binds. A body-level quasi-static term cannot reverse the μ direction. The anti-scaling appears to be a sled-mass cap during the open-loop start transient (normal force 0 at 0.06-0.38 s), but that mechanism is unverified. Next:
- close the weld at t ≥ 0.3 s and re-run μ 0.25 / 0.3 / 0.6;
- try a closed-loop sled drive;
- run all sled cases under the hard-rule support gate (or a task gate declared before looking).

**Sprint, dynamic predictor, re-scored with the new found speeds (post hoc):**

| Case | Predicted / found | Ratio |
|---|---|---|
| G1, 2 ms | 3.9 / 3.14 (peak) or 3.21 (URDF effort) | 1.24 / 1.21 (was 1.76 against the under-searched 2.21) |
| G1, 10 ms | 3.7 / 2.36 | 1.57 |
| H1, 2 ms | 3.5 / no gait at stock contact | miss (≤ 1.09 at 0.004) |

---

## D. OPEN (Claude proposes; Rohit closes)

1. **Head carry beyond 10 ms.** Build a lag-aware stand (state prediction by τ, as in the sprint) and re-search at 12, 16 and 20 ms. Re-search pot/box above their lower bounds with perturbations in the score.
2. **H1 at stock contact.** Run a solref sweep (0.004 / 0.006 / 0.01 / 0.02) with a re-search at each, plus an impact-tolerant stance or contact-detection fix at 0.02.
3. **G1 knee.** Rerun the sprint with the knee at 120 N·m (vendor maximum) at 2 and 10 ms, add a flight-time gate, and run a second independent seed per rating set.
4. **Medbox.** Re-search 45 kg under 10 ms lag with robustness in the score. **Sled:** the delayed weld and the hard-rule gate.
5. **Zero-lag held joints.** kp = I/dt² is dt-dependent, so the T1/T2 zero-lag "both dt" check is weaker than it looks. Re-check those plants with a dt-independent held-joint gain.

---

## E. Update 2026-10-18: K1 (G1 sprint at the published knee 120 N·m, flight gate) and K2 (lag-aware stand, head carry at 15/20 ms)

Sources: `results/overnight/VERIFY_K1_sprint_knee120_flight.md` (095ccf6), `results/overnight/VERIFY_K2_lag_aware_stand.md` (1d0722e), `results/sprint/k1/K1_summary.json`, `results/overnight/K2/k2_summary.json`. Only verifier-confirmed claims enter the quote list. This section supersedes A2, A4 (20 ms line) and D1/D3 where they conflict.

### E1. Now quotable

| Result | Value | Required labels | Robustness | Evidence |
|---|---|---|---|---|
| G1 sprint, 40 ms per-step flight gate, 2 ms lag | **3.11 m/s** (3.1146 / 3.1052), seed 1 | **Rating:** published limits = min(MJCF, URDF effort, Unitree vendor max 120 N·m): knee **120**, hip roll 88, ankle p/r and waist r/p 35. **Gate:** every step (after 2 transient cycles) has >= 40 ms with both feet < 1 N, at 1 and 0.5 ms. Stride extrapolated (SPRINT_EXTRAP). Seed-dependent: seed 2 gives 2.58 | **Point solution**: 3/7 perturbations (fails vx +-0.05, lateral vy +0.05, matched lag x1.25); minimum step flight 40.0 ms, exactly at the gate | `ladder_G1_K1_pub_lag2ms_gate_s1_r2.5.json`, verifier rerun |
| G1 sprint, 40 ms flight gate, 10 ms lag | **2.42 m/s** (seed 1, 2/5); **2.26 m/s** (seed 2) most robust | as above, 10 ms lag | 2.26: **6/7** (all state perturbations incl. new vy and joint-noise seed 7, both dt); fails only the matched lag x1.25 | `ladder_G1_K1_pub_lag10ms_gate_s*_r1.75.json`, `robust_19*.json`, verifier rerun |
| G1 sprint, published limits, ungated | **3.13 m/s** (2 ms, seed 2), **3.20 m/s** (10 ms, seed 2) | **"near-grounded"**: per-step minimum flight 11-27 ms; same rating set | 2/5 each (seed-1 tops 3.09 / 3.11 pass 3/5) | `ladder_G1_K1_pub_lag{2,10}ms_nogate_s2_*.json` |
| Binding joints at knee 120 | hip pitch (88), knee (120), ankle pitch (35) at p95 torque utilisation 1.0 in every top gait; slip 0.018-0.030 m vs 0.03 gate; knee speed up to 1.025x rated | | | `K1_summary.json` |
| Spec planner ceiling | stride planner finds no feasible stride above 1.4 m/s at knee 120 (2.0 at 139) | all K1 rungs above 1.4 use the flagged extrapolated stride | | verifier re-ran `select_stride` |
| Lag-aware stand, stock G1H, unloaded | stands 10 s at **10/15/20 ms** lag, both dt, fresh plants (pelvis 2-9 mm); tolerates lag-model error 0.8x/1.25x (12/12); Q1 capped stand fails at 15 ms and falls at 20 ms | unloaded only; 0.1 W pushes exceed the 2 cm foot gate at every lag incl. 10 ms | 20 ms re-run with 2 new draws per dt: all valid | `K2/stand_accept.json`, `K2/extra.json`, `verify_k2.json` |
| Head pot, 20 ms lag | **44 kg**, valid both dt; 3/3 draws + 2/2 verifier draws per dt; law off drops in 0.78 / 0.75 s; 48 kg not found (36 + 48 evals) | **knee peak 103 N·m, inside the 120 N·m vendor maximum** (verifier-instrumented); K2 plant itself carries the MJCF knee 139 | robust | `K2/refine.json`, `verify_k2.json`, render `K2/head_pot_44kg_lag20ms.mp4` |
| Head pot / box, 15 ms lag | pot **44 kg** (3/3), box **32 kg** (2/3), law off drops (box 1.24 s) | **data only, not re-run; knee rating not instrumented** (record "MJCF knee 139, peak unmeasured"). Box 32 is an **artifact-bounded lower bound**: the fresh-plant settle falls with 36 kg at 0.5 ms and 40 kg at 1 ms | | `K2/refine.json`, `K2/ladder_box_lag15ms.json` |

Wording changes:
- The "+25 % lag mismatch" perturbation (lag125) is a **matched** lag increase (plant lag and compensation both scaled via ACT_TAU; +0.5 ms at 2 ms). Call it "lag x1.25 (matched)" everywhere, including A2's 2.20 / 3.21 rows. A true plant-vs-model mismatch has not been run for the sprint.
- A4's "20 ms lag: no valid head carry" is replaced: that was a failure of the capped stand; the lag-aware stand carries 44 kg at 20 ms.

### E2. Add to Do NOT quote

| Number | Why not |
|---|---|
| Any G1 sprint at knee 139 N·m as a hardware-valid speed (A2's 3.21 / 2.20 / 2.36) | Unitree's published maximum is 120 (EDU); 139 exceeds it. Quote only as "MJCF/URDF knee 139, above vendor maximum" |
| "2.20 m/s at 10 ms lag" as a G1 ceiling | Retracted as search-limited: 3.20 (ungated) at knee 120 |
| Zero-search replay of the 3.21 z under published limits (3.019 / 3.003) | No stored output (refuted for evidence) |
| flight_mean as a flight measure | It averages chatter intervals; use per-step min/median |
| "+25 % lag mismatch" robustness (sprint) | It is a matched lag increase, not a mismatch |
| 3.11 m/s gated as robust | 3/7; sits exactly at the 40 ms gate |
| K1 "these z fall at knee 139", "hip roll/yaw touch 1.0" | Not checked by the verifier |
| K2 'pp' drift 12.7 mm / 'inv' falls at 20 ms | No result file records these runs |
| K2 box 32 kg as a load maximum | Plant-settle artifact bounds it at 36 kg (0.5 ms) and 40 kg (1 ms) |
| K2 loaded-stand lag-model mismatch | Only the unloaded stand was mismatch-tested |

### E3. OPEN (proposed; Rohit closes)

1. Sprint: true lag mismatch (plant x1.25, compensation nominal); re-seed the upward rungs (larger sigma, or continue from the best z at the same rung), since the ladder ceiling is partly the extrapolated scaffold; >= 3 seeds per condition; robustness in the score for the gated tops.
2. K2: enforce or record knee 120 in `_lag_setup` and record `ratings` in every result; re-run 15 ms pot/box with knee instrumentation.
3. K2: fix the `l1_plant` heavy-load settle, then rerun the box ladder above 32 kg; explain `n_capped` 5 (1 ms) vs 10 (0.5 ms).
4. Loaded lag-model mismatch at 15/20 ms; head carry at 25-40 ms with the lag-aware stand.

---

## F. Update 2026-10-19: movement jobs M1-M6 (full detail: `results/movements/MOVEMENTS_2026-10-19.md`)

Every row below uses a stock Menagerie body under published ratings (G1 knee 120, ankles and waist roll/pitch 35 N m) with 10 ms actuator lag, checked on fresh plants at 1 ms and 0.5 ms with a support/slip gate. It was reproduced by an adversarial physics verifier, and the completeness critic re-checked labels on new draws where needed.

**Quotable:**

| Movement | Quote | Robustness | Must carry |
|---|---|---|---|
| Walk (M5) | G1 **0.722 m/s**, H1 **0.986 m/s** periodic double-support walks | robust: 14/16 and 15/16 across all held-out perturbation sets | controller reads the true COM; lateral push recovery is phase- and direction-dependent (G1 falls to -y shoves); solver 50 iterations |
| Walk + head carry (M6) | G1H walks at **0.75 m/s** with a free **15 kg** pot on its head | robust 16/16 (four sets) | load placed at rest at t = 0; flying start; law off drops it in 0.6 s |
| | 20 kg pot at 0.75 m/s | **valid, not robust** (12/16; drops at about 1 s when the load is 10 % heavier than modelled) | waist pitch and roll at their 35 N m rating in the start window |
| Throw (M2) | G1 hits **5 m** (both bearings) and **10 m straight** targets within 0.5 m | robust (5 m 20/20; 10 m straight 14/16 on 16 new draws, though one 4-draw verifier set gave 2/4) | labelled weld grip (no grip-force limit); vacuum flight; 10 m left 20 is at the 12/16 threshold, so call it borderline |
| Kick (M1) | G1 scores a **5 m straight** goal at 4.8-4.9 m/s | robust 16/16 + 4/4, **1 of 12** config/seeds | falls after every kick; the 1 deg joint-stop gate covers the kick phase only (recovery reaches 1.36 deg); labelled 4 cm effector sphere, also its only floor contact at the start |

**Do NOT quote:**
- **Any box jump (M3).** Neither G1 nor H1 holds a box of 0.20 m or more. The G1 landing tolerance is 0-0.30 m/s only with unlagged servos, and **0 m/s with 10 ms lag**. The R2 "0.45/0.50 m/s capture steps" are hops, which the verifier refuted.
- **15 m throws** as robust: they are nominal hits only (7/16 and 10/16). The 15 m left throw loads the wrist to 1.16x its rating counting the brake.
- **The M1 R1 kicks** (12/12): 0/12 under the stop and recovery gates. Also the older **11.8 m/s one-foot kick** as a gated result, because it was never re-checked under those gates.
- **A standing kick**: none exists.
- **G1 walking at 0.6 m/s as robust** (label withdrawn), and **25 kg head carry while walking** (not valid).

**Predictor (pre-registered, M1-M6):**
- The predictors name the right binding joint (M6 waist pitch; M3 G1 landing).
- Capacity is off by 1.4-2.3x in both directions:
  - M6 is conservative (1.38 robust, 1.84 valid);
  - M3 is optimistic (more than 2.3);
  - the M5 speed ceiling over-predicts by 1.39 for G1 and 1.62 for H1.
- Robustness probability calls: 4 right, 3 wrong.
- The M2 15 m P(hit) of 0.07 was badly wrong: a search failure was read as a physical limit.

**OPEN:**
- M1: a stop-margin objective and support-foot recovery.
- M2: a state-triggered release for 15 m.
- M3: a lag-aware landing re-tune.
- M5: bidirectional lateral push scoring and a COM estimator.
- M6: a gait-initiation scaffold for 20 kg.
- M4 was never run.
