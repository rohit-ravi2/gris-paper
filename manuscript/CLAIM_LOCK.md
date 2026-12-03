# CLAIM_LOCK — claims used in the manuscript, with grade and source line (revision r2)

v1 lock: `manuscript-v1/CLAIM_LOCK_v1.md`. This file is the v1 lock with the r2 changes applied. Section numbers
below are r2 section numbers.

## What changed in r2 (wording only; no grade changed, no number added that is not in a source)

- Sections 1–8 no longer print claim IDs, file names, function names or "forbidden phrasing" language. Each result is
  named in words and carries its grade in words ("grade A"). The ID ↔ wording map is Appendix C, Table "Registry claims used".
- Pre-audit / post-audit is now called **original envelope / corrected envelope**, defined once in §3.4 and stated once
  per result (and in the summary table of §5.8). The audit detail (2.72×, 1.05×; 1.16×, 1.13×, 1.05×; 25.2 and 3.5
  retracted) is in Appendix C.2 only.
- No B or B− claim was upgraded. The addendum statuses are quoted as statuses ("supported, n = 3"), not as grades.
- New use of an existing record (no re-run): `results/construct/LEDGER.md` columns "W+ by group", "ownership", "base"
  for the capacity-intervention rows (§5.6, Table "Capacity interventions", Eq. `eq:own`). Arm work is the sum of the
  ledger's rounded shoulder + elbow + wrist values; the 58–64% leg share is computed from the same row (legs / sum of
  all groups) for the three base seeds.
- Removed from the paper (still true, still in v1): the 7.56 vs 7.16 transient anecdote; the first-study 0.08–0.35
  achieved/bound ratio; the 51-case balance scoreboard (24/20/15) and the 16-of-100 balance-oracle run; the 2.81 bar in
  the budget-ladder figure (v1 plotted it; the registry gives only the range 2.6–3.0); the throw seeded-vs-unseeded
  table (now two sentences with the same numbers); the Apollo scaffold-ablation arms A/B (the summary file does not
  define the arms); "seed-0 not bit-reproducible".
- Kept as one sentence each, in the relevant section: one-joint arm-ceiling model not confirmed (§5.5; refuted, full
  record App. B.3); earlier flat-recruitment measurement (§5.2; App. C.4); sustained push not constructed (§6.1);
  box-jump landing not achieved (Table in §6.2; App. A.4); 6.1 kN / 18.6 BW on an unrated link (App. A.6 only);
  wind-up acceptance of friction-infeasible poses with ≥ 2 cm support margin (§3.9, one clause).

Sources (read-only):
- `R` = `CLAIM_REGISTRY.md` (research-tree file, not in this repository) (line numbers as of 2026-12-02)
- `A` = `CLAIM_REGISTRY_ADDENDUM_2026-10-11.md` (research-tree file, not in this repository)

Rule applied: no claim is stated more strongly than its row; grade is given beside the claim in the text; forbidden
phrasings appear only inside quotation marks as forbidden phrasings. "Audit" = whether the quoted speeds are from before
(pre) or after (post) the envelope audit CLAIM-ENV-01; every pre figure is labelled pre-audit in the text.

## Registry claims

| claim | grade (registry) | source line | paper section | numbers quoted | audit | forbidden (registry) — checked absent as assertions |
|---|---|---|---|---|---|---|
| CLAIM-JUMP-01 | A native, B prior-seeded | R:11 | 5.4 | 2.17 (T1), 1.85 (T2); seeded 3.3 | pre | "G1 jumps ~2.2 m/s" as capability; "1.92 m/s T2" |
| CLAIM-JUMP-02 | A | R:12 | 5.4 | 2.02 (T1), 1.91 (T2) | pre | search-limit caveat stated |
| CLAIM-PR-01 | A | R:13 | 5.2 | +1.23 [0.90,1.58], 2.7→4.5; H1 +0.90 [0.61,1.35], 1.9→2.8; +1.24 [0.78,1.70]; +9.6 [3.9,14.8] | n/a | "demand does not change recruitment"; "all humanoids"; ceiling caveat stated |
| CLAIM-NS-01 | B | R:14 | 5.4 | up to ~0.35 m/s (T2) | pre | "native beats mocap by 0.4-0.5 m/s" |
| CLAIM-NS-02 | A | R:15 | 5.4 | +0.006 [−0.14,+0.15]; −0.35 to +0.30 | pre | "native beats mocap-seeded refinement" |
| CLAIM-NS-03 | B | R:16 | 5.4 | 0.47–1.63 m/s | pre | "never produced a valid jump" |
| CLAIM-NS-04 | A | R:17 | 5.4, 4.5 | 3.0–3.6 vs 1.5–1.9; Drake 0.99 [0.94,1.22], 15 solutions; +1.29 to +1.81; H1 +0.71 [0.59,0.81], +0.45 [0.31,0.62], 8/8; 11/40 vs 39/40 | pre | peak-GRF magnitudes; "landable" on G1 in general |
| CLAIM-DEV-01 | B | R:18 | 5.4, 5.4 | 0.2–1.6 vs 0.03–0.12 rad²; 130–160 ms; ~30% | pre | — |
| CLAIM-MECH-01 | B | R:19 | 5.3 | +0.70 → +0.20 m/s, 25 → 1600 iterations | pre | — (outcome C wording kept) |
| CLAIM-MECH-02 | B, demoted | R:20 | 5.2 | 0.75–0.97; residual 0.09–0.15 | n/a | stated as largely definitional |
| CLAIM-MECH-03 | B−, weakened | R:21 | 5.3 | +0.20; ±0.15; 4 seeds | pre | stated as weak |
| CLAIM-AN-01 | C | R:22 | 3.8 | 0.7936 / 0.5909 / 0.5118; 13.4%; 80 bodies | n/a | — |
| CLAIM-AN-03 | C, demoted | R:23 | 3.8 | knees 0.38 of bound | n/a | stated as property of the bound |
| CLAIM-AN-04 | C+B | R:24 | 3.8, 5.2 | depth 1 for D ≤ 2.25–2.55; dynamic 0.5–2.42; PR 2.7–4.5 | n/a | "required_depth predicts recruitment" |
| CLAIM-GATEA-01 | B | R:25 | 5.7 | 32.1 cm (6/8, SD 4.4); 13.3 cm (15/16); 33.3 cm at 275 ms; human 34.6±4.4, 286±39 | n/a | "Gate A passes" unnamed spec; swept points as model; pre-P17 heights |
| CLAIM-GATEA-02 | B | R:26 | 5.7 | 4/6 (32.1→23.4); 7/15 (13.3→14.8) | n/a | "Bobbert passes 7/8" |
| CLAIM-GATEA-03 | B | R:27 | 5.7 | 26.8 vs 32.1; 5.8 vs 13.3; +3 to +4 cm | n/a | — |
| CLAIM-CERT-01 | A | R:28 | 3.9 | within 2%; ≤15 mm | n/a | necessary-not-sufficient wording kept |
| CLAIM-THROW-01 | B | R:35 | 5.5 | 9–13 vs 15–25 m/s | pre | "humanoids need legs to throw" generally |
| CLAIM-THROW-02 | B | R:36 | 5.5 | ~0.2 at 3–9; ~0.42 at 12–15 | pre | "recruitment law confirmed"; cross-condition share comparisons |
| CLAIM-THROW-02 (2026-10-11 row) | B | R:51 | 5.5 | 16.0 m/s; 1.01× rated speed | post | the retracted 25 m/s; "human-like" without envelope caveat |
| CLAIM-THROW-03 | B | R:37 | 5.5 | strict order 12–23% | pre | "proximal-to-distal sequencing always emerges" |
| CLAIM-THROW-04 | B− | R:38 | 5.5, 4.5 | not resolved at 2.4k/9.6k; ~+4 at 38.4k (n = 3 vs 2) | pre | "the analytic prior beats native search on the throw" |
| CLAIM-LAW-01 | refuted (pre-registered) | R:40 | App. B.3 (+ one sentence in 5.5) | predicted 0.72/1.37; result 0.90 [0.78,1.06] / 1.29 [1.17,1.50] | pre | "the recruitment law is predictive"; any re-grading |
| CLAIM-JUMP-03 | B | R:42 | 5.4 | 3.32 / 3.47 / 3.50; 6/6; margin 2.6–3.0, 2/6 | pre | "globally optimal jump"; "deployable" |
| CLAIM-JUMP-04 | B | R:43 | 5.4 | 3.64 vs 3.47–3.50 | pre | human-like CMJ advantage on robots |
| CLAIM-LAND-01 | B | R:44 | App. A.4 | 5/6; 2.5–3.6; best 3.56; 0.16–0.20 rad | pre | "a deployable jump"; "robust to disturbances"; "respects hardware stop margins"; "does not slip" |
| CLAIM-LAND-02 | B | R:45 | App. A.4, App. A.2 | 11/12; 13/16; 19/20 | pre | "works on any humanoid" |
| CLAIM-LAND-03 | B | R:46 | App. A.4 | 5/6; 2.08–2.34; 20–27 cm; 2.55; −8 to −18% | pre | "no speed cost on H1"; "found from scratch" |
| CLAIM-ENV-01 | A (audit) | R:50 | 3.4, App. C.2 | 2.72×, 1.05×; 1.16×, 1.13×, 1.05×; 25.2 and 3.5 retracted | — | verbatim: "any pre-audit speed/height figure in this registry (CLAIM-LAND-01..03, jump/throw stages on the page)". **NOT fully satisfied**: the paper quotes pre-audit figures as labelled pre-audit measurements (see note below) |

Registry claim used without a grade letter: CLAIM-TOOL-01 (R:29, "direct inspection"; §3.2: five of nine Menagerie humanoids ship as position servos, four as torque motors). Registry claims deliberately NOT used: CLAIM-GEN-01 (R:47), CLAIM-WIPE-01 (R:48), CLAIM-GEN-02 (R:49),
CLAIM-V101-* (R:56–61). They concern tooling and manipulation and are outside the paper's argument.

## Addendum rows

| statement | status (addendum) | source line | paper section |
|---|---|---|---|
| Corrected G1 throw replayable: 15.995 (1 ms) / 16.009 (0.5 ms) | Supported | A:5 | 5.5 |
| Historical 25.2 m/s throw is valid | Falsified | A:6 | 5.5 |
| Distal speed amplification in corrected throw | Partially supported | A:7 | 5.5 |
| Kinetic-chain momentum-transfer law | Unsupported | A:8 | 5.5 |
| Prior improves low-budget valid-basin discovery | Partially supported (2-seed exploratory) | A:9 | 4.5, 5.5 |
| Capacity weighting necessary for prior benefit | Unsupported so far | A:10 | 4.5 |
| Transfer to held-out directions | Not tested | A:11 | 5.6, 6.1, 6.1 |
| Transfer across morphology for throwing | Not tested | A:12 | 5.6, 6.1, 6.1 |
| Construction reproduces whole-body throw under envelope (22.6 / 19.6 / 21.2) | Supported | A:18 | 5.6, 6.1 |
| Same procedure → kicks, strikes, ball kick, left-hand throw, H1 throw | Supported (pilot budget mostly) | A:19 | 5.6, 6.1 |
| Beyond-human shoulder excursion required | Not supported (22.7 vs 21.1) | A:21, A:24 | 5.6, 6.1 |
| Mechanically appropriate PUSH | Falsified | A:22, A:26 | 5.6, 6.1 |
| Capacity counterfactuals reorganise technique (n=3) | Supported | A:23 | 5.6, 6.1 |
| Kick 13.7–18.9, strike 17.5–18.4 (n=3, G1 only) | Supported | A:25 | 5.6, 6.1, 6.1 |

Note: A:20 ("technique reorganises … Supported (n=1 each)") is superseded by A:23 (n=3); the paper cites the n=3 row.

## Results quoted from outside the registry (no registry grade)

| result | source file | paper section | labels carried |
|---|---|---|---|
| Recruitment table 3–15 m/s; prior-vs-native table; segment speeds and timings | `docs/historical/PHASE11_RESULTS.md` | 5.5 | pre-audit; cone and horizon INVENTED; held-joint work uncounted |
| Corrected-throw mechanism record | `results/mechanism_corrected_throw.json` | 5.5 | segment-speed units not verified against code |
| Construction ledger rows, incl. W+ by group and release-speed decomposition (r2) | `results/construct/LEDGER.md`; definition in `src/engine/emergence.py analyze()` | 5.6, 6.1 | pilot budget rows marked |
| Budget ladder, squat jump | `docs/historical/PHASE13_RESULTS.md` | 5.4 | pre-audit |
| Landing seeds, objective defects, disturbance map | `docs/historical/PHASE14_RESULTS.md` | App. A.4 | pre-audit; one tuning |
| Ledger entries F-001, F-002, F-011, F-013..F-018 | `docs/historical/FINDINGS_LEDGER.md` | 3.5, 3.8, App. C.2, 5.2, 5.3, 7.2 | superseded entries identified as such |
| Gate 1 audit of pose bank | `docs/GATE1_STATIC_FEASIBILITY.md` | 3.9 | pre-certificate bank |
| Frontier maxima 7.82 / 6.30; 6.59 / 4.75 / 4.25 | `docs/FRONTIER_g1_h1.md`; `docs/historical/ANALYTIC_LAYER_VERDICT.md` | 3.8 | bank version stated; T_push INVENTED |
| Intrinsic table | `results/unified/fall/intrinsic.json` | 3.10 | one posture, stock mass; values re-verified against the file |
| G1 sprint 3.11 / 2.58 / 2.26 / 2.42 / 3.13 / 3.20; H1 3.22 | `results/overnight/QUOTABLE_OCT27.md` §A3, §E1 | 6.3 | knee 120; flight gate; point solution 3/7; near-grounded; contact 0.004 label |
| Sprint ceilings; Apollo and T1 ladders, ablation, documented ratings | `results/heldout/summary.json` | 6.3, App. A.2 | Apollo ω ASSUMED; T1 at MJCF ratings; seed-0 not bit-reproducible |
| M1–M6 | `results/movements/MOVEMENTS_2026-10-19.md`; `QUOTABLE_OCT27.md` §F | 6.1, App. A.4, 6.2, App. A.5 | published ratings; 10 ms lag; robust = ≥12/16 |
| Head carry; predictor scorecard | `results/overnight/QUOTABLE_OCT27.md` §A1, §C1, §E1 | App. A.5 | gain cap; lower bounds; post-hoc score not quoted as skill |
| Fall baselines, commit rule, two-keyframe falls, oracle | `docs/FALLING.md`; `docs/VIABILITY.md`; `docs/DERIVED_MOVEMENTS.md` | App. A.6 | G1 only; "1.0 is not safety" |
| Cell matrix counts | `paper/matrix1/main.tex`, `gen/generated.tex` | App. A.2 | internal run; grader label called "pass label"; no gait |
| Activity counts 916/1192 etc. | `docs/framework/ACTIVITIES_SCOREBOARD.md`; `WRAPUP.md` (2026-12-01) | App. A.3 | 1 ms; labelled proxies; "dev evidence, not certified"; both-timestep: none run |

## Do-not-quote items checked absent

From `QUOTABLE_OCT27.md` §B and §E2 and §F: G1 sprint at knee 139 (3.21 / 2.20 / 2.36) — not quoted as results; H1 3.66 — appears
only inside the predictor scorecard row as the "found" value with its contact label, as in the source table; G1 2.21 — not
quoted; box jump — reported as failure only; 15 m throws — reported as not robust; 11.8 m/s kick — named only as
do-not-quote; post-hoc predictor 6/6 — reported with the instruction that it is not prediction skill.
Website text (`/workspace`, rohitravi.com) was not opened and is not a source for any number.

## ENV-01 (still Rohit's decision; r2 handling)

The registry's ENV-01 row lists "any pre-audit speed/height figure in this registry" as superseded, with no qualifier.
r2 keeps pre-audit figures only as labelled "original envelope" measurements used for within-plant comparisons, says
once (§3.4) that they are not statements of what the robot attains under the corrected envelope, and no longer repeats
the retraction beside each number. The abstract mentions the deep-crouch result with the clause "this comparison was
made under an earlier form of the actuator envelope". Options are unchanged from v1: (a) accept this reading; (b) strip
every pre-audit number and keep directions and counts; (c) re-run under the brake (not done; no re-runs in r2).

## Independent checks

- v1: `logs/factcheck_ch3_5.md`, `logs/factcheck_ch6_8.md` (all corrections applied in v1).
- r2: `logs/factcheck_r2.md` — independent read-only pass over the r2 tex against the sources (numbers, grades,
  mathematics vs code, wording limits, citations). Outcome recorded in PROGRESS.md and DONE.md.

## Wording limits checked in r2 (sections 1–8, comments stripped)

grep for: CLAIM, ENV-01, F-0xx, PHASE, LEDGER, QUOTABLE, WRAPUP, `.py`/`.md`/`.json`/`.yaml`, paths, `\code{`, `\claim{`,
"registry", "addendum", "forbid", "do-not-quote", M1–M6, Gate A / Gate 1, MATRIX, bank v2, P11/P14/P17, "all humanoids",
"universal", "fundamental", "ultimate", "framework", "certified", "equal weight" → none remain, except "claim registry"
in the organisation paragraph of §1 (it names Appendix C). The package name `movement_law` appears once (§3.1).
Activity counts (916/1,192) and cell-matrix counts (206/642) appear only in Appendix A, with their labels.

## r2 fact-check adjustments (2026-12-02)
- Strike 20.56 m/s (unreplayable first run): not quoted.
- Stride-model ceilings 4.75 / 2.5 m/s (withdrawn in the record): not quoted.
- Ball-kick pilot 10.52, 11.78 m/s: quoted only with the label "construction gates only".
- Arm-alone 9-13 m/s (original envelope): quoted only with "1 ms only, on the gate boundary".
- "Robust": 3 of 4, or 12 of 16 on 16-draw sets.
- Release-speed decomposition: legs have no direct term; base term reported by seed; no transfer claim.
