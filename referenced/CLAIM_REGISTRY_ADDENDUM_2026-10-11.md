# Claim registry addendum — execution audit 2026-10-11

| Claim | Status | Evidence | Boundary |
|---|---|---|---|
| Corrected G1 throw is replayable | **Supported** | `results/audit_baseline_manifest.json` | Current MuJoCo 3.2.7/source hashes; replay is 15.995 m/s at 1 ms and 16.009 m/s at 0.5 ms |
| Historical 25.2 m/s throw is valid | **Falsified** | `src/engine/accept_j1.py` replay | Both timestep checks report `OVERSPEED`; historical file remains untouched |
| Corrected throw has distal speed amplification | **Partially supported** | `results/mechanism_corrected_throw.json` | Segment speed peaks increase distally; strict peak-time order is false |
| Corrected throw establishes a kinetic-chain momentum-transfer law | **Unsupported** | measurement audit | No segment momentum balance or causal retiming campaign yet |
| A prepared strategy prior improves low-budget valid-basin discovery | **Partially supported** | `results/throw_ablations_v1/campaign_150.json` | 2-seed exploratory comparison: power prior 2/2 valid versus native 2/2 but much higher speeds; not confirmatory |
| Capacity weighting is necessary for prior benefit | **Unsupported so far** | `results/throw_ablations_v1/campaign_150.json` | Randomized weighting was competitive; more seeds/factorial capacity perturbations required |
| Generator transfers to held-out directions | **Not tested** | registry `DIR-THROW-001` | Direction API now exists; no confirmatory reoptimization yet |
| Generator transfers across morphology for throwing | **Not tested** | registry `MORPH-001` | Existing H1 artifacts are jump, not comparable throw |
| Generator transfers across interaction families | **Exploratory only** | `results/generalize/` | Existing manipulation runs use task-specific interfaces |

## Construct engine (2026-10-11/12, Claude): procedure generalisation
| Claim | Status | Evidence | Boundary |
|---|---|---|---|
| The g1t_3 construction (body-derived wind-up/release reference tracked at searched amplitude + torque-knot refinement + hard gates) reproduces a whole-body throw under the actuator envelope | **Supported** | `results/construct_full/throw_s{0,1,2}.json` 22.6/19.6/21.2 m/s valid at 1 and 0.5 ms | G1, Phase 11 cone, one budget (38,400 evals) |
| The same procedure, given only an effect spec, produces valid kicks (one-foot support), strikes, a football kick (impact on an object), a left-hand throw and an H1 throw | **Supported** | `results/construct/LEDGER.md` (47 rows), `results/construct_full/kick_fwd_s1.json` 16.2, `strike_fwd_s0.json` 17.5 | 2 seeds at the pilot budget for most rows; the one-foot support needed three body-derived preparation elements (weight shift, foot lift, support-dependent hold) added to the procedure |
| The technique reorganises with the body's capacities in the direction physics predicts | **Supported (n=1 each)** | weak arm -> proximal; weak legs -> distal; arm-only 12.9 | single seeds; replicate |
| The beyond-human shoulder excursion is required for the throw's speed | **Not supported** | human-ROM n=3 mean 22.7 vs free 21.1 | one clip definition (ext 60 / rot 90 / elbow 10 deg) |
| The procedure produces a mechanically appropriate PUSH | **Falsified for the current effect model** | push_box: 30-40 ms slap, 1.3-1.6 kN | sustained-force effects need a different objective/contact model |
| Capacity counterfactuals reorganise the technique (n=3 each) | **Supported** | `results/construct_full/throw_weak{arm,legs}_s{0,1,2}.json`, `throw_armonly_s*` | weak legs -> arm-led 3/3 (leg work 51-61 J); weak arm -> body-led 2/3, 3rd seed 21.6 body-led; arm-only 13.2 mean |
| Human shoulder range costs nothing (n=3) | **Supported** | `throw_humanROM_s*` 22.7 vs free 21.1 | one clip definition |
| Kick and strike are reproducible full-budget techniques (n=3) | **Supported** | `kick_fwd_s*` 13.7-18.9, `strike_fwd_s*` 17.5-18.4, all valid | G1 only |
| The wind-up construction produces a sustained push | **Falsified** (screen budget) | `results/construct/push_box_sustained_s{0,1}.json` | 300 N cap, 0.2 s contact: 2-7 cm, contact too brief |
