# Number audit for main.tex (2026-11-25)

Rule: every result number is a macro written by a script from the graded records. Nothing in Results or the abstract is typed.

| Source file | Script | Input |
|---|---|---|
| `gen/generated.tex` (counts, rates, intervals, tables, expectations) | `tools/matrix1/paper.py` | `results/matrix1/heldout/grade.json`, `results/matrix1/dev_pin/grade.json` |
| `gen/ablation.tex` (decision-rule decomposition, `\x...` descriptive macros) | `tools/matrix1_post/ablate.py` | `heldout/grade.json`, `heldout/records_lane*.jsonl`, per-cell `certificate.json` |
| `gen/stage2.tex` (`\st...` macros) | `tools/matrix1_post/stage2.py` | `heldout_dt/`, `heldout_depth/` records |
| `gen/replay.tex` (`\rp...` macros), if stage 3 is run | `tools/matrix1_post/replay_summary.py` | `heldout_replay/` records |

Hand-typed numbers that remain in the prose, each checked against its source:

| Number in text | Where | Source checked |
|---|---|---|
| 1 ms, 0.5 ms; instances 1000-1002; MuJoCo 3.2.7 | protocol | `tools/matrix1/cell.py` defaults, frozen protocol section 3 |
| torque-probe bars 50 ms, 5%, 1.5x for 5 ms, 0.90 | Section on the probe | `src/movement_law/certify/tg1_judge.py` BARS |
| PARTIAL threshold 0.70 | grader description | `tools/matrix1/grade.py` PARTIAL_RATE |
| tier bars 50/30/10%, 4 and 3 form factors, 25 bodies, toy 65% (was 80%) | protocol | frozen protocol section 5 |
| 14-cell pilot; "7 of 14" vs "6 of 14" | protocol changes | pilot records; addendum 1 |
| 218 rechecked cells (`\nRecheck`), 18 fail-to-pass, 0 pass-to-fail | development | `results/matrix1/dev1` vs `dev0` records |
| "nine cells" fixed by the contact changes | failure map | session triage report (contact), seed 0 |
| spec size median 42 lines (29 to 296); 16 bodies with cited speeds | body spec | counted from `spec/bodies/*/body.yaml`; bodies-lane commit 296caf99 message |
| 2-4 ms force dropouts; base limit 0.10 m/s | failure map | session triage reports (contact, wheeled) |
| 10 000 bootstrap draws; rule of three | uncertainty | `tools/matrix1/paper.py` |
| pin commit 3f5ee1f1 | protocol, availability | `git log` |

Not verified by a second person: the triage-report facts (nine cells, 2-4 ms, 0.10 m/s) come from development notes, not from the held-out records.

## Added 2026-11-25 (round-1 revision)
Hand-typed numbers added to the prose, with sources:
- 249 of 642 (38.8%) first development pass: MATRIX1_PREREG.md section 10.
- 65% / 80% toy bars: MATRIX1_PREREG.md tiers section; addendum 3 section 2.
- cell limit 3600 s, lane limit 48 h: MATRIX1_PREREG.md and the lane log command line.
- median cell 41 s, slowest 10 minutes: `wall_s` of the 803 held-out records (median 40.7 s, max 590.6 s).
- "millimetres to a few centimetres" (replay section): development-instance check of three cells; offsets 2 mm to 5 cm.
Generated files: gen/generated.tex (paper.py), gen/ablation.tex (ablate.py), gen/replay.tex (replay_summary.py),
gen/stage2.tex (stage2.py, pending), gen/cells_reasons.csv (paper.py).
