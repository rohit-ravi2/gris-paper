# ANALYTIC_LAYER_VERDICT (Q4: ANSWERED — demoted to a feasibility ceiling / design-time screen)

## 1. What was measured
Analytic required_depth(D) = min |S| with bound(S) >= D on G1 (certified bank v2), over D in
0.3-7 m/s, at the default push-off time (0.25 s) and at the push-off times the dynamics actually
use (0.15, 0.12 s; a rigorous tightening conditional on MEASURED duration). Overlaid on the
dynamic participation ratio from the faithful 1 ms replays. Figure:
`results/phase9/figs/analytic_vs_dynamic_overlay.png`.

## 2. The numbers
| T_push | analytic vmax | required_depth leaves 1 at | depth at D = 0.5/1.0/1.5/2.0/2.4 |
|---|---|---|---|
| 0.25 s | 6.59 m/s | 2.55 m/s | [1.0, 1.0, 1.0, 1.0, 1.0] |
| 0.15 s | 4.75 | 2.30 | [1.0, 1.0, 1.0, 1.0, 2.0] |
| 0.12 s | 4.25 | 2.25 | [1.0, 1.0, 1.0, 1.0, 2.0] |
Dynamic operating range (faithful): 0.5-2.42 m/s; dynamic PR over that range 2.7 -> 4.5 (T1).

## 3. The mechanism
The bound is a sum of per-joint work ceilings with no coupling, timing or balance; a single
strong group (knees) can in principle supply the whole dynamic range's energy, so the minimal
sufficient set is 1 group almost everywhere the robot operates. The optimizer nevertheless uses
~3-4.5 effective groups: recruitment on G1 is chosen by performance, not forced by feasibility.
This answers the Phase 3 central question in its strong form ("recruitment tracks the frontier")
in the negative for this robot and task.

## 4. Tightenings considered (V.2)
| tightening | status | yield |
|---|---|---|
| conditional-on-duration branch | built (Phase 5) | 6.5x -> 4.5x looseness |
| condition on MEASURED push-off time (0.12-0.15 s) | built here | vmax 6.59 -> 4.25; first transition 2.55 -> 2.25 m/s (only the top ~7% of the range) |
| per-subset swept range | already the implementation (stored excursions) | 0 |
| reaction-chain / feasible-wrench bound | not built | cannot move the SINGLE-group ceiling below the knee's own energy ceiling, which is what pins depth at 1; would not create in-range resolution |
The cheapest viable tightening was built and did not suffice.

## 5. What would change the conclusion
A task whose dynamic range extends well past the single-group ceiling (e.g. a heavier load or a
weaker-knee robot) would give required_depth resolution; that is a design-time question the
screen answers cheaply.

## 6. Caveats
Grade C; analytic numbers moved with each of three bank versions.

## 7. Decision
The analytic layer is a **feasibility ceiling and design-time screen** (fast, rigorous upper bound,
useful for "can this robot possibly reach D" and for capacity-allocation sensitivity), **not the
recruitment predictor**. The project's empirical recruitment finding is the dynamic PR result
(CLAIM-PR-01). Registry and tool headline updated accordingly.
