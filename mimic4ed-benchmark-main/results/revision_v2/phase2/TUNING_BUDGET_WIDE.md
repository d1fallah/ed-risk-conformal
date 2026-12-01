# Wider tuning grid: added sensitivity analysis (fixed before any run)

Written 2026-10-08 18:38 local time (+0100), before `p2_32_wide_grid.py` existed or was run. Reason: pre-submission critique item B5. The selected
configuration of the primary model under `TUNING_BUDGET.md` (hidden 64, lr 3e-3) lies at a corner of its four-configuration grid, and contrast C1
(Hybrid GRU-D minus timing-aware trees) rests on that budget.

**Status.** This is an added sensitivity analysis. The pre-specified results under `TUNING_BUDGET.md` remain the primary results of the paper.
The conformal analysis stays on the pre-specified primary model.

**Rule (unchanged from `TUNING_BUDGET.md`).** Tuning seeds {42, 123, 7}. Selection on the `validation` subset by validation AUROC on the primary
outcome Y_L, averaged over the tuning seeds. Ties go to the first configuration in the order listed. The selected configuration is refit on
`training` for the five final seeds {42, 123, 7, 456, 789}. Same early stopping, fixed settings and inputs as the primary analysis. The test
period is never used for tuning or selection.

| Model | Configurations (order = tie-break order) | Count |
|---|---|---|
| Hybrid GRU-D end to end | (hidden, lr) in {32, 64, 128} x {1e-2, 3e-3, 1e-3, 3e-4}, hidden varying fastest: (32,1e-2), (64,1e-2), (128,1e-2), (32,3e-3), (64,3e-3), (128,3e-3), (32,1e-3), (64,1e-3), (128,1e-3), (32,3e-4), (64,3e-4), (128,3e-4) | 12 |
| Timing-aware XGBoost (2 h) | (max_depth, learning_rate) in {3, 4, 6, 8} x {0.03, 0.05, 0.1}, depth varying fastest | 12 |
| Logistic regression (2 h) | C in {0.001, 0.01, 0.1, 1, 10, 100} | 6 |

**Reuse of runs already made.** The four primary configurations of each model are members of these grids. The training code is deterministic
for a given configuration and seed: the stored tuning and final runs of the selected Hybrid configuration with seed 42 give identical
validation AUROC. Their stored tuning results are therefore reused and not rerun. A final refit is reused only when the wide grid selects the same
configuration as the primary analysis. Every other configuration is trained new. The outputs use new names (`*_wide`), so no stored
prediction, checkpoint or run file is overwritten.

**Decision rule (fixed now).**
1. Recompute C1 (Hybrid e2e minus trees) and C2 (Hybrid e2e minus logistic regression) on the wide-grid models. Use the same paired
   patient-cluster bootstrap, the same Holm adjustment over the five pre-specified contrasts (C3 to C5 carried over unchanged) and the same
   significance rule (adjusted p < 0.05 and all five per-seed 95% intervals exclude zero).
2. Report in a supplementary table and one Results sentence: the selected configurations, whether each lies on the edge of the wide grid,
   the test AUROC with seed SD and bootstrap interval, and C1 and C2.
3. If C1 or C2 keeps its sign and its significance status, the main-text claims stand, with the sensitivity result added.
   If either changes sign or significance status, the Abstract, Contribution 2, Discussion and Conclusion wording is revised. The revised
   wording is shown to the author before it is applied, and the pre-specified result is still reported as the primary one.
