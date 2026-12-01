# R5 addendum: intercept recalibration of the MC-MED overprediction (added analysis)

Written 2026-12-01, before the script exists and before any result. Source: a pre-submission review by a professor, shown by the author on 2026-12-01, point "the observed overprediction needs more attention"; the author chose "text plus an added recalibration analysis". This is an **added** analysis (CLAUDE.md §1.3.3) and is logged in `DEVIATIONS.md` as P2-80. It does not change the primary protocol or any number already reported.

## Question
Is the overprediction of risk at MC-MED (predicted mean above the observed rate; calibration intercept below 0) removed by a shift of the intercept alone, or does it need a change of slope as well?

## Data and handling
- Outcome H (direct ED-to-ICU admission in (L, L+24 h]), the eligible MC-MED visits, and the no-count models of the external evaluation, with their stored scores (`preds_nc/<model>_seed<s>.npz`). Nothing is refitted and no new model is trained.
- Split: the existing patient-level 20% calibration part and 80% evaluation part of each seed (`cal_s<seed>` in the cohort file, written by `p3_1_mcmed_cohort.py`). No new split. For the logistic regression (one training seed, 42) the split of seed 42 is used.
- Models: logistic regression with timing features (`lr_t`), trees with timing features (`xgb_t`), Hybrid GRU-D (`hy`). Training seeds {42, 123, 7, 456, 789} for trees and Hybrid GRU-D, paired with the split of the same seed.
- MC-MED is covered by the signed data-use clearance of 2026-11-20 in `GATES.md`. The script writes aggregates only: counts, the mean predicted risk, the observed rate, slopes and intercepts. It prints and stores no row.

## Method
1. On the calibration part, fit the offset `a` in `logit(p_recal) = logit(p) + a` by unpenalized maximum likelihood (the slope is fixed at 1).
2. Evaluate on the evaluation part, before and after applying `a`: mean predicted risk, observed rate, observed/expected ratio (O/E = observed rate divided by mean predicted risk), and the calibration slope and intercept (unpenalized logistic regression of the outcome on the logit of the score, as in `p3_4_metrics.py`).
3. AUROC on the evaluation part is also reported before and after, as a check that the shift leaves the ranking unchanged (it must, since the transformation is monotone; a difference means an error in the script).
4. Reference: the same quantities on the MIMIC-IV-ED test period for outcome H, before recalibration only (from the stored scores).

## Reported
Per model, mean ± SD over the five seeds (training and split variability together; stated as such). Sampling uncertainty of the evaluation part is not bootstrapped here: the 20%/80% split is itself the source of variability, and the full-sample patient-cluster intervals of the calibration slope and intercept before recalibration are already reported in the external-evaluation table. The analysis is descriptive. There is no significance test.

## Reading rule (fixed before the result)
- If after the intercept shift the evaluation-part O/E is between 0.90 and 1.10 and the slope is within 0.20 of 1, the overprediction is described as an intercept (baseline-risk) shift that a local intercept corrects.
- If O/E is outside 0.90 to 1.10 after the shift, or the slope differs from 1 by more than 0.20, the text says that the intercept alone does not remove the miscalibration, and gives the remaining slope and O/E.
- Either outcome is reported as it comes. The thresholds 0.90 to 1.10 and 0.20 are a stated reading convention, not a tested hypothesis, and are not tuned after the result.

## Outputs
- `results/revision_v2/phase3/p3_10_recal.json` (aggregates).
- Script: `src/revision_v2/phase3/p3_10_recal_intercept.py`; macros through `gen_assets_v3.py`; the evidence is added to `freeze_evidence_v2.py` (`ph3_*.json` list).
