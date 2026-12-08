# Predicting motor insurance claim occurrence

**Dataset:** French motor third-party liability (freMTPL2) · **Task:** binary classification

**Evidence status:** Historical results from notebooks 01–04 are retained. Notebook 05 completed a real-data run on 8 December 2026, with metrics supplied by the team member. Detailed segment results and plots have not been independently reviewed.

## 1. Objective
Estimate the probability that a policy has at least one reported claim during its observed exposure. The target is `HasClaim = 1[ClaimNb > 0]`. This is not a prediction of claim severity or expected annual loss. The model is intended as a risk-ranking experiment, not an automated underwriting decision.

## 2. Data and cleaning
The original frequency dataset contains 678,013 policies; the severity file contains 26,639 claim amounts. Severity is aggregated per policy for exploratory analysis, not used as a model predictor. All 9,139 policies in the first ID block (`IDpol <= 24,500`) have a claim, unlike the rest of the population. Most of those rows have no recorded amount. Notebook 02 demonstrates that the other features can identify this block (ROC-AUC about 0.85), so removing the ID alone is insufficient. We exclude the block for the final protocol, and require positive exposure. This leaves 668,874 policies with a 3.73% claim rate, versus 5.02% in the original dataset. The exclusion defines the scope of the final model; performance on that removed population is not established.

The ten predictors are Exposure, VehPower, VehAge, DrivAge, BonusMalus, Density, Area, VehBrand, VehGas and Region. Outcome-derived quantities (ClaimNb, ClaimAmount, severity counts, Frequency and PurePremium) and IDpol are excluded. Fixed caps and log transformations follow notebook 03: log(min(Exposure, 1)), vehicle age capped at 20, driver age at 90, bonus-malus at 150, and log(Density).

## 3. Evaluation protocol
The frozen 80/20 split contains 535,098 training and 133,776 test policies. StratifiedGroupKFold preserves approximate class prevalence and groups identical policyholder characteristics to reduce overlap. Those groups are proxies, not actual unique person identifiers. Five grouped folds within training select models and determine the F1 threshold using out-of-fold predictions. The model's internal early-stopping validation is retained as originally implemented. Average precision (AP, called PR-AUC in the notebooks) is the main metric because the positive class is rare. ROC-AUC, log loss, Brier score, precision, recall and F1 provide complementary views. Accuracy alone is misleading: always predicting no claim is already about 96.27% accurate.

## 4. Model comparison
Source: notebook 03, saved CV and test tables (rounded).

| Model | CV AP | Test AP | Test F1 (CV threshold) |
|---|---:|---:|---:|
| HistGradientBoosting | 0.1182 | 0.1187 | 0.1829 |
| Random Forest | 0.1095 | 0.1109 | 0.1720 |
| MLP | 0.1020 | 0.0927 | 0.1524 |
| Decision Tree | 0.1005 | 0.1042 | 0.1667 |
| Logistic regression + splines | 0.0964 | 0.0943 | 0.1570 |
| Logistic regression | 0.0924 | 0.0901 | 0.1438 |
| SVM (subsample) | 0.0684 | 0.0575 | 0.0902 |
| Dummy prior | 0.0373 | 0.0373 | 0.0719 |

HistGradientBoosting was selected by training CV AP, not by the test ranking. The retained configuration uses learning rate 0.05, 63 maximum leaves, minimum 800 samples per leaf, L2 regularization 10, max_features 1.0, up to 600 iterations, native categorical support and early stopping. Its CV AP is 0.1182 ± 0.0032. The test AP of 0.1187 is approximately 3.19 times the base rate; ROC-AUC is 0.7112 and log loss is 0.1465. The closeness of CV and test AP is reassuring but not proof of generalization to other populations or time periods.

## 5. Feature selection
Notebook 01 compared mutual information, RFECV and L1 logistic regression on the original data. Notebook 04 compared filters, embedded methods and wrappers on clean data using a 100,000-row training sample, then checked the best subset on the full training split. The four-feature forward selection (BonusMalus, Exposure, VehAge, DrivAge) obtains test AP 0.1160 versus 0.1187 for all ten features; both have rounded F1 0.183. The ten-feature model is kept as the selected model. The simpler model is an interpretable alternative. Earlier permutation importance in notebook 02 indicates BonusMalus and Exposure carry the strongest signal; Area is redundant with Density. Feature importance is predictive association, not causation.

## 6. Final evaluation and error interpretation

| Metric | Notebook 05 full-data run (8 Dec 2026) |
|---|---:|
| Test policies | 133,776 |
| Test claim rate | 3.7264% |
| CV AP (mean ± sample SD) | 0.1182 ± 0.0035 |
| OOF-selected threshold | 0.092589 |
| Test AP | 0.1190 |
| Lift | 3.19× |
| ROC-AUC | 0.7116 |
| F1 | 0.1850 |
| Precision | 0.1627 |
| Recall | 0.2144 |
| Flagged rate | 4.91% |
| Brier score | 0.03447 |
| Log loss | 0.14643 |

Confusion matrix (rows actual, columns predicted): TN 123,291; FP 5,500; FN 3,916; TP 1,069. These sum to 133,776 policies. The model flags 6,569 policies and misses 78.56% of actual claim policies. The four highest validation permutation importances (AP decrease) are BonusMalus 0.07913, Exposure 0.06634, DrivAge 0.01506 and VehAge 0.00646.

Source: the full-data run's `evaluation_summary.md`, `final_metrics.csv` and `cv_folds.csv`, supplied by the team member on 8 December 2026. All nine expected diagnostic files were generated. Detailed subgroup tables and figure contents still need team review; no subgroup conclusions are asserted here. Notebook 03/04 historical scores remain unchanged. Notebook 05 reproduces the protocol with slightly different numerical results; exact split identity across runs has not been independently checked here. No further holdout-based tuning is recommended.

At the OOF-selected threshold, only about 16 of every 100 flags correspond to actual claims. The model finds roughly 21 of every 100 actual claim policies. High lift therefore does not imply high absolute precision. Feature importance describes predictive association, not causation. The holdout has already been inspected; these diagnostics are descriptive, not a basis for additional tuning.

## 7. Limitations and future work
- Claim occurrence is rare and depends on unobserved factors. A modest AP is not evidence that the present value is a theoretical performance ceiling.
- Exposure varies across policies, and the task predicts claims over the observed exposure period rather than a standardized annual horizon.
- The first-block exclusion may limit generalizability. Grouping by matching characteristics is an imperfect substitute for real policyholder identifiers.
- A single holdout does not establish temporal, geographic or external generalization. A genuinely new dataset is needed if the model is changed after examining these results.
- The F1 threshold is an academic operating point; operational costs, calibration, privacy, fairness, and regulatory suitability require separate validation before use.

## 8. Conclusion
The most important improvement was the correction of the anomalous data block. On the clean grouped protocol, HistGradientBoosting outperforms the tested baseline and other model families in training CV AP. The four-feature model retains most of the predictive signal. The final model offers useful risk ranking but misses many claims at the F1 threshold, so it is not suitable as a stand-alone decision rule. Notebook 05 completed its real-data run; the team should review its generated figures and subgroup tables before submission.

## Reproduction
From the repository root, install `requirements.txt`, prepare the frequency and severity files following the README, and run notebooks 03, 04 and 05 on the same ordered frequency CSV and split cache. Notebook 05 writes its diagnostic artifacts to `outputs/final_evaluation/` (ignored by Git). Notebooks 01–04 support the historical results; the supplied notebook 05 generated metrics support section 6.
