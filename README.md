# Predicting claim occurrence on French motor insurance (freMTPL2)

Binary classification: will a motor third-party liability policy file **at least one claim** during its exposure period?
Data: `freMTPL2freq` (678,013 policies) + `freMTPL2sev` (26,639 claim amounts), OpenML.

This README is the project summary. It gathers the EDA, the baselines, every model and feature-selection method we tested and the results, and says which notebook each number comes from.

| Week | Plan | Status | Where |
|---|---|---|---|
| 1 | Problem definition & EDA | done | `01`, `03` §2 |
| 2 | Leak-free preprocessing, stratified split, baseline | done | `01`, `03` §3–5 |
| 3 | Feature selection (filter / wrapper / embedded), RF & GB, tuning | done | `01`, `02`, `03` §6, `04` |
| 4 | Final evaluation, error & feature analysis, report | full-data run completed; team review pending | `05`, `reports/final_report.md` |

---

## Repository structure

```
├── README.md                     ← this summary
├── requirements.txt
├── data/                         ← raw + prepared data (CSV files are git-ignored, see "How to run")
│   └── freMTPL2sev.arff
├── src/
│   └── merge_dataset.py          ← ARFF → CSV files + policy-level join + data-quality report
├── notebooks/
│   ├── 01_eda_baselines_feature_selection_linear.ipynb   ← weeks 1–3a (full data, logistic regression)
│   ├── 02_model_comparison_block_artefact.ipynb          ← week 3b (block artefact, A vs B, HGB tuning)
│   ├── 03_clean_pipeline_all_models.ipynb                ← weeks 1–3, final protocol on clean data (all models)
│   ├── 04_feature_selection_hgb.ipynb                    ← week 3c (feature selection with the best model)
│   ├── 05_final_evaluation.ipynb                         ← week 4 (run after 03/04)
│   └── archive/
│       └── 00_team_first_iteration.ipynb                 ← first team attempt (random split, block kept)
├── outputs/                      ← split caches (.pkl) and saved figures (git-ignored)
└── reports/                      ← final report and slides
```

## How to run

```bash
pip install -r requirements.txt
# 1. Download freMTPL2freq.arff (OpenML ID 41214) and freMTPL2sev.arff (OpenML ID 41215) into data/
# 2. Build every CSV the notebooks need
python src/merge_dataset.py data/freMTPL2freq.arff data/freMTPL2sev.arff data
# 3. Run the notebooks in order from the notebooks/ folder (03, 04 and 05 share the split cache)
```

Notebooks 03 and 04 share `outputs/splits_clean_668874.pkl`, so they evaluate on **exactly the same** train/test split. Delete the file to rebuild it.

---

## 1. Problem specification

| Item | Decision |
|---|---|
| Unit | one policy |
| Target | `HasClaim = 1[ClaimNb > 0]` (5.02 % positive on the raw data, 3.73 % after cleaning) |
| Features (10) | Exposure, VehPower, VehAge, DrivAge, BonusMalus, Density, Area, VehBrand, VehGas, Region |
| Excluded (leakage) | `IDpol`, `ClaimNb`, `ClaimAmount`, `ClaimNb_sev`, `Frequency`, `PurePremium`: all derived from the outcome or the row order |
| Removed rows | first IDpol block, `IDpol ≤ 24,500` (9,139 rows, see §2.2) |
| Split | 80 / 20, stratified on the target **and** grouped by policyholder (`StratifiedGroupKFold`) |
| Validation | 5 stratified group folds inside the training set; the test set is only used to report results |
| Primary metric | **PR-AUC** (average precision); compare data versions with **lift = PR-AUC / positive rate** |
| Secondary | ROC-AUC, log loss, Brier; F1 only at a threshold chosen on out-of-fold predictions (never 0.5) |

## 2. EDA (week 1)

### 2.1 Integrity and join
- 678,013 policies, no missing values, `IDpol` unique. Severity amounts are aggregated per policy and left-joined.
- 9,116 policies have `ClaimNb > 0` but no amount in the severity file.
- Implausible values are capped with fixed constants inside the pipeline (stateless, so no leakage): Exposure ≤ 1 year (1,224 rows above), VehAge ≤ 20, DrivAge ≤ 90, BonusMalus ≤ 150, log(Density).

### 2.2 The first IDpol block (the key finding)
- **Every** policy with `IDpol ≤ 24,500` (9,139 rows) has a claim. Outside the block the claim rate is 3.73 %. 8,851 of these rows have no claim amount.
- The block is a different population: newer cars (median VehAge 2 vs 7), 68 % petrol vs 49 %, BonusMalus = 50 in 67 % vs 44 %, shorter exposure.
- Dropping `IDpol` is not enough: a booster recognises the block from the other features with **ROC-AUC 0.85**.
- The "new cars claim more" pattern is the artefact: claim rate at VehAge = 0 is 8.5 % with the block and **2.0 %** without it.
- **Decision:** remove the block before the split (data version **B**). Version **A** (full data) is kept only for comparison (notebook 02).

### 2.3 Duplicated policyholders
Many rows share exactly the same policyholder characteristics (521,925 groups for 668,874 rows). We split by group so that a policyholder never sits on both sides. In practice random CV and group CV differ by ≤ 0.0005 PR-AUC (notebook 02 §6).

### 2.4 Target imbalance and univariate signal
- 5.02 % positives (3.73 % on B): accuracy is meaningless, so we use PR-AUC and stratified splits. `class_weight="balanced"` does not improve ranking and ruins calibration (log loss 0.66 vs 0.19), so we don't use it.
- **BonusMalus** (monotone, sharp rise above 100) and **Exposure** are the strongest drivers. **DrivAge** is U-shaped (young drivers are riskiest). **VehAge** is hump-shaped once the block is removed.
- **Area is a binned Density** (Spearman ≈ 0.98). DrivAge and BonusMalus are correlated (≈ −0.57). Every other correlation is weak.

## 3. Baselines (week 2)

| Model | Data | CV PR-AUC | Lift | CV ROC-AUC | Source |
|---|---|---|---|---|---|
| Dummy (prior) | A | 0.0502 | 1.00 | 0.500 | 02 |
| Logistic regression (L2, C = 1) | A | 0.0914 | 1.82 | 0.636 | 01, 02 |
| Logistic regression, team version (random split) | A | 0.0922 | 1.84 | 0.635 | archive |
| Dummy (prior) | **B** | 0.0373 | 1.00 | 0.500 | 03 |
| **Logistic regression** | **B** | **0.0924** | **2.48** | **0.689** | 03 |

Pipeline: `cap_and_log` → `StandardScaler` (numeric) + `OneHotEncoder` (categorical) → classifier. Everything is refitted inside each CV fold. With 540k rows, no penalty ≈ L2: regularisation does not change accuracy.

## 4. All tested models (week 3)

### 4.1 Final protocol: clean data B, group CV (notebook 03)

| Model | CV PR-AUC (± sd) | Lift | CV ROC-AUC | Test PR-AUC | Test F1 @ CV threshold |
|---|---|---|---|---|---|
| **HistGradientBoosting (tuned)** | **0.1182 ± 0.0032** | **3.17** | **0.712** | **0.1187** | **0.183** |
| Random Forest | 0.1095 ± 0.0022 | 2.94 | 0.704 | 0.1109 | 0.172 |
| MLP (256-128-64) | 0.1020 ± 0.0014 | 2.74 | 0.700 | 0.0927 | 0.152 |
| Decision Tree (random search, 8 configs) | 0.1005 ± 0.0032 | 2.70 | 0.686 | 0.1042 | 0.167 |
| Logistic regression + splines | 0.0964 ± 0.0021 | 2.59 | 0.697 | 0.0943 | 0.157 |
| Logistic regression (baseline) | 0.0924 ± 0.0022 | 2.48 | 0.689 | 0.0901 | 0.144 |
| SVM (RBF, 15k subsample) | 0.0684 ± 0.0114 | 1.84 | 0.586 | 0.0575 | 0.090 |
| Dummy (prior) | 0.0373 | 1.00 | 0.500 | 0.0373 | 0.072 |

Train 535,098 / test 133,776 policies, the same split as notebook 04. The MLP is the only model that loses clearly from CV to test (0.102 → 0.093); on the test set it falls behind the Decision Tree and the spline logistic regression.

### 4.2 Full data A vs clean data B (notebook 02)

| Model | CV A (lift) | CV B (lift) | Test A | Test B | Test A scored on clean rows only |
|---|---|---|---|---|---|
| Logistic regression | 0.0914 (1.82) | 0.0923 (2.48) | 0.0900 | 0.0908 | 0.0779 |
| LogReg + splines | 0.1015 (2.02) | 0.0969 (2.60) | 0.0995 | 0.0935 | 0.0773 |
| Decision Tree | 0.1228 (2.44) | 0.1011 (2.71) | – | – | – |
| Random Forest (team params) | 0.1333 (2.65) | 0.1104 (2.96) | 0.1274 | 0.1065 | 0.0867 |
| HistGB (tuned) | 0.1419 (2.82) | 0.1195 (3.21) | 0.1356 | 0.1147 | 0.0893 |

- The ranking is the same on both versions, but part of the tree advantage on A is the block. Trained on A, HistGB scores **0.089** on ordinary (clean) test policies, against **0.115** when trained on B (−22 %).
- **Tuning** (notebook 02 §7): 10 random HistGB configurations score between 0.1178 and 0.1195, about one fold-SD apart. Best: learning rate 0.05, 63 leaves, min_samples_leaf 800, L2 = 10. The model family matters much more than the hyperparameters.
- **Threshold:** probabilities almost never exceed 0.5, so F1 @ 0.5 ≈ 0 for every model. The F1-optimal threshold chosen on OOF predictions is ≈ 0.09. HistGB then flags 5.5 % of policies with precision 15.6 % (≈ 4× the base rate) and recall 22.9 %.

### 4.3 First team iteration (archive, data A, random split, 50k tuning sample)
Random Forest 0.1157 · Decision Tree 0.0945 · MLP 0.0877 · SVM 0.0704 (CV PR-AUC). RF test PR-AUC 0.134, but F1 @ 0.5 = 0.002. An AutoML grid crossing 4 feature selectors (MI, mRMR, RFE, L1) with 4 models (DT, Bagging, SVM, Naive Bayes) was started but not run to the end. Its scores are inflated by the block, which is why the protocol was rebuilt.

## 5. Tested feature selections (week 3)

### 5.1 With logistic regression, full data A (notebook 01)

| Method | Family | Encoded columns | CV PR-AUC | CV ROC-AUC |
|---|---|---|---|---|
| All features | – | 47 | 0.0914 | 0.636 |
| Mutual information, top 6 raw features (1-SE rule) | Filter | 27 | 0.0915 | 0.636 |
| RFECV, 1-SE rule | Wrapper | 19 | 0.0910 | 0.636 |
| L1 logistic regression, 1-SE C ≈ 0.018 | Embedded | 22 | 0.0912 | 0.636 |

All methods tie. **RFE is fooled by collinear dummies**: it keeps VehGas/Area dummies and drops Density. **L1 is the most trustworthy** selector: it keeps Density and drops most of Area.

### 5.2 With HistGradientBoosting, clean data B (notebook 04, 100k-row sample, group CV)

| Method | Family | # variables | CV PR-AUC |
|---|---|---|---|
| **Forward selection** | Wrapper | **4** | **0.1143** |
| Backward elimination | Wrapper | 7 | 0.1141 |
| Mutual information k = 8 | Filter | 8 | 0.1123 |
| RF importance k = 8 | Embedded | 8 | 0.1123 |
| All variables (reference) | – | 10 | 0.1122 |
| Lasso L1 k = 8 | Embedded | 8 | 0.1121 |
| ANOVA / χ² k = 8 | Filter | 8 | 0.1108 |
| (k = 4 / 6 versions of the filters and embedded methods) | | 4–6 | 0.1040 – 0.1112 |

- Forward selection keeps **BonusMalus, Exposure, VehAge, DrivAge**. On the full training set: CV 0.1170 vs 0.1182 (all 10), test 0.1160 vs 0.1187, same F1 (0.183). These all-10 numbers are identical to notebook 03's HistGB, which confirms both notebooks use the same split.
- Permutation importance agrees (notebook 02 §9): BonusMalus 0.062 and Exposure 0.055 dominate. DrivAge, VehAge, VehBrand and Region add a little. Area adds 0.

## 6. Results so far

**Best pipeline: `cap_and_log` → HistGradientBoosting (native categories, lr 0.05, 63 leaves, min_samples_leaf 800, L2 10, early stopping), all 10 features, trained on clean data B.**

| | CV (5 group folds) | Test (133,776 policies) |
|---|---|---|
| PR-AUC | 0.1182 ± 0.0032 | **0.1187** |
| Lift over base rate | 3.17× | **3.19×** |
| ROC-AUC | 0.712 | 0.711 |
| F1 @ threshold 0.0926 (chosen on CV) | 0.184 | 0.183 (precision 0.161, recall 0.212) |

Test ≈ CV, which is reassuring but does not establish external generalization. A 4-variable HistGB (BonusMalus, Exposure, VehAge, DrivAge) scores 0.1170 CV / 0.1160 test on the same split: only ≈ 0.003 less, and easier to explain to an insurer.

**Take-aways**
1. The data artefact (first IDpol block) mattered more than any model choice. Removing it lowers the headline scores but gives honest ones.
2. Model family > tuning > feature selection: trees and boosting beat linear models because of non-linear effects (U-shaped DrivAge) and interactions.
3. Two variables, BonusMalus and Exposure, carry most of the signal. Claim occurrence is difficult to predict with these features; PR-AUC ≈ 0.12 is the observed result, not a proven ceiling.


## 7. Week 4 — final evaluation

Notebook 05 completed its full-data run on 8 December 2026. See `reports/final_report.md` and `reports/final_presentation.pptx`. Generated artifacts are under `outputs/final_evaluation/` (ignored by Git).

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
