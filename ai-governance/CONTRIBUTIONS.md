# Project Contributions & Module Ownership

**Project:** Predicting Motor Insurance Claim Occurrence (`freMTPL2` Dataset)  
**Task:** Binary Classification (Risk Ranking under Class Imbalance)

This document defines the clear module ownership across the four stages of our machine learning pipeline, assigning one primary owner per team member.

---

## Module Ownership Overview

| Module | Primary Owner | Core Responsibilities | Associated Notebooks / Artifacts |
| :--- | :--- | :--- | :--- |
| **Module 1: Exploratory Data Analysis & Baseline Modeling** | **LE DU Guilhem** | Initial EDA, baseline models, early non-linear & kernel models, initial gradient boosting (pre-cleaning) | Notebook 01, Notebook 03 (Baselines & Models) |
| **Module 2: Data Integrity Auditing & Tree Ensembles** | **NGUYEN Dinh Chi** | Detection & removal of anomalous `IDpol <= 24,500` block, Random Forest & HistGradientBoosting models | Notebook 02, Notebook 03 (Ensemble Models) |
| **Module 3: Feature Selection & Protocol Benchmarking** | **POUELMO NGONDIA Russine Maurine** | Complete feature selection benchmark (Filter, Embedded, Wrapper methods) & CV validation | Notebook 04 |
| **Module 4: Final Model, Pipeline Integration & Conclusion** | **PALLEPOGU Rakesh** | Final HistGradientBoosting run, unified evaluation pipeline, error analysis & project conclusion | Notebook 05, `outputs/final_evaluation/`, Final Report |

---

## Detailed Module Breakdown

### Module 1 — Exploratory Data Analysis & Baseline Modeling
**Owner:** LE DU Guilhem  
- Conducted the initial Exploratory Data Analysis (EDA) on the raw `freMTPL2` frequency and severity datasets (678,013 policies / 26,639 claim amounts).
- Established both core baselines: `DummyClassifier` (`strategy="prior"`) and `LogisticRegression` (L2-regularized linear baseline).
- Implemented and evaluated initial model families:
  - Logistic Regression with cubic spline basis expansions across all 6 numeric features.
  - Support Vector Machine (RBF kernel on a 15,000-row subsample).
  - Decision Tree (CART, tuned via 8-trial random search).
  - Multi-Layer Perceptron (`MLPClassifier`, architecture `256-128-64`).
  - First gradient boosting prototype prior to the removal of the anomalous ID block.

### Module 2 — Data Integrity Auditing & Tree Ensembles
**Owner:** NGUYEN Dinh Chi  
- Identified, investigated, and removed the corrupted initial data block (`IDpol <= 24,500`, 9,139 policies with a 100% claim rate).
- Demonstrated that dropping `IDpol` alone was insufficient because tree models could still detect the block from the remaining covariates (ROC-AUC ≈ 0.85), establishing the clean 668,874-row dataset (3.73% claim rate).
- Built, configured, and evaluated the primary tree ensemble models on the clean `StratifiedGroupKFold` split:
  - **Random Forest** (bagged ensemble reducing single-tree variance).
  - **HistGradientBoosting** (histogram-based boosting with native categorical support, L2 regularization, and early stopping).

### Module 3 — Feature Selection & Protocol Benchmarking
**Owner:** POUELMO NGONDIA Russine Maurine  
- Designed and executed the complete feature selection benchmark on the clean dataset across all three major selection families:
  - **Filter methods:** Mutual Information and ANOVA/$\chi^2$ test ($k \in \{4, 6, 8\}$).
  - **Embedded methods:** Lasso L1 (`class_weight="balanced"`, $C=0.01$) and Random Forest importance ($k \in \{4, 6, 8\}$).
  - **Wrapper methods:** Forward selection and Backward elimination.
- Evaluated all methods via 5-fold group-aware CV on the 100,000-row subsample and validated the top 4-feature subset (`BonusMalus`, `Exposure`, `VehAge`, `DrivAge`) against the full 10-feature training and test splits.
- Documented the trade-off between model compactness (4 features, 0.1160 test AP) and full predictive performance (10 features, 0.1187 test AP).

### Module 4 — Final Model, Pipeline Integration & Project Conclusion
**Owner:** PALLEPOGU Rakesh  
- Consolidated the final selected **HistGradientBoosting** configuration into the end-to-end reproducible evaluation pipeline (Notebook 05).
- Executed the final full-data run on the frozen 535,098 / 133,776 split, generating all nine diagnostic artifacts (`evaluation_summary.md`, `final_metrics.csv`, `cv_folds.csv`, confusion matrix, and permutation importances).
- Conducted the final error interpretation, OOF-selected F1 threshold analysis (threshold `0.092589`, F1 `0.1850`, precision `16.27%`, recall `21.44%`), and operational failure-mode discussion.
- Synthesized the project conclusions, limitations, and recommendations for future work.

---

## Shared Responsibilities
All four team members contributed to code reviews, result verification, checking for data leakage, and reviewing the final report (`Final_Report_Group.pdf`).