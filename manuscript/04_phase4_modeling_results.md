# Phase 4 Results Draft: Supervised Modeling & Antibiotic Ablation Study

## Primary Outcome: Self-Reported Acid Reflux (N = 14,784; 22.7% prevalence)
Using 5x5 nested cross-validation with fold-internal MICE imputation, all 8 models exhibited minimal optimism between internal nested CV and the untouched 30% hold-out test set (resolving the overfitting gap noted in Zhu et al., 2024). Strict Boruta feature selection confirmed only 4 of 31 features, including the engineered interaction **`abx_x_age`** (Rank 1, alongside `age_years`, `mental_illness_bin`, and `bmi`; LASSO coefficient = +0.1394).

In the hold-out ablation comparison, **Logistic Regression** achieved the highest discrimination (Nested CV AUC = 0.6586; Hold-out Test AUC = 0.6541 vs. 0.6508 without antibiotics; Delta AUC = +0.0033, DeLong p = 0.1725). Restricting the outcome to medically diagnosed acid reflux strengthened the antibiotic incremental gain (LightGBM AUC: 0.6568 to 0.6640; Delta AUC = +0.0073, DeLong p = 0.0729).

## Secondary Outcome: Composite Gut-Symptom Burden >=1 (N = 13,715; 38.4% prevalence)
Excluding all constituent bowel-condition indicators to prevent target leakage, **XGBoost** achieved the highest hold-out discrimination (Nested CV AUC = 0.6664; Hold-out Test AUC = 0.6830 vs. 0.6856 without antibiotics; Delta AUC = -0.0026, DeLong p = 2.3443e-01). Full model tables, LASSO/Boruta rankings, sensitivity checks (severe burden >=2 indicators and SMOTE), calibration curves, and decision curve analyses are stored in `results/tables/09–16` and `results/figures/fig4–fig7`.
