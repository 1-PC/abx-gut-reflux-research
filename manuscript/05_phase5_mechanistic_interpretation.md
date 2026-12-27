# Phase 5 Results & Discussion Draft: Explainability & Mechanistic Interpretation

## Global Feature Attribution & Permutation Cross-Check
SHAP attributions showed high concordance with hold-out permutation AUC importance for both Acid Reflux (Spearman rho = 0.886, p = 3.54e-11) and Severe Gut-Symptom Burden >=2 (Spearman rho = 0.842, p = 1.00e-08).

- **Primary Outcome (Acid Reflux):** Top predictors were age (`age_years`), mental illness (`mental_illness_bin`), seasonal allergies, BMI, probiotic use frequency, and bowel-habit alterations (constipation/diarrhea). Among engineered antibiotic features, **`abx_x_age`** ranked **#6** overall (mean |SHAP| = 0.0954; permutation AUC drop = 0.0078).
- **Severe Multi-Indicator Gut Burden (>=2):** **`abx_recency_score`** ranked **#5** overall (mean |SHAP| = 0.1694), alongside female sex, mental illness, probiotic frequency, autoimmune disease, and bowel movement frequency.

## Coherent Dose-Response Partial Dependence Analysis
Coupling `abx_recency_score` with `abx_recent_6m` and all three interaction terms during partial dependence perturbation demonstrated a clear upward risk staircase across all four clinical endpoints:

- **Acid Reflux (Any):** Adjusted risk climbs from **20.97%** (None >1 yr) to **31.82%** (Past Week) (+10.85 percentage points; relative risk ratio = **1.52x**).
- **Acid Reflux (Med. Diagnosed):** Adjusted risk climbs from **16.46%** (None >1 yr) to **28.07%** (Past Week) (+11.61 percentage points; relative risk ratio = **1.71x**).
- **Gut Burden (>=1 Indicator):** Adjusted risk climbs from **36.94%** (None >1 yr) to **47.21%** (Past Week) (+10.27 percentage points; relative risk ratio = **1.28x**).
- **Severe Gut Burden (>=2):** Adjusted risk climbs from **11.00%** (None >1 yr) to **19.52%** (Past Week) (+8.52 percentage points; relative risk ratio = **1.77x**).

## Clinical Plausibility & Critical Epidemiologic Nuances
1. **Antibiotic Recency & Age (`abx_x_age`):** Broad-spectrum antibiotics disrupt commensal short-chain fatty acid (SCFA) producers, impair intestinal barrier integrity, and alter gut-hormone/motility signaling (GLP-1, PYY, gastric emptying), while age-related lower esophageal sphincter laxity and reduced microbiome resilience compound susceptibility.
2. **Probiotic Frequency (Reverse Causality):** Positive SHAP contributions for `probiotic_freq_ord` do **not** imply that probiotics cause reflux or gut dysbiosis; in cross-sectional citizen-science surveys, adults experiencing GI discomfort or taking antibiotics preferentially initiate probiotics (indication/reverse-causality bias).
3. **Mental Illness & Gut–Brain Axis:** Strong positive SHAP values for `mental_illness_bin` across both upper- and lower-GI models align directly with Zhu et al. (2024) and Rome IV gut–brain interaction mechanisms (visceral hypersensitivity and stress-mediated motility changes).
4. **Confounding by Indication:** Higher predicted risk among recent antibiotic users likely reflects both biological dysbiosis and underlying baseline morbidity (sicker patients receive more prescriptions), reinforcing that this framework serves non-invasive preliminary risk stratification rather than causal inference.
