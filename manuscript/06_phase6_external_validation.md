# Phase 6 Results Draft: Zero-Shot External Validation & Recalibration (CDC NHANES 2017–2018)

## External Cohort & Objective Clinical Endpoints
To address the absence of external validation in Zhu et al. (2024), we evaluated our frozen AGP-trained models without retraining in the nationally representative CDC NHANES 2017–2018 adult cohort ($N = 5,846$, aged 18–80 years with valid prescription medication interviews). Past-30-day systemic antibacterial prescriptions were identified in 203 adults (3.47%) via the Multum Lexicon drug dictionary. Objective clinical endpoints comprised physician-coded ICD-10 GERD (`K21`) or acid-suppressant therapy (PPI/H2-blocker; $n = 673$, 11.51%), strict ICD-10 `K21` GERD alone ($n = 378$, 6.47%), and past-30-day stomach/intestinal illness (`HSQ510`; $n = 384$, 7.50%).

## Zero-Shot Discrimination & External Transportability
Applying the frozen AGP models directly to NHANES without retraining yielded strong cross-cohort discrimination—actually **exceeding** internal AGP hold-out discrimination on objective clinical GERD endpoints:
- **Clinical GERD (`K21`) or PPI/H2 Therapy:** Harmonized AGP Logistic Regression (+Abx) achieved **AUC = 0.7399** (95% CI: 0.7221-0.7578), and the frozen full 31-feature AGP Logistic Regression achieved **AUC = 0.7435** (95% CI: 0.7257-0.7613).
- **Strict ICD-10 `K21` GERD Only:** Harmonized AGP Logistic Regression (+Abx) achieved **AUC = 0.7286** (95% CI: 0.7056-0.7515).
- **External Antibiotic Ablation (Clinical GERD/PPI):** Adding antibiotic features shifted external AUC from 0.7444 to 0.7399 (Delta AUC = -0.0045, DeLong p = 0.0112), reflecting the lower 30-day prescription prevalence in NHANES (3.5%) compared with AGP's 1-year exposure window (34.8%).

## Calibration & Logistic Recalibration Analysis
Because self-reported acid reflux prevalence in AGP (22.7%) is roughly double the prevalence of prescription-treated clinical GERD/PPI use in NHANES (11.5%), uncalibrated frozen AGP probabilities systematically overestimated absolute risk (Observed/Expected ratio = 0.47; Brier score = 0.1126; calibration slope = 1.52). Out-of-fold logistic recalibration—updating only the intercept and slope while keeping all AGP feature weights frozen—restored calibration across risk deciles (O/E = 1.00, calibration slope = 0.99) and reduced Brier score from **0.1126** to **0.0956** (Figure 12B).
