from pathlib import Path
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
TABLES_DIR = Path("results/tables")
MANUSCRIPT_DIR = Path("manuscript")

INPUT_CSV = PROCESSED_DIR / "agp_clean_cohort.csv"

# 1. Exact mappings
ABX_MAP = {
    "I have not taken antibiotics in the past year.": 0,
    "Year": 1,
    "6 months": 2,
    "Month": 3,
    "Week": 4,
}

PLANTS_MAP = {
    "Less than 5": 0,
    "6 to 10": 1,
    "11 to 20": 2,
    "21 to 30": 3,
    "More than 30": 4,
}

SLEEP_MAP = {
    "Less than 5 hours": 0,
    "5-6 hours": 1,
    "6-7 hours": 2,
    "7-8 hours": 3,
    "8 or more hours": 4,
}

BMI_CAT_MAP = {
    "Underweight": 0,
    "Normal": 1,
    "Overweight": 2,
    "Obese": 3,
}

BM_FREQ_MAP = {
    "Less than one": 0,
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five or more": 5,
}

CONDITION_POS = {
    "Diagnosed by a medical professional (doctor, physician assistant)",
    "Self-diagnosed",
    "Diagnosed by an alternative medicine practitioner",
}
CONDITION_NEG = {"I do not have this condition"}


def map_five_level_freq(series: pd.Series, col_name: str) -> pd.Series:
    """Map AGP 5-level frequency strings (Never..Daily) safely to 0..4."""
    def _parse(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip().lower()
        if s == "never":
            return 0
        if s.startswith("rarely"):
            return 1
        if s.startswith("occasionally"):
            return 2
        if s.startswith("regularly"):
            return 3
        if s == "daily":
            return 4
        return np.nan

    mapped = series.apply(_parse)
    unmapped = series[series.notna() & mapped.isna()].unique().tolist()
    if unmapped:
        print(f"  [WARNING] Unmapped values in {col_name}: {unmapped}")
    return mapped


def map_condition_binary(series: pd.Series, col_name: str) -> pd.Series:
    """Map AGP condition status to 1 (any diagnosis) vs 0 (absent)."""
    mapped = pd.Series(np.nan, index=series.index, dtype=float)
    mapped[series.isin(CONDITION_POS)] = 1.0
    mapped[series.isin(CONDITION_NEG)] = 0.0
    unmapped = series[series.notna() & mapped.isna()].unique().tolist()
    if unmapped:
        print(f"  [WARNING] Unmapped values in {col_name}: {unmapped}")
    return mapped


def map_yes_no(series: pd.Series, col_name: str) -> pd.Series:
    s = series.str.strip().str.lower()
    mapped = s.map({"no": 0.0, "yes": 1.0})
    unmapped = series[series.notna() & mapped.isna()].unique().tolist()
    if unmapped:
        print(f"  [WARNING] Unmapped values in {col_name}: {unmapped}")
    return mapped


def map_exact(series: pd.Series, mapping: dict, col_name: str) -> pd.Series:
    mapped = series.map(mapping).astype(float)
    unmapped = series[series.notna() & mapped.isna()].unique().tolist()
    if unmapped:
        print(f"  [WARNING] Unmapped values in {col_name}: {unmapped}")
    return mapped


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    print(f"Loaded clean cohort: {len(df):,} rows x {len(df.columns)} cols\n")

    feat = pd.DataFrame(index=df.index)
    feat["sample_name"] = df["sample_name"]
    feat["host_subject_id"] = df["host_subject_id"]

    # =========================================================================
    # A. OUTCOMES
    # =========================================================================
    # Primary outcome: acid reflux (any diagnosis vs absent)
    feat["y_acid_reflux"] = map_condition_binary(df["acid_reflux"], "acid_reflux").astype(int)

    # Sensitivity outcome: medically diagnosed acid reflux ONLY vs absent (self/alt = NaN)
    feat["y_acid_reflux_med_only"] = np.where(
        df["acid_reflux"] == "Diagnosed by a medical professional (doctor, physician assistant)",
        1.0,
        np.where(df["acid_reflux"] == "I do not have this condition", 0.0, np.nan),
    )

    # Gut condition indicators (used to build secondary outcome; NEVER fed as predictors of secondary outcome)
    feat["ibs_bin"] = map_condition_binary(df["ibs"], "ibs")
    feat["ibd_bin"] = map_condition_binary(df["ibd"], "ibd")
    feat["cdiff_bin"] = map_condition_binary(df["cdiff"], "cdiff")
    feat["sibo_bin"] = map_condition_binary(df["sibo"], "sibo")

    # Bristol stool quality decomposition
    bmq = df["bowel_movement_quality"].fillna("")
    is_normal_stool = bmq.str.contains("Type 3 and 4", case=False, na=False)
    is_constipated = bmq.str.contains("Type 1 and 2", case=False, na=False)
    is_diarrhea = bmq.str.contains("Type 5, 6 and 7", case=False, na=False)
    valid_stool = is_normal_stool | is_constipated | is_diarrhea

    feat["stool_constipated"] = np.where(valid_stool, is_constipated.astype(float), np.nan)
    feat["stool_diarrhea"] = np.where(valid_stool, is_diarrhea.astype(float), np.nan)
    feat["stool_abnormal"] = np.where(valid_stool, (is_constipated | is_diarrhea).astype(float), np.nan)

    # Secondary outcome: Composite Gut-Symptom Burden Score (0 to 4; strict complete-case across 4 components)
    burden_components = ["ibs_bin", "ibd_bin", "cdiff_bin", "stool_abnormal"]
    complete_burden = feat[burden_components].notna().all(axis=1)
    feat["gut_symptom_burden_score"] = np.where(
        complete_burden, feat[burden_components].sum(axis=1), np.nan
    )
    # Primary dichotomization: >=1 indicator present (any dysbiosis/GI burden) vs 0 (none)
    feat["y_gut_burden_ge1"] = np.where(
        complete_burden, (feat["gut_symptom_burden_score"] >= 1).astype(float), np.nan
    )
    # High-severity sensitivity dichotomization: >=2 indicators vs <2
    feat["y_gut_burden_ge2"] = np.where(
        complete_burden, (feat["gut_symptom_burden_score"] >= 2).astype(float), np.nan
    )

    # =========================================================================
    # B. NOVEL ANTIBIOTIC EXPOSURE FEATURES (ABLATION BLOCK)
    # =========================================================================
    feat["abx_recency_score"] = map_exact(df["antibiotic_history"], ABX_MAP, "antibiotic_history").astype(int)
    feat["abx_recent_6m"] = (feat["abx_recency_score"] >= 2).astype(int)

    # =========================================================================
    # C. BASELINE DEMOGRAPHICS, ANTHROPOMETRICS & ZHU ET AL. PREDICTORS
    # =========================================================================
    feat["age_years"] = pd.to_numeric(df["age_years_clean"], errors="coerce")
    feat["bmi"] = pd.to_numeric(df["bmi_computed"], errors="coerce")
    feat["bmi_grade_ord"] = map_exact(df["bmi_cat"], BMI_CAT_MAP, "bmi_cat")

    # Sex encoding (binary female indicator; 15 'other' set to NaN for binary ML, retained in mixed file)
    sex_clean = df["sex"].str.strip().str.lower()
    feat["sex_female"] = sex_clean.map({"female": 1.0, "male": 0.0})

    # Lifestyle & Diet ordinal scales (0..4)
    freq_cols = {
        "alcohol_frequency": "alcohol_freq_ord",
        "smoking_frequency": "smoking_freq_ord",
        "exercise_frequency": "exercise_freq_ord",
        "probiotic_frequency": "probiotic_freq_ord",
        "vegetable_frequency": "vegetable_freq_ord",
        "fruit_frequency": "fruit_freq_ord",
        "whole_grain_frequency": "whole_grain_freq_ord",
        "sugary_sweets_frequency": "sugary_sweets_freq_ord",
        "red_meat_frequency": "red_meat_freq_ord",
        "milk_cheese_frequency": "milk_cheese_freq_ord",
    }
    for raw_col, new_col in freq_cols.items():
        if raw_col in df.columns:
            feat[new_col] = map_five_level_freq(df[raw_col], raw_col)

    # Binary drinking history (replicates Zhu et al.'s drinking history predictor)
    feat["alcohol_drinker"] = np.where(
        feat["alcohol_freq_ord"].notna(), (feat["alcohol_freq_ord"] > 0).astype(float), np.nan
    )

    feat["types_of_plants_ord"] = map_exact(df["types_of_plants"], PLANTS_MAP, "types_of_plants")
    feat["sleep_duration_ord"] = map_exact(df["sleep_duration"], SLEEP_MAP, "sleep_duration")
    feat["bm_freq_ord"] = map_exact(df["bowel_movement_frequency"], BM_FREQ_MAP, "bowel_movement_frequency")

    # Plant-based / dietary pattern indicator
    diet_lower = df["diet_type"].str.strip().str.lower()
    feat["diet_plant_based"] = diet_lower.map({
        "omnivore": 0.0,
        "omnivore but do not eat red meat": 0.0,
        "vegetarian but eat seafood": 1.0,
        "vegetarian": 1.0,
        "vegan": 1.0,
    })

    # Comorbidities & Psychosocial covariates
    feat["diabetes_bin"] = map_condition_binary(df["diabetes"], "diabetes")
    feat["autoimmune_bin"] = map_condition_binary(df["autoimmune"], "autoimmune")
    feat["seasonal_allergies_bin"] = map_yes_no(df["seasonal_allergies"], "seasonal_allergies")
    feat["mental_illness_bin"] = map_yes_no(df["mental_illness"], "mental_illness")

    # =========================================================================
    # D. COMPOSITE DIET & ANTIBIOTIC INTERACTION FEATURES
    # =========================================================================
    # Low-fiber / low-plant-diversity index (0.0 = highest fiber/diversity, 4.0 = lowest)
    fiber_cols = ["vegetable_freq_ord", "fruit_freq_ord", "whole_grain_freq_ord", "types_of_plants_ord"]
    valid_fiber_cnt = feat[fiber_cols].notna().sum(axis=1)
    feat["low_fiber_index"] = np.where(
        valid_fiber_cnt >= 3, (4.0 - feat[fiber_cols].mean(axis=1)).round(3), np.nan
    )

    # Preregistered interaction terms (recomputed deterministically post-MICE inside CV folds as well)
    feat["abx_x_probiotic"] = feat["abx_recency_score"] * feat["probiotic_freq_ord"]
    feat["abx_x_low_fiber"] = (feat["abx_recency_score"] * feat["low_fiber_index"]).round(3)
    feat["abx_x_age"] = (feat["abx_recency_score"] * feat["age_years"]).round(2)

    # =========================================================================
    # E. SAVE NUMERIC MATRIX + MIXED-DATA MATRIX (FOR PHASE 3 K-PROTOTYPES)
    # =========================================================================
    num_out = PROCESSED_DIR / "agp_features_numeric.csv"
    feat.to_csv(num_out, index=False)

    mixed = pd.DataFrame({
        "sample_name": df["sample_name"],
        "host_subject_id": df["host_subject_id"],
        # Numeric features
        "age_years": feat["age_years"],
        "bmi": feat["bmi"],
        "abx_recency_score": feat["abx_recency_score"],
        "low_fiber_index": feat["low_fiber_index"],
        "probiotic_freq_ord": feat["probiotic_freq_ord"],
        "alcohol_freq_ord": feat["alcohol_freq_ord"],
        "exercise_freq_ord": feat["exercise_freq_ord"],
        "sleep_duration_ord": feat["sleep_duration_ord"],
        "sugary_sweets_freq_ord": feat["sugary_sweets_freq_ord"],
        "bm_freq_ord": feat["bm_freq_ord"],
        # Categorical features for k-prototypes & FAMD
        "sex_cat": df["sex"].fillna("Missing"),
        "bmi_cat": df["bmi_cat"].fillna("Missing"),
        "abx_history_cat": df["antibiotic_history"],
        "stool_quality_cat": np.where(
            is_normal_stool, "Normal",
            np.where(is_constipated, "Constipated", np.where(is_diarrhea, "Diarrhea", "Missing")),
        ),
        "diet_type_cat": df["diet_type"].fillna("Missing"),
        "alcohol_drinker_cat": np.where(feat["alcohol_drinker"] == 1, "Yes", np.where(feat["alcohol_drinker"] == 0, "No", "Missing")),
        "diabetes_cat": np.where(feat["diabetes_bin"] == 1, "Yes", np.where(feat["diabetes_bin"] == 0, "No", "Missing")),
        "autoimmune_cat": np.where(feat["autoimmune_bin"] == 1, "Yes", np.where(feat["autoimmune_bin"] == 0, "No", "Missing")),
        "seasonal_allergies_cat": df["seasonal_allergies"].fillna("Missing"),
        "mental_illness_cat": df["mental_illness"].fillna("Missing"),
        # Outcomes retained for cluster enrichment testing (NOT used as clustering inputs)
        "y_acid_reflux": feat["y_acid_reflux"],
        "gut_symptom_burden_score": feat["gut_symptom_burden_score"],
        "y_gut_burden_ge1": feat["y_gut_burden_ge1"],
        "y_gut_burden_ge2": feat["y_gut_burden_ge2"],
        "ibs_bin": feat["ibs_bin"],
        "ibd_bin": feat["ibd_bin"],
        "cdiff_bin": feat["cdiff_bin"],
        "sibo_bin": feat["sibo_bin"],
    })
    mixed_out = PROCESSED_DIR / "agp_features_mixed.csv"
    mixed.to_csv(mixed_out, index=False)

    # =========================================================================
    # F. SUMMARY AUDIT & UNADJUSTED DOSE-RESPONSE CHECK
    # =========================================================================
    summary_rows = []
    for col in feat.columns:
        if col in {"sample_name", "host_subject_id"}:
            continue
        s = feat[col]
        summary_rows.append({
            "feature": col,
            "non_missing_n": int(s.notna().sum()),
            "missing_pct": round(s.isna().mean() * 100, 2),
            "mean": round(s.mean(), 3),
            "std": round(s.std(), 3),
            "min": round(s.min(), 3),
            "median": round(s.median(), 3),
            "max": round(s.max(), 3),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLES_DIR / "04_feature_matrix_summary.csv", index=False)

    # Crude prevalence by antibiotic recency score (dose-response sanity check)
    dose_df = (
        feat.groupby("abx_recency_score")
        .agg(
            n=("y_acid_reflux", "size"),
            acid_reflux_pct=("y_acid_reflux", lambda x: round(x.mean() * 100, 2)),
            acid_reflux_med_only_pct=("y_acid_reflux_med_only", lambda x: round(x.mean() * 100, 2)),
            gut_burden_ge1_pct=("y_gut_burden_ge1", lambda x: round(x.mean() * 100, 2)),
            gut_burden_ge2_pct=("y_gut_burden_ge2", lambda x: round(x.mean() * 100, 2)),
            mean_gut_burden=("gut_symptom_burden_score", lambda x: round(x.mean(), 3)),
        )
        .reset_index()
    )
    dose_df.to_csv(TABLES_DIR / "05_crude_abx_dose_response.csv", index=False)

    # Write Phase 2 Manuscript Deliverable: Feature Engineering Justification
    just_md = """# Feature Engineering Justification (Phase 2 — Methods Draft)

To address the primary limitation identified in Zhu et al. (2024)—where antibiotic usage was captured only as a coarse binary flag (58.3% prevalence) and excluded from predictive modeling—we engineered a structured antibiotic-exposure feature block alongside harmonized demographic, lifestyle, dietary, and symptom covariates:

1. **Ordinal Antibiotic Recency Score (`abx_recency_score`, 0–4):** Recodes `antibiotic_history` from `"I have not taken antibiotics in the past year."` (0) through `"Year"` (1), `"6 months"` (2), `"Month"` (3), and `"Week"` (4). Preserves temporal proximity to perturbation, enabling formal dose-response evaluation via SHAP and partial dependence plots.
2. **Binary Recent Exposure (`abx_recent_6m`, 0/1):** Flags exposure within the past 6 months (`abx_recency_score >= 2`), capturing the clinically critical window during which microbial community recovery remains incomplete after broad-spectrum perturbation.
3. **Low-Fiber / Low-Plant-Diversity Index (`low_fiber_index`, 0–4):** Composite reverse-coded mean of vegetable, fruit, whole-grain, and weekly plant-variety frequencies (computed when >=3 of 4 items are present). Higher values reflect depleted fermentable substrate availability, which impairs post-antibiotic commensal resilience.
4. **Interaction Terms (`abx_x_probiotic`, `abx_x_low_fiber`, `abx_x_age`):** Capture plausible effect modification—specifically whether probiotic co-use, fiber depletion, or advancing age modifies the association between recent antibiotic exposure and GI/acid symptoms. During supervised cross-validation, interactions will be deterministically recomputed after fold-internal MICE imputation to preserve algebraic consistency and prevent leakage.
5. **Composite Gut-Symptom Burden Score (`gut_symptom_burden_score`, 0–4):** Sum of four binary lower-GI dysbiosis indicators—IBS, IBD, *Clostridioides difficile* infection, and abnormal stool form (Bristol Types 1–2 constipation or Types 5–7 watery stool vs. normal Types 3–4)—computed strictly on complete cases across all four components (`y_gut_burden_ge1` for >=1 indicator; `y_gut_burden_ge2` for >=2 indicators). To prevent target leakage, none of its four constituent indicators are entered as predictors when modeling gut-symptom burden.
6. **Baseline Benchmark Harmonization:** Retains `age_years`, continuous `bmi` and ordinal `bmi_grade_ord`, `sex_female`, binary `alcohol_drinker` (and ordinal `alcohol_freq_ord`), stool/bowel movement features, sleep duration, exercise, smoking, and chronic comorbidities (`diabetes_bin`, `autoimmune_bin`, `seasonal_allergies_bin`, `mental_illness_bin`), directly extending the predictor space of Zhu et al. (2024).
"""
    (MANUSCRIPT_DIR / "02_feature_engineering_justification.md").write_text(just_md, encoding="utf-8")

    # Terminal Report
    print("=" * 78)
    print("FEATURE MATRIX SUMMARY (Numeric Matrix)")
    print("=" * 78)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 78)
    print("SECONDARY OUTCOME DISTRIBUTION (gut_symptom_burden_score)")
    print("=" * 78)
    vc = feat["gut_symptom_burden_score"].value_counts(dropna=False).sort_index()
    for k, v in vc.items():
        label = "Missing" if pd.isna(k) else f"Score {int(k)}"
        print(f"  {label:10s}: {v:6,} ({v / len(feat) * 100:5.2f}%)")

    print("\n" + "=" * 78)
    print("UNADJUSTED DOSE-RESPONSE CHECK BY ANTIBIOTIC RECENCY (0=None .. 4=Week)")
    print("=" * 78)
    print(dose_df.to_string(index=False))

    print("\nSaved files:")
    print(f"  - {num_out} ({len(feat):,} rows x {len(feat.columns)} cols)")
    print(f"  - {mixed_out} ({len(mixed):,} rows x {len(mixed.columns)} cols)")
    print("  - results/tables/04_feature_matrix_summary.csv")
    print("  - results/tables/05_crude_abx_dose_response.csv")
    print("  - manuscript/02_feature_engineering_justification.md")


if __name__ == "__main__":
    main()