from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
TABLES_DIR = Path("results/tables")
MANUSCRIPT_DIR = Path("manuscript")

for d in (PROCESSED_DIR, TABLES_DIR, MANUSCRIPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Exact placeholder strings to recode as missing (case-insensitive)
MISSING_TOKENS = {
    "",
    "nan",
    "none",
    "null",
    "not provided",
    "not applicable",
    "not collected",
    "unspecified",
    "unknown",
    "restricted",
    "control sample",
    "labcontrol test",
    "i don't know, i do not have a point of reference",
}

VALID_ANTIBIOTIC = {
    "I have not taken antibiotics in the past year.",
    "Year",
    "6 months",
    "Month",
    "Week",
}

VALID_CONDITION = {
    "I do not have this condition",
    "Diagnosed by a medical professional (doctor, physician assistant)",
    "Self-diagnosed",
    "Diagnosed by an alternative medicine practitioner",
}

# Columns to extract from the raw AGP metadata TSV
TARGET_COLS = [
    # Identifiers & scope
    "sample_name",
    "host_subject_id",
    "collection_timestamp",
    "host_common_name",
    "sample_type",
    "env_package",
    "country_residence",
    # Exposure & Outcomes
    "antibiotic_history",
    "acid_reflux",
    "ibs",
    "ibd",
    "cdiff",
    "sibo",  # Retained for sensitivity / secondary clinical context
    "bowel_movement_quality",
    "bowel_movement_frequency",
    # Demographics & Anthropometrics
    "host_age_normalized_years",
    "age_cat",
    "sex",
    "bmi_cat",
    "height_cm",
    "weight_kg",
    "host_height",
    "host_height_units",
    "host_weight",
    "host_weight_units",
    # Lifestyle & Diet
    "alcohol_frequency",
    "alcohol_consumption",
    "smoking_frequency",
    "exercise_frequency",
    "sleep_duration",
    "probiotic_frequency",
    "vegetable_frequency",
    "fruit_frequency",
    "whole_grain_frequency",
    "sugary_sweets_frequency",
    "types_of_plants",
    "diet_type",
    "red_meat_frequency",
    "milk_cheese_frequency",
    # Comorbidities
    "diabetes",
    "autoimmune",
    "seasonal_allergies",
    "mental_illness",
]

ROLE_MAP = {
    "sample_name": "Identifier",
    "host_subject_id": "Identifier",
    "collection_timestamp": "Metadata",
    "country_residence": "Demographic",
    "antibiotic_history": "Primary Exposure",
    "acid_reflux": "Primary Outcome",
    "ibs": "Secondary Outcome Component",
    "ibd": "Secondary Outcome Component",
    "cdiff": "Secondary Outcome Component",
    "bowel_movement_quality": "Secondary Outcome Component / Symptom",
    "sibo": "Auxiliary GI Marker (Sensitivity Only)",
    "bowel_movement_frequency": "GI Symptom Covariate",
    "age_years_clean": "Demographic Covariate",
    "age_cat": "Demographic Covariate",
    "sex": "Demographic Covariate",
    "bmi_cat": "Anthropometric Covariate",
    "bmi_computed": "Anthropometric Covariate",
    "alcohol_frequency": "Lifestyle Covariate",
    "alcohol_consumption": "Lifestyle Covariate",
    "smoking_frequency": "Lifestyle Covariate",
    "exercise_frequency": "Lifestyle Covariate",
    "sleep_duration": "Lifestyle Covariate",
    "probiotic_frequency": "Diet / Microbiome Covariate",
    "vegetable_frequency": "Diet Covariate",
    "fruit_frequency": "Diet Covariate",
    "whole_grain_frequency": "Diet Covariate",
    "sugary_sweets_frequency": "Diet Covariate",
    "types_of_plants": "Diet Covariate",
    "diet_type": "Diet Covariate",
    "red_meat_frequency": "Diet Covariate",
    "milk_cheese_frequency": "Diet Covariate",
    "diabetes": "Comorbidity Covariate",
    "autoimmune": "Comorbidity Covariate",
    "seasonal_allergies": "Comorbidity Covariate",
    "mental_illness": "Comorbidity / Psychosocial Covariate",
}


def find_metadata_file() -> Path:
    candidates = sorted(
        [p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".tsv"}],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No .txt or .tsv file found inside data/raw.")
    return candidates[0]


def clean_string_series(s: pd.Series) -> pd.Series:
    cleaned = s.astype(str).str.strip()
    is_missing = s.isna() | cleaned.str.lower().isin(MISSING_TOKENS)
    return cleaned.mask(is_missing, np.nan)


def compute_bmi_if_possible(df: pd.DataFrame) -> pd.Series:
    """Attempt to reconstruct continuous BMI from height/weight if unredacted."""
    h_cm = pd.to_numeric(df.get("height_cm"), errors="coerce")
    w_kg = pd.to_numeric(df.get("weight_kg"), errors="coerce")

    # Fallback to host_height / host_weight with unit conversion
    if h_cm.notna().sum() < 100 and "host_height" in df.columns:
        hh = pd.to_numeric(df["host_height"], errors="coerce")
        hu = df.get("host_height_units", pd.Series(index=df.index, dtype=object)).fillna("").str.lower()
        h_cm = np.where(hu.str.contains("inch|in"), hh * 2.54, np.where(hu.str.contains("centi|cm"), hh, np.nan))
        h_cm = pd.Series(h_cm, index=df.index, dtype=float)

    if w_kg.notna().sum() < 100 and "host_weight" in df.columns:
        hw = pd.to_numeric(df["host_weight"], errors="coerce")
        wu = df.get("host_weight_units", pd.Series(index=df.index, dtype=object)).fillna("").str.lower()
        w_kg = np.where(wu.str.contains("pound|lb"), hw * 0.45359237, np.where(wu.str.contains("kilo|kg"), hw, np.nan))
        w_kg = pd.Series(w_kg, index=df.index, dtype=float)

    # Filter to physiologically plausible bounds before computing BMI
    h_cm = h_cm.where((h_cm >= 100) & (h_cm <= 230))
    w_kg = w_kg.where((w_kg >= 30) & (w_kg <= 250))
    bmi = w_kg / ((h_cm / 100.0) ** 2)
    bmi = bmi.where((bmi >= 12.0) & (bmi <= 70.0))
    return bmi.round(2)


def main() -> None:
    meta_path = find_metadata_file()
    header = pd.read_csv(meta_path, sep="\t", nrows=0, low_memory=False).columns.tolist()
    usecols = [c for c in TARGET_COLS if c in header]

    print(f"Loading {len(usecols)} selected columns from {meta_path.name}...")
    df = pd.read_csv(meta_path, sep="\t", usecols=usecols, dtype=str, low_memory=False)

    flow = []

    def record_step(step_name: str, frame: pd.DataFrame, note: str = "") -> None:
        prev_n = flow[-1]["remaining_n"] if flow else len(frame)
        removed = prev_n - len(frame) if flow else 0
        flow.append({
            "step": step_name,
            "remaining_n": len(frame),
            "removed_n": removed,
            "note": note,
        })

    record_step("0. Raw AGP Study 10317 records", df, "All rows in Qiita sample information table")

    # Step 1: Human host only
    df = df[df["host_common_name"].str.strip().str.lower() == "human"].copy()
    record_step("1. Human host records only", df, "Excluded non-human, blanks, and lab controls")

    # Step 2: Human gut / stool samples only (matches OSF preregistration)
    mask_gut = (df["sample_type"].str.strip().str.lower() == "stool") | (
        df["env_package"].str.strip().str.lower() == "human-gut"
    )
    df = df[mask_gut].copy()
    record_step("2. Human fecal (gut) records", df, "Excluded oral, skin, blood, and vaginal body sites")

    # Clean all string placeholder tokens across columns
    for col in df.columns:
        df[col] = clean_string_series(df[col])

    # Normalize minor casing variant in bowel_movement_quality
    if "bowel_movement_quality" in df.columns:
        df["bowel_movement_quality"] = df["bowel_movement_quality"].replace(
            {
                "I tend to have normal formed stool - type 3 and 4": (
                    "I tend to have normal formed stool - Type 3 and 4"
                )
            }
        )

    # Step 3: Adults aged 18–80 years
    df["age_years_clean"] = pd.to_numeric(df["host_age_normalized_years"], errors="coerce")
    df = df[(df["age_years_clean"] >= 18.0) & (df["age_years_clean"] <= 80.0)].copy()
    record_step("3. Adults aged 18-80 years", df, "Excluded missing age, <18, >80, and implausible ages")

    # Step 4: Non-missing valid primary exposure (antibiotic_history)
    df = df[df["antibiotic_history"].isin(VALID_ANTIBIOTIC)].copy()
    record_step("4. Valid antibiotic_history", df, "Excluded missing or unmapped antibiotic responses")

    # Step 5: Non-missing valid primary outcome (acid_reflux)
    df = df[df["acid_reflux"].isin(VALID_CONDITION)].copy()
    record_step("5. Valid acid_reflux", df, "Excluded missing or unmapped acid reflux responses")

    # Step 6: Valid host_subject_id & deduplicate to 1 record per unique participant
    df = df[df["host_subject_id"].notna()].copy()
    record_step("6a. Non-missing host_subject_id", df, "Required for subject-level deduplication")

    # Attempt continuous BMI reconstruction before scoring completeness
    df["bmi_computed"] = compute_bmi_if_possible(df)

    # Score row completeness across core covariates to keep the richest record per subject
    score_cols = [
        c for c in [
            "ibs", "ibd", "cdiff", "bowel_movement_quality", "bowel_movement_frequency",
            "sex", "bmi_cat", "alcohol_frequency", "smoking_frequency", "exercise_frequency",
            "sleep_duration", "probiotic_frequency", "vegetable_frequency", "fruit_frequency",
            "whole_grain_frequency", "sugary_sweets_frequency", "types_of_plants", "diet_type",
            "diabetes", "autoimmune", "seasonal_allergies", "mental_illness",
        ] if c in df.columns
    ]
    df["_non_null_score"] = df[score_cols].notna().sum(axis=1)
    df["_ts_parsed"] = pd.to_datetime(df["collection_timestamp"], errors="coerce", utc=True)

    # Deterministic tie-breaking: highest completeness -> earliest timestamp -> sample_name
    df = df.sort_values(
        by=["host_subject_id", "_non_null_score", "_ts_parsed", "sample_name"],
        ascending=[True, False, True, True],
        na_position="last",
    )
    df = df.drop_duplicates(subset=["host_subject_id"], keep="first").copy()
    df = df.drop(columns=["_non_null_score", "_ts_parsed"])
    record_step(
        "6b. Unique adult participants (deduplicated)",
        df,
        "Retained 1 record per unique host_subject_id (most complete, earliest timestamp)",
    )

    # Drop temporary raw scope/unit columns no longer needed
    drop_raw_helpers = [
        "host_common_name", "sample_type", "env_package", "host_age_normalized_years",
        "height_cm", "weight_kg", "host_height", "host_height_units", "host_weight", "host_weight_units",
    ]
    df = df.drop(columns=[c for c in drop_raw_helpers if c in df.columns])

    # Audit missingness against preregistered 40% threshold
    n_final = len(df)
    dict_rows = []
    dropped_high_missing = []

    for col in df.columns:
        miss_n = int(df[col].isna().sum())
        miss_pct = round(miss_n / n_final * 100.0, 2)
        non_null = df[col].dropna()
        n_unique = int(non_null.nunique())
        if col in {"age_years_clean", "bmi_computed"}:
            dtype_desc = "Continuous (float)"
            sample_vals = (
                f"Median={non_null.median():.1f}, IQR=[{non_null.quantile(0.25):.1f}, {non_null.quantile(0.75):.1f}]"
                if len(non_null) > 0 else "All missing"
            )
        else:
            dtype_desc = "Categorical / Ordinal"
            top_vals = non_null.value_counts().head(5).index.tolist()
            sample_vals = " | ".join(top_vals)

        status = "Retained"
        if col not in {"sample_name", "host_subject_id", "collection_timestamp", "country_residence", "sibo"} and miss_pct > 40.0:
            status = "Dropped (>40% missing)"
            dropped_high_missing.append((col, miss_pct))

        dict_rows.append({
            "variable": col,
            "role": ROLE_MAP.get(col, "Covariate"),
            "data_type": dtype_desc,
            "non_missing_n": n_final - miss_n,
            "missing_n": miss_n,
            "missing_pct": miss_pct,
            "n_unique": n_unique,
            "status": status,
            "values_or_distribution": sample_vals,
        })

    # Drop covariates exceeding 40% missingness (keep audit record in data dictionary)
    if dropped_high_missing:
        df = df.drop(columns=[c for c, _ in dropped_high_missing])

    # Save outputs
    flow_df = pd.DataFrame(flow)
    dict_df = pd.DataFrame(dict_rows)

    cohort_csv = PROCESSED_DIR / "agp_clean_cohort.csv"
    df.to_csv(cohort_csv, index=False)
    flow_df.to_csv(TABLES_DIR / "01_cohort_flow.csv", index=False)
    dict_df.to_csv(TABLES_DIR / "02_data_dictionary.csv", index=False)

    # Build quick Cohort Summary (Table 1 preview)
    summary_rows = []
    for col in ["antibiotic_history", "acid_reflux", "ibs", "ibd", "cdiff", "sibo", "bowel_movement_quality", "sex", "bmi_cat"]:
        if col in df.columns:
            vc = df[col].fillna("Missing").value_counts()
            for val, cnt in vc.items():
                summary_rows.append({
                    "variable": col,
                    "category": val,
                    "count": int(cnt),
                    "pct_of_cohort": round(cnt / n_final * 100.0, 2),
                })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLES_DIR / "03_cohort_summary_preview.csv", index=False)

    # Write draft Data Provenance section for manuscript
    ar_pos = df["acid_reflux"].isin([
        "Diagnosed by a medical professional (doctor, physician assistant)",
        "Self-diagnosed",
        "Diagnosed by an alternative medicine practitioner",
    ]).sum()
    ar_med = (df["acid_reflux"] == "Diagnosed by a medical professional (doctor, physician assistant)").sum()
    ar_self = (df["acid_reflux"] == "Self-diagnosed").sum()
    ar_alt = (df["acid_reflux"] == "Diagnosed by an alternative medicine practitioner").sum()

    prov_text = f"""# Data Provenance (Phase 1 — Methods Draft)

Development cohort data were obtained exclusively from the public participant sample metadata table of the American Gut Project (AGP; Qiita Study ID 10317, file `{meta_path.name}`, downloaded December 2026). No 16S rRNA, shotgun metagenomic, or other bioinformatics sequencing files were downloaded or analyzed.

From {flow[0]['remaining_n']:,} total metadata records, we sequentially excluded non-human and laboratory control entries ({flow[1]['removed_n']:,} removed), non-fecal body-site samples ({flow[2]['removed_n']:,} removed), participants outside the adult age range of 18–80 years or with missing/implausible ages ({flow[3]['removed_n']:,} removed), records lacking valid `antibiotic_history` ({flow[4]['removed_n']:,} removed) or `acid_reflux` responses ({flow[5]['removed_n']:,} removed), and repeat longitudinal submissions from the same participant ({flow[-1]['removed_n']:,} duplicate records removed by retaining the single most complete, earliest-timestamped record per unique `host_subject_id`).

The final analytic development cohort comprised **N = {n_final:,} unique adults** (median age {df['age_years_clean'].median():.1f} years, IQR {df['age_years_clean'].quantile(0.25):.1f}–{df['age_years_clean'].quantile(0.75):.1f} years). Self-reported acid reflux was present in {ar_pos:,} participants ({ar_pos / n_final * 100:.1f}%): {ar_med:,} medically diagnosed, {ar_self:,} self-diagnosed, and {ar_alt:,} diagnosed by an alternative medicine practitioner. Placeholder strings ("Not provided", "Unspecified", "Not applicable", "Not collected", and "I don't know") were recoded as missing. Candidate covariates exceeding 40% missingness were excluded prior to feature engineering; remaining missing covariate values were preserved un-imputed at this stage so that Multiple Imputation by Chained Equations (MICE) can be fit strictly within training folds during model development to prevent data leakage.
"""
    (MANUSCRIPT_DIR / "01_data_provenance.md").write_text(prov_text, encoding="utf-8")

    # Print clean report to terminal
    print("\n" + "=" * 75)
    print("COHORT SELECTION FLOW (CONSORT / TRIPOD+AI)")
    print("=" * 75)
    print(flow_df[["step", "remaining_n", "removed_n"]].to_string(index=False))

    print("\n" + "=" * 75)
    print("MISSINGNESS AUDIT (Preregistered Cutoff: <= 40% Missing)")
    print("=" * 75)
    print(dict_df[["variable", "role", "missing_pct", "status"]].to_string(index=False))

    print("\n" + "=" * 75)
    print(f"FINAL COHORT SUMMARY (N = {n_final:,} unique adults)")
    print("=" * 75)
    print(f"Age: Median = {df['age_years_clean'].median():.1f} yrs (IQR: {df['age_years_clean'].quantile(0.25):.1f}-{df['age_years_clean'].quantile(0.75):.1f})")
    for col in ["antibiotic_history", "acid_reflux", "sex", "bmi_cat"]:
        if col in df.columns:
            print(f"\n--- {col} ---")
            vc = df[col].fillna("Missing").value_counts()
            for k, v in vc.items():
                print(f"  {k}: {v:,} ({v / n_final * 100:.1f}%)")

    print("\nSaved files:")
    print(f"  - {cohort_csv} ({len(df):,} rows x {len(df.columns)} cols)")
    print("  - results/tables/01_cohort_flow.csv")
    print("  - results/tables/02_data_dictionary.csv")
    print("  - results/tables/03_cohort_summary_preview.csv")
    print("  - manuscript/01_data_provenance.md")


if __name__ == "__main__":
    main()