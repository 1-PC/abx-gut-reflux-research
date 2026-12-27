from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
TABLES_DIR = Path("results/tables")
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def find_metadata_file() -> Path:
    candidates = sorted(
        [p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".tsv"}],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No .txt or .tsv metadata file found inside data/raw.")
    return candidates[0]


def main() -> None:
    meta_path = find_metadata_file()
    print(f"Auditing file: {meta_path}")

    # 1. Read header only and save full inventory of all 1,402 columns
    all_cols = pd.read_csv(meta_path, sep="\t", nrows=0, low_memory=False).columns.tolist()
    pd.DataFrame({"column_name": all_cols}).to_csv(TABLES_DIR / "agp_all_columns.csv", index=False)
    print(f"Saved full column list ({len(all_cols):,} columns) to results/tables/agp_all_columns.csv\n")

    # 2. Discover potentially useful columns by keyword
    keyword_groups = {
        "Sample / Host Scope": ["sample_type", "body_site", "body_habitat", "empo", "host_common", "host_taxid", "taxon_id", "collection_timestamp", "country"],
        "Acid / Reflux / Gastric / Meds": ["acid", "reflux", "gerd", "ppi", "proton", "antacid", "ulcer", "gastr", "pylori", "antibiot", "medicat"],
        "Gut / Bowel / GI": ["ibs", "ibd", "cdiff", "bowel", "stool", "diarrh", "constip", "bloat", "sibo", "celiac", "lactose"],
        "Comorbidities & Mental/Sleep": ["diabet", "autoimm", "allerg", "sleep", "mental", "depress", "anxiet", "migraine", "thyroid", "bmi_cat", "smoking", "alcohol", "exercise"],
        "Diet & Probiotics": ["probiot", "vegetable", "whole_grain", "sugary", "types_of_plants", "fruit", "fiber", "diet_type", "fermented"],
    }

    print("=" * 70)
    print("SECTION A: CANDIDATE COLUMNS DISCOVERED BY KEYWORD")
    print("=" * 70)
    for group_name, kws in keyword_groups.items():
        matched = [c for c in all_cols if any(kw in c.lower() for kw in kws)]
        print(f"\n[{group_name}] ({len(matched)} matches):")
        print("  " + (", ".join(matched[:40]) if matched else "None"))
        if len(matched) > 40:
            print(f"  ... (+{len(matched) - 40} more in agp_all_columns.csv)")

    # 3. Load only the core + scope + comorbidity columns (fast & low memory)
    core_cols = [
        "sample_name",
        "host_subject_id",
        "sample_type",
        "body_site",
        "empo_3",
        "host_common_name",
        "host_taxid",
        "collection_timestamp",
        "antibiotic_history",
        "acid_reflux",
        "ibs",
        "ibd",
        "cdiff",
        "bowel_movement_quality",
        "bowel_movement_frequency",
        "age_years",
        "sex",
        "bmi",
        "bmi_cat",
        "alcohol_frequency",
        "alcohol_consumption",
        "probiotic_frequency",
        "vegetable_frequency",
        "whole_grain_frequency",
        "sugary_sweets_frequency",
        "types_of_plants",
        "diabetes",
        "autoimmune",
        "seasonal_allergies",
        "smoking_frequency",
        "sleep_duration",
        "mental_illness",
    ]
    present_cols = [c for c in core_cols if c in all_cols]
    df = pd.read_csv(meta_path, sep="\t", usecols=present_cols, dtype=str, low_memory=False)

    # 4. Sample scope & deduplication audit
    print("\n" + "=" * 70)
    print("SECTION B: SAMPLE SCOPE & SUBJECT DUPLICATION AUDIT")
    print("=" * 70)
    print(f"Total rows loaded: {len(df):,}")
    if "host_subject_id" in df.columns:
        valid_subj = df["host_subject_id"].dropna()
        print(f"Non-null host_subject_id rows: {len(valid_subj):,}")
        print(f"Unique host_subject_id values: {valid_subj.nunique():,}")

    for col in ["host_common_name", "host_taxid", "sample_type", "body_site", "empo_3"]:
        if col in df.columns:
            print(f"\n--- {col} (top 10) ---")
            print(df[col].fillna("<NaN>").value_counts().head(10).to_string())

    # 5. Exact value counts for exposure, outcomes, and key categorical covariates
    print("\n" + "=" * 70)
    print("SECTION C: EXACT VALUES OF KEY STUDY VARIABLES")
    print("=" * 70)
    inspect_cats = [
        "antibiotic_history",
        "acid_reflux",
        "ibs",
        "ibd",
        "cdiff",
        "bowel_movement_quality",
        "bowel_movement_frequency",
        "sex",
        "alcohol_frequency",
        "probiotic_frequency",
        "vegetable_frequency",
        "whole_grain_frequency",
        "sugary_sweets_frequency",
        "types_of_plants",
        "diabetes",
        "autoimmune",
        "seasonal_allergies",
        "smoking_frequency",
        "sleep_duration",
        "mental_illness",
    ]
    for col in inspect_cats:
        if col in df.columns:
            print(f"\n--- {col} (top 10) ---")
            print(df[col].fillna("<NaN>").value_counts().head(10).to_string())

    # 6. Numeric sanity check for age_years and bmi
    print("\n" + "=" * 70)
    print("SECTION D: NUMERIC AUDIT (age_years & bmi)")
    print("=" * 70)
    for col in ["age_years", "bmi"]:
        if col in df.columns:
            num = pd.to_numeric(df[col], errors="coerce")
            print(f"\n{col}:")
            print(f"  Parseable numeric rows: {num.notna().sum():,} / {len(df):,}")
            print(f"  Min={num.min()}, P1={num.quantile(0.01):.2f}, Median={num.median():.2f}, P99={num.quantile(0.99):.2f}, Max={num.max()}")
            if col == "age_years":
                print(f"  Rows with 18 <= age_years <= 80: {((num >= 18) & (num <= 80)).sum():,}")
            if col == "bmi":
                print(f"  Rows with 12 <= bmi <= 70: {((num >= 12) & (num <= 70)).sum():,}")


if __name__ == "__main__":
    main()