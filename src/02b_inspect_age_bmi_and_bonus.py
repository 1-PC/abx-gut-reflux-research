from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")


def find_metadata_file() -> Path:
    candidates = sorted(
        [p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".tsv"}],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    return candidates[0]


def main() -> None:
    meta_path = find_metadata_file()
    all_cols = pd.read_csv(meta_path, sep="\t", nrows=0, low_memory=False).columns.tolist()

    # 1. Find all columns related to age, bmi, height, weight, and high-value GI/lifestyle features
    patterns = ["age", "bmi", "height", "weight", "sibo", "bloat", "exercise", "diet_type", "fermented_frequency", "fruit_frequency", "whole_eggs", "milk_cheese", "red_meat"]
    matched = sorted({c for c in all_cols if any(p in c.lower() for p in patterns)})

    print(f"Matched {len(matched)} candidate columns:")
    for c in matched:
        print(f"  - {c}")

    # 2. Load human rows only for exact inspection
    load_cols = list(dict.fromkeys(["host_common_name", "antibiotic_history", "acid_reflux"] + matched))
    df = pd.read_csv(meta_path, sep="\t", usecols=load_cols, dtype=str, low_memory=False)
    human = df[df["host_common_name"].str.lower() == "human"].copy()
    print(f"\nHuman rows: {len(human):,}")

    # 3. Inspect top values for age/bmi/height/weight and bonus GI columns
    inspect_priority = [
        c for c in matched
        if any(k in c.lower() for k in ["age", "bmi", "sibo", "bloat", "exercise_frequency", "diet_type", "fermented_frequency", "fruit_frequency"])
        and "skin_" not in c.lower()
        and "covid_" not in c.lower()
        and "vioscreen_" not in c.lower()
        and "pm_" not in c.lower()
    ]

    print("\n" + "=" * 70)
    print("VALUE COUNTS AMONG HUMAN ROWS")
    print("=" * 70)
    for col in inspect_priority:
        num = pd.to_numeric(human[col], errors="coerce")
        print(f"\n--- {col} (numeric parseable: {num.notna().sum():,}) ---")
        if num.notna().sum() > 50:
            print(f"  Min={num.min()}, P1={num.quantile(0.01):.2f}, Median={num.median():.2f}, P99={num.quantile(0.99):.2f}, Max={num.max()}")
        print(human[col].fillna("<NaN>").value_counts().head(10).to_string())


if __name__ == "__main__":
    main()