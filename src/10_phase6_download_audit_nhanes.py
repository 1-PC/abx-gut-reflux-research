from pathlib import Path
import requests
import pandas as pd

NHANES_DIR = Path("data/raw/nhanes_2017_2018")
NHANES_DIR.mkdir(parents=True, exist_ok=True)

# 2017-2018 (J cycle) modules + official Multum drug dictionary (RXQ_DRUG)
CYCLE_FILES = [
    "DEMO_J",     # Demographics (age, sex)
    "BMX_J",      # Body measures (measured BMI)
    "RXQ_RX_J",   # Prescription medications (30-day use, RXDDAYS, ICD-10 RXDRSC1-3)
    "DR1TOT_J",   # Day-1 dietary totals (fiber, sugar, kcal)
    "ALQ_J",      # Alcohol use
    "SMQ_J",      # Smoking
    "PAQ_J",      # Physical activity
    "SLQ_J",      # Sleep duration
    "DIQ_J",      # Diabetes
    "DPQ_J",      # Mental health (PHQ-9 depression screener)
    "HSQ_J",      # Current health status (30-day stomach/intestinal illness)
]


def candidate_urls(name: str) -> list[str]:
    if name == "RXQ_DRUG":
        return [
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1988/DataFiles/RXQ_DRUG.xpt",
            "https://wwwn.cdc.gov/Nchs/Nhanes/1999-2000/RXQ_DRUG.XPT",
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/RXQ_DRUG.xpt",
        ]
    return [
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{name}.xpt",
        f"https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/{name}.XPT",
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{name}.XPT",
    ]


def is_valid_xpt(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    with open(path, "rb") as f:
        head = f.read(80)
    return b"HEADER RECORD" in head


def download_xpt(name: str) -> Path:
    dest = NHANES_DIR / f"{name}.xpt"
    if is_valid_xpt(dest):
        print(f"  [CACHED] {name}.xpt ({dest.stat().st_size / 1e3:.1f} KB)")
        return dest

    headers = {"User-Agent": "Mozilla/5.0 (Academic Research Pipeline)"}
    last_err = ""
    for url in candidate_urls(name):
        try:
            resp = requests.get(url, headers=headers, timeout=90)
            if resp.status_code == 200 and b"HEADER RECORD" in resp.content[:120]:
                dest.write_bytes(resp.content)
                print(f"  [OK]     {name}.xpt ({len(resp.content) / 1e3:.1f} KB) <- {url}")
                return dest
            last_err = f"HTTP {resp.status_code} (not valid XPT)"
        except Exception as e:
            last_err = str(e)

    raise RuntimeError(f"Failed to download valid XPT for {name}: {last_err}")


def read_xpt_clean(path: Path) -> pd.DataFrame:
    df = pd.read_sas(path, format="xport", encoding="latin1")
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip().replace({"nan": "", "None": ""})
    return df


def main() -> None:
    print("Step 1/3: Downloading CDC NHANES 2017-2018 public .xpt files...")
    all_names = CYCLE_FILES + ["RXQ_DRUG"]
    paths = {}
    for name in all_names:
        paths[name] = download_xpt(name)

    print("\nStep 2/3: Auditing module dimensions and key column schemas...")
    loaded = {}
    for name, path in paths.items():
        df = read_xpt_clean(path)
        loaded[name] = df
        print(f"  {name:10s}: {len(df):6,} rows x {len(df.columns):3d} cols")

    print("\n--- RXQ_RX_J columns ---")
    print(" ", ", ".join(loaded["RXQ_RX_J"].columns.tolist()))
    print("\n--- RXQ_DRUG columns ---")
    print(" ", ", ".join(loaded["RXQ_DRUG"].columns.tolist()))

    # Verify adult cohort size (18-80) and clinical outcomes/exposures
    print("\nStep 3/3: Auditing adult cohort (18-80), Multum drug classes, antibiotics & GERD (K21)...")
    demo = loaded["DEMO_J"]
    adults = demo[(demo["RIDAGEYR"] >= 18) & (demo["RIDAGEYR"] <= 80)].copy()
    adult_ids = set(adults["SEQN"].dropna().astype(int))
    print(f"  Total DEMO_J rows: {len(demo):,} | Adults aged 18-80: {len(adults):,}")

    rx = loaded["RXQ_RX_J"].copy()
    rx["SEQN_INT"] = rx["SEQN"].astype(int)
    rx_ad = rx[rx["SEQN_INT"].isin(adult_ids)].copy()

    # Check ICD-10 columns for K21 (GERD)
    icd_cols = [c for c in rx_ad.columns if c.startswith("RXDRSC")]
    desc_cols = [c for c in rx_ad.columns if c.startswith("RXDRSD")]
    print(f"  ICD-10 code columns in RXQ_RX_J: {icd_cols}")

    if icd_cols:
        has_k21_row = rx_ad[icd_cols].apply(lambda col: col.str.upper().str.startswith("K21", na=False)).any(axis=1)
        k21_seqns = set(rx_ad.loc[has_k21_row, "SEQN_INT"])
        print(f"  Adults with ICD-10 K21 (GERD) prescription diagnosis: {len(k21_seqns):,} ({len(k21_seqns)/len(adult_ids)*100:.2f}%)")

        # Show top GI ICD-10 descriptions starting with K2
        if desc_cols:
            k2_mask = rx_ad[icd_cols[0]].str.upper().str.startswith("K2", na=False)
            print("\n  Top K2x upper-GI ICD-10 codes in RXQ_RX_J:")
            print(
                rx_ad.loc[k2_mask, [icd_cols[0], desc_cols[0]]]
                .value_counts()
                .head(10)
                .to_string()
            )

    # Join RXQ_RX_J to RXQ_DRUG to inspect Multum therapeutic classes
    drug = loaded["RXQ_DRUG"].copy()
    if "RXDDRGID" in rx_ad.columns and "RXDDRGID" in drug.columns:
        rx_merged = rx_ad.merge(drug, on="RXDDRGID", how="left")

        cat1_cols = [c for c in drug.columns if "CN1A" in c or "CN2A" in c or "CN3A" in c]
        cat2_cols = [c for c in drug.columns if "CN1B" in c or "CN2B" in c or "CN3B" in c]
        print(f"\n  Multum category name columns found: Level-1={cat1_cols}, Level-2={cat2_cols}")

        if "RXDDCN1A" in rx_merged.columns and "RXDDCN1B" in rx_merged.columns:
            # Show all Level-2 classes under Anti-infectives
            anti_mask = rx_merged["RXDDCN1A"].str.contains("anti-infective", case=False, na=False)
            print("\n  Multum Level-2 subclasses under 'anti-infectives' in adult prescriptions:")
            print(rx_merged.loc[anti_mask, "RXDDCN1B"].value_counts().head(20).to_string())

            # Show all Level-2 classes under Gastrointestinal agents
            gi_mask = rx_merged["RXDDCN1A"].str.contains("gastrointestinal", case=False, na=False)
            print("\n  Multum Level-2 subclasses under 'gastrointestinal agents' in adult prescriptions:")
            print(rx_merged.loc[gi_mask, "RXDDCN1B"].value_counts().head(20).to_string())

    # Check HSQ510 (30-day stomach/intestinal illness)
    hsq = loaded["HSQ_J"].copy()
    hsq_ad = hsq[hsq["SEQN"].astype(int).isin(adult_ids)]
    if "HSQ510" in hsq_ad.columns:
        print("\n  HSQ510 (Stomach/intestinal illness past 30 days) among adults 18-80:")
        print(hsq_ad["HSQ510"].value_counts(dropna=False).to_string())

    # Check key covariate column presence across remaining modules
    cov_checks = {
        "BMX_J": ["BMXBMI"],
        "DR1TOT_J": ["DR1TFIBE", "DR1TSUGR", "DR1TKCAL"],
        "ALQ_J": ["ALQ111", "ALQ121", "ALQ130"],
        "SMQ_J": ["SMQ020", "SMQ040"],
        "PAQ_J": ["PAQ605", "PAQ620", "PAQ650", "PAQ665"],
        "SLQ_J": ["SLD012", "SLD013"],
        "DIQ_J": ["DIQ010"],
        "DPQ_J": ["DPQ010", "DPQ020", "DPQ030", "DPQ040", "DPQ050", "DPQ060", "DPQ070", "DPQ080", "DPQ090"],
    }
    print("\n--- Key Covariate Column Verification ---")
    for mod, cols in cov_checks.items():
        present = [c for c in cols if c in loaded[mod].columns]
        missing = [c for c in cols if c not in loaded[mod].columns]
        print(f"  {mod:10s}: OK={len(present)}/{len(cols)}" + (f" | MISSING={missing}" if missing else ""))


if __name__ == "__main__":
    main()