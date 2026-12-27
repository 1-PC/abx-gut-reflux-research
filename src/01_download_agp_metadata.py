from pathlib import Path
import zipfile
import requests
import pandas as pd

# Paths
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOAD_PATH = RAW_DIR / "qiita_10317_sample_info.download"

# Official Qiita public endpoint for sample metadata ONLY (Study 10317 = AGP)
URL = "https://qiita.ucsd.edu/public_download/?data=sample_information&study_id=10317"

EXPECTED_COLS = [
    "sample_name",
    "host_subject_id",
    "antibiotic_history",
    "acid_reflux",
    "ibs",
    "ibd",
    "cdiff",
    "bowel_movement_quality",
    "age_years",
    "sex",
    "bmi",
    "alcohol_frequency",
    "probiotic_frequency",
    "vegetable_frequency",
    "whole_grain_frequency",
    "sugary_sweets_frequency",
    "types_of_plants",
]


def download_metadata() -> Path:
    print(f"Downloading AGP sample metadata (Study 10317) from:\n  {URL}")
    with requests.get(URL, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(DOWNLOAD_PATH, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        print(f"\r  Progress: {downloaded / 1e6:.1f} MB ({pct:.1f}%)", end="")
                    else:
                        print(f"\r  Downloaded: {downloaded / 1e6:.1f} MB", end="")
    print("\nDownload complete.")

    # Extract if Qiita returned a ZIP archive; otherwise rename to TSV
    if zipfile.is_zipfile(DOWNLOAD_PATH):
        with zipfile.ZipFile(DOWNLOAD_PATH, "r") as zf:
            names = zf.namelist()
            print("Files inside ZIP:", names)
            zf.extractall(RAW_DIR)
        DOWNLOAD_PATH.unlink()
        candidates = sorted(
            [p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".tsv"}],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError("ZIP extracted, but no .txt or .tsv file was found in data/raw.")
        meta_path = candidates[0]
    else:
        meta_path = RAW_DIR / "agp_sample_metadata.tsv"
        DOWNLOAD_PATH.replace(meta_path)

    print(f"Metadata file ready: {meta_path} ({meta_path.stat().st_size / 1e6:.2f} MB)")
    return meta_path


def quick_audit(meta_path: Path) -> None:
    print("\nRunning quick column & row audit (this may take 15-30 seconds)...")
    # Read header only first
    header = pd.read_csv(meta_path, sep="\t", nrows=0, low_memory=False).columns.tolist()
    # Count rows efficiently
    with open(meta_path, "r", encoding="utf-8", errors="ignore") as f:
        n_rows = sum(1 for _ in f) - 1

    print(f"Total rows (samples): {n_rows:,}")
    print(f"Total columns:        {len(header):,}")

    found = [c for c in EXPECTED_COLS if c in header]
    missing = [c for c in EXPECTED_COLS if c not in header]
    print(f"\nKey study columns found ({len(found)}/{len(EXPECTED_COLS)}):")
    for c in found:
        print(f"  [OK] {c}")
    if missing:
        print("\nColumns not matched by exact name (we will inspect close matches next):")
        for c in missing:
            matches = [h for h in header if c.split("_")[0] in h.lower()]
            print(f"  [CHECK] {c} -> similar columns: {matches[:8]}")


if __name__ == "__main__":
    path = download_metadata()
    quick_audit(path)