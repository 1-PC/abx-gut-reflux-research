from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster
from kmodes.kprototypes import KPrototypes

warnings.filterwarnings("ignore", category=FutureWarning)

PROCESSED_DIR = Path("data/processed")
TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures")
for d in (PROCESSED_DIR, TABLES_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

INPUT_CSV = PROCESSED_DIR / "agp_features_numeric.csv"

# Clustering feature space (baseline profile + antibiotic exposure; ALL outcomes excluded)
CONT_COLS = ["age_years", "bmi", "low_fiber_index"]
ORD_COLS = [
    "abx_recency_score",
    "probiotic_freq_ord",
    "alcohol_freq_ord",
    "smoking_freq_ord",
    "exercise_freq_ord",
    "sleep_duration_ord",
    "sugary_sweets_freq_ord",
    "bm_freq_ord",
]
BIN_COLS = [
    "sex_female",
    "stool_constipated",
    "stool_diarrhea",
    "diet_plant_based",
    "diabetes_bin",
    "autoimmune_bin",
    "seasonal_allergies_bin",
    "mental_illness_bin",
]
CLUSTER_COLS = CONT_COLS + ORD_COLS + BIN_COLS

# Bounds for post-MICE clamping
COL_BOUNDS = {
    "age_years": (18.0, 80.0),
    "bmi": (12.0, 70.0),
    "low_fiber_index": (0.0, 4.0),
    "abx_recency_score": (0, 4),
    "probiotic_freq_ord": (0, 4),
    "alcohol_freq_ord": (0, 4),
    "smoking_freq_ord": (0, 4),
    "exercise_freq_ord": (0, 4),
    "sleep_duration_ord": (0, 4),
    "sugary_sweets_freq_ord": (0, 4),
    "bm_freq_ord": (0, 5),
}

K_RANGE = range(2, 8)
N_IMPUTATIONS = 20
SIL_SAMPLE_SIZE = 5000  # Fast, low-RAM consistent Silhouette estimation across all models


def clean_imputed_frame(arr: np.ndarray, cols: list[str]) -> pd.DataFrame:
    df_imp = pd.DataFrame(arr, columns=cols)
    for c, (lo, hi) in COL_BOUNDS.items():
        df_imp[c] = df_imp[c].clip(lo, hi)
        if c in ORD_COLS:
            df_imp[c] = df_imp[c].round().astype(int)
    for c in BIN_COLS:
        df_imp[c] = (df_imp[c] >= 0.5).astype(int)
    # Prevent impossible simultaneous constipated + diarrhea flags after rounding
    both = (df_imp["stool_constipated"] == 1) & (df_imp["stool_diarrhea"] == 1)
    if both.any():
        df_imp.loc[both, "stool_constipated"] = 0
    return df_imp


def run_mice_20(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    print(f"Step 1/5: Running MICE ({N_IMPUTATIONS} imputed datasets, mirroring Zhu et al. 2024)...")
    t0 = time.time()
    X_raw = df_raw[CLUSTER_COLS].to_numpy(dtype=float)

    imputed_list = []
    accum = np.zeros_like(X_raw, dtype=float)
    for m in range(1, N_IMPUTATIONS + 1):
        imp = IterativeImputer(
            max_iter=10,
            sample_posterior=True,
            random_state=100 + m,
            initial_strategy="median",
        )
        X_m = imp.fit_transform(X_raw)
        accum += X_m
        imputed_list.append(clean_imputed_frame(X_m, CLUSTER_COLS))

    pooled_df = clean_imputed_frame(accum / N_IMPUTATIONS, CLUSTER_COLS)
    print(f"  Completed {N_IMPUTATIONS} MICE datasets in {time.time() - t0:.1f}s.")
    return pooled_df, imputed_list


def check_imputation_stability(pooled_df: pd.DataFrame, imputed_list: list[pd.DataFrame], k: int = 4) -> tuple[float, float]:
    print(f"\nStep 2/5: Checking clustering stability across all {N_IMPUTATIONS} MICE datasets (K-means, k={k})...")
    scaler_ref = StandardScaler()
    X_ref = scaler_ref.fit_transform(pooled_df[CLUSTER_COLS])
    ref_labels = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(X_ref)

    aris = []
    for df_m in imputed_list:
        X_m = StandardScaler().fit_transform(df_m[CLUSTER_COLS])
        labels_m = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_m)
        aris.append(adjusted_rand_score(ref_labels, labels_m))

    mean_ari = float(np.mean(aris))
    std_ari = float(np.std(aris))
    print(f"  Stability across 20 MICE datasets: Mean ARI = {mean_ari:.4f} (SD = {std_ari:.4f})")
    return mean_ari, std_ari


def build_mixed_matrix_for_kproto(pooled_df: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    """Standardized numeric/ordinal columns + explicit string categorical columns for k-prototypes."""
    num_cols = CONT_COLS + ORD_COLS
    scaler = StandardScaler()
    X_num = scaler.fit_transform(pooled_df[num_cols])

    stool_cat = np.where(
        pooled_df["stool_diarrhea"] == 1,
        "Diarrhea",
        np.where(pooled_df["stool_constipated"] == 1, "Constipated", "Normal"),
    )
    cat_df = pd.DataFrame({
        "sex": np.where(pooled_df["sex_female"] == 1, "Female", "Male"),
        "stool_quality": stool_cat,
        "diet_plant": np.where(pooled_df["diet_plant_based"] == 1, "PlantBased", "Omnivore"),
        "diabetes": np.where(pooled_df["diabetes_bin"] == 1, "Yes", "No"),
        "autoimmune": np.where(pooled_df["autoimmune_bin"] == 1, "Yes", "No"),
        "allergies": np.where(pooled_df["seasonal_allergies_bin"] == 1, "Yes", "No"),
        "mental_illness": np.where(pooled_df["mental_illness_bin"] == 1, "Yes", "No"),
    })

    X_mixed = np.hstack([X_num.astype(object), cat_df.to_numpy(dtype=object)])
    cat_indices = list(range(X_num.shape[1], X_mixed.shape[1]))
    return X_mixed, cat_indices


def eval_metrics(X_scaled: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    sil = float(silhouette_score(X_scaled, labels, sample_size=SIL_SAMPLE_SIZE, random_state=42))
    ch = float(calinski_harabasz_score(X_scaled, labels))
    min_pct = float(pd.Series(labels).value_counts(normalize=True).min() * 100.0)
    return sil, ch, min_pct


def plot_selection_curves(metrics_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    # Panel A: Elbow (Normalized cost/inertia for K-means & k-prototypes)
    ax = axes[0]
    for algo in ["K-Means", "k-Prototypes"]:
        sub = metrics_df[metrics_df["algorithm"] == algo].sort_values("k")
        vals = sub["internal_criterion"].to_numpy(dtype=float)
        vals_norm = vals / vals[0]
        ax.plot(sub["k"], vals_norm, marker="o", linewidth=2, label=f"{algo} (rel. cost)")
    ax.set_title("A. Elbow Curve (Relative Inertia / Cost)", fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Relative Cost (k=2 normalized to 1.0)")
    ax.set_xticks(list(K_RANGE))
    ax.grid(alpha=0.3)
    ax.legend()

    # Panel B: Silhouette Score
    ax = axes[1]
    for algo, grp in metrics_df.groupby("algorithm"):
        grp = grp.sort_values("k")
        ax.plot(grp["k"], grp["silhouette"], marker="o", linewidth=2, label=algo)
    ax.set_title("B. Silhouette Score (Higher = Better)", fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(list(K_RANGE))
    ax.grid(alpha=0.3)
    ax.legend()

    # Panel C: Calinski-Harabasz Index
    ax = axes[2]
    for algo, grp in metrics_df.groupby("algorithm"):
        grp = grp.sort_values("k")
        ax.plot(grp["k"], grp["calinski_harabasz"], marker="o", linewidth=2, label=algo)
    ax.set_title("C. Calinski-Harabasz Index (Higher = Better)", fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Calinski-Harabasz Score")
    ax.set_xticks(list(K_RANGE))
    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()
    out_fig = FIGURES_DIR / "fig1_clustering_model_selection.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved selection figure: {out_fig}")


def main() -> None:
    df_raw = pd.read_csv(INPUT_CSV, low_memory=False)
    print(f"Loaded feature matrix: {len(df_raw):,} adults\n")

    # 1. MICE (20 datasets) + pooled frame
    pooled_df, imputed_list = run_mice_20(df_raw)

    # Save pooled dataset merged with IDs & held-out outcomes for Step 3.2
    id_and_outcome_cols = [
        "sample_name", "host_subject_id",
        "y_acid_reflux", "y_acid_reflux_med_only",
        "ibs_bin", "ibd_bin", "cdiff_bin", "sibo_bin",
        "stool_abnormal", "gut_symptom_burden_score",
        "y_gut_burden_ge1", "y_gut_burden_ge2", "abx_recent_6m",
    ]
    pooled_export = pd.concat(
        [df_raw[id_and_outcome_cols].reset_index(drop=True), pooled_df.reset_index(drop=True)],
        axis=1,
    )
    pooled_out = PROCESSED_DIR / "agp_mice_pooled_clustering.csv"
    pooled_export.to_csv(pooled_out, index=False)

    # 2. Imputation stability check
    mean_ari, std_ari = check_imputation_stability(pooled_df, imputed_list, k=4)

    # Standardized feature matrix for distance/density models & unified metrics
    X_scaled = StandardScaler().fit_transform(pooled_df[CLUSTER_COLS])
    X_mixed, cat_indices = build_mixed_matrix_for_kproto(pooled_df)

    results = []
    label_store = pd.DataFrame({"sample_name": df_raw["sample_name"]})

    # 3A. K-Means (Zhu et al. benchmark)
    print("\nStep 3/5: Evaluating K-Means, GMM, and Hierarchical (Ward) across k=2..7...")
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil, ch, min_pct = eval_metrics(X_scaled, labels)
        results.append({
            "algorithm": "K-Means",
            "k": k,
            "silhouette": round(sil, 4),
            "calinski_harabasz": round(ch, 2),
            "internal_criterion": round(float(km.inertia_), 2),
            "criterion_name": "Inertia",
            "smallest_cluster_pct": round(min_pct, 2),
        })
        label_store[f"kmeans_k{k}"] = labels
    print("  [OK] K-Means complete.")

    # 3B. Gaussian Mixture Models (GMM)
    for k in K_RANGE:
        gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=5, random_state=42)
        labels = gmm.fit_predict(X_scaled)
        sil, ch, min_pct = eval_metrics(X_scaled, labels)
        results.append({
            "algorithm": "GMM",
            "k": k,
            "silhouette": round(sil, 4),
            "calinski_harabasz": round(ch, 2),
            "internal_criterion": round(float(gmm.bic(X_scaled)), 2),
            "criterion_name": "BIC",
            "smallest_cluster_pct": round(min_pct, 2),
        })
        label_store[f"gmm_k{k}"] = labels
    print("  [OK] GMM complete.")

    # 3C. Agglomerative Hierarchical Clustering (Ward linkage — build tree once!)
    t_h = time.time()
    Z = linkage(X_scaled.astype(np.float32), method="ward")
    for k in K_RANGE:
        labels = fcluster(Z, t=k, criterion="maxclust") - 1
        sil, ch, min_pct = eval_metrics(X_scaled, labels)
        results.append({
            "algorithm": "Hierarchical (Ward)",
            "k": k,
            "silhouette": round(sil, 4),
            "calinski_harabasz": round(ch, 2),
            "internal_criterion": np.nan,
            "criterion_name": "Ward",
            "smallest_cluster_pct": round(min_pct, 2),
        })
        label_store[f"hier_k{k}"] = labels
    print(f"  [OK] Hierarchical (Ward) complete in {time.time() - t_h:.1f}s.")

    # 4. k-Prototypes (Mixed numeric + categorical clustering)
    print("\nStep 4/5: Evaluating k-Prototypes across k=2..7 (this takes ~1-3 minutes on CPU)...")
    for k in K_RANGE:
        t_k = time.time()
        try:
            kp = KPrototypes(n_clusters=k, init="Huang", n_init=3, max_iter=25, random_state=42, n_jobs=-1)
            labels = kp.fit_predict(X_mixed, categorical=cat_indices)
        except Exception:
            kp = KPrototypes(n_clusters=k, init="Huang", n_init=3, max_iter=25, random_state=42, n_jobs=1)
            labels = kp.fit_predict(X_mixed, categorical=cat_indices)
        sil, ch, min_pct = eval_metrics(X_scaled, labels)
        results.append({
            "algorithm": "k-Prototypes",
            "k": k,
            "silhouette": round(sil, 4),
            "calinski_harabasz": round(ch, 2),
            "internal_criterion": round(float(kp.cost_), 2),
            "criterion_name": "MixedCost",
            "smallest_cluster_pct": round(min_pct, 2),
        })
        label_store[f"kproto_k{k}"] = labels
        print(f"  [OK] k-Prototypes k={k}: Silhouette={sil:.4f}, CH={ch:.1f}, Cost={kp.cost_:.1f} ({time.time() - t_k:.1f}s)")

    # 5. Save tables & figure
    print("\nStep 5/5: Saving comparison table, cluster labels, and selection plots...")
    metrics_df = pd.DataFrame(results)
    metrics_df["mice_20_ari_note"] = f"{mean_ari:.4f} +/- {std_ari:.4f}"
    metrics_out = TABLES_DIR / "06_clustering_comparison.csv"
    metrics_df.to_csv(metrics_out, index=False)

    labels_out = PROCESSED_DIR / "agp_cluster_labels_all.csv"
    label_store.to_csv(labels_out, index=False)

    plot_selection_curves(metrics_df)

    # Print clean summary table
    print("\n" + "=" * 82)
    print("CLUSTERING ALGORITHM COMPARISON (k = 2 to 7)")
    print("=" * 82)
    print(
        metrics_df[
            ["algorithm", "k", "silhouette", "calinski_harabasz", "internal_criterion", "smallest_cluster_pct"]
        ].to_string(index=False)
    )
    print("\nSaved files:")
    print(f"  - {pooled_out}")
    print(f"  - {labels_out}")
    print(f"  - {metrics_out}")
    print("  - results/figures/fig1_clustering_model_selection.png")


if __name__ == "__main__":
    main()