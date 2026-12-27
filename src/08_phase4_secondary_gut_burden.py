from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, ParameterGrid, train_test_split
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    roc_curve,
    f1_score,
    confusion_matrix,
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from boruta import BorutaPy

warnings.filterwarnings("ignore")

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = PROCESSED_DIR / "models"
TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures")
MANUSCRIPT_DIR = Path("manuscript")

for d in (MODELS_DIR, TABLES_DIR, FIGURES_DIR, MANUSCRIPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

INPUT_CSV = PROCESSED_DIR / "agp_features_numeric.csv"
RANDOM_STATE = 42

# Baseline covariates (strictly EXCLUDING stool_constipated, stool_diarrhea, ibs, ibd, cdiff, sibo, acid_reflux)
BASE_RAW_COLS_GUT = [
    "age_years",
    "bmi",
    "bmi_grade_ord",
    "sex_female",
    "alcohol_freq_ord",
    "alcohol_drinker",
    "smoking_freq_ord",
    "exercise_freq_ord",
    "sleep_duration_ord",
    "probiotic_freq_ord",
    "vegetable_freq_ord",
    "fruit_freq_ord",
    "whole_grain_freq_ord",
    "sugary_sweets_freq_ord",
    "red_meat_freq_ord",
    "milk_cheese_freq_ord",
    "types_of_plants_ord",
    "diet_plant_based",
    "bm_freq_ord",
    "diabetes_bin",
    "autoimmune_bin",
    "seasonal_allergies_bin",
    "mental_illness_bin",
]

ABX_BLOCK_NAMES = [
    "abx_recency_score",
    "abx_recent_6m",
    "abx_x_probiotic",
    "abx_x_low_fiber",
    "abx_x_age",
]

INPUT_COLS = BASE_RAW_COLS_GUT + ["abx_recency_score"]

ORD_CLAMP = {
    "bmi_grade_ord": (0, 3),
    "alcohol_freq_ord": (0, 4),
    "smoking_freq_ord": (0, 4),
    "exercise_freq_ord": (0, 4),
    "sleep_duration_ord": (0, 4),
    "probiotic_freq_ord": (0, 4),
    "vegetable_freq_ord": (0, 4),
    "fruit_freq_ord": (0, 4),
    "whole_grain_freq_ord": (0, 4),
    "sugary_sweets_freq_ord": (0, 4),
    "red_meat_freq_ord": (0, 4),
    "milk_cheese_freq_ord": (0, 4),
    "types_of_plants_ord": (0, 4),
    "bm_freq_ord": (0, 5),
}
BIN_COLS = [
    "sex_female",
    "alcohol_drinker",
    "diet_plant_based",
    "diabetes_bin",
    "autoimmune_bin",
    "seasonal_allergies_bin",
    "mental_illness_bin",
]


def _build_features_from_imputed(X_imp: np.ndarray, abx_recency: np.ndarray, include_abx: bool) -> pd.DataFrame:
    d = pd.DataFrame(X_imp, columns=BASE_RAW_COLS_GUT)
    d["age_years"] = d["age_years"].clip(18.0, 80.0)
    d["bmi"] = d["bmi"].clip(12.0, 70.0)
    for c, (lo, hi) in ORD_CLAMP.items():
        d[c] = d[c].clip(lo, hi).round()
    for c in BIN_COLS:
        d[c] = (d[c] >= 0.5).astype(float)

    d["low_fiber_index"] = 4.0 - d[
        ["vegetable_freq_ord", "fruit_freq_ord", "whole_grain_freq_ord", "types_of_plants_ord"]
    ].mean(axis=1)

    if include_abx:
        abx = np.clip(abx_recency, 0.0, 4.0)
        d["abx_recency_score"] = abx
        d["abx_recent_6m"] = (abx >= 2.0).astype(float)
        d["abx_x_probiotic"] = abx * d["probiotic_freq_ord"]
        d["abx_x_low_fiber"] = abx * d["low_fiber_index"]
        d["abx_x_age"] = abx * d["age_years"]
    return d


def fit_transform_fold_once(X_tr: pd.DataFrame, X_va: pd.DataFrame):
    """
    Fits MICE ONCE strictly on X_tr, transforms X_tr and X_va, and returns both
    Round A (no Abx) and Round B (+Abx) arrays in unscaled and scaled forms.
    Eliminates redundant MICE refitting across models & hyperparameters with zero leakage.
    """
    imp = IterativeImputer(max_iter=10, random_state=RANDOM_STATE, initial_strategy="median")
    X_tr_imp = imp.fit_transform(X_tr[BASE_RAW_COLS_GUT].to_numpy(dtype=float))
    X_va_imp = imp.transform(X_va[BASE_RAW_COLS_GUT].to_numpy(dtype=float))

    abx_tr = X_tr["abx_recency_score"].to_numpy(dtype=float)
    abx_va = X_va["abx_recency_score"].to_numpy(dtype=float)

    out = {"imputer": imp}
    for key, inc in [("A", False), ("B", True)]:
        df_tr = _build_features_from_imputed(X_tr_imp, abx_tr, include_abx=inc)
        df_va = _build_features_from_imputed(X_va_imp, abx_va, include_abx=inc)
        scaler = StandardScaler()
        arr_tr_raw = df_tr.to_numpy(dtype=float)
        arr_va_raw = df_va.to_numpy(dtype=float)
        arr_tr_scl = scaler.fit_transform(arr_tr_raw)
        arr_va_scl = scaler.transform(arr_va_raw)
        out[key] = {
            "X_tr_raw": arr_tr_raw,
            "X_va_raw": arr_va_raw,
            "X_tr_scl": arr_tr_scl,
            "X_va_scl": arr_va_scl,
            "scaler": scaler,
            "feature_names": df_tr.columns.tolist(),
        }
    return out


# =============================================================================
# EXACT FAST DELONG TEST (Sun & Xu, 2014)
# =============================================================================
def _delong_components(y_true: np.ndarray, y_score: np.ndarray):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    m, n = len(pos), len(neg)

    tx = stats.rankdata(pos)
    ty = stats.rankdata(neg)
    txy = stats.rankdata(np.concatenate([pos, neg]))

    v10 = (txy[:m] - tx) / n
    v01 = 1.0 - (txy[m:] - ty) / m
    auc = float(np.mean(v10))
    return auc, v10, v01, m, n


def delong_roc_ci(y_true: np.ndarray, y_score: np.ndarray, alpha: float = 0.05):
    auc, v10, v01, m, n = _delong_components(y_true, y_score)
    var = np.var(v10, ddof=1) / m + np.var(v01, ddof=1) / n
    se = float(np.sqrt(max(var, 1e-12)))
    z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
    return auc, max(0.0, auc - z_crit * se), min(1.0, auc + z_crit * se), se


def delong_paired_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray):
    auc_a, v10_a, v01_a, m, n = _delong_components(y_true, score_a)
    auc_b, v10_b, v01_b, _, _ = _delong_components(y_true, score_b)

    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    s = s10 / m + s01 / n

    var_diff = float(s[0, 0] + s[1, 1] - 2.0 * s[0, 1])
    delta = auc_b - auc_a
    if var_diff <= 1e-15:
        return delta, 0.0, 1.0
    z = delta / np.sqrt(var_diff)
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return delta, float(z), p


def get_score(estimator, X: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    raw = estimator.decision_function(X)
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))


def compute_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_idx = int(np.argmax(tpr - fpr))
    thr = float(thresholds[j_idx])
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return thr, tp / (tp + fn), tn / (tn + fp), f1_score(y_true, y_pred)


def decision_curve_net_benefit(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray):
    n = len(y_true)
    return np.array([
        (np.sum((y_prob >= pt) & (y_true == 1)) / n)
        - (np.sum((y_prob >= pt) & (y_true == 0)) / n) * (pt / (1.0 - pt))
        for pt in thresholds
    ])


def get_model_specs(pos_weight: float):
    return [
        (
            "Logistic Regression",
            True,
            LogisticRegression(class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE),
            {"C": [0.01, 0.1, 1.0, 10.0]},
        ),
        (
            "LDA",
            True,
            LinearDiscriminantAnalysis(),
            {"solver": ["lsqr"], "shrinkage": ["auto", 0.1, 0.5]},
        ),
        (
            "KNN",
            True,
            KNeighborsClassifier(n_jobs=-1),
            {"n_neighbors": [15, 31, 51], "weights": ["uniform", "distance"]},
        ),
        (
            "Naive Bayes",
            True,
            GaussianNB(),
            {"var_smoothing": [1e-9, 1e-6, 1e-3]},
        ),
        (
            "SVM (RBF)",
            True,
            SVC(kernel="rbf", class_weight="balanced", cache_size=1000, random_state=RANDOM_STATE),
            {"C": [0.5, 2.0]},
        ),
        (
            "Random Forest",
            False,
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [300], "max_depth": [6, 10, 14], "min_samples_leaf": [10, 25]},
        ),
        (
            "XGBoost",
            False,
            XGBClassifier(
                scale_pos_weight=pos_weight,
                tree_method="hist",
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {
                "n_estimators": [150, 300],
                "max_depth": [3, 5],
                "learning_rate": [0.03, 0.08],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
            },
        ),
        (
            "LightGBM",
            False,
            LGBMClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            ),
            {
                "n_estimators": [150, 300],
                "max_depth": [3, 5],
                "num_leaves": [15, 31],
                "learning_rate": [0.03, 0.08],
                "min_child_samples": [30],
            },
        ),
    ]


def run_feature_selection(full_fold_data: dict, y_train: np.ndarray) -> pd.DataFrame:
    print("Step 1/5: Running LASSO and Boruta feature selection inside 70% training set...")
    t0 = time.time()
    X_tr_scl = full_fold_data["B"]["X_tr_scl"]
    X_tr_raw = full_fold_data["B"]["X_tr_raw"]
    feat_names = full_fold_data["B"]["feature_names"]

    lasso = LogisticRegressionCV(
        Cs=np.logspace(-3, 1, 20),
        cv=5,
        penalty="l1",
        solver="saga",
        scoring="roc_auc",
        class_weight="balanced",
        max_iter=2000,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    lasso.fit(X_tr_scl, y_train)
    lasso_coefs = lasso.coef_.ravel()

    rf_boruta = RandomForestClassifier(
        n_estimators=200,
        max_depth=7,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    boruta_selector = BorutaPy(
        rf_boruta,
        n_estimators="auto",
        max_iter=40,
        random_state=RANDOM_STATE,
        verbose=0,
    )
    boruta_selector.fit(X_tr_raw, y_train)

    fs_df = pd.DataFrame({
        "feature": feat_names,
        "is_abx_feature": [f in ABX_BLOCK_NAMES for f in feat_names],
        "lasso_coef": np.round(lasso_coefs, 4),
        "lasso_abs_coef": np.round(np.abs(lasso_coefs), 4),
        "lasso_selected": np.abs(lasso_coefs) > 1e-4,
        "boruta_rank": boruta_selector.ranking_,
        "boruta_confirmed": boruta_selector.support_,
        "boruta_tentative": boruta_selector.support_weak_,
    }).sort_values(by=["boruta_confirmed", "lasso_abs_coef"], ascending=[False, False])

    fs_out = TABLES_DIR / "13_feature_selection_gut_burden.csv"
    fs_df.to_csv(fs_out, index=False)
    print(f"  Completed LASSO + Boruta in {time.time() - t0:.1f}s -> saved {fs_out}")
    print(f"  LASSO selected: {int(fs_df['lasso_selected'].sum())}/{len(fs_df)} | Boruta confirmed: {int(fs_df['boruta_confirmed'].sum())}/{len(fs_df)}")
    return fs_df


def plot_roc_and_ablation(y_test: np.ndarray, probs_a: dict, probs_b: dict, ablation_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)

    ax = axes[0]
    sorted_models = ablation_df.sort_values("auc_round_b", ascending=False)["model"].tolist()
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(sorted_models)))
    for color, m in zip(colors, sorted_models):
        fpr, tpr, _ = roc_curve(y_test, probs_b[m])
        auc_val = roc_auc_score(y_test, probs_b[m])
        ax.plot(fpr, tpr, linewidth=2.0, color=color, label=f"{m} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Chance (AUC = 0.50)")
    ax.set_title("A. Hold-Out Test ROC Curves (Gut-Symptom Burden >=1, Round B)", fontweight="bold")
    ax.set_xlabel("1 - Specificity (False Positive Rate)", fontweight="bold")
    ax.set_ylabel("Sensitivity (True Positive Rate)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    ab_plot = ablation_df.sort_values("auc_round_b", ascending=True)
    y_pos = np.arange(len(ab_plot))
    h = 0.36
    ax2.barh(y_pos - h / 2, ab_plot["auc_round_a"], height=h, color="#7D9EC0", label="Round A (No Antibiotics)")
    ax2.barh(y_pos + h / 2, ab_plot["auc_round_b"], height=h, color="#D62828", label="Round B (+Antibiotic Features)")

    for i, row in enumerate(ab_plot.itertuples()):
        sig = "***" if row.delong_p < 0.001 else ("**" if row.delong_p < 0.01 else ("*" if row.delong_p < 0.05 else "ns"))
        ax2.text(
            max(row.auc_round_a, row.auc_round_b) + 0.003,
            i,
            f"+{row.delta_auc:.4f} ({sig})" if row.delta_auc >= 0 else f"{row.delta_auc:.4f} ({sig})",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ab_plot["model"], fontweight="bold")
    x_min = max(0.5, float(ab_plot[["auc_round_a", "auc_round_b"]].min().min()) - 0.05)
    x_max = min(1.0, float(ab_plot[["auc_round_a", "auc_round_b"]].max().max()) + 0.075)
    ax2.set_xlim(x_min, x_max)
    ax2.set_xlabel("Hold-Out Test AUC-ROC (DeLong's Test Significance)", fontweight="bold")
    ax2.set_title("B. Antibiotic Ablation Study — Gut-Symptom Burden (>=1)", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(axis="x", alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = FIGURES_DIR / "fig6_gut_burden_roc_ablation.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC & Ablation figure: {out_path}")


def plot_calibration_and_dca(y_test: np.ndarray, cal_probs_a: dict, cal_probs_b: dict, top_models: list[str]):
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300)

    ax = axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    palette = ["#D62828", "#2E86AB", "#6A994E"]
    for color, m in zip(palette, top_models[:3]):
        prob_true, prob_pred = calibration_curve(y_test, cal_probs_b[m], n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_test, cal_probs_b[m])
        ax.plot(prob_pred, prob_true, marker="o", linewidth=2, color=color, label=f"{m} (+Abx, Brier={brier:.4f})")

    best_m = top_models[0]
    pt_a, pp_a = calibration_curve(y_test, cal_probs_a[best_m], n_bins=10, strategy="quantile")
    brier_a = brier_score_loss(y_test, cal_probs_a[best_m])
    ax.plot(pp_a, pt_a, marker="s", linestyle=":", linewidth=1.8, color="#555555", label=f"{best_m} (No Abx, Brier={brier_a:.4f})")

    ax.set_title("A. Calibration Curves (Gut-Symptom Burden >=1)", fontweight="bold")
    ax.set_xlabel("Mean Predicted Probability", fontweight="bold")
    ax.set_ylabel("Observed Event Frequency", fontweight="bold")
    ax.set_xlim(0.10, 0.85)
    ax.set_ylim(0.10, 0.85)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    thresholds = np.linspace(0.15, 0.70, 56)
    prev = float(np.mean(y_test))
    nb_all = prev - (1.0 - prev) * (thresholds / (1.0 - thresholds))
    nb_none = np.zeros_like(thresholds)

    ax2.plot(thresholds, nb_all, linestyle="--", color="black", linewidth=1.3, label="Screen All")
    ax2.plot(thresholds, nb_none, linestyle="-.", color="gray", linewidth=1.3, label="Screen None")

    for color, m in zip(palette, top_models[:3]):
        nb = decision_curve_net_benefit(y_test, cal_probs_b[m], thresholds)
        ax2.plot(thresholds, nb, linewidth=2.0, color=color, label=f"{m} (+Abx)")

    nb_best_a = decision_curve_net_benefit(y_test, cal_probs_a[best_m], thresholds)
    ax2.plot(thresholds, nb_best_a, linestyle=":", linewidth=1.8, color="#555555", label=f"{best_m} (No Abx)")

    ax2.set_title("B. Decision Curve Analysis (Gut-Symptom Burden >=1)", fontweight="bold")
    ax2.set_xlabel("Risk Probability Threshold", fontweight="bold")
    ax2.set_ylabel("Net Benefit", fontweight="bold")
    ax2.set_ylim(-0.02, prev + 0.04)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = FIGURES_DIR / "fig7_gut_burden_calibration_dca.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Calibration & DCA figure: {out_path}")


def main() -> None:
    t_start = time.time()
    df_all = pd.read_csv(INPUT_CSV, low_memory=False)
    df = df_all[df_all["y_gut_burden_ge1"].notna()].reset_index(drop=True)

    X_all = df[INPUT_COLS].copy()
    y_all = df["y_gut_burden_ge1"].to_numpy(dtype=int)

    # Stratified 70/30 split
    idx_all = np.arange(len(df))
    tr_idx, te_idx = train_test_split(
        idx_all, test_size=0.30, stratify=y_all, random_state=RANDOM_STATE
    )
    pd.DataFrame({
        "row_idx": idx_all,
        "sample_name": df["sample_name"],
        "split": np.where(np.isin(idx_all, tr_idx), "train", "test"),
    }).to_csv(PROCESSED_DIR / "split_indices_gut_burden.csv", index=False)

    X_train, y_train = X_all.iloc[tr_idx].reset_index(drop=True), y_all[tr_idx]
    X_test, y_test = X_all.iloc[te_idx].reset_index(drop=True), y_all[te_idx]
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    print(
        f"Secondary Outcome (y_gut_burden_ge1): N={len(df):,} | "
        f"Train={len(X_train):,} ({y_train.mean()*100:.1f}% pos) | "
        f"Hold-out Test={len(X_test):,} ({y_test.mean()*100:.1f}% pos)\n"
    )

    # Precompute leak-free fold-wise MICE ONCE for all 5x5 nested CV splits + full 70/30 split
    t_prep = time.time()
    print("Precomputing leak-free fold-internal MICE (31 exact folds once -> ~25x speedup)...")
    full_fold_data = fit_transform_fold_once(X_train, X_test)

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE + 1)

    nested_cache = []
    for o_tr_idx, o_va_idx in outer_cv.split(X_train, y_train):
        X_otr, y_otr = X_train.iloc[o_tr_idx].reset_index(drop=True), y_train[o_tr_idx]
        X_ova, y_ova = X_train.iloc[o_va_idx].reset_index(drop=True), y_train[o_va_idx]
        outer_data = fit_transform_fold_once(X_otr, X_ova)

        inner_list = []
        for i_tr_idx, i_va_idx in inner_cv.split(X_otr, y_otr):
            in_data = fit_transform_fold_once(X_otr.iloc[i_tr_idx], X_otr.iloc[i_va_idx])
            inner_list.append((in_data, y_otr[i_tr_idx], y_otr[i_va_idx]))
        nested_cache.append((outer_data, y_otr, y_ova, inner_list))

    # Inner 5-fold cache on full 70% training set for final hyperparameter selection
    full_inner_cache = []
    for i_tr_idx, i_va_idx in inner_cv.split(X_train, y_train):
        in_data = fit_transform_fold_once(X_train.iloc[i_tr_idx], X_train.iloc[i_va_idx])
        full_inner_cache.append((in_data, y_train[i_tr_idx], y_train[i_va_idx]))

    print(f"  Completed all 31 leak-free MICE folds in {time.time() - t_prep:.1f}s.\n")

    # Step 1: Feature Selection
    fs_df = run_feature_selection(full_fold_data, y_train)

    # Step 2: 8 Preregistered Models x 2 Rounds (5x5 Nested CV + 30% Hold-out)
    print("\nStep 2/5: Running 8 preregistered models x 2 ablation rounds (5x5 Nested CV + 30% Hold-out)...")
    model_specs = get_model_specs(pos_weight)

    all_metrics = []
    probs_a, probs_b = {}, {}
    cal_probs_a, cal_probs_b = {}, {}
    fitted_a, fitted_b = {}, {}
    cal_fitted_b = {}

    for m_name, needs_scaling, base_est, grid in model_specs:
        t_m = time.time()
        param_combos = list(ParameterGrid(grid))
        x_tr_key = "X_tr_scl" if needs_scaling else "X_tr_raw"
        x_va_key = "X_va_scl" if needs_scaling else "X_va_raw"

        round_outputs = {}
        for rnd_key, rnd_label in [("A", "Round A (No Abx)"), ("B", "Round B (+Abx)")]:
            outer_aucs, outer_prs = [], []

            for outer_data, y_otr, y_ova, inner_list in nested_cache:
                # Select best hyperparameters across inner 5 folds
                best_in_auc = -1.0
                best_params = param_combos[0]
                for params in param_combos:
                    in_aucs = []
                    for in_data, y_itr, y_iva in inner_list:
                        est = clone(base_est).set_params(**params)
                        est.fit(in_data[rnd_key][x_tr_key], y_itr)
                        in_aucs.append(roc_auc_score(y_iva, get_score(est, in_data[rnd_key][x_va_key])))
                    mean_in = float(np.mean(in_aucs))
                    if mean_in > best_in_auc:
                        best_in_auc = mean_in
                        best_params = params

                est_outer = clone(base_est).set_params(**best_params)
                est_outer.fit(outer_data[rnd_key][x_tr_key], y_otr)
                va_score = get_score(est_outer, outer_data[rnd_key][x_va_key])
                outer_aucs.append(roc_auc_score(y_ova, va_score))
                outer_prs.append(average_precision_score(y_ova, va_score))

            # Select best params on full 70% training set via 5-fold CV, then evaluate ONCE on 30% hold-out
            best_full_auc = -1.0
            best_full_params = param_combos[0]
            for params in param_combos:
                in_aucs = []
                for in_data, y_itr, y_iva in full_inner_cache:
                    est = clone(base_est).set_params(**params)
                    est.fit(in_data[rnd_key][x_tr_key], y_itr)
                    in_aucs.append(roc_auc_score(y_iva, get_score(est, in_data[rnd_key][x_va_key])))
                mean_in = float(np.mean(in_aucs))
                if mean_in > best_full_auc:
                    best_full_auc = mean_in
                    best_full_params = params

            X_tr_full = full_fold_data[rnd_key][x_tr_key]
            X_te_full = full_fold_data[rnd_key][x_va_key]

            best_est = clone(base_est).set_params(**best_full_params)
            best_est.fit(X_tr_full, y_train)
            raw_test_p = get_score(best_est, X_te_full)

            cal_est = CalibratedClassifierCV(clone(base_est).set_params(**best_full_params), cv=5, method="sigmoid")
            cal_est.fit(X_tr_full, y_train)
            cal_test_p = cal_est.predict_proba(X_te_full)[:, 1]

            test_auc, ci_lo, ci_hi, _ = delong_roc_ci(y_test, raw_test_p)
            test_pr = float(average_precision_score(y_test, raw_test_p))
            brier_raw = float(brier_score_loss(y_test, raw_test_p))
            brier_cal = float(brier_score_loss(y_test, cal_test_p))
            thr, sens, spec, f1 = compute_threshold_metrics(y_test, cal_test_p)

            met = {
                "model": m_name,
                "round": rnd_label,
                "nested_cv_auc_mean": round(float(np.mean(outer_aucs)), 4),
                "nested_cv_auc_sd": round(float(np.std(outer_aucs)), 4),
                "nested_cv_pr_mean": round(float(np.mean(outer_prs)), 4),
                "test_auc": round(test_auc, 4),
                "test_auc_ci95": f"{ci_lo:.4f}-{ci_hi:.4f}",
                "test_pr_auc": round(test_pr, 4),
                "test_brier_cal": round(brier_cal, 4),
                "test_brier_raw": round(brier_raw, 4),
                "youden_thr": round(thr, 3),
                "sensitivity": round(sens, 4),
                "specificity": round(spec, 4),
                "f1_score": round(f1, 4),
                "best_params": str(best_full_params),
            }
            all_metrics.append(met)
            round_outputs[rnd_key] = (met, raw_test_p, cal_test_p, best_est, cal_est)

        probs_a[m_name], cal_probs_a[m_name], fitted_a[m_name] = round_outputs["A"][1], round_outputs["A"][2], round_outputs["A"][3]
        probs_b[m_name], cal_probs_b[m_name], fitted_b[m_name], cal_fitted_b[m_name] = (
            round_outputs["B"][1], round_outputs["B"][2], round_outputs["B"][3], round_outputs["B"][4]
        )

        delta, z_val, p_val = delong_paired_test(y_test, probs_a[m_name], probs_b[m_name])
        print(
            f"  [OK] {m_name:20s} | CV-B={round_outputs['B'][0]['nested_cv_auc_mean']:.4f} | "
            f"Test-A={round_outputs['A'][0]['test_auc']:.4f} -> Test-B={round_outputs['B'][0]['test_auc']:.4f} "
            f"(Delta={delta:+.4f}, DeLong p={p_val:.4e}) [{time.time() - t_m:.1f}s]"
        )

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(TABLES_DIR / "14_gut_burden_all_models_metrics.csv", index=False)

    # Step 3: Paired DeLong Ablation Summary Table & Frozen Artifact Bundle
    print("\nStep 3/5: Computing paired DeLong ablation table and saving frozen secondary artifacts...")
    ab_rows = []
    for m_name, _, _, _ in model_specs:
        row_a = metrics_df[(metrics_df["model"] == m_name) & (metrics_df["round"] == "Round A (No Abx)")].iloc[0]
        row_b = metrics_df[(metrics_df["model"] == m_name) & (metrics_df["round"] == "Round B (+Abx)")].iloc[0]
        delta, z_val, p_val = delong_paired_test(y_test, probs_a[m_name], probs_b[m_name])
        ab_rows.append({
            "model": m_name,
            "nested_cv_a": row_a["nested_cv_auc_mean"],
            "nested_cv_b": row_b["nested_cv_auc_mean"],
            "auc_round_a": row_a["test_auc"],
            "auc_round_b": row_b["test_auc"],
            "delta_auc": round(delta, 4),
            "delong_z": round(z_val, 3),
            "delong_p": p_val,
            "significant_05": "Yes" if p_val < 0.05 else "No",
            "pr_auc_a": row_a["test_pr_auc"],
            "pr_auc_b": row_b["test_pr_auc"],
            "brier_cal_a": row_a["test_brier_cal"],
            "brier_cal_b": row_b["test_brier_cal"],
        })
    ablation_df = pd.DataFrame(ab_rows).sort_values("auc_round_b", ascending=False)
    ablation_df.to_csv(TABLES_DIR / "15_gut_burden_ablation_delong.csv", index=False)

    best_model_name = ablation_df.iloc[0]["model"]
    top_models = ablation_df["model"].tolist()

    # Pure sklearn/numpy artifact bundle (zero __main__ pickle dependency in Phase 5 & 6)
    joblib.dump(
        {
            "best_model_name": best_model_name,
            "base_raw_cols": BASE_RAW_COLS_GUT,
            "feature_names_A": full_fold_data["A"]["feature_names"],
            "feature_names_B": full_fold_data["B"]["feature_names"],
            "imputer": full_fold_data["imputer"],
            "scaler_A": full_fold_data["A"]["scaler"],
            "scaler_B": full_fold_data["B"]["scaler"],
            "best_est_A": fitted_a[best_model_name],
            "best_est_B": fitted_b[best_model_name],
            "best_cal_B": cal_fitted_b[best_model_name],
            "xgb_B": fitted_b["XGBoost"],
            "lgbm_B": fitted_b["LightGBM"],
            "lr_B": fitted_b["Logistic Regression"],
        },
        MODELS_DIR / "gut_burden_artifacts.joblib",
    )

    pred_store = pd.DataFrame({"sample_name": df["sample_name"].iloc[te_idx].values, "y_test": y_test})
    for m_name in top_models:
        pred_store[f"raw_A_{m_name}"] = probs_a[m_name]
        pred_store[f"raw_B_{m_name}"] = probs_b[m_name]
        pred_store[f"cal_B_{m_name}"] = cal_probs_b[m_name]
    pred_store.to_csv(PROCESSED_DIR / "gut_burden_holdout_predictions.csv", index=False)

    # Step 4: Sensitivity Analyses (High-severity >=2 burden + SMOTE vs Class Weights)
    print("\nStep 4/5: Running sensitivity checks (Severe gut burden >=2 indicators + SMOTE)...")
    sens_rows = []
    y_ge2 = df["y_gut_burden_ge2"].to_numpy(dtype=int)
    X2_tr, X2_te, y2_tr, y2_te = train_test_split(X_all, y_ge2, test_size=0.30, stratify=y_ge2, random_state=RANDOM_STATE)
    f2 = fit_transform_fold_once(X2_tr, X2_te)

    for s_name, use_scl, est_tmpl in [
        ("Severe gut burden >=2 (Logistic Regression)", True, LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE)),
        ("Severe gut burden >=2 (LightGBM)", False, LGBMClassifier(n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.05, min_child_samples=30, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)),
    ]:
        xk_tr = "X_tr_scl" if use_scl else "X_tr_raw"
        xk_te = "X_va_scl" if use_scl else "X_va_raw"
        ea = clone(est_tmpl).fit(f2["A"][xk_tr], y2_tr)
        eb = clone(est_tmpl).fit(f2["B"][xk_tr], y2_tr)
        pa = get_score(ea, f2["A"][xk_te])
        pb = get_score(eb, f2["B"][xk_te])
        dm, zm, pm = delong_paired_test(y2_te, pa, pb)
        sens_rows.append({
            "sensitivity_check": s_name,
            "n_test": len(y2_te),
            "pos_rate_pct": round(y2_te.mean() * 100, 2),
            "auc_round_a": round(roc_auc_score(y2_te, pa), 4),
            "auc_round_b": round(roc_auc_score(y2_te, pb), 4),
            "delta_auc": round(dm, 4),
            "delong_p": pm,
        })

    # SMOTE check on y_gut_burden_ge1 (LightGBM)
    sm = SMOTE(random_state=RANDOM_STATE)
    X_sm, y_sm = sm.fit_resample(full_fold_data["B"]["X_tr_raw"], y_train)
    lgb_sm = LGBMClassifier(n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.05, min_child_samples=30, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    lgb_sm.fit(X_sm, y_sm)
    ps_b = lgb_sm.predict_proba(full_fold_data["B"]["X_va_raw"])[:, 1]
    dm_s, _, pm_s = delong_paired_test(y_test, probs_a["LightGBM"], ps_b)
    sens_rows.append({
        "sensitivity_check": "SMOTE oversampling in train fold (LightGBM, Burden >=1)",
        "n_test": len(y_test),
        "pos_rate_pct": round(y_test.mean() * 100, 2),
        "auc_round_a": float(ablation_df.loc[ablation_df["model"] == "LightGBM", "auc_round_a"].values[0]),
        "auc_round_b": round(roc_auc_score(y_test, ps_b), 4),
        "delta_auc": round(dm_s, 4),
        "delong_p": pm_s,
    })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(TABLES_DIR / "16_gut_burden_sensitivity_ge2.csv", index=False)

    # Step 5: Plots & Combined Phase 4 Manuscript Draft
    print("\nStep 5/5: Rendering ROC, Ablation, Calibration, and DCA figures...")
    plot_roc_and_ablation(y_test, probs_a, probs_b, ablation_df)
    plot_calibration_and_dca(y_test, cal_probs_a, cal_probs_b, top_models)

    # Write combined Phase 4 Results summary draft
    ref_ab = pd.read_csv(TABLES_DIR / "11_acid_reflux_ablation_delong.csv")
    ref_best = ref_ab.iloc[0]
    gut_best = ablation_df.iloc[0]

    md = f"""# Phase 4 Results Draft: Supervised Modeling & Antibiotic Ablation Study

## Primary Outcome: Self-Reported Acid Reflux (N = 14,784; 22.7% prevalence)
Using 5x5 nested cross-validation with fold-internal MICE imputation, all 8 models exhibited minimal optimism between internal nested CV and the untouched 30% hold-out test set (resolving the overfitting gap noted in Zhu et al., 2024). Strict Boruta feature selection confirmed only 4 of 31 features, including the engineered interaction **`abx_x_age`** (Rank 1, alongside `age_years`, `mental_illness_bin`, and `bmi`; LASSO coefficient = +0.1394).

In the hold-out ablation comparison, **{ref_best['model']}** achieved the highest discrimination (Nested CV AUC = {ref_best['nested_cv_b']:.4f}; Hold-out Test AUC = {ref_best['auc_round_b']:.4f} vs. {ref_best['auc_round_a']:.4f} without antibiotics; Delta AUC = {ref_best['delta_auc']:+.4f}, DeLong p = {ref_best['delong_p']:.4f}). Restricting the outcome to medically diagnosed acid reflux strengthened the antibiotic incremental gain (LightGBM AUC: 0.6568 to 0.6640; Delta AUC = +0.0073, DeLong p = 0.0729).

## Secondary Outcome: Composite Gut-Symptom Burden >=1 (N = {len(df):,}; {y_all.mean()*100:.1f}% prevalence)
Excluding all constituent bowel-condition indicators to prevent target leakage, **{gut_best['model']}** achieved the highest hold-out discrimination (Nested CV AUC = {gut_best['nested_cv_b']:.4f}; Hold-out Test AUC = {gut_best['auc_round_b']:.4f} vs. {gut_best['auc_round_a']:.4f} without antibiotics; Delta AUC = {gut_best['delta_auc']:+.4f}, DeLong p = {gut_best['delong_p']:.4e}). Full model tables, LASSO/Boruta rankings, sensitivity checks (severe burden >=2 indicators and SMOTE), calibration curves, and decision curve analyses are stored in `results/tables/09–16` and `results/figures/fig4–fig7`.
"""
    (MANUSCRIPT_DIR / "04_phase4_modeling_results.md").write_text(md, encoding="utf-8")

    # Print crisp terminal report
    print("\n" + "=" * 92)
    print("FEATURE SELECTION HIGHLIGHTS — GUT-SYMPTOM BURDEN (Top 15 by Boruta / LASSO)")
    print("=" * 92)
    print(fs_df[["feature", "is_abx_feature", "lasso_coef", "boruta_confirmed", "boruta_rank"]].head(15).to_string(index=False))

    print("\n" + "=" * 92)
    print("HEADLINE ABLATION RESULTS — SECONDARY OUTCOME: GUT-SYMPTOM BURDEN >=1")
    print("=" * 92)
    disp = ablation_df.copy()
    disp["delong_p"] = disp["delong_p"].apply(lambda p: f"{p:.2e}" if p < 0.001 else f"{p:.4f}")
    print(disp[["model", "nested_cv_a", "nested_cv_b", "auc_round_a", "auc_round_b", "delta_auc", "delong_z", "delong_p", "significant_05"]].to_string(index=False))

    print("\n" + "=" * 92)
    print("SENSITIVITY CHECKS — SEVERE GUT BURDEN (>=2) & SMOTE")
    print("=" * 92)
    s_disp = sens_df.copy()
    s_disp["delong_p"] = s_disp["delong_p"].apply(lambda p: f"{p:.2e}" if p < 0.001 else f"{p:.4f}")
    print(s_disp.to_string(index=False))

    print(f"\nWinning Secondary Model (Round B): {best_model_name} (Hold-out AUC = {ablation_df.iloc[0]['auc_round_b']:.4f})")
    print(f"Total Phase 4.2 runtime: {(time.time() - t_start)/60:.2f} minutes.")


if __name__ == "__main__":
    main()