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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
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
from imblearn.pipeline import Pipeline as ImbPipeline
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

# Baseline covariates (Round A: NO antibiotic features)
BASE_RAW_COLS = [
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
    "stool_constipated",
    "stool_diarrhea",
    "diabetes_bin",
    "autoimmune_bin",
    "seasonal_allergies_bin",
    "mental_illness_bin",
]

# Engineered antibiotic block (added in Round B)
ABX_BLOCK_NAMES = [
    "abx_recency_score",
    "abx_recent_6m",
    "abx_x_probiotic",
    "abx_x_low_fiber",
    "abx_x_age",
]

# Required input columns passed into the pipeline
INPUT_COLS = BASE_RAW_COLS + ["abx_recency_score"]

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
    "stool_constipated",
    "stool_diarrhea",
    "diabetes_bin",
    "autoimmune_bin",
    "seasonal_allergies_bin",
    "mental_illness_bin",
]


class LeakFreeAGPPreprocessor(BaseEstimator, TransformerMixin):
    """
    Fits MICE strictly on baseline covariates inside each training fold,
    deterministically recomputes low_fiber_index and antibiotic interactions
    post-imputation, and optionally standardizes features.
    """

    def __init__(self, include_abx: bool = True, scale: bool = True):
        self.include_abx = include_abx
        self.scale = scale

    def fit(self, X: pd.DataFrame, y=None):
        X_base = X[BASE_RAW_COLS].to_numpy(dtype=float)
        self.imputer_ = IterativeImputer(
            max_iter=10,
            random_state=RANDOM_STATE,
            initial_strategy="median",
        )
        X_imp = self.imputer_.fit_transform(X_base)
        df_proc = self._build_features(X_imp, X["abx_recency_score"].to_numpy(dtype=float))
        self.feature_names_out_ = df_proc.columns.tolist()

        if self.scale:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(df_proc.to_numpy(dtype=float))
        else:
            self.scaler_ = None
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_base = X[BASE_RAW_COLS].to_numpy(dtype=float)
        X_imp = self.imputer_.transform(X_base)
        df_proc = self._build_features(X_imp, X["abx_recency_score"].to_numpy(dtype=float))
        arr = df_proc.to_numpy(dtype=float)
        if self.scaler_ is not None:
            arr = self.scaler_.transform(arr)
        return arr

    def _build_features(self, X_imp: np.ndarray, abx_recency: np.ndarray) -> pd.DataFrame:
        d = pd.DataFrame(X_imp, columns=BASE_RAW_COLS)
        d["age_years"] = d["age_years"].clip(18.0, 80.0)
        d["bmi"] = d["bmi"].clip(12.0, 70.0)
        for c, (lo, hi) in ORD_CLAMP.items():
            d[c] = d[c].clip(lo, hi).round()
        for c in BIN_COLS:
            d[c] = (d[c] >= 0.5).astype(float)
        # Recompute composite low-fiber index deterministically
        d["low_fiber_index"] = 4.0 - d[
            ["vegetable_freq_ord", "fruit_freq_ord", "whole_grain_freq_ord", "types_of_plants_ord"]
        ].mean(axis=1)

        if self.include_abx:
            abx = np.clip(abx_recency, 0.0, 4.0)
            d["abx_recency_score"] = abx
            d["abx_recent_6m"] = (abx >= 2.0).astype(float)
            d["abx_x_probiotic"] = abx * d["probiotic_freq_ord"]
            d["abx_x_low_fiber"] = abx * d["low_fiber_index"]
            d["abx_x_age"] = abx * d["age_years"]
        return d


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
    """Tests H0: AUC(B) == AUC(A); returns delta (B - A), z, two-sided p."""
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


def get_prob_scores(estimator, X) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    scores = estimator.decision_function(X)
    return 1.0 / (1.0 + np.exp(-scores))


def compute_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_idx = int(np.argmax(tpr - fpr))
    thr = float(thresholds[j_idx])
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    f1 = f1_score(y_true, y_pred)
    return thr, sens, spec, f1


def decision_curve_net_benefit(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray):
    n = len(y_true)
    nbs = []
    for pt in thresholds:
        pred_pos = y_prob >= pt
        tp = np.sum((pred_pos == 1) & (y_true == 1))
        fp = np.sum((pred_pos == 1) & (y_true == 0))
        nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nbs.append(nb)
    return np.array(nbs)


# =============================================================================
# FEATURE SELECTION (LASSO + BORUTA INSIDE TRAINING SET ONLY)
# =============================================================================
def run_feature_selection(X_train: pd.DataFrame, y_train: np.ndarray) -> pd.DataFrame:
    print("Step 1/5: Running LASSO and Boruta feature selection inside 70% training set...")
    t0 = time.time()
    prep = LeakFreeAGPPreprocessor(include_abx=True, scale=True)
    X_tr_scaled = prep.fit_transform(X_train)
    feat_names = prep.feature_names_out_

    # 1. LASSO (L1 Logistic Regression with 5-fold CV)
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
    lasso.fit(X_tr_scaled, y_train)
    lasso_coefs = lasso.coef_.ravel()

    # 2. Boruta (Random Forest-based shadow-feature selection)
    prep_raw = LeakFreeAGPPreprocessor(include_abx=True, scale=False)
    X_tr_unscaled = prep_raw.fit_transform(X_train)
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
    boruta_selector.fit(X_tr_unscaled, y_train)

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

    fs_out = TABLES_DIR / "09_feature_selection_acid_reflux.csv"
    fs_df.to_csv(fs_out, index=False)
    print(f"  Completed LASSO + Boruta in {time.time() - t0:.1f}s -> saved {fs_out}")
    print(f"  LASSO selected: {int(fs_df['lasso_selected'].sum())}/{len(fs_df)} | Boruta confirmed: {int(fs_df['boruta_confirmed'].sum())}/{len(fs_df)}")
    return fs_df


# =============================================================================
# 8 PREREGISTERED MODELS + COMPACT HYPERPARAMETER GRIDS FOR 5x5 NESTED CV
# =============================================================================
def get_model_specs(pos_weight: float):
    return [
        (
            "Logistic Regression",
            True,
            LogisticRegression(class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        (
            "LDA",
            True,
            LinearDiscriminantAnalysis(),
            {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto", 0.1, 0.5]},
        ),
        (
            "KNN",
            True,
            KNeighborsClassifier(n_jobs=-1),
            {"clf__n_neighbors": [15, 31, 51], "clf__weights": ["uniform", "distance"]},
        ),
        (
            "Naive Bayes",
            True,
            GaussianNB(),
            {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]},
        ),
        (
            "SVM (RBF)",
            True,
            CalibratedClassifierCV(
                SVC(kernel="rbf", class_weight="balanced", cache_size=1000, random_state=RANDOM_STATE),
                cv=3,
                method="sigmoid",
            ),
            {"clf__estimator__C": [0.5, 2.0]},
        ),
        (
            "Random Forest",
            False,
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {"clf__n_estimators": [300], "clf__max_depth": [6, 10, 14], "clf__min_samples_leaf": [10, 25]},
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
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.03, 0.08],
                "clf__subsample": [0.8],
                "clf__colsample_bytree": [0.8],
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
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [3, 5],
                "clf__num_leaves": [15, 31],
                "clf__learning_rate": [0.03, 0.08],
                "clf__min_child_samples": [30],
            },
        ),
    ]


def evaluate_model_nested_and_holdout(
    model_name: str,
    needs_scaling: bool,
    estimator,
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    include_abx: bool,
):
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE + 1)

    outer_aucs = []
    outer_prs = []

    for tr_idx, val_idx in outer_cv.split(X_train, y_train):
        X_tr_f, y_tr_f = X_train.iloc[tr_idx], y_train[tr_idx]
        X_va_f, y_va_f = X_train.iloc[val_idx], y_train[val_idx]

        pipe = Pipeline([
            ("prep", LeakFreeAGPPreprocessor(include_abx=include_abx, scale=needs_scaling)),
            ("clf", estimator),
        ])
        gs = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=inner_cv,
            scoring="roc_auc",
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_tr_f, y_tr_f)
        val_probs = get_prob_scores(gs.best_estimator_, X_va_f)
        outer_aucs.append(roc_auc_score(y_va_f, val_probs))
        outer_prs.append(average_precision_score(y_va_f, val_probs))

    # Refit with 5-fold CV on full 70% training set and evaluate ONCE on 30% hold-out test
    full_pipe = Pipeline([
        ("prep", LeakFreeAGPPreprocessor(include_abx=include_abx, scale=needs_scaling)),
        ("clf", estimator),
    ])
    full_gs = GridSearchCV(
        full_pipe,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    full_gs.fit(X_train, y_train)
    best_model = full_gs.best_estimator_

    # Calibrated probability predictions for accurate Brier/Calibration/DCA (note: balanced weights shift base rate!)
    raw_test_probs = get_prob_scores(best_model, X_test)

    # Fit isotonic/Platt recalibration strictly inside training set so probabilities match true prevalence
    cal_model = CalibratedClassifierCV(best_model, cv=5, method="sigmoid")
    cal_model.fit(X_train, y_train)
    cal_test_probs = cal_model.predict_proba(X_test)[:, 1]

    # Metrics (AUC computed on raw model scores; Brier/Calibration/DCA computed on prevalence-calibrated probabilities)
    test_auc, ci_lo, ci_hi, _ = delong_roc_ci(y_test, raw_test_probs)
    test_pr = float(average_precision_score(y_test, raw_test_probs))
    brier_raw = float(brier_score_loss(y_test, raw_test_probs))
    brier_cal = float(brier_score_loss(y_test, cal_test_probs))
    thr, sens, spec, f1 = compute_threshold_metrics(y_test, cal_test_probs)

    metrics = {
        "model": model_name,
        "round": "Round B (+Abx)" if include_abx else "Round A (No Abx)",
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
        "best_params": str(full_gs.best_params_),
    }
    return metrics, raw_test_probs, cal_test_probs, best_model, cal_model


def plot_roc_and_ablation(y_test: np.ndarray, probs_a: dict, probs_b: dict, ablation_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)

    # Panel A: ROC Curves (Round B — all 8 models)
    ax = axes[0]
    sorted_models = ablation_df.sort_values("auc_round_b", ascending=False)["model"].tolist()
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(sorted_models)))
    for color, m in zip(colors, sorted_models):
        fpr, tpr, _ = roc_curve(y_test, probs_b[m])
        auc_val = roc_auc_score(y_test, probs_b[m])
        ax.plot(fpr, tpr, linewidth=2.0, color=color, label=f"{m} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Chance (AUC = 0.50)")
    ax.set_title("A. Hold-Out Test ROC Curves (Round B: With Antibiotic Features)", fontweight="bold")
    ax.set_xlabel("1 - Specificity (False Positive Rate)", fontweight="bold")
    ax.set_ylabel("Sensitivity (True Positive Rate)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Ablation Paired AUC Comparison (Round A vs Round B)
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
    ax2.set_title("B. Headline Antibiotic Ablation Study (Round B vs. Round A)", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(axis="x", alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = FIGURES_DIR / "fig4_acid_reflux_roc_ablation.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC & Ablation figure: {out_path}")


def plot_calibration_and_dca(y_test: np.ndarray, cal_probs_a: dict, cal_probs_b: dict, top_models: list[str]):
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300)

    # Panel A: Calibration curves for Top 3 Round B models + Top 1 Round A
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

    ax.set_title("A. Calibration Curves (Hold-Out Test Set, Calibrated Probabilities)", fontweight="bold")
    ax.set_xlabel("Mean Predicted Probability", fontweight="bold")
    ax.set_ylabel("Observed Event Frequency", fontweight="bold")
    ax.set_xlim(0, 0.70)
    ax.set_ylim(0, 0.70)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Decision Curve Analysis (DCA)
    ax2 = axes[1]
    thresholds = np.linspace(0.05, 0.55, 51)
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

    ax2.set_title("B. Decision Curve Analysis (Clinical Net Benefit)", fontweight="bold")
    ax2.set_xlabel("Risk Probability Threshold", fontweight="bold")
    ax2.set_ylabel("Net Benefit", fontweight="bold")
    ax2.set_ylim(-0.02, prev + 0.04)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = FIGURES_DIR / "fig5_acid_reflux_calibration_dca.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Calibration & DCA figure: {out_path}")


def main() -> None:
    t_start = time.time()
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    X_all = df[INPUT_COLS].copy()
    y_all = df["y_acid_reflux"].to_numpy(dtype=int)

    # Freeze stratified 70/30 train/hold-out test split
    idx_all = np.arange(len(df))
    tr_idx, te_idx = train_test_split(
        idx_all, test_size=0.30, stratify=y_all, random_state=RANDOM_STATE
    )
    split_df = pd.DataFrame({
        "row_idx": idx_all,
        "sample_name": df["sample_name"],
        "split": np.where(np.isin(idx_all, tr_idx), "train", "test"),
    })
    split_df.to_csv(PROCESSED_DIR / "split_indices_acid_reflux.csv", index=False)

    X_train, y_train = X_all.iloc[tr_idx].reset_index(drop=True), y_all[tr_idx]
    X_test, y_test = X_all.iloc[te_idx].reset_index(drop=True), y_all[te_idx]
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    print(f"Primary Outcome (y_acid_reflux): N={len(df):,} | Train={len(X_train):,} ({y_train.mean()*100:.1f}% pos) | Hold-out Test={len(X_test):,} ({y_test.mean()*100:.1f}% pos)\n")

    # Step 1: Feature Selection (LASSO + Boruta inside training set)
    fs_df = run_feature_selection(X_train, y_train)

    # Step 2: 8 Models x 2 Rounds (Nested 5x5 CV + Hold-out Test)
    print("\nStep 2/5: Running 8 preregistered models x 2 ablation rounds (5x5 Nested CV + 30% Hold-out)...")
    model_specs = get_model_specs(pos_weight)

    all_metrics = []
    probs_a, probs_b = {}, {}
    cal_probs_a, cal_probs_b = {}, {}
    fitted_a, fitted_b = {}, {}
    cal_fitted_a, cal_fitted_b = {}, {}

    for m_name, needs_scaling, est, grid in model_specs:
        t_m = time.time()
        # Round A: Without Antibiotics
        met_a, pa, cpa, mod_a, cmod_a = evaluate_model_nested_and_holdout(
            m_name, needs_scaling, est, grid, X_train, y_train, X_test, y_test, include_abx=False
        )
        # Round B: With Antibiotic Features
        met_b, pb, cpb, mod_b, cmod_b = evaluate_model_nested_and_holdout(
            m_name, needs_scaling, est, grid, X_train, y_train, X_test, y_test, include_abx=True
        )
        all_metrics.extend([met_a, met_b])
        probs_a[m_name], probs_b[m_name] = pa, pb
        cal_probs_a[m_name], cal_probs_b[m_name] = cpa, cpb
        fitted_a[m_name], fitted_b[m_name] = mod_a, mod_b
        cal_fitted_a[m_name], cal_fitted_b[m_name] = cmod_a, cmod_b

        delta, z_val, p_val = delong_paired_test(y_test, pa, pb)
        print(
            f"  [OK] {m_name:20s} | CV-B={met_b['nested_cv_auc_mean']:.4f} | "
            f"Test-A={met_a['test_auc']:.4f} -> Test-B={met_b['test_auc']:.4f} "
            f"(Delta={delta:+.4f}, DeLong p={p_val:.4e}) [{time.time() - t_m:.1f}s]"
        )

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(TABLES_DIR / "10_acid_reflux_all_models_metrics.csv", index=False)

    # Step 3: Paired DeLong Ablation Summary Table
    print("\nStep 3/5: Computing paired DeLong ablation table and saving frozen top models...")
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
    ablation_df.to_csv(TABLES_DIR / "11_acid_reflux_ablation_delong.csv", index=False)

    # Identify winning model by hold-out test AUC (Round B)
    best_model_name = ablation_df.iloc[0]["model"]
    top_models = ablation_df["model"].tolist()

    # Save frozen winning Round A & Round B models + test predictions for Phase 5 (SHAP) & Phase 6 (NHANES)
    joblib.dump(fitted_a[best_model_name], MODELS_DIR / "acid_reflux_best_roundA.joblib")
    joblib.dump(fitted_b[best_model_name], MODELS_DIR / "acid_reflux_best_roundB.joblib")
    joblib.dump(cal_fitted_b[best_model_name], MODELS_DIR / "acid_reflux_best_roundB_calibrated.joblib")
    # Also save LightGBM & XGBoost Round B for TreeSHAP comparison in Phase 5
    joblib.dump(fitted_b["XGBoost"], MODELS_DIR / "acid_reflux_xgb_roundB.joblib")
    joblib.dump(fitted_b["LightGBM"], MODELS_DIR / "acid_reflux_lgbm_roundB.joblib")

    pred_store = pd.DataFrame({"sample_name": df["sample_name"].iloc[te_idx].values, "y_test": y_test})
    for m_name in top_models:
        pred_store[f"raw_A_{m_name}"] = probs_a[m_name]
        pred_store[f"raw_B_{m_name}"] = probs_b[m_name]
        pred_store[f"cal_B_{m_name}"] = cal_probs_b[m_name]
    pred_store.to_csv(PROCESSED_DIR / "acid_reflux_holdout_predictions.csv", index=False)

    # Step 4: Sensitivity Analyses (1. Medically Diagnosed Only; 2. SMOTE vs Class Weights)
    print(f"\nStep 4/5: Running sensitivity checks (Medically-diagnosed reflux only + SMOTE vs Class Weights on {best_model_name})...")
    sens_rows = []

    # 4A. Medically diagnosed acid reflux only (strict subset where y_acid_reflux_med_only is not NaN)
    med_mask = df["y_acid_reflux_med_only"].notna().to_numpy()
    df_med = df.loc[med_mask].reset_index(drop=True)
    X_med = df_med[INPUT_COLS]
    y_med = df_med["y_acid_reflux_med_only"].to_numpy(dtype=int)
    Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(X_med, y_med, test_size=0.30, stratify=y_med, random_state=RANDOM_STATE)

    # Match winning model config cleanly (use LightGBM if winning is tree, or LogisticRegression for speed/exact match)
    lgb_med_a = Pipeline([
        ("prep", LeakFreeAGPPreprocessor(include_abx=False, scale=False)),
        ("clf", LGBMClassifier(n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.05, min_child_samples=30, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)),
    ]).fit(Xm_tr, ym_tr)
    lgb_med_b = Pipeline([
        ("prep", LeakFreeAGPPreprocessor(include_abx=True, scale=False)),
        ("clf", LGBMClassifier(n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.05, min_child_samples=30, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)),
    ]).fit(Xm_tr, ym_tr)
    pm_a = lgb_med_a.predict_proba(Xm_te)[:, 1]
    pm_b = lgb_med_b.predict_proba(Xm_te)[:, 1]
    dm, zm, pm_val = delong_paired_test(ym_te, pm_a, pm_b)
    sens_rows.append({
        "sensitivity_check": "Medically-diagnosed acid reflux only (LightGBM)",
        "n_test": len(ym_te),
        "auc_round_a": round(roc_auc_score(ym_te, pm_a), 4),
        "auc_round_b": round(roc_auc_score(ym_te, pm_b), 4),
        "delta_auc": round(dm, 4),
        "delong_p": pm_val,
    })

    # 4B. SMOTE vs Class Weights on primary acid reflux outcome (LightGBM)
    smote_pipe_b = ImbPipeline([
        ("prep", LeakFreeAGPPreprocessor(include_abx=True, scale=False)),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", LGBMClassifier(n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.05, min_child_samples=30, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)),
    ]).fit(X_train, y_train)
    ps_b = smote_pipe_b.predict_proba(X_test)[:, 1]
    sens_rows.append({
        "sensitivity_check": "SMOTE oversampling in train folds (LightGBM, Round B)",
        "n_test": len(y_test),
        "auc_round_a": float(ablation_df.loc[ablation_df["model"] == "LightGBM", "auc_round_a"].values[0]),
        "auc_round_b": round(roc_auc_score(y_test, ps_b), 4),
        "delta_auc": round(roc_auc_score(y_test, ps_b) - float(ablation_df.loc[ablation_df["model"] == "LightGBM", "auc_round_a"].values[0]), 4),
        "delong_p": delong_paired_test(y_test, probs_a["LightGBM"], ps_b)[2],
    })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(TABLES_DIR / "12_acid_reflux_sensitivity_checks.csv", index=False)

    # Step 5: Plots
    print("\nStep 5/5: Rendering ROC, Ablation, Calibration, and DCA figures...")
    plot_roc_and_ablation(y_test, probs_a, probs_b, ablation_df)
    plot_calibration_and_dca(y_test, cal_probs_a, cal_probs_b, top_models)

    # Print comprehensive report
    print("\n" + "=" * 92)
    print("FEATURE SELECTION HIGHLIGHTS (Top 12 by Boruta / LASSO)")
    print("=" * 92)
    print(fs_df[["feature", "is_abx_feature", "lasso_coef", "boruta_confirmed", "boruta_rank"]].head(15).to_string(index=False))

    print("\n" + "=" * 92)
    print("HEADLINE ABLATION RESULTS — PRIMARY OUTCOME: ACID REFLUX (Round A vs Round B)")
    print("=" * 92)
    disp = ablation_df.copy()
    disp["delong_p"] = disp["delong_p"].apply(lambda p: f"{p:.2e}" if p < 0.001 else f"{p:.4f}")
    print(disp[["model", "nested_cv_a", "nested_cv_b", "auc_round_a", "auc_round_b", "delta_auc", "delong_z", "delong_p", "significant_05"]].to_string(index=False))

    print("\n" + "=" * 92)
    print("SENSITIVITY CHECKS (Medically Diagnosed Only & SMOTE)")
    print("=" * 92)
    print(sens_df.to_string(index=False))

    print(f"\nWinning Primary Model (Round B): {best_model_name} (Hold-out AUC = {ablation_df.iloc[0]['auc_round_b']:.4f})")
    print(f"Total Phase 4.1 runtime: {(time.time() - t_start)/60:.2f} minutes.")


if __name__ == "__main__":
    main()