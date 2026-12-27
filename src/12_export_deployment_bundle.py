from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
import shap

warnings.filterwarnings("ignore")

PROCESSED_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

BASE_RAW_ACID = [
    "age_years", "bmi", "bmi_grade_ord", "sex_female",
    "alcohol_freq_ord", "alcohol_drinker", "smoking_freq_ord",
    "exercise_freq_ord", "sleep_duration_ord", "probiotic_freq_ord",
    "vegetable_freq_ord", "fruit_freq_ord", "whole_grain_freq_ord",
    "sugary_sweets_freq_ord", "red_meat_freq_ord", "milk_cheese_freq_ord",
    "types_of_plants_ord", "diet_plant_based", "bm_freq_ord",
    "stool_constipated", "stool_diarrhea",
    "diabetes_bin", "autoimmune_bin", "seasonal_allergies_bin", "mental_illness_bin",
]
BASE_RAW_GUT = [c for c in BASE_RAW_ACID if c not in {"stool_constipated", "stool_diarrhea"}]

ORD_CLAMP = {
    "bmi_grade_ord": (0, 3), "alcohol_freq_ord": (0, 4), "smoking_freq_ord": (0, 4),
    "exercise_freq_ord": (0, 4), "sleep_duration_ord": (0, 4), "probiotic_freq_ord": (0, 4),
    "vegetable_freq_ord": (0, 4), "fruit_freq_ord": (0, 4), "whole_grain_freq_ord": (0, 4),
    "sugary_sweets_freq_ord": (0, 4), "red_meat_freq_ord": (0, 4), "milk_cheese_freq_ord": (0, 4),
    "types_of_plants_ord": (0, 4), "bm_freq_ord": (0, 5),
}
BIN_ALL = {
    "sex_female", "alcohol_drinker", "diet_plant_based", "stool_constipated",
    "stool_diarrhea", "diabetes_bin", "autoimmune_bin", "seasonal_allergies_bin",
    "mental_illness_bin",
}


def build_features(X_imp: np.ndarray, base_cols: list[str], abx_recency: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame(X_imp, columns=base_cols)
    d["age_years"] = d["age_years"].clip(18.0, 80.0)
    d["bmi"] = d["bmi"].clip(12.0, 70.0)
    for c, (lo, hi) in ORD_CLAMP.items():
        if c in d.columns:
            d[c] = d[c].clip(lo, hi).round()
    for c in base_cols:
        if c in BIN_ALL:
            d[c] = (d[c] >= 0.5).astype(float)

    d["low_fiber_index"] = 4.0 - d[
        ["vegetable_freq_ord", "fruit_freq_ord", "whole_grain_freq_ord", "types_of_plants_ord"]
    ].mean(axis=1)

    abx = np.clip(abx_recency, 0.0, 4.0)
    d["abx_recency_score"] = abx
    d["abx_recent_6m"] = (abx >= 2.0).astype(float)
    d["abx_x_probiotic"] = abx * d["probiotic_freq_ord"]
    d["abx_x_low_fiber"] = abx * d["low_fiber_index"]
    d["abx_x_age"] = abx * d["age_years"]
    return d


def fit_deploy_model(df: pd.DataFrame, target_col: str, base_cols: list[str], C_val: float, split_csv: Path | None):
    sub = df[df[target_col].notna()].reset_index(drop=True)
    y = sub[target_col].to_numpy(dtype=int)

    if split_csv is not None and split_csv.exists():
        sp = pd.read_csv(split_csv)
        tr_names = set(sp.loc[sp["split"] == "train", "sample_name"])
        tr_mask = sub["sample_name"].isin(tr_names).to_numpy()
        tr_df, te_df = sub.loc[tr_mask].reset_index(drop=True), sub.loc[~tr_mask].reset_index(drop=True)
        y_tr, y_te = y[tr_mask], y[~tr_mask]
    else:
        tr_df, te_df, y_tr, y_te = train_test_split(sub, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
        tr_df, te_df = tr_df.reset_index(drop=True), te_df.reset_index(drop=True)

    imp = IterativeImputer(max_iter=10, random_state=RANDOM_STATE, initial_strategy="median")
    X_tr_imp = imp.fit_transform(tr_df[base_cols].to_numpy(dtype=float))
    X_te_imp = imp.transform(te_df[base_cols].to_numpy(dtype=float))

    df_tr = build_features(X_tr_imp, base_cols, tr_df["abx_recency_score"].to_numpy(dtype=float))
    df_te = build_features(X_te_imp, base_cols, te_df["abx_recency_score"].to_numpy(dtype=float))

    scaler = StandardScaler()
    X_tr_scl = scaler.fit_transform(df_tr.to_numpy(dtype=float))
    X_te_scl = scaler.transform(df_te.to_numpy(dtype=float))

    lr = LogisticRegression(C=C_val, class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE).fit(X_tr_scl, y_tr)
    cal_lr = CalibratedClassifierCV(
        LogisticRegression(C=C_val, class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE),
        cv=5, method="sigmoid",
    ).fit(X_tr_scl, y_tr)

    # Verify exact closed-form interventional LinearSHAP matches shap.LinearExplainer
    shap_bg_mean = X_tr_scl.mean(axis=0)
    masker = shap.maskers.Independent(X_tr_scl, max_samples=len(X_tr_scl))
    exp = shap.LinearExplainer(lr, masker)
    sv_lib = np.asarray(exp.shap_values(X_te_scl[:25]), dtype=float)
    sv_exact = lr.coef_.ravel() * (X_te_scl[:25] - shap_bg_mean)
    max_diff = float(np.max(np.abs(sv_lib - sv_exact)))
    assert max_diff < 1e-6, f"LinearSHAP mismatch: {max_diff}"

    auc_te = float(roc_auc_score(y_te, lr.predict_proba(X_te_scl)[:, 1]))
    return {
        "base_raw_cols": base_cols,
        "feature_names": df_tr.columns.tolist(),
        "imputer": imp,
        "scaler": scaler,
        "lr_model": lr,
        "cal_model": cal_lr,
        "shap_bg_mean": shap_bg_mean,
        "shap_base_value": float(lr.intercept_[0] + np.dot(lr.coef_.ravel(), shap_bg_mean)),
        "train_prevalence": float(y_tr.mean()),
        "holdout_auc": round(auc_te, 4),
    }


def compute_nhanes_recalibration(acid_art: dict) -> dict:
    """Computes only the 2 scalar logistic recalibration parameters (intercept, slope) on NHANES."""
    nh = pd.read_csv(PROCESSED_DIR / "nhanes_2017_2018_harmonized.csv")
    base_cols = acid_art["base_raw_cols"]
    X_raw_df = pd.DataFrame(np.nan, index=nh.index, columns=base_cols)
    for c in base_cols:
        if c in nh.columns:
            X_raw_df[c] = nh[c].to_numpy(dtype=float)

    X_imp = acid_art["imputer"].transform(X_raw_df.to_numpy(dtype=float))
    d = pd.DataFrame(X_imp, columns=base_cols)
    d["age_years"] = d["age_years"].clip(18.0, 80.0)
    d["bmi"] = d["bmi"].clip(12.0, 70.0)
    for c, (lo, hi) in ORD_CLAMP.items():
        if c in d.columns:
            d[c] = d[c].clip(lo, hi).round()
    agp_lf = 4.0 - d[["vegetable_freq_ord", "fruit_freq_ord", "whole_grain_freq_ord", "types_of_plants_ord"]].mean(axis=1)
    d["low_fiber_index"] = np.where(nh["low_fiber_index"].notna(), nh["low_fiber_index"], agp_lf)

    abx = nh["abx_recency_score"].to_numpy(dtype=float)
    d["abx_recency_score"] = abx
    d["abx_recent_6m"] = nh["abx_recent_6m"].to_numpy(dtype=float)
    d["abx_x_probiotic"] = abx * d["probiotic_freq_ord"]
    d["abx_x_low_fiber"] = abx * d["low_fiber_index"]
    d["abx_x_age"] = abx * d["age_years"]

    X_scl = acid_art["scaler"].transform(d[acid_art["feature_names"]].to_numpy(dtype=float))
    p_cal = np.clip(acid_art["cal_model"].predict_proba(X_scl)[:, 1], 1e-5, 1.0 - 1e-5)
    y_nh = nh["y_nhanes_gerd_or_ppi"].to_numpy(dtype=int)

    recal_lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(logit(p_cal).reshape(-1, 1), y_nh)
    ext_auc = float(roc_auc_score(y_nh, p_cal))
    return {
        "intercept": float(recal_lr.intercept_[0]),
        "slope": float(recal_lr.coef_[0, 0]),
        "nhanes_prevalence": float(y_nh.mean()),
        "nhanes_ext_auc": round(ext_auc, 4),
    }


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "agp_features_numeric.csv", low_memory=False)
    print("Exporting compact, patient-data-free deployment bundle...")

    acid_art = fit_deploy_model(df, "y_acid_reflux", BASE_RAW_ACID, C_val=0.01, split_csv=PROCESSED_DIR / "split_indices_acid_reflux.csv")
    gut2_art = fit_deploy_model(df, "y_gut_burden_ge2", BASE_RAW_GUT, C_val=0.1, split_csv=None)
    nh_recal = compute_nhanes_recalibration(acid_art)

    bundle = {
        "version": "1.0.0",
        "acid_reflux": acid_art,
        "gut_burden_ge2": gut2_art,
        "nhanes_gerd_recal": nh_recal,
    }

    out_path = ARTIFACTS_DIR / "deployment_models.joblib"
    joblib.dump(bundle, out_path, compress=3)

    size_kb = out_path.stat().st_size / 1024.0
    print(f"  [OK] Acid Reflux LR hold-out AUC:       {acid_art['holdout_auc']:.4f} (LinearSHAP verified exact)")
    print(f"  [OK] Severe Gut Burden >=2 hold-out AUC:{gut2_art['holdout_auc']:.4f} (LinearSHAP verified exact)")
    print(f"  [OK] NHANES Clinical GERD zero-shot AUC:{nh_recal['nhanes_ext_auc']:.4f} (recal intercept={nh_recal['intercept']:.3f}, slope={nh_recal['slope']:.3f})")
    print(f"  [OK] Saved {out_path} ({size_kb:.1f} KB — zero raw patient data stored)")


if __name__ == "__main__":
    main()