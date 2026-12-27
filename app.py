from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.special import logit, expit

st.set_page_config(
    page_title="Antibiotic-Associated GI & Acid Reflux Risk Screener",
    page_icon="🩺",
    layout="wide",
)

ARTIFACT_PATH = Path(__file__).parent / "artifacts" / "deployment_models.joblib"

PRETTY_NAMES = {
    "age_years": "Age (years)",
    "bmi": "BMI (kg/m²)",
    "bmi_grade_ord": "BMI Category",
    "sex_female": "Female Sex",
    "alcohol_freq_ord": "Alcohol Frequency",
    "alcohol_drinker": "Alcohol Drinker",
    "smoking_freq_ord": "Smoking Frequency",
    "exercise_freq_ord": "Exercise Frequency",
    "sleep_duration_ord": "Sleep Duration",
    "probiotic_freq_ord": "Probiotic Use Frequency",
    "vegetable_freq_ord": "Vegetable Intake",
    "fruit_freq_ord": "Fruit Intake",
    "whole_grain_freq_ord": "Whole Grain Intake",
    "sugary_sweets_freq_ord": "Sugary Sweets Intake",
    "red_meat_freq_ord": "Red Meat Intake",
    "milk_cheese_freq_ord": "Dairy / Cheese Intake",
    "types_of_plants_ord": "Weekly Plant Diversity",
    "diet_plant_based": "Plant-Based Diet",
    "bm_freq_ord": "Daily Bowel Movements",
    "stool_constipated": "Constipated Stool (Types 1–2)",
    "stool_diarrhea": "Diarrhea Stool (Types 5–7)",
    "diabetes_bin": "Diabetes",
    "autoimmune_bin": "Autoimmune Disease",
    "seasonal_allergies_bin": "Seasonal Allergies",
    "mental_illness_bin": "Mental Illness / Distress",
    "low_fiber_index": "Low-Fiber Diet Index",
    "abx_recency_score": "Antibiotic Recency (0–4)",
    "abx_recent_6m": "Antibiotics ≤ 6 Months",
    "abx_x_probiotic": "Antibiotics × Probiotic",
    "abx_x_low_fiber": "Antibiotics × Low Fiber",
    "abx_x_age": "Antibiotics × Age",
}

ABX_FEATURES = {
    "abx_recency_score",
    "abx_recent_6m",
    "abx_x_probiotic",
    "abx_x_low_fiber",
    "abx_x_age",
}

ABX_OPTIONS = [
    ("No antibiotics in the past year", 0),
    ("Within the past year (6–12 months ago)", 1),
    ("Within the past 6 months", 2),
    ("Within the past month", 3),
    ("Within the past week", 4),
]

FREQ_5 = [
    ("Never", 0),
    ("Rarely (a few times/month or <1/week)", 1),
    ("Occasionally (1–2 times/week)", 2),
    ("Regularly (3–5 times/week)", 3),
    ("Daily", 4),
]

PLANTS_5 = [
    ("Less than 5 plant types/week", 0),
    ("6 to 10 plant types/week", 1),
    ("11 to 20 plant types/week", 2),
    ("21 to 30 plant types/week", 3),
    ("More than 30 plant types/week", 4),
]

SLEEP_5 = [
    ("Less than 5 hours", 0),
    ("5–6 hours", 1),
    ("6–7 hours", 2),
    ("7–8 hours", 3),
    ("8 or more hours", 4),
]

BM_FREQ_6 = [
    ("Less than once/day", 0),
    ("Once/day", 1),
    ("Twice/day", 2),
    ("3 times/day", 3),
    ("4 times/day", 4),
    ("5 or more times/day", 5),
]


@st.cache_resource
def load_bundle():
    if not ARTIFACT_PATH.exists():
        st.error(f"Model bundle not found at `{ARTIFACT_PATH}`. Run `python src/12_export_deployment_bundle.py` first.")
        st.stop()
    return joblib.load(ARTIFACT_PATH)


def build_single_row(inputs: dict, base_cols: list[str], abx_level: int) -> pd.DataFrame:
    row = {c: float(inputs[c]) for c in base_cols}
    d = pd.DataFrame([row])
    d["low_fiber_index"] = 4.0 - d[
        ["vegetable_freq_ord", "fruit_freq_ord", "whole_grain_freq_ord", "types_of_plants_ord"]
    ].mean(axis=1)
    abx = float(abx_level)
    d["abx_recency_score"] = abx
    d["abx_recent_6m"] = 1.0 if abx >= 2.0 else 0.0
    d["abx_x_probiotic"] = abx * d["probiotic_freq_ord"]
    d["abx_x_low_fiber"] = abx * d["low_fiber_index"]
    d["abx_x_age"] = abx * d["age_years"]
    return d


def predict_and_explain(art: dict, inputs: dict, abx_level: int):
    df_row = build_single_row(inputs, art["base_raw_cols"], abx_level)
    X_raw = df_row[art["feature_names"]].to_numpy(dtype=float)
    X_scl = art["scaler"].transform(X_raw)
    prob = float(art["cal_model"].predict_proba(X_scl)[0, 1])

    # Exact interventional LinearSHAP in log-odds units
    coef = art["lr_model"].coef_.ravel()
    shap_vals = coef * (X_scl[0] - art["shap_bg_mean"])
    shap_df = pd.DataFrame({
        "feature": art["feature_names"],
        "label": [PRETTY_NAMES.get(f, f) for f in art["feature_names"]],
        "is_abx": [f in ABX_FEATURES for f in art["feature_names"]],
        "shap_value": shap_vals,
        "abs_shap": np.abs(shap_vals),
    }).sort_values("abs_shap", ascending=False)
    return prob, shap_df


def risk_tier(prob: float, base_prev: float) -> tuple[str, str]:
    ratio = prob / max(base_prev, 1e-4)
    if ratio < 0.85:
        return "Lower than Average", "normal"
    if ratio <= 1.25:
        return "Moderate (Near Cohort Baseline)", "off"
    return "Elevated Risk", "inverse"


def plot_local_shap(shap_df: pd.DataFrame, title: str):
    top = shap_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=160)
    colors = []
    for _, r in top.iterrows():
        if r["is_abx"]:
            colors.append("#C1121F" if r["shap_value"] >= 0 else "#0077B6")
        else:
            colors.append("#E76F51" if r["shap_value"] >= 0 else "#457B9D")

    y_pos = np.arange(len(top))
    ax.barh(y_pos, top["shap_value"], color=colors, height=0.68, edgecolor="white")
    ax.axvline(0, color="#222222", linewidth=1.0)
    ax.set_yticks(y_pos)
    labels = [f"{r['label']}  [ABX]" if r["is_abx"] else r["label"] for _, r in top.iterrows()]
    ax.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_xlabel("SHAP Contribution (Log-Odds Shift; Right = Higher Risk)", fontsize=8.8, fontweight="bold")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_personalized_staircase(acid_art: dict, gut2_art: dict, nh_recal: dict, inputs: dict, current_abx: int):
    levels = [0, 1, 2, 3, 4]
    labels = ["None\n(>1 yr)", "Past\nYear", "Past\n6 Mo", "Past\nMonth", "Past\nWeek"]
    p_acid, p_nh, p_gut = [], [], []
    for lv in levels:
        pa, _ = predict_and_explain(acid_art, inputs, lv)
        pg, _ = predict_and_explain(gut2_art, inputs, lv)
        p_clip = np.clip(pa, 1e-5, 1.0 - 1e-5)
        pn = float(expit(nh_recal["intercept"] + nh_recal["slope"] * logit(p_clip)))
        p_acid.append(pa * 100.0)
        p_nh.append(pn * 100.0)
        p_gut.append(pg * 100.0)

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    ax.plot(levels, p_acid, marker="o", linewidth=2.2, color="#D62828", label="Acid Reflux Risk (AGP Calibrated)")
    ax.plot(levels, p_nh, marker="s", linestyle="--", linewidth=2.0, color="#9B2226", label="Clinical GERD / PPI Risk (NHANES Recalibrated)")
    ax.plot(levels, p_gut, marker="D", linewidth=2.2, color="#2A9D8F", label="Severe Gut-Symptom Burden >=2 (AGP Calibrated)")

    ax.axvline(current_abx, color="#264653", linestyle=":", linewidth=1.6, label="Selected Exposure Level")
    ax.scatter([current_abx], [p_acid[current_abx]], color="#D62828", s=90, zorder=5)
    ax.scatter([current_abx], [p_gut[current_abx]], color="#2A9D8F", s=90, zorder=5)

    ax.set_xticks(levels)
    ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Predicted Risk Probability (%)", fontsize=9, fontweight="bold")
    ax.set_title("Personalized Antibiotic Recency Sensitivity (Counterfactual Staircase)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, loc="upper left", frameon=True)
    plt.tight_layout()
    return fig


def main():
    bundle = load_bundle()
    acid_art = bundle["acid_reflux"]
    gut2_art = bundle["gut_burden_ge2"]
    nh_recal = bundle["nhanes_gerd_recal"]

    st.title("🩺 Explainable Risk Screener: Antibiotic-Associated Acid Reflux & Gut Dysbiosis")
    st.markdown(
        "Non-invasive preliminary risk stratification built on **American Gut Project** questionnaire metadata "
        "(**N = 14,784** unique adults; zero sequencing data) and externally validated on **CDC NHANES 2017–2018** "
        f"(**N = 5,846**; zero-shot Clinical GERD/PPI **AUC = {nh_recal['nhanes_ext_auc']:.4f}**)."
    )

    st.warning(
        "**Research Prototype Disclaimer:** This interactive screening tool is intended solely for academic demonstration "
        "and preliminary non-invasive risk stratification. It is **not** a clinical diagnostic device and does not replace "
        "evaluation by a gastroenterologist or physician."
    )

    # Sidebar Profile Inputs
    st.sidebar.header("Participant Profile Inputs")

    st.sidebar.subheader("1. Antibiotic Exposure (Primary Factor)")
    abx_label = st.sidebar.selectbox(
        "Most recent systemic antibiotic use",
        [x[0] for x in ABX_OPTIONS],
        index=2,
    )
    abx_level = dict(ABX_OPTIONS)[abx_label]

    st.sidebar.subheader("2. Demographics & Anthropometrics")
    age_years = st.sidebar.slider("Age (years)", 18, 80, 48)
    sex_choice = st.sidebar.radio("Biological Sex", ["Female", "Male"], horizontal=True)
    sex_female = 1.0 if sex_choice == "Female" else 0.0

    col_h, col_w = st.sidebar.columns(2)
    height_cm = col_h.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=168.0, step=1.0)
    weight_kg = col_w.number_input("Weight (kg)", min_value=35.0, max_value=200.0, value=72.0, step=0.5)
    bmi = float(np.clip(weight_kg / ((height_cm / 100.0) ** 2), 12.0, 70.0))
    bmi_grade_ord = 0.0 if bmi < 18.5 else (1.0 if bmi < 25.0 else (2.0 if bmi < 30.0 else 3.0))
    bmi_text = ["Underweight", "Normal", "Overweight", "Obese"][int(bmi_grade_ord)]
    st.sidebar.caption(f"Calculated BMI: **{bmi:.1f} kg/m²** ({bmi_text})")

    st.sidebar.subheader("3. Bowel Habits & Comorbidities")
    stool_choice = st.sidebar.selectbox(
        "Typical stool form (Bristol Stool Scale)",
        [
            "Normal formed stool (Types 3–4)",
            "Constipated / hard stool (Types 1–2)",
            "Diarrhea / watery stool (Types 5–7)",
        ],
    )
    stool_constipated = 1.0 if "Constipated" in stool_choice else 0.0
    stool_diarrhea = 1.0 if "Diarrhea" in stool_choice else 0.0
    bm_freq_lbl = st.sidebar.selectbox("Daily bowel movement frequency", [x[0] for x in BM_FREQ_6], index=1)
    bm_freq_ord = float(dict(BM_FREQ_6)[bm_freq_lbl])

    diabetes_bin = float(st.sidebar.checkbox("Diabetes", value=False))
    autoimmune_bin = float(st.sidebar.checkbox("Autoimmune condition", value=False))
    seasonal_allergies_bin = float(st.sidebar.checkbox("Seasonal allergies", value=False))
    mental_illness_bin = float(st.sidebar.checkbox("Mental health condition (e.g., anxiety/depression)", value=False))

    st.sidebar.subheader("4. Lifestyle & Diet")
    probiotic_lbl = st.sidebar.selectbox("Probiotic intake frequency", [x[0] for x in FREQ_5], index=1)
    alcohol_lbl = st.sidebar.selectbox("Alcohol consumption frequency", [x[0] for x in FREQ_5], index=1)
    smoking_lbl = st.sidebar.selectbox("Smoking frequency", [x[0] for x in FREQ_5], index=0)
    exercise_lbl = st.sidebar.selectbox("Exercise frequency", [x[0] for x in FREQ_5], index=2)
    sleep_lbl = st.sidebar.selectbox("Typical sleep duration", [x[0] for x in SLEEP_5], index=3)

    veg_lbl = st.sidebar.selectbox("Vegetable intake", [x[0] for x in FREQ_5], index=3)
    fruit_lbl = st.sidebar.selectbox("Fruit intake", [x[0] for x in FREQ_5], index=2)
    grain_lbl = st.sidebar.selectbox("Whole-grain intake", [x[0] for x in FREQ_5], index=2)
    plants_lbl = st.sidebar.selectbox("Unique plant types per week", [x[0] for x in PLANTS_5], index=2)
    sweets_lbl = st.sidebar.selectbox("Sugary sweets intake", [x[0] for x in FREQ_5], index=2)
    meat_lbl = st.sidebar.selectbox("Red meat intake", [x[0] for x in FREQ_5], index=2)
    dairy_lbl = st.sidebar.selectbox("Milk / cheese intake", [x[0] for x in FREQ_5], index=2)
    diet_plant_based = float(st.sidebar.checkbox("Plant-based diet (Vegetarian / Vegan / Pescatarian)", value=False))

    alcohol_freq_ord = float(dict(FREQ_5)[alcohol_lbl])
    inputs = {
        "age_years": float(age_years),
        "bmi": bmi,
        "bmi_grade_ord": bmi_grade_ord,
        "sex_female": sex_female,
        "alcohol_freq_ord": alcohol_freq_ord,
        "alcohol_drinker": 1.0 if alcohol_freq_ord > 0 else 0.0,
        "smoking_freq_ord": float(dict(FREQ_5)[smoking_lbl]),
        "exercise_freq_ord": float(dict(FREQ_5)[exercise_lbl]),
        "sleep_duration_ord": float(dict(SLEEP_5)[sleep_lbl]),
        "probiotic_freq_ord": float(dict(FREQ_5)[probiotic_lbl]),
        "vegetable_freq_ord": float(dict(FREQ_5)[veg_lbl]),
        "fruit_freq_ord": float(dict(FREQ_5)[fruit_lbl]),
        "whole_grain_freq_ord": float(dict(FREQ_5)[grain_lbl]),
        "sugary_sweets_freq_ord": float(dict(FREQ_5)[sweets_lbl]),
        "red_meat_freq_ord": float(dict(FREQ_5)[meat_lbl]),
        "milk_cheese_freq_ord": float(dict(FREQ_5)[dairy_lbl]),
        "types_of_plants_ord": float(dict(PLANTS_5)[plants_lbl]),
        "diet_plant_based": diet_plant_based,
        "bm_freq_ord": bm_freq_ord,
        "stool_constipated": stool_constipated,
        "stool_diarrhea": stool_diarrhea,
        "diabetes_bin": diabetes_bin,
        "autoimmune_bin": autoimmune_bin,
        "seasonal_allergies_bin": seasonal_allergies_bin,
        "mental_illness_bin": mental_illness_bin,
    }

    # Run predictions + exact LinearSHAP
    p_acid, shap_acid = predict_and_explain(acid_art, inputs, abx_level)
    p_gut2, shap_gut2 = predict_and_explain(gut2_art, inputs, abx_level)
    p_acid_clip = np.clip(p_acid, 1e-5, 1.0 - 1e-5)
    p_nh_gerd = float(expit(nh_recal["intercept"] + nh_recal["slope"] * logit(p_acid_clip)))

    # Top KPI Risk Summary Cards
    c1, c2, c3 = st.columns(3)
    lbl_a, col_a = risk_tier(p_acid, acid_art["train_prevalence"])
    lbl_n, col_n = risk_tier(p_nh_gerd, nh_recal["nhanes_prevalence"])
    lbl_g, col_g = risk_tier(p_gut2, gut2_art["train_prevalence"])

    c1.metric(
        "Acid Reflux Risk (AGP Calibrated)",
        f"{p_acid * 100:.1f}%",
        f"{lbl_a} (Base {acid_art['train_prevalence']*100:.1f}%)",
        delta_color=col_a,
    )
    c2.metric(
        "Clinical GERD / PPI Risk (NHANES Recalibrated)",
        f"{p_nh_gerd * 100:.1f}%",
        f"{lbl_n} (Base {nh_recal['nhanes_prevalence']*100:.1f}%)",
        delta_color=col_n,
    )
    c3.metric(
        "Severe Gut-Symptom Burden >=2 (AGP)",
        f"{p_gut2 * 100:.1f}%",
        f"{lbl_g} (Base {gut2_art['train_prevalence']*100:.1f}%)",
        delta_color=col_g,
    )

    st.divider()

    # Local SHAP Explanations Side-by-Side
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Why This Acid Reflux Risk Score? (Top 10 SHAP Drivers)")
        fig_a = plot_local_shap(shap_acid, "Individual SHAP Attribution — Acid Reflux")
        st.pyplot(fig_a)
        plt.close(fig_a)

    with col_r:
        st.subheader("Why This Severe Gut Burden Risk? (Top 10 SHAP Drivers)")
        fig_g = plot_local_shap(shap_gut2, "Individual SHAP Attribution — Severe Gut Burden (>=2)")
        st.pyplot(fig_g)
        plt.close(fig_g)

    st.divider()

    # Personalized Antibiotic Dose-Response Staircase + Summary Table
    col_p1, col_p2 = st.columns([1.35, 1.0])
    with col_p1:
        st.subheader("Personalized Antibiotic Recency Sensitivity")
        fig_s = plot_personalized_staircase(acid_art, gut2_art, nh_recal, inputs, abx_level)
        st.pyplot(fig_s)
        plt.close(fig_s)

    with col_p2:
        st.subheader("Model Provenance & Validation Benchmarks")
        bench = pd.DataFrame([
            {"Endpoint": "Acid Reflux (AGP Hold-Out, N=4,436)", "AUC-ROC": f"{acid_art['holdout_auc']:.4f}", "Notes": "5x5 Nested CV; Logistic Regression"},
            {"Endpoint": "Severe Gut Burden >=2 (AGP Hold-Out, N=4,115)", "AUC-ROC": f"{gut2_art['holdout_auc']:.4f}", "Notes": "DeLong Abx Ablation p = 0.0269"},
            {"Endpoint": "Clinical GERD/PPI (NHANES Zero-Shot, N=5,846)", "AUC-ROC": f"{nh_recal['nhanes_ext_auc']:.4f}", "Notes": "Frozen Weights + Recalibrated O/E=1.00"},
        ])
        st.dataframe(bench, hide_index=True, use_container_width=True)

        abx_sum_acid = float(shap_acid.loc[shap_acid["is_abx"], "shap_value"].sum())
        abx_sum_gut = float(shap_gut2.loc[shap_gut2["is_abx"], "shap_value"].sum())
        st.info(
            f"**Combined Antibiotic Block SHAP Shift for This Profile:**\n\n"
            f"- Acid Reflux log-odds shift: **`{abx_sum_acid:+.3f}`**\n"
            f"- Severe Gut Burden (>=2) log-odds shift: **`{abx_sum_gut:+.3f}`**\n\n"
            "*(Note: Cross-sectional probiotic associations reflect reverse causality—symptomatic adults take probiotics more often.)*"
        )


if __name__ == "__main__":
    main()