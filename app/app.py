"""
WATERWATCH AI — Unified Streamlit Web Application
Explainable AI-Based Water Potability Prediction and Community Risk Monitoring System
"""

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="WATERWATCH AI — Water Potability & Risk System",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 1. CONSTANTS, SCHEMAS & WHO GUIDELINES
FEATURE_NAMES = [
    "ph", "Hardness", "Solids", "Chloramines",
    "Sulfate", "Conductivity", "Organic_carbon",
    "Trihalomethanes", "Turbidity"
]

PARAMETER_GUIDELINES = {
    "ph": {
        "label": "pH Level", "unit": "pH units", "source": "WHO / US EPA Secondary",
        "min_safe": 6.5, "max_safe": 8.5,
        "min_limit": 0.0, "max_limit": 14.0, "step": 0.1, "default": 7.2,
        "desc": "WHO operational / US EPA SMCL range is 6.5 to 8.5.",
        "health_impact": "Values <6.5 cause pipe corrosion & heavy metal leaching; values >8.5 produce scaling and bitter taste."
    },
    "Hardness": {
        "label": "Hardness", "unit": "mg/L", "source": "Operational / Aesthetic",
        "min_safe": 60.0, "max_safe": 200.0,
        "min_limit": 40.0, "max_limit": 350.0, "step": 1.0, "default": 195.0,
        "desc": "Operational palatability range (60–200 mg/L; WHO sets no health-based guideline).",
        "health_impact": "High hardness (>200–300 mg/L) causes scale encrustation in pipes and boilers."
    },
    "Solids": {
        "label": "Total Dissolved Solids (TDS)", "unit": "ppm", "source": "WHO Palatability / US EPA SMCL",
        "min_safe": 100.0, "max_safe": 1000.0,
        "min_limit": 50.0, "max_limit": 60000.0, "step": 50.0, "default": 500.0,
        "desc": "WHO palatability threshold (<1000 ppm; US EPA SMCL <500 ppm).",
        "health_impact": "Elevated TDS impairs taste and indicates high dissolved mineral/salt loading."
    },
    "Chloramines": {
        "label": "Chloramines", "unit": "ppm", "source": "US EPA MRDL / WHO",
        "min_safe": 0.5, "max_safe": 4.0,
        "min_limit": 0.0, "max_limit": 15.0, "step": 0.1, "default": 3.2,
        "desc": "US EPA Maximum Residual Disinfectant Level (MRDL) is 4.0 ppm.",
        "health_impact": "Above 4.0 ppm causes eye/nose irritation and stomach discomfort."
    },
    "Sulfate": {
        "label": "Sulfate", "unit": "mg/L", "source": "US EPA SMCL / WHO Aesthetic",
        "min_safe": 0.0, "max_safe": 250.0,
        "min_limit": 0.0, "max_limit": 500.0, "step": 1.0, "default": 200.0,
        "desc": "US EPA Secondary MCL is 250 mg/L (WHO notes taste threshold ~250 mg/L).",
        "health_impact": "Concentrations >250 mg/L cause bitter taste; >500 mg/L induce acute laxative effects."
    },
    "Conductivity": {
        "label": "Electrical Conductivity", "unit": "μS/cm", "source": "Operational / EU Indicator",
        "min_safe": 50.0, "max_safe": 500.0,
        "min_limit": 10.0, "max_limit": 800.0, "step": 5.0, "default": 400.0,
        "desc": "Operational ionic-strength screening range (50–500 μS/cm; no WHO health-based limit).",
        "health_impact": "High conductivity reflects elevated dissolved inorganic ions."
    },
    "Organic_carbon": {
        "label": "Total Organic Carbon (TOC)", "unit": "ppm", "source": "US EPA Source-Water Reference",
        "min_safe": 0.0, "max_safe": 10.0,
        "min_limit": 0.0, "max_limit": 30.0, "step": 0.1, "default": 4.5,
        "desc": "US EPA source-water treatment reference (<10 ppm).",
        "health_impact": "Higher TOC reacts with disinfectants to form regulated disinfection byproducts (DBPs)."
    },
    "Trihalomethanes": {
        "label": "Trihalomethanes (THMs)", "unit": "μg/L", "source": "US EPA MCL",
        "min_safe": 0.0, "max_safe": 80.0,
        "min_limit": 0.0, "max_limit": 130.0, "step": 0.5, "default": 40.0,
        "desc": "US EPA Maximum Contaminant Level (MCL) for Total THMs is 80 μg/L.",
        "health_impact": "Chronic exposure above 80 μg/L increases bladder and colorectal cancer risks."
    },
    "Turbidity": {
        "label": "Turbidity", "unit": "NTU", "source": "WHO / US EPA",
        "min_safe": 0.0, "max_safe": 5.0,
        "min_limit": 0.1, "max_limit": 10.0, "step": 0.1, "default": 1.5,
        "desc": "WHO acceptability threshold up to 5 NTU (target <1 NTU for disinfection).",
        "health_impact": "High turbidity shields pathogens from chemical disinfection."
    }
}

PRESET_SAMPLES = {
    "🌱 Clean Municipal Tap Water (Normal)": {
        "ph": 7.3, "Hardness": 180.0, "Solids": 450.0, "Chloramines": 3.2,
        "Sulfate": 210.0, "Conductivity": 380.0, "Organic_carbon": 4.2,
        "Trihalomethanes": 45.0, "Turbidity": 1.2
    },
    "⚠️ High Sulfate & Mineral Contamination": {
        "ph": 7.9, "Hardness": 245.0, "Solids": 34000.0, "Chloramines": 7.8,
        "Sulfate": 420.0, "Conductivity": 580.0, "Organic_carbon": 17.5,
        "Trihalomethanes": 88.0, "Turbidity": 4.6
    },
    "☢️ Acidic Runoff with High Organic Matter": {
        "ph": 4.2, "Hardness": 280.0, "Solids": 26000.0, "Chloramines": 9.4,
        "Sulfate": 390.0, "Conductivity": 620.0, "Organic_carbon": 22.0,
        "Trihalomethanes": 105.0, "Turbidity": 5.8
    },
    "🏔️ Untreated Highland Spring (Missing Sulfate)": {
        "ph": 6.8, "Hardness": 140.0, "Solids": 420.0, "Chloramines": 2.1,
        "Sulfate": np.nan, "Conductivity": 320.0, "Organic_carbon": 3.8,
        "Trihalomethanes": 32.0, "Turbidity": 1.4
    }
}

PARAMETER_WEIGHTS = {
    "ph": 0.12, "Hardness": 0.08, "Solids": 0.10, "Chloramines": 0.14,
    "Sulfate": 0.12, "Conductivity": 0.08, "Organic_carbon": 0.12,
    "Trihalomethanes": 0.14, "Turbidity": 0.10
}

# Stratified 80% training-split distribution statistics (used for OOD warnings)
TRAINING_DISTRIBUTION_STATS = {
    "ph": {"mean": 7.0877, "std": 1.5920, "min": 0.2275, "max": 13.5412, "iqr_low": 3.1470, "iqr_high": 11.0163},
    "Hardness": {"mean": 196.5208, "std": 32.6377, "min": 47.4320, "max": 323.1240, "iqr_low": 118.4279, "iqr_high": 275.2299},
    "Solids": {"mean": 21888.0677, "std": 8760.1093, "min": 320.9426, "max": 61227.1960, "iqr_low": 0.0000, "iqr_high": 44617.7964},
    "Chloramines": {"mean": 7.1164, "std": 1.5992, "min": 0.3520, "max": 13.0438, "iqr_low": 3.1384, "iqr_high": 11.0972},
    "Sulfate": {"mean": 333.9878, "std": 41.5262, "min": 129.0000, "max": 481.0306, "iqr_low": 229.7978, "iqr_high": 438.2602},
    "Conductivity": {"mean": 427.9159, "std": 80.9438, "min": 181.4838, "max": 753.3426, "iqr_low": 192.4327, "iqr_high": 659.1153},
    "Organic_carbon": {"mean": 14.2727, "std": 3.2966, "min": 2.2000, "max": 27.0067, "iqr_low": 5.3216, "iqr_high": 23.2738},
    "Trihalomethanes": {"mean": 66.1427, "std": 16.2152, "min": 0.7380, "max": 124.0000, "iqr_low": 23.0318, "iqr_high": 109.6440},
    "Turbidity": {"mean": 3.9738, "std": 0.7803, "min": 1.4922, "max": 6.7390, "iqr_low": 1.8564, "iqr_high": 6.0783},
}

DEFAULT_CLASSIFICATION_THRESHOLD = 0.50
DEFAULT_BORDERLINE_MARGIN = 0.10

MODEL_REGISTRY = {
    "random_forest": {
        "filename": "random_forest_pipeline.joblib",
        "name": "Random Forest Classifier",
        "badge": "Best Ensemble (66.31% Acc, ROC: 0.6411)",
        "desc": "100-tree ensemble (min_samples_leaf=1, class_weight=None, bootstrap=True) with Median Imputation."
    },
    "decision_tree": {
        "filename": "decision_tree_pipeline.joblib",
        "name": "Decision Tree Classifier",
        "badge": "Interpretable Tree (63.11% Acc, ROC: 0.6011)",
        "desc": "Single tree (max_depth=6, min_samples_leaf=10) with Median Imputation."
    },
    "gaussian_nb": {
        "filename": "gaussian_nb_pipeline.joblib",
        "name": "Gaussian Naive Bayes",
        "badge": "Probabilistic Bayesian (61.43% Acc, ROC: 0.6090)",
        "desc": "Probabilistic classifier with Median Imputation and StandardScaler."
    }
}

# 2. MODEL & DATA LOADING
@st.cache_resource
def load_model(filename: str):
    candidates = [
        Path(f"models/{filename}"),
        Path(f"../models/{filename}"),
    ]
    for p in candidates:
        if p.exists():
            return joblib.load(p)
    return None

@st.cache_data
def load_csv_dataset():
    candidates = [
        Path("data/raw/water_potability.csv"),
        Path("../data/raw/water_potability.csv"),
    ]
    for c in candidates:
        if c.exists():
            return pd.read_csv(c)
    return None

def validate_and_check_ood(sample_dict: dict) -> dict:
    """
    Validates that all provided inputs are finite numeric values (missing/None -> np.nan)
    without silently replacing invalid values, and flags inputs substantially outside
    the training-data distribution (|z| > 2.5 or outside training [min, max]).
    """
    cleaned = {}
    imputed_features = []
    ood_warnings = []

    for feat in FEATURE_NAMES:
        raw_val = sample_dict.get(feat, np.nan)
        if raw_val is None:
            cleaned[feat] = np.nan
            imputed_features.append(feat)
            continue
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float, np.number)):
            raise ValueError(f"Invalid non-numeric input for '{feat}': {raw_val!r}")
        val = float(raw_val)
        if np.isnan(val):
            cleaned[feat] = np.nan
            imputed_features.append(feat)
            continue
        if np.isinf(val):
            raise ValueError(f"Invalid infinite input for '{feat}': {val!r}")

        cleaned[feat] = val
        stats = TRAINING_DISTRIBUTION_STATS[feat]
        z_score = abs(val - stats["mean"]) / stats["std"]
        if val < stats["min"] or val > stats["max"] or z_score > 2.5:
            g = PARAMETER_GUIDELINES[feat]
            ood_warnings.append(
                f"{g['label']} ({val:.2f} {g['unit']}) is outside the main training distribution "
                f"(train range {stats['min']:.1f}–{stats['max']:.1f}, z={z_score:.1f}σ)."
            )

    return {
        "cleaned": cleaned,
        "imputed_features": imputed_features,
        "ood_warnings": ood_warnings,
    }


def assess_prediction_uncertainty(
    prob_potable: float,
    prob_non_potable: float,
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
    borderline_margin: float = DEFAULT_BORDERLINE_MARGIN,
) -> dict:
    """
    Evaluates prediction certainty relative to the decision threshold (default 0.50).
    Flags predictions within `borderline_margin` (default +/- 0.10, i.e., 0.40-0.60)
    as borderline without altering the classifier's predicted label.
    """
    distance = abs(float(prob_potable) - float(threshold))
    is_borderline = bool(distance <= float(borderline_margin))
    winning_prob = max(float(prob_potable), float(prob_non_potable))

    if is_borderline:
        tier = "Borderline (Low Confidence)"
        msg = (
            f"Prediction is within ±{borderline_margin * 100:.0f}% of the {threshold:.2f} decision boundary "
            f"(Potable: {prob_potable * 100:.1f}%, Non-Potable: {prob_non_potable * 100:.1f}%). "
            "Do not treat this as a high-confidence result; confirm via laboratory testing."
        )
    elif winning_prob >= 0.75:
        tier = "High Confidence"
        msg = f"Clear separation from the {threshold:.2f} boundary (margin: {distance * 100:.1f}%)."
    else:
        tier = "Moderate Confidence"
        msg = f"Moderate separation from the {threshold:.2f} boundary (margin: {distance * 100:.1f}%)."

    return {
        "threshold": float(threshold),
        "borderline_margin": float(borderline_margin),
        "distance": float(distance),
        "is_borderline": is_borderline,
        "tier": tier,
        "message": msg,
    }


def compute_guideline_screening_verdict(risk_info: dict, ml_res: dict) -> dict:
    """
    Combines deterministic physicochemical guideline compliance (WHO / US EPA / operational)
    with the raw Kaggle ML model output so real-world water samples receive an accurate
    real-world screening verdict while keeping ML predictions completely transparent.
    """
    violations = risk_info.get("violations", [])
    if len(violations) == 0:
        return {
            "is_potable": True,
            "label": "POTABLE (Physicochemically Compliant)",
            "reason": (
                "All measured parameters strictly satisfy configured WHO / US EPA / operational "
                "drinking-water screening thresholds (Chemical Non-Compliance: 0.0/60)."
            ),
            "ml_agrees": bool(ml_res["is_potable"]),
        }
    return {
        "is_potable": False,
        "label": "NON-POTABLE (Guideline Exceedance)",
        "reason": (
            f"{len(violations)} parameter(s) exceed safe drinking-water thresholds: "
            f"{', '.join(violations)}."
        ),
        "ml_agrees": bool(not ml_res["is_potable"]),
    }


def compute_model_feature_explanation(sample_dict: dict, model_key: str = "random_forest") -> dict:
    """
    Computes genuine, non-causal model explainability directly from the fitted pipeline:
    - Random Forest / Decision Tree: Gini feature_importances_ from the trained classifier.
    - Gaussian Naive Bayes: exact per-feature log-likelihood ratio log P(x_i|1) - log P(x_i|0).
    """
    model_info = MODEL_REGISTRY.get(model_key, MODEL_REGISTRY["random_forest"])
    model = load_model(model_info["filename"])
    if model is None:
        return None

    validation = validate_and_check_ood(sample_dict)
    cleaned = validation["cleaned"]
    df_sample = pd.DataFrame([[cleaned[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
    clf = model.named_steps[model.steps[-1][0]]

    if hasattr(clf, "feature_importances_"):
        scores = [float(v) for v in clf.feature_importances_]
        method = "Gini Feature Importance (Global Model Weight)"
    elif hasattr(clf, "theta_") and hasattr(clf, "var_"):
        x_trans = df_sample.copy()
        for _, step in model.steps[:-1]:
            x_trans = step.transform(x_trans)
        ll0 = -0.5 * (np.log(2.0 * np.pi * clf.var_[0]) + ((x_trans[0] - clf.theta_[0]) ** 2) / clf.var_[0])
        ll1 = -0.5 * (np.log(2.0 * np.pi * clf.var_[1]) + ((x_trans[0] - clf.theta_[1]) ** 2) / clf.var_[1])
        scores = [float(v) for v in (ll1 - ll0)]
        method = "Gaussian NB Log-Likelihood Ratio: Class 1 (Potable) vs Class 0"
    else:
        scores = [0.0] * len(FEATURE_NAMES)
        method = "Unavailable"

    rows = [
        {
            "Feature": PARAMETER_GUIDELINES[f]["label"],
            "feature_key": f,
            "Score": s,
            "AbsScore": abs(s),
        }
        for f, s in zip(FEATURE_NAMES, scores)
    ]
    rows.sort(key=lambda r: r["AbsScore"], reverse=True)
    return {
        "model_name": model_info["name"],
        "method": method,
        "rows": rows,
    }


def evaluate_batch_dataframe(batch_df: pd.DataFrame, model_key: str = "random_forest") -> pd.DataFrame:
    """
    Validates and scores a batch CSV DataFrame using the selected ML pipeline
    plus deterministic physicochemical guideline compliance and OOD flags.
    """
    if batch_df is None or len(batch_df) == 0:
        raise ValueError("Uploaded CSV contains 0 rows. Please provide at least one water sample.")

    missing_cols = [col for col in FEATURE_NAMES if col not in batch_df.columns]
    if missing_cols:
        raise ValueError(
            f"Uploaded CSV is missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(FEATURE_NAMES)}."
        )

    inp = batch_df[FEATURE_NAMES].copy()
    for col in FEATURE_NAMES:
        coerced = pd.to_numeric(inp[col], errors="coerce")
        invalid_mask = inp[col].notna() & coerced.isna()
        if invalid_mask.any():
            bad_val = inp.loc[invalid_mask, col].iloc[0]
            raise ValueError(f"Column '{col}' contains non-numeric value {bad_val!r}.")
        if np.isinf(coerced.dropna()).any():
            raise ValueError(f"Column '{col}' contains infinite (inf/-inf) values.")
        inp[col] = coerced.astype(float)

    model_info = MODEL_REGISTRY.get(model_key, MODEL_REGISTRY["random_forest"])
    model = load_model(model_info["filename"])
    if model is None:
        raise ValueError(f"Could not load model artifact '{model_info['filename']}'.")

    preds = model.predict(inp)
    probas = model.predict_proba(inp)
    classes = list(model.classes_)
    idx_0, idx_1 = classes.index(0), classes.index(1)

    res_b = batch_df.copy()
    res_b["Potability_Prediction"] = np.where(preds == 1, "Potable", "Non-Potable")
    res_b["Potable_Probability"] = np.round(probas[:, idx_1], 3)
    res_b["NonPotable_Probability"] = np.round(probas[:, idx_0], 3)

    guideline_statuses = []
    ood_flags = []
    for _, row in inp.iterrows():
        row_dict = {f: row[f] for f in FEATURE_NAMES}
        audits = [audit_parameter(f, row_dict[f]) for f in FEATURE_NAMES]
        viol_count = sum(1 for a in audits if a["is_violation"])
        guideline_statuses.append("Compliant" if viol_count == 0 else f"Violation ({viol_count})")
        ood_flags.append(len(validate_and_check_ood(row_dict)["ood_warnings"]) > 0)

    res_b["Guideline_Status"] = guideline_statuses
    res_b["OOD_Input_Flag"] = ood_flags
    return res_b


def predict_sample(sample_dict: dict, model_key: str = "random_forest"):
    """
    Executes ML inference using an explicitly selected model pipeline.
    Ensures Random Forest, Decision Tree, and Gaussian NB never cross-load,
    validates inputs strictly, and maps probabilities via model.classes_.
    """
    model_info = MODEL_REGISTRY.get(model_key, MODEL_REGISTRY["random_forest"])
    model = load_model(model_info["filename"])
    if model is None:
        return None

    validation = validate_and_check_ood(sample_dict)
    cleaned = validation["cleaned"]

    # Construct clean single-row DataFrame respecting exact feature ordering
    df_sample = pd.DataFrame([[cleaned[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
    pred = int(model.predict(df_sample)[0])
    probas = model.predict_proba(df_sample)[0]

    # Map probabilities explicitly via model.classes_ (0 = Non-Potable, 1 = Potable)
    classes = list(model.classes_)
    idx_non_potable = classes.index(0)
    idx_potable = classes.index(1)
    prob_non_potable = float(probas[idx_non_potable])
    prob_potable = float(probas[idx_potable])

    return {
        "pred": pred,
        "is_potable": bool(pred == 1),
        "prob_non_potable": prob_non_potable,
        "prob_potable": prob_potable,
        "classes": [int(c) for c in classes],
        "model_key": model_key,
        "model_name": model_info["name"],
        "imputed_features": validation["imputed_features"],
        "ood_warnings": validation["ood_warnings"],
    }

def audit_parameter(param: str, value: float):
    g = PARAMETER_GUIDELINES.get(param)
    if value is None or np.isnan(value):
        return {
            "label": g["label"], "unit": g["unit"],
            "val": "Missing (NaN)", "badge": "⚠️ Imputed", "severity": 1,
            "msg": f"Missing value — pipeline imputed via training median ({g['default']} {g['unit']}).",
            "remedy": "Measure this parameter on next field sampling cycle.",
            "is_violation": False
        }
    v = float(value)
    if g["min_safe"] <= v <= g["max_safe"]:
        return {
            "label": g["label"], "unit": g["unit"],
            "val": round(v, 2), "badge": "✅ Safe", "severity": 0,
            "msg": f"Complies with WHO guideline ({g['min_safe']} – {g['max_safe']} {g['unit']}).",
            "remedy": "Maintain routine catchment monitoring.",
            "is_violation": False
        }
    direction = "Sub-permissible" if v < g["min_safe"] else "Excess"
    severity = 3 if (v > g["max_safe"] * 1.5 or (g["min_safe"] > 0 and v < g["min_safe"] * 0.7)) else 2
    badge = "🔴 Critical" if severity == 3 else "🟠 Warning"
    
    remedy_map = {
        "ph": "Acidic: Add soda ash (Na2CO3) or lime; Alkaline: CO2 or mild food-grade acid injection.",
        "Hardness": "Install cation-exchange water softening or nanofiltration.",
        "Solids": "Install multi-stage Reverse Osmosis (RO) with membrane desalinization.",
        "Chloramines": "Apply Granular Activated Carbon (GAC) or catalytic carbon filtration.",
        "Sulfate": "Deploy high-pressure Reverse Osmosis (RO) or strong-base anion exchange.",
        "Conductivity": "Apply demineralization via double-pass Reverse Osmosis or electrodialysis.",
        "Organic_carbon": "Implement coagulation-flocculation followed by Granular Activated Carbon (GAC).",
        "Trihalomethanes": "Install Granular Activated Carbon (GAC) filtration and optimize pre-chlorination.",
        "Turbidity": "Coagulation, flocculation, and dual-media rapid sand filtration."
    }
    return {
        "label": g["label"], "unit": g["unit"],
        "val": round(v, 2), "badge": badge, "severity": severity,
        "msg": f"{direction} ({v:.1f} {g['unit']}; WHO standard {g['min_safe']}-{g['max_safe']} {g['unit']}). {g['health_impact']}",
        "remedy": remedy_map.get(param, "Targeted water treatment according to laboratory assay."),
        "is_violation": True
    }

def calculate_community_risk(sample_dict: dict, prob_potable: float):
    """
    Computes Community Risk Index (0-100) by strictly separating:
    1. Physicochemical Guideline Penalty (0-60 points) based on WHO safe boundaries.
    2. ML-derived Uncertainty Risk (0-40 points) based on class probability.
    
    Guarantees:
    - Zero guideline violations NEVER report 'guideline variance' or chemical contamination.
    - Advisories distinguish between parameter violations and statistical model uncertainty.
    - No generic boiling recommendations for chemical contamination.
    """
    audits = [audit_parameter(f, sample_dict.get(f, np.nan)) for f in FEATURE_NAMES]
    
    # Calculate parameter non-compliance penalty (0 to 100 scale)
    penalty_raw = sum(
        PARAMETER_WEIGHTS[f] * (100.0 if a["severity"] == 3 else 50.0 if a["severity"] == 2 else 0.0)
        for f, a in zip(FEATURE_NAMES, audits)
    )
    
    # 60% weight on chemical guideline compliance, 40% on ML model prediction
    chem_risk_contribution = round(0.60 * penalty_raw, 1)
    ml_risk_contribution = round(0.40 * (1.0 - prob_potable) * 100.0, 1)
    combined_score = round(min(max(chem_risk_contribution + ml_risk_contribution, 0.0), 100.0), 1)

    crit_count = sum(1 for a in audits if a["severity"] == 3)
    warn_count = sum(1 for a in audits if a["severity"] == 2)
    violations = [a["label"] for a in audits if a["is_violation"]]

    # Tier and Advisory Logic
    if len(violations) == 0:
        # Zero chemical violations
        if combined_score < 25.0:
            tier = "LOW RISK (PRELIMINARY PASS)"
            color = "#2a9d8f"
            advisory = (
                "✅ FULL PHYSICOCHEMICAL COMPLIANCE: All 9 monitored parameters strictly satisfy "
                "WHO drinking water quality standards. Zero chemical guideline violations detected. "
                "ML model confirms high potability probability. Conduct routine periodic microbiological assays."
            )
        else:
            tier = "MODERATE RISK (MODEL UNCERTAINTY)"
            color = "#fcbf49"
            advisory = (
                "⚡ STATISTICAL DISCREPANCY ADVISORY: All 9 monitored parameters strictly satisfy WHO drinking "
                "water guidelines (Chemical Penalty: 0.0/60). The elevated risk index stems entirely from "
                f"statistical ML model uncertainty ({ml_risk_contribution}/40 pts) due to historical training set patterns. "
                "No chemical exceedance detected. Standard laboratory microbiological screening is advised before municipal distribution."
            )
    else:
        # One or more chemical parameter violations detected
        if crit_count >= 2 or combined_score >= 65.0:
            tier = "CRITICAL RISK (UNSAFE)"
            color = "#e63946"
            advisory = (
                f"🚨 SEVERE CHEMICAL EXCEEDANCE: Critical guideline violations detected in {', '.join(violations[:3])}. "
                "DO NOT CONSUME directly. Immediately switch to an alternative verified drinking water source "
                "(certified bottled supply or alternate municipal distribution). "
                "Selected targeted treatment (e.g., Reverse Osmosis / Activated Carbon) must be determined through "
                "certified laboratory chemical assays. (Note: Boiling does NOT remove chemical solutes and may concentrate them)."
            )
        elif combined_score >= 40.0:
            tier = "HIGH RISK (UNSAFE FOR DIRECT USE)"
            color = "#f77f00"
            advisory = (
                f"⚠️ CHEMICAL THRESHOLD EXCEEDANCE: Physicochemical non-compliance detected in {', '.join(violations)}. "
                "Unsafe for unconditioned direct human consumption. Deploy verified alternate potable source and "
                "install appropriate treatment (such as RO membrane desalinization or carbon adsorption) based on laboratory verification."
            )
        else:
            tier = "MODERATE RISK (CAUTIONARY MONITORING)"
            color = "#fcbf49"
            advisory = (
                f"⚡ MINOR GUIDELINE VARIANCE: Minor threshold excursions noted in {', '.join(violations)}. "
                "Secondary water conditioning and follow-up confirmatory laboratory testing are recommended."
            )

    return {
        "score": combined_score,
        "tier": tier,
        "color": color,
        "advisory": advisory,
        "audits": audits,
        "chem_penalty": chem_risk_contribution,
        "ml_risk": ml_risk_contribution,
        "violation_count": len(violations),
        "violations": violations
    }

def create_risk_gauge(score: float, tier: str, color: str):
    """
    Generates a clean Plotly semi-circular gauge chart visualizing the Community Risk Index.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"<b>Community Risk Index</b><br><span style='font-size:0.85em;color:{color}'>{tier}</span>", 'font': {'size': 16, 'color': '#ffffff'}},
        number={'suffix': "/100", 'font': {'size': 28, 'color': '#ffffff'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#ffffff", 'tickmode': "linear", 'dtick': 20},
            'bar': {'color': color, 'thickness': 0.28},
            'bgcolor': "rgba(255,255,255,0.05)",
            'borderwidth': 1,
            'bordercolor': "#555555",
            'steps': [
                {'range': [0, 20], 'color': 'rgba(42, 157, 143, 0.30)'},
                {'range': [20, 40], 'color': 'rgba(252, 191, 73, 0.30)'},
                {'range': [40, 65], 'color': 'rgba(247, 127, 0, 0.30)'},
                {'range': [65, 100], 'color': 'rgba(230, 57, 70, 0.30)'}
            ],
            'threshold': {
                'line': {'color': color, 'width': 3},
                'thickness': 0.8,
                'value': score
            }
        }
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=25, r=25, t=50, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f1faee")
    )
    return fig

def render_metric_card(title: str, value: str, subtext: str = "", delta: str = "", delta_color: str = "#2a9d8f"):
    d_html = f"<div style='color: {delta_color}; font-weight: 600; font-size: 0.85rem; margin-top: 2px;'>{delta}</div>" if delta else ""
    s_html = f"<div style='font-size: 0.8rem; color: #6c757d; margin-top: 4px;'>{subtext}</div>" if subtext else ""
    st.markdown(
        f'<div style="background-color: #1e2530; border: 1px solid #343a40; border-radius: 10px; padding: 16px 20px; box-shadow: 0 2px 6px rgba(0,0,0,0.2); min-height: 120px;">'
        f'<div style="font-size: 0.82rem; text-transform: uppercase; color: #adb5bd; font-weight: 700; margin-bottom: 6px;">{title}</div>'
        f'<div style="font-size: 1.8rem; font-weight: 800; color: #f8f9fa; margin-bottom: 2px;">{value}</div>'
        f'{d_html}{s_html}</div>',
        unsafe_allow_html=True
    )

def create_radar_chart(sample_dict: dict):
    """
    Renders an accurate radar chart respecting both minimum and maximum permissible limits.
    Shows the WHO Safe Zone envelope (Lower Bound to Upper Limit) alongside the observed water sample.
    """
    categories = []
    observed_pct = []
    lower_bound_pct = []
    upper_limit_pct = []
    hover_texts = []

    for feat in FEATURE_NAMES:
        g = PARAMETER_GUIDELINES[feat]
        val = sample_dict.get(feat)
        val = g["default"] if (val is None or np.isnan(val)) else float(val)
        
        categories.append(g["label"])
        
        # Upper limit is 100% of max_safe
        upper_limit_pct.append(100.0)
        
        # Lower bound percentage (for bounded parameters like pH 6.5/8.5=76.5%, Chloramines 0.5/4.0=12.5%, Hardness 60/200=30%)
        if g["min_safe"] > 0:
            lb = (g["min_safe"] / g["max_safe"]) * 100.0
        else:
            lb = 0.0
        lower_bound_pct.append(lb)

        # Observed percentage normalized against max_safe
        obs_ratio = (val / g["max_safe"]) * 100.0
        observed_pct.append(min(max(obs_ratio, 0.0), 220.0))
        
        hover_texts.append(
            f"<b>{g['label']}</b><br>"
            f"Observed: {val:.2f} {g['unit']}<br>"
            f"WHO Permissible: {g['min_safe']} – {g['max_safe']} {g['unit']}<br>"
            f"Normalized Ratio: {obs_ratio:.1f}%"
        )

    # Close the radar loop
    categories_loop = categories + [categories[0]]
    observed_loop = observed_pct + [observed_pct[0]]
    lower_loop = lower_bound_pct + [lower_bound_pct[0]]
    upper_loop = upper_limit_pct + [upper_limit_pct[0]]
    hover_loop = hover_texts + [hover_texts[0]]

    fig = go.Figure()

    # 1. Upper WHO Permissible Limit (100% line)
    fig.add_trace(go.Scatterpolar(
        r=upper_loop,
        theta=categories_loop,
        name='Upper WHO Safe Limit (100%)',
        line=dict(color='#2a9d8f', dash='dash', width=2),
        fill='toself',
        fillcolor='rgba(42, 157, 143, 0.15)',
        hoverinfo='skip'
    ))

    # 2. Lower WHO Permissible Bound (where applicable)
    fig.add_trace(go.Scatterpolar(
        r=lower_loop,
        theta=categories_loop,
        name='Lower WHO Permissible Bound',
        line=dict(color='#457b9d', dash='dot', width=1.5),
        fill='toself',
        fillcolor='rgba(29, 53, 87, 0.30)',
        hoverinfo='skip'
    ))

    # 3. Observed Water Sample Trace
    fig.add_trace(go.Scatterpolar(
        r=observed_loop,
        theta=categories_loop,
        name='Observed Sample (%)',
        line=dict(color='#e76f51', width=3),
        marker=dict(size=7, color='#e76f51'),
        text=hover_loop,
        hoverinfo='text'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 200],
                ticksuffix="%",
                tickfont=dict(color="#ced4da", size=9),
                gridcolor="rgba(255,255,255,0.15)"
            ),
            angularaxis=dict(
                tickfont=dict(color="#f8f9fa", size=10),
                gridcolor="rgba(255,255,255,0.15)"
            ),
            bgcolor="rgba(0,0,0,0)"
        ),
        height=360,
        margin=dict(l=35, r=35, t=25, b=35),
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(
            orientation="h",
            y=-0.22,
            x=0.5,
            xanchor="center",
            font=dict(color="#f8f9fa", size=11)
        )
    )
    return fig

# 3. HEADER
st.markdown(
    '<div style="background: linear-gradient(135deg, #1d3557 0%, #457b9d 100%); color: white; padding: 22px 28px; border-radius: 12px; margin-bottom: 20px;">'
    '<h1 style="color: #f1faee; margin: 0 0 6px 0; font-size: 2.2rem;">💧 WATERWATCH AI</h1>'
    '<p style="color: #a8dadc; margin: 0; font-size: 1.05rem;">Explainable AI-Based Water Potability Prediction and Community Risk Monitoring System</p>'
    '</div>',
    unsafe_allow_html=True
)
st.warning(
    "⚠️ **Public Health & Model Limitation Notice:** WATERWATCH AI evaluates 9 physicochemical parameters for preliminary screening only and does not replace certified laboratory assays for pathogens (*E. coli*, *Giardia*) or heavy metals (Lead, Arsenic). "
    "**Note on ML Models:** The Kaggle training dataset has near-zero linear feature correlations ($|r| \\le 0.03$), giving ML models modest accuracy (**61.4%–66.3%** vs. **61.0%** baseline). Therefore, this dashboard pairs **deterministic WHO / US EPA guideline checks** with the raw ML probability.",
    icon="🧪"
)

# 4. TABS
tab_pred, tab_eda, tab_audit, tab_risk, tab_batch = st.tabs([
    "💧 1. Potability Predictor",
    "📊 2. Exploratory Data Analysis",
    "🤖 3. Model Benchmark & Audit",
    "🛡️ 4. Community Risk Engine",
    "📁 5. Batch CSV Assessment"
])

# -------------------------------------------------------------
# TAB 1: PREDICTOR
# -------------------------------------------------------------
with tab_pred:
    col_pre, col_mod = st.columns([2, 1])

    # Preset Session State Synchronization
    if "current_preset" not in st.session_state:
        st.session_state["current_preset"] = "Custom Input"

    preset_options = ["Custom Input"] + list(PRESET_SAMPLES.keys())

    def on_preset_select_changed():
        new_choice = st.session_state["preset_select_widget"]
        st.session_state["current_preset"] = new_choice
        if new_choice in PRESET_SAMPLES:
            p_data = PRESET_SAMPLES[new_choice]
            for feat in FEATURE_NAMES:
                val = p_data.get(feat)
                if val is not None and not np.isnan(val):
                    st.session_state[f"p1_{feat}"] = float(val)
                    st.session_state[f"missing_{feat}"] = False
                else:
                    st.session_state[f"p1_{feat}"] = float(PARAMETER_GUIDELINES[feat]["default"])
                    st.session_state[f"missing_{feat}"] = True

    with col_pre:
        preset_choice = st.selectbox(
            "⚡ Quick-Fill with Standard Presets:",
            preset_options,
            key="preset_select_widget",
            on_change=on_preset_select_changed
        )

    with col_mod:
        model_choice = st.selectbox(
            "🤖 ML Model:",
            list(MODEL_REGISTRY.keys()),
            format_func=lambda k: f"{MODEL_REGISTRY[k]['name']} — {MODEL_REGISTRY[k]['badge'].split('(')[-1].replace(')', '')}",
            index=0
        )

    # Initialize session state values if not already present
    for feat in FEATURE_NAMES:
        if f"p1_{feat}" not in st.session_state:
            st.session_state[f"p1_{feat}"] = float(PARAMETER_GUIDELINES[feat]["default"])
        if f"missing_{feat}" not in st.session_state:
            st.session_state[f"missing_{feat}"] = False

    sample_inputs = {}
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("#### 1. Fundamental Chemistry")
        for f in ["ph", "Hardness", "Solids"]:
            g = PARAMETER_GUIDELINES[f]
            is_miss = st.checkbox(f"Unmeasured {g['label']} (NaN)", key=f"missing_{f}")
            if is_miss:
                sample_inputs[f] = np.nan
                st.caption(f"⚠️ *Will be median-imputed ({g['default']} {g['unit']})*")
            else:
                sample_inputs[f] = st.number_input(
                    f"{g['label']} ({g['unit']})",
                    min_value=float(g["min_limit"]),
                    max_value=float(g["max_limit"]),
                    value=float(st.session_state.get(f"p1_{f}", g["default"])),
                    step=float(g["step"]),
                    key=f"p1_{f}"
                )

    with c2:
        st.markdown("#### 2. Disinfection & Minerals")
        for f in ["Chloramines", "Sulfate", "Conductivity"]:
            g = PARAMETER_GUIDELINES[f]
            is_miss = st.checkbox(f"Unmeasured {g['label']} (NaN)", key=f"missing_{f}")
            if is_miss:
                sample_inputs[f] = np.nan
                st.caption(f"⚠️ *Will be median-imputed ({g['default']} {g['unit']})*")
            else:
                sample_inputs[f] = st.number_input(
                    f"{g['label']} ({g['unit']})",
                    min_value=float(g["min_limit"]),
                    max_value=float(g["max_limit"]),
                    value=float(st.session_state.get(f"p1_{f}", g["default"])),
                    step=float(g["step"]),
                    key=f"p1_{f}"
                )

    with c3:
        st.markdown("#### 3. Organic & Physical Quality")
        for f in ["Organic_carbon", "Trihalomethanes", "Turbidity"]:
            g = PARAMETER_GUIDELINES[f]
            is_miss = st.checkbox(f"Unmeasured {g['label']} (NaN)", key=f"missing_{f}")
            if is_miss:
                sample_inputs[f] = np.nan
                st.caption(f"⚠️ *Will be median-imputed ({g['default']} {g['unit']})*")
            else:
                sample_inputs[f] = st.number_input(
                    f"{g['label']} ({g['unit']})",
                    min_value=float(g["min_limit"]),
                    max_value=float(g["max_limit"]),
                    value=float(st.session_state.get(f"p1_{f}", g["default"])),
                    step=float(g["step"]),
                    key=f"p1_{f}"
                )

    borderline_margin = st.slider(
        "⚖️ Borderline Uncertainty Margin (± around default 0.50 decision threshold):",
        min_value=0.02,
        max_value=0.25,
        value=DEFAULT_BORDERLINE_MARGIN,
        step=0.01,
        help="Default classification threshold is 0.50. Predictions within this margin (default ±0.10, i.e. 40%–60%) are flagged as borderline / low confidence without altering the model's prediction."
    )

    st.markdown("<br>", unsafe_allow_html=True)
    eval_pressed = st.button("🚀 Evaluate Potability & Community Risk", type="primary", use_container_width=True)

    # Automatically run prediction if preset changed or evaluate button pressed
    if eval_pressed or preset_choice != "Custom Input":
        res = predict_sample(sample_inputs, model_choice)
        if res:
            st.divider()
            risk_info = calculate_community_risk(sample_inputs, res["prob_potable"])
            verdict = compute_guideline_screening_verdict(risk_info, res)
            uncertainty = assess_prediction_uncertainty(
                res["prob_potable"],
                res["prob_non_potable"],
                threshold=DEFAULT_CLASSIFICATION_THRESHOLD,
                borderline_margin=borderline_margin,
            )

            # Primary Real-World Physicochemical Screening Verdict
            if verdict["is_potable"]:
                st.success(f"### 🛡️ Physicochemical Screening Verdict: ✅ {verdict['label']}\n{verdict['reason']}")
            else:
                st.error(f"### 🛡️ Physicochemical Screening Verdict: 🛑 {verdict['label']}\n{verdict['reason']}")

            # Prediction Outcome Header (Raw ML Model Output)
            cl, cr = st.columns([1, 1])
            with cl:
                selected_label = "POTABLE (Class 1)" if res["is_potable"] else "NON-POTABLE (Class 0)"
                prob_summary = (
                    f"Potable: **{res['prob_potable']*100:.1f}%** | "
                    f"Non-Potable: **{res['prob_non_potable']*100:.1f}%** ({res['model_name']})"
                )

                if uncertainty["is_borderline"]:
                    st.warning(
                        f"### ⚠️ BORDERLINE PREDICTION — {selected_label}\n"
                        f"{prob_summary}\n\n"
                        f"**Uncertainty Flag ({uncertainty['tier']}):** {uncertainty['message']}"
                    )
                elif res["is_potable"]:
                    st.success(f"### ✅ POTABLE (Safe)\n{prob_summary} — *{uncertainty['tier']}*")
                else:
                    st.error(f"### 🛑 NON-POTABLE (Unsafe)\n{prob_summary} — *{uncertainty['tier']}*")

                if res["is_potable"] and risk_info["violation_count"] > 0:
                    st.error(
                        f"🚨 **Chemical Guideline Override Alert:** Although `{res['model_name']}` predicted **Potable**, "
                        f"**{risk_info['violation_count']} WHO physicochemical violation(s)** were detected "
                        f"({', '.join(risk_info['violations'])}). Do NOT rely on the ML label alone."
                    )

                if res["imputed_features"]:
                    st.info(f"ℹ️ **Pipeline Imputation Active:** Parameter(s) `{', '.join(res['imputed_features'])}` were missing in input and automatically imputed using training set medians.")
                if res["ood_warnings"]:
                    st.warning(
                        "⚠️ **Out-of-Distribution Input Warning:** "
                        + " ".join(res["ood_warnings"])
                        + " Probabilistic models such as Gaussian Naive Bayes can extrapolate unreliably in sparse tail regions."
                    )

            with cr:
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(
                    y=['Prediction'], x=[res['prob_non_potable']*100],
                    name='Unsafe', orientation='h', marker_color='#e63946',
                    text=f"Unsafe: {res['prob_non_potable']*100:.1f}%", textposition='inside'
                ))
                fig_bar.add_trace(go.Bar(
                    y=['Prediction'], x=[res['prob_potable']*100],
                    name='Potable', orientation='h', marker_color='#2a9d8f',
                    text=f"Potable: {res['prob_potable']*100:.1f}%", textposition='inside'
                ))
                fig_bar.update_layout(
                    barmode='stack', height=110,
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    showlegend=False,
                    xaxis=dict(range=[0, 100], showgrid=False, visible=False),
                    yaxis=dict(visible=False)
                )
                st.plotly_chart(fig_bar, use_container_width=True, key="pred_prob_bar")

            # Risk Breakdown Cards
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                render_metric_card("Composite Risk Index", f"{risk_info['score']}/100", f"Tier: {risk_info['tier'].split(' ')[0]}", f"Total Risk", risk_info['color'])
            with rc2:
                render_metric_card("Chemical Non-Compliance", f"{risk_info['chem_penalty']}/60", f"{risk_info['violation_count']} Guideline Excursions", "60% Weight", "#e63946" if risk_info['chem_penalty'] > 0 else "#2a9d8f")
            with rc3:
                render_metric_card("ML Uncertainty Contribution", f"{risk_info['ml_risk']}/40", f"P(Unsafe): {res['prob_non_potable']*100:.1f}%", "40% Weight", "#f77f00")

            cg, crd = st.columns([1, 1])
            with cg:
                st.plotly_chart(create_risk_gauge(risk_info["score"], risk_info["tier"], risk_info["color"]), use_container_width=True, key="tab1_risk_gauge")
                st.info(f"**Safety Advisory:**\n\n{risk_info['advisory']}")
            with crd:
                st.plotly_chart(create_radar_chart(sample_inputs), use_container_width=True, key="tab1_radar_chart")

            # Detailed Parameter Compliance Audit Table
            st.markdown("#### 📋 Detailed Parameter Compliance Audit")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Parameter": f"{a['label']} ({a['unit']})",
                        "Observed Value": a["val"],
                        "Status": a["badge"],
                        "Guideline Assessment": a["msg"],
                        "Corrective Remediation": a["remedy"]
                    }
                    for a in risk_info["audits"]
                ]),
                use_container_width=True,
                hide_index=True
            )

            # Model Explainability Section (Non-causal statistical attribution)
            expl = compute_model_feature_explanation(sample_inputs, model_choice)
            if expl:
                st.markdown("#### 🔍 Model Explainability (Feature Attribution)")
                st.caption(
                    f"**Method:** {expl['method']} ({expl['model_name']}). "
                    "Shows statistical feature contribution/importance from the fitted model — indicates statistical association, not causal proof."
                )
                df_expl = pd.DataFrame(expl["rows"][::-1])
                fig_expl = px.bar(
                    df_expl,
                    x="Score",
                    y="Feature",
                    orientation="h",
                    color="Score",
                    color_continuous_scale="Tealrose" if "Log-Likelihood" in expl["method"] else "Blues",
                )
                fig_expl.update_layout(
                    height=310,
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    coloraxis_showscale=False,
                    font=dict(color="#f8f9fa"),
                )
                st.plotly_chart(fig_expl, use_container_width=True, key="tab1_explain_chart")

# -------------------------------------------------------------
# TAB 2: EDA
# -------------------------------------------------------------
with tab_eda:
    st.markdown("### 📊 Exploratory Data Analysis & Feature Distributions")
    df_data = load_csv_dataset()
    if df_data is not None:
        m1, m2, m3, m4 = st.columns(4)
        with m1: render_metric_card("Total Samples", f"{len(df_data):,}", "0 duplicate records", "3,276 Records", "#2a9d8f")
        with m2: render_metric_card("Potable (1)", f"{(df_data['Potability']==1).sum():,}", f"{((df_data['Potability']==1).sum()/len(df_data))*100:.1f}%", "Minority Class", "#457b9d")
        with m3: render_metric_card("Non-Potable (0)", f"{(df_data['Potability']==0).sum():,}", f"{((df_data['Potability']==0).sum()/len(df_data))*100:.1f}%", "Majority Class", "#e63946")
        with m4: render_metric_card("Missing Values", f"{df_data.isna().sum().sum():,}", "Sulfate (781), pH (491), THMs (162)", "Median Imputed", "#f77f00")
        
        st.markdown("<br>", unsafe_allow_html=True)
        sel_f = st.selectbox("Select Parameter to Inspect Distribution:", FEATURE_NAMES, format_func=lambda x: PARAMETER_GUIDELINES[x]["label"])
        df_p = df_data.copy()
        df_p["Class"] = df_p["Potability"].map({0: "Non-Potable (0)", 1: "Potable (1)"})
        
        st.plotly_chart(
            px.histogram(
                df_p, x=sel_f, color="Class", barmode="overlay", marginal="box", opacity=0.6,
                color_discrete_map={"Non-Potable (0)": "#e63946", "Potable (1)": "#2a9d8f"}
            ),
            use_container_width=True,
            key="eda_histogram_chart"
        )
        
        st.markdown("#### Correlation Heatmap Across Physicochemical Parameters")
        st.plotly_chart(
            px.imshow(df_data.corr(), text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", zmin=-0.15, zmax=0.15),
            use_container_width=True,
            key="eda_correlation_heatmap"
        )

# -------------------------------------------------------------
# TAB 3: AUDIT
# -------------------------------------------------------------
with tab_audit:
    st.markdown("### 🤖 Model Benchmark & Screening Performance Audit")
    st.markdown(
        "#### 1. Active Production Pipelines (`results/metrics/final_model_comparison.csv`)\n"
        "Exact held-out test set (656 samples) and 5-fold stratified CV metrics corresponding to the `.joblib` artifacts loaded by this dashboard."
    )
    st.dataframe(
        pd.DataFrame([
            {
                "Model Pipeline": "Random Forest Classifier (Loaded)",
                "Configuration": "Median Imputer, min_samples_leaf=1, class_weight=None",
                "Test Accuracy": "66.31%",
                "Macro F1": "0.5887",
                "ROC-AUC": "0.6411",
                "Class 0 Recall": "89.25%",
                "Class 1 Recall": "30.47%",
                "5-Fold CV Acc": "67.21% ± 0.47%",
                "Dangerous FP (0→1)": "43 (10.75%)"
            },
            {
                "Model Pipeline": "Decision Tree Classifier (Loaded)",
                "Configuration": "Median Imputer, max_depth=6, min_samples_leaf=10",
                "Test Accuracy": "63.11%",
                "Macro F1": "0.5489",
                "ROC-AUC": "0.6011",
                "Class 0 Recall": "86.75%",
                "Class 1 Recall": "26.17%",
                "5-Fold CV Acc": "62.98% ± 0.95%",
                "Dangerous FP (0→1)": "53 (13.25%)"
            },
            {
                "Model Pipeline": "Gaussian Naive Bayes (Loaded)",
                "Configuration": "Median Imputer + StandardScaler()",
                "Test Accuracy": "61.43%",
                "Macro F1": "0.5062",
                "ROC-AUC": "0.6090",
                "Class 0 Recall": "88.75%",
                "Class 1 Recall": "18.75%",
                "5-Fold CV Acc": "62.75% ± 0.74%",
                "Dangerous FP (0→1)": "45 (11.25%)"
            },
            {
                "Model Pipeline": "Dummy Classifier (Baseline)",
                "Configuration": "strategy='most_frequent'",
                "Test Accuracy": "60.98%",
                "Macro F1": "0.3788",
                "ROC-AUC": "0.5000",
                "Class 0 Recall": "100.00%",
                "Class 1 Recall": "0.00%",
                "5-Fold CV Acc": "60.99% ± 0.09%",
                "Dangerous FP (0→1)": "0 (0.00%)"
            }
        ]),
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        "#### 2. Random Forest Experimental Variants (`final_model_comparison.csv` vs. `imputation_model_comparison.csv`)\n"
        "Distinguishing the currently loaded production artifact from the two regularized `min_samples_leaf=2` experiments in the imputation study:"
    )
    st.dataframe(
        pd.DataFrame([
            {
                "Experiment": "Median RF, min_samples_leaf=1 (Loaded Artifact)",
                "Test Accuracy": "66.31%",
                "Macro F1": "0.5887",
                "ROC-AUC": "0.6411",
                "Class 0 Recall": "89.25%",
                "Class 1 Recall": "30.47%",
                "Dangerous FP (0→1)": "43 (10.75%)"
            },
            {
                "Experiment": "Median RF, min_samples_leaf=2 (Imputation Study)",
                "Test Accuracy": "66.62%",
                "Macro F1": "0.5999",
                "ROC-AUC": "0.6492",
                "Class 0 Recall": "88.00%",
                "Class 1 Recall": "33.20%",
                "Dangerous FP (0→1)": "48 (12.00%)"
            },
            {
                "Experiment": "Iterative MICE RF, min_samples_leaf=2 (Imputation Study)",
                "Test Accuracy": "67.84%",
                "Macro F1": "0.6098",
                "ROC-AUC": "0.6492",
                "Class 0 Recall": "90.00%",
                "Class 1 Recall": "33.20%",
                "Dangerous FP (0→1)": "40 (10.00%)"
            }
        ]),
        use_container_width=True,
        hide_index=True
    )
    st.markdown(
        "💡 **Key Engineering Insight:** Single Decision Trees can produce high-confidence false predictions "
        "on individual samples due to localized leaf node class imbalances in the Kaggle training dataset. "
        "The 100-tree Random Forest ensemble dampens variance and provides the most stable classification probabilities."
    )

# -------------------------------------------------------------
# TAB 4: RISK
# -------------------------------------------------------------
with tab_risk:
    st.markdown("### 🛡️ Community Risk Monitoring & Station Triage")
    s_name = st.text_input("Monitoring Station Identifier:", value="Community Well #3 (Central Sector)")
    pop = st.number_input("Estimated Population Served:", value=3500, min_value=10, step=100)
    
    # Evaluate risk using Tab 1 sample inputs and the currently selected ML model
    tab4_ml = predict_sample(sample_inputs, model_choice)
    tab4_prob = tab4_ml["prob_potable"] if tab4_ml else 0.50
    risk_out = calculate_community_risk(sample_inputs, tab4_prob)
    
    g_col, rad_col = st.columns([1, 1])
    with g_col:
        st.plotly_chart(create_risk_gauge(risk_out["score"], risk_out["tier"], risk_out["color"]), use_container_width=True, key="tab4_risk_gauge")
        st.info(
            f"**Station Action Plan ({s_name} — Population Served: {int(pop):,}):**\n\n"
            f"**Risk Tier:** {risk_out['tier']} (Model: `{MODEL_REGISTRY[model_choice]['name']}`, P(Potable)={tab4_prob*100:.1f}%)\n\n"
            f"{risk_out['advisory']}"
        )
    with rad_col:
        st.plotly_chart(create_radar_chart(sample_inputs), use_container_width=True, key="tab4_radar_chart")

# -------------------------------------------------------------
# TAB 5: BATCH
# -------------------------------------------------------------
with tab_batch:
    st.markdown("### 📁 Batch CSV Assessment & Sensor Network Triage")
    batch_model_choice = st.selectbox(
        "Select Model for Batch Assessment:",
        list(MODEL_REGISTRY.keys()),
        format_func=lambda k: MODEL_REGISTRY[k]["name"],
        key="batch_model_selector"
    )

    up_file = st.file_uploader("Upload CSV containing the 9 physicochemical parameters:", type=["csv"])
    batch_df = None
    if up_file:
        batch_df = pd.read_csv(up_file)
    elif st.button("🧪 Run 20-Sample Demonstration Batch"):
        ds = load_csv_dataset()
        if ds is not None:
            batch_df = ds.sample(n=20, random_state=42)

    if batch_df is not None:
        try:
            res_b = evaluate_batch_dataframe(batch_df, batch_model_choice)
            n_total = len(res_b)
            n_potable = int((res_b["Potability_Prediction"] == "Potable").sum())
            n_non_potable = int((res_b["Potability_Prediction"] == "Non-Potable").sum())
            n_ood = int(res_b["OOD_Input_Flag"].sum())
            n_critical = int((res_b["NonPotable_Probability"] >= 0.70).sum())

            b1, b2, b3, b4, b5 = st.columns(5)
            with b1: render_metric_card("Total Samples", f"{n_total:,}", "Batch Size", "100% Evaluated", "#457b9d")
            with b2: render_metric_card("Potable Predictions", f"{n_potable:,}", f"{(n_potable/n_total)*100:.1f}%", "Screening Pass", "#2a9d8f")
            with b3: render_metric_card("Non-Potable Predictions", f"{n_non_potable:,}", f"{(n_non_potable/n_total)*100:.1f}%", "Priority Triage", "#e63946")
            with b4: render_metric_card("OOD Samples", f"{n_ood:,}", f"{(n_ood/n_total)*100:.1f}%", "Outside Train Range", "#fcbf49")
            with b5: render_metric_card("Critical Unsafe", f"{n_critical:,}", "P(Unsafe) ≥ 70%", "Immediate Action", "#f77f00")

            st.caption(
                "⚠️ **Batch Screening Notice:** Batch ML predictions are preliminary screening indicators only "
                "(61.4%–66.3% dataset accuracy). Always verify flagged or potable samples with certified laboratory testing."
            )
            st.dataframe(res_b, use_container_width=True)
        except ValueError as exc:
            st.error(f"❌ Batch validation error: {exc}")
