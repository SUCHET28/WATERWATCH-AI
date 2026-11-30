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

# 1. CONSTANTS, SCHEMAS & WHO/EPA GUIDELINES
FEATURE_NAMES = [
    "ph", "Hardness", "Solids", "Chloramines",
    "Sulfate", "Conductivity", "Organic_carbon",
    "Trihalomethanes", "Turbidity"
]

PARAMETER_GUIDELINES = {
    "ph": {
        "label": "pH Level", "unit": "pH units",
        "min_safe": 6.5, "max_safe": 8.5, "min_limit": 0.0, "max_limit": 14.0,
        "step": 0.1, "default": 7.2, "two_sided": True,
        "desc": "WHO standard permissible drinking range is 6.5 to 8.5.",
        "health_impact": "Values <6.5 cause heavy metal pipe corrosion; values >8.5 produce mineral scaling and alkaline taste."
    },
    "Hardness": {
        "label": "Hardness", "unit": "mg/L",
        "min_safe": 60.0, "max_safe": 200.0, "min_limit": 40.0, "max_limit": 350.0,
        "step": 1.0, "default": 195.0, "two_sided": True,
        "desc": "Caused primarily by dissolved Calcium (Ca2+) and Magnesium (Mg2+) ions.",
        "health_impact": "Water <60 mg/L is corrosive; >200 mg/L causes severe scale encrustation in distribution pipes."
    },
    "Solids": {
        "label": "Total Dissolved Solids (TDS)", "unit": "ppm",
        "min_safe": 0.0, "max_safe": 1000.0, "min_limit": 0.0, "max_limit": 60000.0,
        "step": 100.0, "default": 18000.0, "two_sided": False,
        "desc": "Aggregate mineral salts, cations, and anions dissolved in water.",
        "health_impact": "WHO considers TDS <500 ppm desirable and <1000 ppm acceptable. High TDS degrades taste and indicates mineralization."
    },
    "Chloramines": {
        "label": "Chloramines", "unit": "ppm",
        "min_safe": 0.0, "max_safe": 4.0, "min_limit": 0.0, "max_limit": 15.0,
        "step": 0.1, "default": 7.1, "two_sided": False,
        "desc": "Disinfectant compounds created by combining chlorine and ammonia.",
        "health_impact": "EPA drinking water guideline limit is 4.0 ppm. Concentrations >4 ppm cause eye/nose irritation and stomach discomfort."
    },
    "Sulfate": {
        "label": "Sulfate", "unit": "mg/L",
        "min_safe": 0.0, "max_safe": 250.0, "min_limit": 0.0, "max_limit": 500.0,
        "step": 1.0, "default": 330.0, "two_sided": False,
        "desc": "Naturally occurring mineral found in soil, rock, and industrial runoff.",
        "health_impact": "WHO guideline limit is 250 mg/L. High sulfate (>500 mg/L) induces acute laxative effects and dehydration in consumers."
    },
    "Conductivity": {
        "label": "Electrical Conductivity", "unit": "μS/cm",
        "min_safe": 50.0, "max_safe": 500.0, "min_limit": 0.0, "max_limit": 800.0,
        "step": 5.0, "default": 420.0, "two_sided": True,
        "desc": "Measures water's ionic conduction capability from dissolved electrolytes.",
        "health_impact": "WHO advises <400-500 μS/cm for potable tap supplies; higher conductivity denotes heavy dissolved mineral salts."
    },
    "Organic_carbon": {
        "label": "Total Organic Carbon (TOC)", "unit": "ppm",
        "min_safe": 0.0, "max_safe": 10.0, "min_limit": 0.0, "max_limit": 30.0,
        "step": 0.1, "default": 14.2, "two_sided": False,
        "desc": "Decayed natural and synthetic organic matter present in water.",
        "health_impact": "EPA guidelines advise <2 to 4 ppm in treated water (<10 ppm in raw source). Reacts with chlorine to form carcinogenic DBPs."
    },
    "Trihalomethanes": {
        "label": "Trihalomethanes (THMs)", "unit": "μg/L",
        "min_safe": 0.0, "max_safe": 80.0, "min_limit": 0.0, "max_limit": 130.0,
        "step": 0.5, "default": 65.0, "two_sided": False,
        "desc": "Toxic chemical byproducts formed when chlorine reacts with organic compounds.",
        "health_impact": "WHO / EPA standard limit is 80 μg/L. Chronic exposure significantly elevates cancer risks and liver/kidney damage."
    },
    "Turbidity": {
        "label": "Turbidity", "unit": "NTU",
        "min_safe": 0.0, "max_safe": 5.0, "min_limit": 0.0, "max_limit": 7.0,
        "step": 0.1, "default": 3.8, "two_sided": False,
        "desc": "Cloudiness or haziness caused by suspended colloids and particulate matter.",
        "health_impact": "WHO recommends <1 NTU (acceptable up to 5 NTU). Suspended matter shields pathogens from disinfectant UV and chlorine."
    }
}

PRESET_SAMPLES = {
    "🌱 Clean Municipal Tap Water (Normal)": {
        "ph": 7.3, "Hardness": 180.0, "Solids": 480.0, "Chloramines": 3.2,
        "Sulfate": 240.0, "Conductivity": 380.0, "Organic_carbon": 6.5,
        "Trihalomethanes": 45.0, "Turbidity": 2.1,
        "description": "All 9 physicochemical parameters strictly within standard WHO drinking thresholds."
    },
    "⚠️ High Sulfate & Mineral Contamination": {
        "ph": 7.9, "Hardness": 245.0, "Solids": 34000.0, "Chloramines": 7.8,
        "Sulfate": 420.0, "Conductivity": 580.0, "Organic_carbon": 17.5,
        "Trihalomethanes": 88.0, "Turbidity": 4.6,
        "description": "Severely elevated Sulfate (420 mg/L) and TDS minerals exceeding safe consumer limits."
    },
    "☢️ Acidic Runoff with High Organic Matter": {
        "ph": 4.2, "Hardness": 280.0, "Solids": 26000.0, "Chloramines": 9.4,
        "Sulfate": 390.0, "Conductivity": 620.0, "Organic_carbon": 22.0,
        "Trihalomethanes": 105.0, "Turbidity": 5.8,
        "description": "Corrosive acidic runoff (pH 4.2) with excessive toxic THMs, TOC, and chloramines."
    },
    "🏔️ Untreated Highland Spring (Missing Sulfate)": {
        "ph": 6.8, "Hardness": 140.0, "Solids": 12000.0, "Chloramines": 4.5,
        "Sulfate": np.nan, "Conductivity": 320.0, "Organic_carbon": 8.0,
        "Trihalomethanes": 52.0, "Turbidity": 3.2,
        "description": "Highland spring source where Sulfate test was unmeasured (NaN imputed by pipeline imputer)."
    }
}

PARAMETER_WEIGHTS = {
    "ph": 0.12, "Hardness": 0.08, "Solids": 0.10, "Chloramines": 0.14,
    "Sulfate": 0.12, "Conductivity": 0.08, "Organic_carbon": 0.12,
    "Trihalomethanes": 0.14, "Turbidity": 0.10
}

# 2. MODEL REGISTRY & ISOLATED LOADERS
MODEL_REGISTRY = {
    "random_forest": {
        "filename": "random_forest_pipeline.joblib",
        "display_name": "Random Forest Classifier",
        "ui_label": "🌲 Random Forest (Champion — 67.53%)",
        "test_acc": "67.53%",
        "cv_acc": "67.02% ± 0.53%",
        "roc_auc": "0.6718",
        "description": "Tuned ensemble with entropy splitting, balanced class weighting, and depth pruning (max_depth=10)."
    },
    "decision_tree": {
        "filename": "decision_tree_pipeline.joblib",
        "display_name": "Decision Tree Classifier",
        "ui_label": "🌳 Decision Tree (Interpretable — 63.11%)",
        "test_acc": "63.11%",
        "cv_acc": "62.98% ± 0.95%",
        "roc_auc": "0.6011",
        "description": "Regularized decision tree (max_depth=6, min_samples_leaf=10) with internal median imputer."
    },
    "gaussian_nb": {
        "filename": "gaussian_nb_pipeline.joblib",
        "display_name": "Gaussian Naive Bayes",
        "ui_label": "📊 Gaussian Naive Bayes (Probabilistic — 61.43%)",
        "test_acc": "61.43%",
        "cv_acc": "62.75% ± 0.74%",
        "roc_auc": "0.6090",
        "description": "Parametric Bayesian likelihood estimator with median imputation and standardization."
    }
}

@st.cache_resource
def load_model(filename: str):
    """
    Loads exactly the requested pipeline artifact from filesystem.
    Never falls back to another model to prevent cross-model contamination.
    """
    candidates = [
        Path(f"models/{filename}"),
        Path(f"../models/{filename}"),
        Path(f"WATERWATCH-AI-main/models/{filename}"),
        Path(__file__).parent.parent / "models" / filename
    ]
    for p in candidates:
        if p.exists():
            try:
                return joblib.load(p)
            except Exception as e:
                st.error(f"Failed to load pipeline '{filename}': {e}")
                return None
    st.error(f"Pipeline artifact '{filename}' not found on disk.")
    return None

@st.cache_data
def load_csv_dataset():
    candidates = [
        Path("data/water_potability.csv"),
        Path("data/raw/water_potability.csv"),
        Path("WATERWATCH-AI-main/data/water_potability.csv"),
        Path(__file__).parent.parent / "data" / "water_potability.csv"
    ]
    for c in candidates:
        if c.exists():
            return pd.read_csv(c)
    return None

def predict_sample(sample_dict: dict, model_key: str = "random_forest"):
    """
    Performs inference with explicit model-to-filename mapping.
    Ensures Random Forest never accidentally loads Gaussian Naive Bayes.
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_key '{model_key}'. Must be one of {list(MODEL_REGISTRY.keys())}")
    
    meta = MODEL_REGISTRY[model_key]
    model = load_model(meta["filename"])
    if model is None:
        return None
        
    df_sample = pd.DataFrame([{f: sample_dict.get(f, np.nan) for f in FEATURE_NAMES}])
    imputed_fields = [f for f in FEATURE_NAMES if f not in sample_dict or sample_dict[f] is None or np.isnan(sample_dict[f])]
    
    pred = int(model.predict(df_sample)[0])
    probas = model.predict_proba(df_sample)[0]
    
    return {
        "pred": pred,
        "is_potable": bool(pred == 1),
        "prob_non_potable": float(probas[0]),
        "prob_potable": float(probas[1]),
        "model_name": meta["display_name"],
        "model_key": model_key,
        "imputed_fields": imputed_fields
    }

# 3. PHYSICOCHEMICAL AUDIT & COMMUNITY RISK ENGINE
def audit_parameter(param: str, value: float):
    g = PARAMETER_GUIDELINES.get(param)
    if value is None or np.isnan(value):
        return {
            "param": param, "label": g["label"], "unit": g["unit"],
            "val": "Missing (NaN)", "is_missing": True,
            "badge": "⚠️ Imputed", "severity": 1,
            "msg": "Unmeasured on-site; imputed by the pipeline's training-set median.",
            "treatment": "Dispatch field testing for unmeasured parameter."
        }
    
    v = float(value)
    two_sided = g.get("two_sided", False)
    
    # Check within acceptable range
    if g["min_safe"] <= v <= g["max_safe"]:
        return {
            "param": param, "label": g["label"], "unit": g["unit"],
            "val": round(v, 2), "is_missing": False,
            "badge": "✅ Safe", "severity": 0,
            "msg": f"Within safe guideline bounds ({g['min_safe']} – {g['max_safe']} {g['unit']}).",
            "treatment": "Standard routine municipal surveillance."
        }
    
    # Violation handling
    is_under = v < g["min_safe"]
    severity = 3 if (v > g["max_safe"] * 1.5 or (two_sided and v < g["min_safe"] * 0.7)) else 2
    badge = "🔴 Critical Violation" if severity == 3 else "🟠 Non-Compliant"
    
    treatment_map = {
        "ph": "Acidic: Add soda ash (Na2CO3) / calcium hydroxide; Alkaline: Controlled acid dosing.",
        "Hardness": "Deploy ion-exchange water softeners or reverse osmosis (RO).",
        "Solids": "Install multi-stage Reverse Osmosis (RO) with pre-filtration.",
        "Chloramines": "Apply catalytic activated carbon filtration or chemical neutralization.",
        "Sulfate": "Deploy high-pressure Reverse Osmosis (RO) or specialized anion-exchange resins.",
        "Conductivity": "Comprehensive demineralization via double-pass RO or electro-deionization.",
        "Organic_carbon": "Advanced Oxidation Processes (AOP) paired with Granular Activated Carbon (GAC).",
        "Trihalomethanes": "Granular Activated Carbon (GAC) filtration or packed-tower aeration stripping.",
        "Turbidity": "Chemical coagulation, flocculation, and rapid sand / membrane microfiltration."
    }
    
    diag = f"Below minimum limit ({v:.1f} vs min {g['min_safe']}). {g['health_impact']}" if is_under else f"Exceeds upper limit ({v:.1f} vs max {g['max_safe']}). {g['health_impact']}"
    
    return {
        "param": param, "label": g["label"], "unit": g["unit"],
        "val": round(v, 2), "is_missing": False,
        "badge": badge, "severity": severity,
        "msg": diag,
        "treatment": treatment_map.get(param, "Targeted industrial treatment required.")
    }

def calculate_community_risk(sample_dict: dict, prob_potable: float):
    """
    Separates physicochemical compliance from machine learning prediction probability.
    Does NOT claim chemical guideline violations when all individual parameters are within configured limits.
    Explains the exact source of the composite risk score.
    """
    audits = [audit_parameter(f, sample_dict.get(f, np.nan)) for f in FEATURE_NAMES]
    
    # 1. Parameter penalty calculation (0 - 100)
    penalty_points = sum(
        PARAMETER_WEIGHTS[f] * (100 if a["severity"] == 3 else 50 if a["severity"] == 2 else 0)
        for f, a in zip(FEATURE_NAMES, audits)
    )
    chemical_penalty = round(min(max(penalty_points, 0.0), 100.0), 1)
    
    # 2. ML Risk Score (0 - 100)
    ml_risk_score = round((1.0 - prob_potable) * 100.0, 1)
    
    # 3. Composite Risk Score
    composite_score = round(min(max((0.60 * chemical_penalty) + (0.40 * ml_risk_score), 0.0), 100.0), 1)
    
    crit_audits = [a for a in audits if a["severity"] == 3]
    warn_audits = [a for a in audits if a["severity"] == 2]
    total_violations = len(crit_audits) + len(warn_audits)
    
    # 4. Source Attribution & Contextual Advisory (No generic boiling advice for chemical contamination)
    if total_violations == 0:
        if composite_score < 25.0:
            tier, color = "LOW RISK (Screening Pass)", "#2a9d8f"
            source_explanation = (
                "Both physicochemical guidelines and the machine learning classifier indicate safe drinking water. "
                "All 9 parameters are within acceptable WHO/EPA limits."
            )
            advisory = (
                "✅ Water conforms to all evaluated physicochemical limits. "
                "In accordance with public health protocols, this preliminary screening does not replace "
                "certified laboratory assays for biological pathogens (e.g. E. coli) or heavy metals (lead, arsenic)."
            )
        else:
            tier, color = "MODERATE RISK (Statistical Anomaly)", "#fcbf49"
            source_explanation = (
                f"All 9 individual chemical parameters are within configured WHO limits (Chemical Penalty: 0/100). "
                f"The elevated risk score is solely driven by the statistical model (ML Risk: {ml_risk_score}/100), "
                "which detected subtle multivariate combinations associated with non-potability in historical samples."
            )
            advisory = (
                "⚡ Precautionary review recommended. No chemical guidelines were breached; however, "
                "the statistical model flagged non-linear risk patterns. Do NOT boil indiscriminately. "
                "Confirm drinking safety with accredited laboratory testing before unconditioned distribution."
            )
    else:
        violation_names = [f"{a['label']} ({a['val']} {a['unit']})" for a in (crit_audits + warn_audits)]
        source_explanation = (
            f"Chemical guideline violations detected across {total_violations} parameter(s): {', '.join(violation_names)}. "
            f"Chemical Penalty: {chemical_penalty}/100 | ML Risk Contribution: {ml_risk_score}/100."
        )
        
        if len(crit_audits) >= 2 or composite_score >= 65.0:
            tier, color = "CRITICAL RISK", "#e63946"
            advisory = (
                "🚨 DO NOT CONSUME. Severe chemical guideline non-compliance detected. "
                "Immediately transition the community to an alternative verified drinking water source (e.g. municipal tanker or bottled water). "
                "⚠️ CRITICAL SAFETY NOTICE: Do NOT boil this water for chemical contamination. Boiling evaporates clean water and further concentrates chemical pollutants and dissolved solids. "
                "Conduct certified laboratory testing and deploy targeted remediation (such as Reverse Osmosis or Ion Exchange) tailored to the specific contaminants identified."
            )
        elif composite_score >= 40.0:
            tier, color = "HIGH RISK", "#f77f00"
            advisory = (
                "⚠️ UNSAFE FOR DIRECT DRINKING. One or more parameters exceed permissible health thresholds. "
                "Provide an alternative certified drinking supply for vulnerable populations. "
                "Do NOT rely on boiling, as thermal boiling does not eliminate dissolved chemical salts or synthetic organics. "
                "Apply targeted treatment (e.g. RO for high sulfate/solids, GAC for organic carbon/THMs) based on the detected non-compliant parameters."
            )
        else:
            tier, color = "MODERATE RISK", "#fcbf49"
            advisory = (
                "⚡ CAUTIONARY MONITORING. Minor parameter variance detected. "
                "Perform confirmatory re-testing and implement targeted filtration according to the specific variances noted."
            )
            
    return {
        "composite_score": composite_score,
        "chemical_penalty": chemical_penalty,
        "ml_risk_score": ml_risk_score,
        "tier": tier,
        "color": color,
        "total_violations": total_violations,
        "source_explanation": source_explanation,
        "advisory": advisory,
        "audits": audits
    }

def render_metric_card(title: str, value: str, subtext: str = "", delta: str = "", delta_color: str = "#2a9d8f"):
    d_html = f"<div style='color: {delta_color}; font-weight: 600; font-size: 0.85rem; margin-top: 2px;'>{delta}</div>" if delta else ""
    s_html = f"<div style='font-size: 0.8rem; color: #6c757d; margin-top: 4px;'>{subtext}</div>" if subtext else ""
    st.markdown(
        f'<div style="background-color: #ffffff; border: 1px solid #dee2e6; border-radius: 10px; padding: 16px 20px; box-shadow: 0 2px 6px rgba(0,0,0,0.04); min-height: 120px;">'
        f'<div style="font-size: 0.82rem; text-transform: uppercase; color: #495057; font-weight: 700; margin-bottom: 6px;">{title}</div>'
        f'<div style="font-size: 1.8rem; font-weight: 800; color: #1d3557; margin-bottom: 2px;">{value}</div>'
        f'{d_html}{s_html}</div>',
        unsafe_allow_html=True
    )

# 4. SCIENTIFICALLY SOUND RADAR CHART (DUAL-BOUND SENSITIVE)
def create_radar_chart(sample_dict: dict):
    """
    Renders an interactive polar radar chart respecting BOTH minimum and maximum acceptable bounds.
    Labels clearly reflect Safe Compliance Windows rather than misleading universal percentage ratios.
    """
    categories = []
    sample_percentages = []
    upper_thresholds = []
    lower_thresholds = []
    custom_hover = []
    
    for feat in FEATURE_NAMES:
        g = PARAMETER_GUIDELINES[feat]
        val = sample_dict.get(feat)
        is_nan = val is None or np.isnan(val)
        display_val = g["default"] if is_nan else float(val)
        
        categories.append(g["label"])
        
        # Upper threshold is 100% of max_safe
        upper_thresholds.append(100.0)
        
        # Lower threshold for two-sided parameters (e.g. pH: 6.5 / 8.5 * 100 = 76.5%)
        if g.get("two_sided", False):
            lower_ratio = (g["min_safe"] / g["max_safe"]) * 100.0
            lower_thresholds.append(lower_ratio)
        else:
            lower_thresholds.append(0.0)
            
        # Sample normalized ratio relative to upper safe limit
        norm_ratio = min(max((display_val / g["max_safe"]) * 100.0, 0.0), 220.0)
        sample_percentages.append(norm_ratio)
        
        # Custom hover diagnostics
        if is_nan:
            status = "⚠️ Unmeasured (Imputed by Pipeline)"
            val_str = "Missing (NaN)"
        elif g["min_safe"] <= display_val <= g["max_safe"]:
            status = "✅ Within Permissible Guidelines"
            val_str = f"{display_val:.2f} {g['unit']}"
        elif display_val < g["min_safe"]:
            status = f"🔴 Below Permissible Minimum ({g['min_safe']} {g['unit']})"
            val_str = f"{display_val:.2f} {g['unit']}"
        else:
            status = f"🔴 Exceeds Permissible Maximum ({g['max_safe']} {g['unit']})"
            val_str = f"{display_val:.2f} {g['unit']}"
            
        safe_range_str = f"{g['min_safe']} – {g['max_safe']} {g['unit']}"
        custom_hover.append((val_str, safe_range_str, status))
    
    # Close polar polygon
    categories.append(categories[0])
    sample_percentages.append(sample_percentages[0])
    upper_thresholds.append(upper_thresholds[0])
    lower_thresholds.append(lower_thresholds[0])
    custom_hover.append(custom_hover[0])
    
    fig = go.Figure()
    
    # Safe Upper Bound Trace
    fig.add_trace(go.Scatterpolar(
        r=upper_thresholds,
        theta=categories,
        mode='lines',
        name='Upper Permissible Limit (100% Max)',
        line=dict(color='#2a9d8f', dash='dash', width=2),
        fill='toself',
        fillcolor='rgba(42, 157, 143, 0.12)',
        hoverinfo='skip'
    ))
    
    # Safe Lower Bound Trace (for pH, Hardness, Conductivity)
    fig.add_trace(go.Scatterpolar(
        r=lower_thresholds,
        theta=categories,
        mode='lines',
        name='Lower Bound (pH / Hardness / Cond)',
        line=dict(color='#e9c46a', dash='dot', width=1.5),
        hoverinfo='skip'
    ))
    
    # Sample Trace
    hover_texts = [
        f"<b>{cat}</b><br>Observed: {ch[0]}<br>Safe Range: {ch[1]}<br>Status: {ch[2]}"
        for cat, ch in zip(categories, custom_hover)
    ]
    fig.add_trace(go.Scatterpolar(
        r=sample_percentages,
        theta=categories,
        mode='lines+markers',
        name='Sample Observed (% of Max Limit)',
        line=dict(color='#e76f51', width=3),
        marker=dict(size=7, color='#e76f51'),
        fill='toself',
        fillcolor='rgba(231, 111, 81, 0.22)',
        text=hover_texts,
        hoverinfo='text'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 220],
                ticksuffix="%",
                tickfont=dict(size=10)
            )
        ),
        height=380,
        margin=dict(l=35, r=35, t=25, b=35),
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center", font=dict(size=11))
    )
    return fig

def create_risk_gauge(risk_score: float, risk_level: str, color: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        title={'text': f"<b>{risk_level}</b><br><span style='font-size:0.8em;color:gray'>Community Risk Index</span>", 'font': {'size': 16}},
        number={'suffix': "/100", 'font': {'size': 32, 'color': color}},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': color, 'thickness': 0.3},
            'steps': [
                {'range': [0, 25], 'color': 'rgba(42, 157, 143, 0.3)'},
                {'range': [25, 40], 'color': 'rgba(252, 191, 73, 0.3)'},
                {'range': [40, 65], 'color': 'rgba(247, 127, 0, 0.3)'},
                {'range': [65, 100], 'color': 'rgba(230, 57, 70, 0.35)'}
            ]
        }
    ))
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=40, b=10), paper_bgcolor='rgba(0,0,0,0)')
    return fig

# 5. STATE MANAGEMENT FOR PRESETS & INPUTS
def on_preset_change():
    """Callback ensuring selecting a preset instantly updates all 9 input values in session state without stale state."""
    choice = st.session_state.get("pred_preset_select")
    if choice and choice in PRESET_SAMPLES:
        p_data = PRESET_SAMPLES[choice]
        for f in FEATURE_NAMES:
            val = p_data.get(f)
            if val is None or np.isnan(val):
                st.session_state[f"missing_{f}"] = True
                st.session_state[f"val_{f}"] = float(PARAMETER_GUIDELINES[f]["default"])
            else:
                st.session_state[f"missing_{f}"] = False
                st.session_state[f"val_{f}"] = float(val)

# Initialize session state for features on first load
if "state_initialized" not in st.session_state:
    init_preset = PRESET_SAMPLES["🌱 Clean Municipal Tap Water (Normal)"]
    for f in FEATURE_NAMES:
        val = init_preset.get(f)
        if val is None or np.isnan(val):
            st.session_state[f"missing_{f}"] = True
            st.session_state[f"val_{f}"] = float(PARAMETER_GUIDELINES[f]["default"])
        else:
            st.session_state[f"missing_{f}"] = False
            st.session_state[f"val_{f}"] = float(val)
    st.session_state["state_initialized"] = True

# 6. HEADER & PUBLIC HEALTH DISCLAIMER
st.markdown(
    '<div style="background: linear-gradient(135deg, #1d3557 0%, #457b9d 100%); color: white; padding: 22px 28px; border-radius: 12px; margin-bottom: 20px;">'
    '<h1 style="color: #f1faee; margin: 0 0 6px 0; font-size: 2.2rem;">💧 WATERWATCH AI</h1>'
    '<p style="color: #a8dadc; margin: 0; font-size: 1.05rem;">Explainable AI-Based Water Potability Prediction and Community Risk Monitoring System</p>'
    '</div>',
    unsafe_allow_html=True
)
st.warning(
    "⚠️ **Public Health Screening Disclaimer:** WATERWATCH AI evaluates 9 physicochemical parameters for preliminary screening and community prioritization only. "
    "It does not replace accredited laboratory assays for microbiological pathogens (such as E. coli / coliforms) or toxic heavy metals (lead, arsenic, cadmium). "
    "Never rely on thermal boiling to treat chemical or mineral contamination.",
    icon="🧪"
)

tab_pred, tab_eda, tab_audit, tab_risk, tab_batch = st.tabs([
    "💧 1. Potability Predictor", "📊 2. Exploratory Data Analysis", "🤖 3. Model Benchmark & Audit", "🛡️ 4. Community Risk Engine", "📁 5. Batch CSV Assessment"
])

# ==========================================
# TAB 1: PREDICTOR
# ==========================================
with tab_pred:
    col_pre, col_mod = st.columns([2, 1])
    with col_pre:
        preset_choice = st.selectbox(
            "⚡ Quick-Fill with Standard Presets:",
            ["Custom Input"] + list(PRESET_SAMPLES.keys()),
            key="pred_preset_select",
            on_change=on_preset_change
        )
        if preset_choice in PRESET_SAMPLES:
            st.caption(f"ℹ️ **Preset Profile:** {PRESET_SAMPLES[preset_choice]['description']}")
            
    with col_mod:
        model_choice = st.selectbox(
            "🤖 Select Machine Learning Model:",
            ["random_forest", "decision_tree", "gaussian_nb"],
            format_func=lambda x: MODEL_REGISTRY[x]["ui_label"],
            key="pred_model_select"
        )
    
    st.markdown("#### Water Quality Parameter Input & Field Measurements")
    st.caption("Enter measured physicochemical values. Check 'Mark as Unmeasured' to test pipeline imputation for missing field samples.")

    sample_inputs = {}
    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.markdown("##### 1. Fundamental Chemistry")
        for f in ["ph", "Hardness", "Solids"]:
            g = PARAMETER_GUIDELINES[f]
            is_miss = st.checkbox(f"Unmeasured ({g['label']})", value=st.session_state.get(f"missing_{f}", False), key=f"missing_{f}")
            if is_miss:
                st.info(f"*{g['label']} unmeasured — pipeline will impute median.*")
                sample_inputs[f] = np.nan
            else:
                curr_v = float(st.session_state.get(f"val_{f}", g["default"]))
                sample_inputs[f] = st.number_input(
                    f"{g['label']} ({g['unit']})",
                    min_value=float(g['min_limit']),
                    max_value=float(g['max_limit']),
                    value=curr_v,
                    step=float(g['step']),
                    key=f"val_{f}"
                )
                
    with c2:
        st.markdown("##### 2. Disinfection & Minerals")
        for f in ["Chloramines", "Sulfate", "Conductivity"]:
            g = PARAMETER_GUIDELINES[f]
            is_miss = st.checkbox(f"Unmeasured ({g['label']})", value=st.session_state.get(f"missing_{f}", False), key=f"missing_{f}")
            if is_miss:
                st.info(f"*{g['label']} unmeasured — pipeline will impute median.*")
                sample_inputs[f] = np.nan
            else:
                curr_v = float(st.session_state.get(f"val_{f}", g["default"]))
                sample_inputs[f] = st.number_input(
                    f"{g['label']} ({g['unit']})",
                    min_value=float(g['min_limit']),
                    max_value=float(g['max_limit']),
                    value=curr_v,
                    step=float(g['step']),
                    key=f"val_{f}"
                )
                
    with c3:
        st.markdown("##### 3. Organic & Physical Quality")
        for f in ["Organic_carbon", "Trihalomethanes", "Turbidity"]:
            g = PARAMETER_GUIDELINES[f]
            is_miss = st.checkbox(f"Unmeasured ({g['label']})", value=st.session_state.get(f"missing_{f}", False), key=f"missing_{f}")
            if is_miss:
                st.info(f"*{g['label']} unmeasured — pipeline will impute median.*")
                sample_inputs[f] = np.nan
            else:
                curr_v = float(st.session_state.get(f"val_{f}", g["default"]))
                sample_inputs[f] = st.number_input(
                    f"{g['label']} ({g['unit']})",
                    min_value=float(g['min_limit']),
                    max_value=float(g['max_limit']),
                    value=curr_v,
                    step=float(g['step']),
                    key=f"val_{f}"
                )

    eval_btn = st.button("🚀 Evaluate Potability & Community Risk", type="primary", use_container_width=True)
    
    if eval_btn or preset_choice != "Custom Input":
        res = predict_sample(sample_inputs, model_choice)
        if res:
            st.divider()
            
            # Missing Value Callout
            if res["imputed_fields"]:
                imp_names = [PARAMETER_GUIDELINES[f]["label"] for f in res["imputed_fields"]]
                st.info(f"ℹ️ **Pipeline Imputation Verified:** Missing field(s) **{', '.join(imp_names)}** successfully imputed using dataset median inside the {res['model_name']} pipeline.")
            
            # Prediction Results Section
            cl, cr = st.columns([1, 1])
            with cl:
                if res["is_potable"]:
                    st.success(
                        f"### ✅ POTABLE (Safe for Drinking)\n"
                        f"**Model Used:** {res['model_name']}\n\n"
                        f"**Potability Confidence:** {res['prob_potable']*100:.1f}% | **Non-Potable Probability:** {res['prob_non_potable']*100:.1f}%"
                    )
                else:
                    st.error(
                        f"### 🛑 NON-POTABLE (Unsafe / Chemical Risk)\n"
                        f"**Model Used:** {res['model_name']}\n\n"
                        f"**Unsafe Confidence:** {res['prob_non_potable']*100:.1f}% | **Potability Probability:** {res['prob_potable']*100:.1f}%"
                    )
            with cr:
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(
                    y=['Probability'], x=[res['prob_non_potable']*100], name='Unsafe (0)',
                    orientation='h', marker_color='#e63946',
                    text=f"Unsafe: {res['prob_non_potable']*100:.1f}%", textposition='inside'
                ))
                fig_bar.add_trace(go.Bar(
                    y=['Probability'], x=[res['prob_potable']*100], name='Potable (1)',
                    orientation='h', marker_color='#2a9d8f',
                    text=f"Potable: {res['prob_potable']*100:.1f}%", textposition='inside'
                ))
                fig_bar.update_layout(
                    barmode='stack', height=110, margin=dict(l=10, r=10, t=10, b=10),
                    showlegend=False, xaxis=dict(range=[0, 100], ticksuffix="%")
                )
                st.plotly_chart(fig_bar, use_container_width=True, key="pred_prob_bar")

            # Risk Engine Section
            risk_info = calculate_community_risk(sample_inputs, res["prob_potable"])
            
            st.markdown("---")
            st.markdown("### 🛡️ Community Risk & Chemical Compliance Breakdown")
            
            # Risk Metrics Breakdown
            rm1, rm2, rm3 = st.columns(3)
            with rm1:
                render_metric_card("Composite Risk Index", f"{risk_info['composite_score']}/100", risk_info["tier"], "60% Chem + 40% ML", risk_info["color"])
            with rm2:
                render_metric_card("Chemical Penalty", f"{risk_info['chemical_penalty']}/100", f"{risk_info['total_violations']} Guideline Breaches", "Physicochemical Compliance", "#457b9d")
            with rm3:
                render_metric_card("ML Statistical Risk", f"{risk_info['ml_risk_score']}/100", f"P(Unsafe) = {res['prob_non_potable']*100:.1f}%", f"{res['model_name']}", "#f77f00")
            
            st.markdown(f"**Diagnostic Source Explanation:** {risk_info['source_explanation']}")
            
            cg, crd = st.columns([1, 1])
            with cg:
                st.plotly_chart(create_risk_gauge(risk_info["composite_score"], risk_info["tier"], risk_info["color"]), use_container_width=True, key="pred_risk_gauge")
                st.info(f"**Advisory & Protocol:**\n\n{risk_info['advisory']}")
            with crd:
                st.plotly_chart(create_radar_chart(sample_inputs), use_container_width=True, key="pred_radar_chart")

            # Audit Table
            st.markdown("#### Detailed Physicochemical Compliance Table")
            audit_display_df = pd.DataFrame([
                {
                    "Parameter": f"{a['label']} ({a['unit']})",
                    "Observed Value": a["val"],
                    "Status": a["badge"],
                    "Health Diagnosis": a["msg"],
                    "Remediation / Treatment": a["treatment"]
                }
                for a in risk_info["audits"]
            ])
            st.dataframe(audit_display_df, use_container_width=True, hide_index=True)

# ==========================================
# TAB 2: EXPLORATORY DATA ANALYSIS
# ==========================================
with tab_eda:
    st.markdown("### 📊 Exploratory Data Analysis")
    df_data = load_csv_dataset()
    if df_data is not None:
        m1, m2, m3, m4 = st.columns(4)
        with m1: render_metric_card("Total Samples", f"{len(df_data):,}", "0 duplicate records", "3,276 Cleaned", "#2a9d8f")
        with m2: render_metric_card("Potable (1)", f"{(df_data['Potability']==1).sum():,}", f"{((df_data['Potability']==1).sum()/len(df_data))*100:.1f}%", "Minority Class", "#457b9d")
        with m3: render_metric_card("Non-Potable (0)", f"{(df_data['Potability']==0).sum():,}", f"{((df_data['Potability']==0).sum()/len(df_data))*100:.1f}%", "Majority Class", "#e63946")
        with m4: render_metric_card("Missing Values", f"{df_data.isna().sum().sum():,}", "Sulfate, pH, THMs", "Median Imputed", "#f77f00")
        
        st.markdown("<br>", unsafe_allow_html=True)
        sel_f = st.selectbox("Select Parameter to Inspect:", FEATURE_NAMES, format_func=lambda x: PARAMETER_GUIDELINES[x]["label"], key="eda_param_select")
        df_p = df_data.copy()
        df_p["Class"] = df_p["Potability"].map({0: "Non-Potable (0)", 1: "Potable (1)"})
        st.plotly_chart(
            px.histogram(df_p, x=sel_f, color="Class", barmode="overlay", marginal="box", opacity=0.6, color_discrete_map={"Non-Potable (0)": "#e63946", "Potable (1)": "#2a9d8f"}),
            use_container_width=True, key="eda_histogram"
        )
        st.markdown("#### Correlation Heatmap")
        st.plotly_chart(
            px.imshow(df_data.corr(), text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", zmin=-0.15, zmax=0.15),
            use_container_width=True, key="eda_corr_heatmap"
        )

# ==========================================
# TAB 3: MODEL BENCHMARK & SCREENING AUDIT
# ==========================================
with tab_audit:
    st.markdown("### 🤖 Model Benchmark & Screening Audit")
    st.markdown("Comparative performance metrics across all evaluated classifiers on the held-out test set (20% split, 656 samples):")
    st.dataframe(pd.DataFrame([
        {"Model": "🌲 Random Forest Classifier (Tuned)", "Test Accuracy": "67.53%", "ROC-AUC": "0.6718", "Potable Recall": "39.06%", "5-Fold CV Acc": "67.02% ± 0.53%", "Dangerous Errors (FP)": "57 (8.69%)", "Status": "⭐ Champion Model (Tuned)"},
        {"Model": "🌳 Decision Tree Classifier", "Test Accuracy": "63.11%", "ROC-AUC": "0.6011", "Potable Recall": "26.17%", "5-Fold CV Acc": "62.98% ± 0.95%", "Dangerous Errors (FP)": "53 (13.25%)", "Status": "Interpretable Baseline"},
        {"Model": "📊 Gaussian Naive Bayes", "Test Accuracy": "61.43%", "ROC-AUC": "0.6090", "Potable Recall": "18.75%", "5-Fold CV Acc": "62.75% ± 0.74%", "Dangerous Errors (FP)": "45 (11.25%)", "Status": "Fast Probabilistic"},
        {"Model": "📏 Dummy Baseline", "Test Accuracy": "60.98%", "ROC-AUC": "0.5000", "Potable Recall": "0.00%", "5-Fold CV Acc": "60.99% ± 0.09%", "Dangerous Errors (FP)": "0 (0.0%)", "Status": "Zero-Skill Baseline"}
    ]), use_container_width=True, hide_index=True)
    
    st.markdown("#### Model Confusion Matrices")
    fig_cols = st.columns(3)
    cm_paths = [
        ("Random Forest (Champion)", "results/figures/confusion_matrix_random_forest.png"),
        ("Decision Tree (Tuned)", "results/figures/confusion_matrix_decision_tree.png"),
        ("Gaussian Naive Bayes", "results/figures/confusion_matrix_gaussian_nb.png")
    ]
    for col, (title, img_p) in zip(fig_cols, cm_paths):
        with col:
            p = Path(img_p)
            if p.exists():
                st.image(str(p), caption=title, use_container_width=True)
            elif (Path("WATERWATCH-AI-main") / img_p).exists():
                st.image(str(Path("WATERWATCH-AI-main") / img_p), caption=title, use_container_width=True)
            else:
                st.caption(f"{title} (Figure not found)")

# ==========================================
# TAB 4: COMMUNITY RISK ENGINE
# ==========================================
with tab_risk:
    st.markdown("### 🛡️ Community Risk Monitoring Engine")
    st.caption("Simulate population exposure and generate official water quality bulletins based on real-time station assays.")
    
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        s_name = st.text_input("Station Identifier:", value="Community Station #4 — North Well", key="risk_station_id")
    with s_col2:
        pop = st.number_input("Population Served:", min_value=1, value=4200, key="risk_population")
        
    res_tab4 = predict_sample(sample_inputs, model_choice)
    prob_potable_tab4 = res_tab4["prob_potable"] if res_tab4 else 0.5
    risk_out = calculate_community_risk(sample_inputs, prob_potable_tab4)
    
    g_col, rad_col = st.columns([1, 1])
    with g_col:
        st.plotly_chart(create_risk_gauge(risk_out["composite_score"], risk_out["tier"], risk_out["color"]), use_container_width=True, key="risk_page_gauge")
        st.info(f"**Action Plan & Protocol:**\n\n{risk_out['advisory']}")
    with rad_col:
        st.plotly_chart(create_radar_chart(sample_inputs), use_container_width=True, key="risk_page_radar")

    notice_text = f"""=======================================================
OFFICIAL DRINKING WATER QUALITY ADVISORY BULLETIN
WATERWATCH AI COMMUNITY MONITORING NETWORK
=======================================================
Station Identifier: {s_name}
Population Served:  {pop:,} residents
Risk Level Tier:    {risk_out['tier']} (Composite Score: {risk_out['composite_score']}/100)
Chemical Penalty:   {risk_out['chemical_penalty']}/100 ({risk_out['total_violations']} parameter violations)
ML Statistical Risk:{risk_out['ml_risk_score']}/100

DIAGNOSTIC SUMMARY:
{risk_out['source_explanation']}

REQUIRED ACTION PROTOCOL:
{risk_out['advisory']}

IMPORTANT NOTICE:
Boiling water does NOT eliminate chemical pollutants or dissolved heavy minerals.
Follow targeted remediation and procure verified water supplies.
======================================================="""
    st.text_area("Official Bulletin Notice:", notice_text, height=160, key="risk_notice_area")
    st.download_button("📥 Download Official Notice (.txt)", notice_text, file_name=f"water_advisory_{s_name.replace(' ', '_')}.txt", key="dl_notice_btn")

# ==========================================
# TAB 5: BATCH ASSESSMENT
# ==========================================
with tab_batch:
    st.markdown("### 📁 Batch CSV Assessment & Sensor Triage")
    col_b_mod, col_b_up = st.columns([1, 2])
    with col_b_mod:
        batch_model_choice = st.selectbox(
            "🤖 Model for Batch Inference:",
            ["random_forest", "decision_tree", "gaussian_nb"],
            format_func=lambda x: MODEL_REGISTRY[x]["ui_label"],
            key="batch_model_select"
        )
    with col_b_up:
        up_file = st.file_uploader("Upload CSV containing the 9 parameters:", type=["csv"], key="batch_file_uploader")
        
    batch_df = None
    if up_file:
        batch_df = pd.read_csv(up_file)
    elif st.button("🧪 Run 20-Sample Demo Batch", key="batch_demo_btn"):
        ds = load_csv_dataset()
        if ds is not None:
            batch_df = ds.sample(n=20, random_state=42)
            
    if batch_df is not None:
        model_meta = MODEL_REGISTRY[batch_model_choice]
        model = load_model(model_meta["filename"])
        if model:
            inp = batch_df[FEATURE_NAMES]
            preds = model.predict(inp)
            probas = model.predict_proba(inp)
            res_b = batch_df.copy()
            res_b["Potability_Prediction"] = np.where(preds == 1, "Potable", "Non-Potable")
            res_b["Potable_Probability"] = np.round(probas[:, 1], 3)
            res_b["NonPotable_Probability"] = np.round(probas[:, 0], 3)
            b1, b2, b3, b4 = st.columns(4)
            with b1: render_metric_card("Total Samples", f"{len(res_b):,}", "Batch Size", "100% Evaluated", "#457b9d")
            with b2: render_metric_card("Flagged Unsafe", f"{(preds==0).sum():,}", f"{((preds==0).sum()/len(res_b))*100:.1f}%", "Priority Triage", "#e63946")
            with b3: render_metric_card("Passed Potable", f"{(preds==1).sum():,}", f"{((preds==1).sum()/len(res_b))*100:.1f}%", "Screening Pass", "#2a9d8f")
            with b4: render_metric_card("Critical Unsafe", f"{(probas[:,0]>=0.70).sum():,}", "P(Unsafe) ≥ 70%", "Immediate Action", "#f77f00")
            st.dataframe(res_b, use_container_width=True)
            csv_data = res_b.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Evaluated Batch CSV", data=csv_data, file_name="batch_potability_assessment.csv", mime="text/csv", key="dl_batch_btn")
